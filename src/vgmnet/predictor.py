"""High-level pretrained VGM-Net inference API."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from .features import MODEL_FEATURE_COLUMNS, RAW_INPUT_COLUMNS, build_model_features
from .model import GroupedMTLMLP


DEFAULT_ASSET_DIRECTORY = Path(__file__).resolve().parent / "assets"


def resolve_device(requested: str) -> torch.device:
    """Resolve and validate a user-requested inference device."""
    normalized = requested.strip().lower()
    if normalized == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if normalized.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    if normalized == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is None or not mps.is_available():
            raise RuntimeError("MPS was requested but is not available.")
    return torch.device(normalized)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required model asset not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        values = json.load(handle)
    if not isinstance(values, dict):
        raise ValueError(f"Model asset must contain a JSON object: {path}")
    return values


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class VGMNetPredictor:
    """Load the released model once and predict one or more CSV rows."""

    def __init__(
        self,
        *,
        asset_directory: str | Path | None = None,
        device: str = "auto",
        batch_size: int = 4096,
        verify_checksum: bool = True,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")

        self.asset_directory = Path(
            asset_directory if asset_directory is not None else DEFAULT_ASSET_DIRECTORY
        ).expanduser().resolve()
        self.device = resolve_device(device)
        self.batch_size = int(batch_size)

        self.config = _read_json(self.asset_directory / "model_config.json")
        self.scalers = _read_json(self.asset_directory / "scalers.json")
        checkpoint_path = self.asset_directory / self.config["checkpoint_file"]

        expected_features = list(self.config["feature_columns"])
        if expected_features != MODEL_FEATURE_COLUMNS:
            raise ValueError(
                "The model configuration feature order does not match this "
                "software version."
            )
        if list(self.scalers["feature_cols"]) != expected_features:
            raise ValueError("Scaler feature order does not match model_config.json.")

        self.target_columns = list(self.config["target_columns"])
        if list(self.scalers["target_cols"]) != self.target_columns:
            raise ValueError("Scaler target order does not match model_config.json.")

        if verify_checksum:
            actual = _sha256(checkpoint_path)
            expected = str(self.config["checkpoint_sha256"])
            if actual != expected:
                raise ValueError(
                    "Checkpoint SHA-256 mismatch. The model asset may be damaged "
                    "or may not belong to this release."
                )

        architecture = self.config["architecture"]
        self.model = GroupedMTLMLP(
            in_dim=len(expected_features),
            task_names=self.target_columns,
            shared_hidden=int(architecture["shared_hidden"]),
            shared_layers=int(architecture["shared_layers"]),
            peak_hidden=int(architecture["peak_hidden"]),
            peak_mid=int(architecture["peak_mid"]),
            shape_hidden=int(architecture["shape_hidden"]),
            shape_mid=int(architecture["shape_mid"]),
            dropout=float(architecture["dropout"]),
        )

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            checkpoint = checkpoint["state_dict"]
        if not isinstance(checkpoint, dict):
            raise TypeError("The checkpoint does not contain a state dictionary.")
        self.model.load_state_dict(checkpoint, strict=True)
        self.model.to(self.device)
        self.model.eval()

        self.input_mean = np.asarray(
            self.scalers["x_scaler"]["mean"], dtype=np.float32
        )
        self.input_std = np.asarray(
            self.scalers["x_scaler"]["std"], dtype=np.float32
        )
        self.target_mean = np.asarray(
            self.scalers["y_scaler_train_space"]["mean"], dtype=np.float32
        )
        self.target_std = np.asarray(
            self.scalers["y_scaler_train_space"]["std"], dtype=np.float32
        )
        expected_shape = (len(expected_features),)
        if self.input_mean.shape != expected_shape or self.input_std.shape != expected_shape:
            raise ValueError("Input scaler dimensions do not match the model features.")
        target_shape = (len(self.target_columns),)
        if self.target_mean.shape != target_shape or self.target_std.shape != target_shape:
            raise ValueError("Target scaler dimensions do not match model outputs.")
        if np.any(self.input_std <= 0.0) or np.any(self.target_std <= 0.0):
            raise ValueError("Scaler standard deviations must be positive.")

    @torch.inference_mode()
    def predict_dataframe(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Predict five physical parameters without reordering input rows."""
        feature_frame = build_model_features(frame)
        raw_features = feature_frame.to_numpy(dtype=np.float32)
        standardized = (raw_features - self.input_mean) / self.input_std

        batches: list[np.ndarray] = []
        for start in range(0, len(standardized), self.batch_size):
            stop = min(start + self.batch_size, len(standardized))
            batch = torch.from_numpy(standardized[start:stop]).to(self.device)
            batches.append(self.model(batch).detach().cpu().numpy())
        standardized_predictions = np.concatenate(batches, axis=0)

        train_space = standardized_predictions * self.target_std + self.target_mean
        physical = train_space.astype(np.float32, copy=True)
        physical[:, 0] = np.exp(np.minimum(train_space[:, 0], np.float32(20.0)))
        physical[:, 0:3] = np.maximum(physical[:, 0:3], np.float32(1e-6))
        physical[:, 3:5] = np.clip(
            physical[:, 3:5], np.float32(-1.0), np.float32(1.0)
        )
        return pd.DataFrame(
            physical,
            columns=self.target_columns,
            index=frame.index,
        )

    def predict_csv(
        self,
        input_path: str | Path,
        output_path: str | Path,
        *,
        include_input: bool = False,
        overwrite: bool = False,
    ) -> pd.DataFrame:
        """Read an input CSV, predict, and save a UTF-8 output CSV."""
        source = Path(input_path).expanduser().resolve()
        destination = Path(output_path).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"Input CSV not found: {source}")
        if destination.exists() and not overwrite:
            raise FileExistsError(
                f"Output already exists: {destination}. Use --overwrite to replace it."
            )

        frame = pd.read_csv(source)
        predictions = self.predict_dataframe(frame)
        if include_input:
            output = pd.concat(
                [
                    frame.loc[:, RAW_INPUT_COLUMNS].reset_index(drop=True),
                    predictions.reset_index(drop=True),
                ],
                axis=1,
            )
        else:
            output = predictions.reset_index(drop=True)

        destination.parent.mkdir(parents=True, exist_ok=True)
        output.to_csv(destination, index=False)
        return output

