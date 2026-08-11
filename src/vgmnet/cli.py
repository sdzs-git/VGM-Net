"""Command-line interface for unified VGM-Net/GM-Net inference."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from . import __version__
from .features import InputValidationError
from .predictor import VGMNetPredictor


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vgmnet-predict",
        description=(
            "Infer NmF2, hmF2, H0, a1, and a2 from a prepared CSV using "
            "VGM-Net when GIMVTEC > 0 and GM-Net when GIMVTEC <= 0."
        ),
    )
    parser.add_argument("--input", required=True, help="Path to the input CSV.")
    parser.add_argument(
        "--output",
        default="predictions.csv",
        help="Output CSV path (default: predictions.csv).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Inference device: auto, cpu, cuda, cuda:N, or mps.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4096,
        help="Inference batch size (default: 4096).",
    )
    parser.add_argument(
        "--asset-directory",
        type=Path,
        help="Optional directory containing both model configs, scalers, and checkpoints.",
    )
    parser.add_argument(
        "--include-input",
        action="store_true",
        help="Copy the eight required inputs into the output before the five predictions.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing output file.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        predictor = VGMNetPredictor(
            asset_directory=args.asset_directory,
            device=args.device,
            batch_size=args.batch_size,
        )
        output = predictor.predict_csv(
            args.input,
            args.output,
            include_input=args.include_input,
            overwrite=args.overwrite,
        )
    except (InputValidationError, FileNotFoundError, FileExistsError, ValueError, RuntimeError) as exc:
        print(f"vgmnet-predict: error: {exc}", file=sys.stderr)
        return 2

    print(
        f"Predicted {len(output):,} row(s) on {predictor.device}; "
        f"VGM-Net={predictor.last_model_counts['VGM-Net']:,}, "
        f"GM-Net={predictor.last_model_counts['GM-Net']:,}; "
        f"saved {Path(args.output).expanduser().resolve()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
