"""Input validation and feature construction for unified five-parameter inference."""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd


RAW_INPUT_COLUMNS: Final[list[str]] = [
    "UT_DateTime",
    "edmaxlat",
    "edmaxlon",
    "Mlat",
    "Mlon",
    "F10.7",
    "Kp",
    "GIMVTEC",
]

NUMERIC_INPUT_COLUMNS: Final[list[str]] = RAW_INPUT_COLUMNS[1:]

GMNET_FEATURE_COLUMNS: Final[list[str]] = [
    "DOY_sin",
    "DOY_cos",
    "LT_sin",
    "LT_cos",
    "edmaxlat",
    "edmaxlon_sin",
    "edmaxlon_cos",
    "Mlat",
    "Mlon_sin",
    "Mlon_cos",
    "F10.7",
    "Kp",
]

VGMNET_FEATURE_COLUMNS: Final[list[str]] = [
    *GMNET_FEATURE_COLUMNS,
    "GIMVTEC",
]

# Backward-compatible name for callers that previously imported the
# VGM-Net-only feature order.
MODEL_FEATURE_COLUMNS: Final[list[str]] = VGMNET_FEATURE_COLUMNS


class InputValidationError(ValueError):
    """Raised when an inference table cannot be used safely."""


def _csv_rows(mask: pd.Series | np.ndarray) -> str:
    positions = np.flatnonzero(np.asarray(mask)) + 2
    shown = ", ".join(str(value) for value in positions[:10])
    if len(positions) > 10:
        shown += ", ..."
    return shown


def _cyclical_encode(values: np.ndarray, period: float) -> tuple[np.ndarray, np.ndarray]:
    angle = 2.0 * np.pi * (np.asarray(values, dtype=np.float64) / period)
    return np.sin(angle).astype(np.float32), np.cos(angle).astype(np.float32)


def _longitude_encode(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    normalized = (np.asarray(values, dtype=np.float64) + 180.0) % 360.0
    return _cyclical_encode(normalized, 360.0)


def _validate_range(
    frame: pd.DataFrame,
    column: str,
    lower: float,
    upper: float,
    *,
    lower_inclusive: bool = True,
    upper_inclusive: bool = True,
) -> None:
    values = frame[column]
    below = values < lower if lower_inclusive else values <= lower
    above = values > upper if upper_inclusive else values >= upper
    invalid = below | above
    if invalid.any():
        left = "[" if lower_inclusive else "("
        right = "]" if upper_inclusive else ")"
        raise InputValidationError(
            f"Column '{column}' must be in {left}{lower}, {upper}{right}; "
            f"invalid CSV row(s): {_csv_rows(invalid)}."
        )


def validate_inputs(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Validate and normalize a raw inference table.

    Returns a copy with numeric columns converted to float64 and a timezone-
    aware UTC timestamp series. Additional input columns are retained.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")
    if frame.empty:
        raise InputValidationError("The input CSV contains no data rows.")

    missing = [column for column in RAW_INPUT_COLUMNS if column not in frame.columns]
    if missing:
        raise InputValidationError(
            "Missing required column(s): " + ", ".join(missing) + "."
        )

    validated = frame.copy()
    timestamp = pd.to_datetime(
        validated["UT_DateTime"],
        errors="coerce",
        utc=True,
    )
    invalid_time = timestamp.isna()
    if invalid_time.any():
        raise InputValidationError(
            "Column 'UT_DateTime' contains invalid UTC timestamp(s) at CSV "
            f"row(s): {_csv_rows(invalid_time)}."
        )

    for column in NUMERIC_INPUT_COLUMNS:
        converted = pd.to_numeric(validated[column], errors="coerce")
        invalid = converted.isna() | ~np.isfinite(converted.to_numpy(dtype=np.float64))
        if invalid.any():
            raise InputValidationError(
                f"Column '{column}' contains missing or non-numeric value(s) "
                f"at CSV row(s): {_csv_rows(invalid)}."
            )
        validated[column] = converted.astype(np.float64)

    _validate_range(validated, "edmaxlat", -90.0, 90.0)
    _validate_range(validated, "edmaxlon", -180.0, 180.0)
    _validate_range(validated, "Mlat", -90.0, 90.0)
    _validate_range(validated, "Mlon", -180.0, 180.0)
    _validate_range(
        validated,
        "F10.7",
        0.0,
        400.0,
        lower_inclusive=False,
        upper_inclusive=False,
    )
    _validate_range(validated, "Kp", 0.0, 9.0)

    return validated, timestamp


def build_model_features(
    frame: pd.DataFrame,
    *,
    include_vtec: bool = True,
) -> pd.DataFrame:
    """Convert eight user inputs into the trained 13- or 12-feature order.

    ``GIMVTEC`` remains a required routing input. When ``include_vtec`` is
    false, its value is deliberately excluded from the returned GM-Net
    features.
    """
    validated, timestamp = validate_inputs(frame)

    day_of_year = timestamp.dt.dayofyear.to_numpy(dtype=np.float32)
    utc_hour = (
        timestamp.dt.hour
        + timestamp.dt.minute / 60.0
        + timestamp.dt.second / 3600.0
        + timestamp.dt.microsecond / 3.6e9
    ).to_numpy(dtype=np.float32)

    geographic_longitude = validated["edmaxlon"].to_numpy(dtype=np.float32)
    local_time = (utc_hour + geographic_longitude / 15.0) % 24.0

    day_sin, day_cos = _cyclical_encode(day_of_year, 365.25)
    local_time_sin, local_time_cos = _cyclical_encode(local_time, 24.0)
    geographic_lon_sin, geographic_lon_cos = _longitude_encode(
        geographic_longitude
    )
    magnetic_lon_sin, magnetic_lon_cos = _longitude_encode(
        validated["Mlon"].to_numpy(dtype=np.float32)
    )

    features = pd.DataFrame(
        {
            "DOY_sin": day_sin,
            "DOY_cos": day_cos,
            "LT_sin": local_time_sin,
            "LT_cos": local_time_cos,
            "edmaxlat": validated["edmaxlat"].to_numpy(dtype=np.float32),
            "edmaxlon_sin": geographic_lon_sin,
            "edmaxlon_cos": geographic_lon_cos,
            "Mlat": validated["Mlat"].to_numpy(dtype=np.float32),
            "Mlon_sin": magnetic_lon_sin,
            "Mlon_cos": magnetic_lon_cos,
            "F10.7": validated["F10.7"].to_numpy(dtype=np.float32),
            "Kp": validated["Kp"].to_numpy(dtype=np.float32),
            "GIMVTEC": validated["GIMVTEC"].to_numpy(dtype=np.float32),
        },
        index=frame.index,
    )
    columns = VGMNET_FEATURE_COLUMNS if include_vtec else GMNET_FEATURE_COLUMNS
    return features.loc[:, columns]
