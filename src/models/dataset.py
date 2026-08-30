"""Processed-dataset validation and horizon-specific cohort construction."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

import pandas as pd  # type: ignore[import-untyped]

from src.features.aqi_features import MODEL_FEATURE_COLUMNS
from src.features.targets import TARGET_COLUMNS
from src.features.temporal_split import chronological_splits
from src.models.contracts import HORIZON_TARGETS, Horizon, SplitName

PROCESSED_FRAME_COLUMNS = (
    "location_id",
    "timestamp_utc",
    *MODEL_FEATURE_COLUMNS,
    *TARGET_COLUMNS,
)


class DatasetContractError(ValueError):
    """Raised when a processed frame violates a frozen ML data contract."""


@dataclass(frozen=True)
class LearnedCohort:
    """Rows eligible for learned-model fitting or evaluation."""

    split: SplitName
    horizon: Horizon
    target_name: str
    source: pd.DataFrame
    features: pd.DataFrame
    target: pd.Series


@dataclass(frozen=True)
class BaselineComparisonCohort:
    """Rows on which persistence and learned models can be compared fairly."""

    split: SplitName
    horizon: Horizon
    target_name: str
    source: pd.DataFrame
    features: pd.DataFrame
    target: pd.Series


def validate_processed_frame(frame: pd.DataFrame) -> None:
    """Validate the exact source schema and timestamp/location invariants."""

    if len(MODEL_FEATURE_COLUMNS) != 56:
        raise DatasetContractError("The frozen model feature count must be 56.")

    duplicated = frame.columns[frame.columns.duplicated()].tolist()
    if duplicated:
        raise DatasetContractError(f"Duplicate processed-frame columns: {duplicated}")

    actual = tuple(frame.columns)
    if actual != PROCESSED_FRAME_COLUMNS:
        missing = [column for column in PROCESSED_FRAME_COLUMNS if column not in actual]
        unexpected = [
            column for column in actual if column not in PROCESSED_FRAME_COLUMNS
        ]
        details = []
        if missing:
            details.append(f"missing={missing}")
        if unexpected:
            details.append(f"unexpected={unexpected}")
        if not details:
            details.append("column order differs")
        raise DatasetContractError(
            "Processed-frame schema is incompatible: " + ", ".join(details)
        )

    timestamps = frame["timestamp_utc"]
    if timestamps.isna().any():
        raise DatasetContractError("timestamp_utc must not contain missing values.")
    if not isinstance(timestamps.dtype, pd.DatetimeTZDtype):
        raise DatasetContractError("timestamp_utc must be timezone-aware UTC.")
    if any(stamp.utcoffset() != timedelta(0) for stamp in timestamps):
        raise DatasetContractError("timestamp_utc must use UTC offsets.")
    if not timestamps.is_monotonic_increasing:
        raise DatasetContractError("Processed rows must be chronologically ordered.")

    locations = frame["location_id"]
    if locations.isna().any() or locations.nunique(dropna=False) != 1:
        raise DatasetContractError("Processed training data must contain one location.")
    if frame.duplicated(["location_id", "timestamp_utc"]).any():
        raise DatasetContractError("Processed timestamps must be unique per location.")


def _extract_validated_features(frame: pd.DataFrame) -> pd.DataFrame:
    features = frame.loc[:, MODEL_FEATURE_COLUMNS].copy()
    if tuple(features.columns) != MODEL_FEATURE_COLUMNS or features.shape[1] != 56:
        raise DatasetContractError(
            "Extracted model features violate the frozen schema."
        )
    return features


def extract_model_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return only the exact ordered 56-column model matrix."""

    validate_processed_frame(frame)
    return _extract_validated_features(frame)


def chronological_ml_splits(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return only the three frozen chronological splits, excluding purges."""

    validate_processed_frame(frame)
    return chronological_splits(frame)


def _validate_selection(horizon: Horizon, split: SplitName) -> str:
    if horizon not in HORIZON_TARGETS:
        raise DatasetContractError(f"Unsupported forecast horizon: {horizon}")
    if split not in ("train", "validation", "test"):
        raise DatasetContractError(f"Unsupported temporal split: {split}")
    return HORIZON_TARGETS[horizon]


def learned_cohort(
    frame: pd.DataFrame, *, horizon: Horizon, split: SplitName
) -> LearnedCohort:
    """Select target-present rows while preserving feature nulls."""

    target_name = _validate_selection(horizon, split)
    selected = chronological_ml_splits(frame)[split]
    eligible = selected.loc[selected[target_name].notna(), :].copy()
    return LearnedCohort(
        split=split,
        horizon=horizon,
        target_name=target_name,
        source=eligible,
        features=_extract_validated_features(eligible),
        target=eligible[target_name].copy(),
    )


def baseline_comparison_cohort(
    frame: pd.DataFrame, *, horizon: Horizon, split: SplitName
) -> BaselineComparisonCohort:
    """Select rows with both the target and current AQI available."""

    target_name = _validate_selection(horizon, split)
    selected = chronological_ml_splits(frame)[split]
    eligible = selected.loc[
        selected[target_name].notna() & selected["openweather_aqi"].notna(), :
    ].copy()
    return BaselineComparisonCohort(
        split=split,
        horizon=horizon,
        target_name=target_name,
        source=eligible,
        features=_extract_validated_features(eligible),
        target=eligible[target_name].copy(),
    )
