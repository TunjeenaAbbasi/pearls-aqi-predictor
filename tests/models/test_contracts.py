from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import pytest

from src.features.aqi_features import MODEL_FEATURE_COLUMNS
from src.features.targets import TARGET_COLUMNS
from src.features.temporal_split import SPLIT_RANGES
from src.models.contracts import (
    HORIZON_TARGETS,
    PROJECT_RANDOM_SEED,
    PURGE_RANGES,
    SUPPORTED_HORIZONS,
    TEMPORAL_SPLIT_RANGES,
)
from src.models.dataset import (
    PROCESSED_FRAME_COLUMNS,
    BaselineComparisonCohort,
    DatasetContractError,
    LearnedCohort,
    baseline_comparison_cohort,
    chronological_ml_splits,
    extract_model_features,
    learned_cohort,
    validate_processed_frame,
)


def processed_frame(timestamps: Sequence[str] | None = None) -> pd.DataFrame:
    stamps = pd.to_datetime(
        timestamps
        or [
            "2021-01-01T00:00:00Z",
            "2023-12-28T23:00:00Z",
            "2024-01-01T00:00:00Z",
            "2024-01-01T01:00:00Z",
            "2024-01-01T02:00:00Z",
            "2024-12-28T23:00:00Z",
            "2025-01-01T00:00:00Z",
            "2025-12-28T23:00:00Z",
        ],
        utc=True,
    )
    row_count = len(stamps)
    values: dict[str, object] = {
        "location_id": ["lat_24.860700_lon_67.001100"] * row_count,
        "timestamp_utc": stamps,
    }
    for index, feature in enumerate(MODEL_FEATURE_COLUMNS, start=1):
        values[feature] = np.full(row_count, float(index))
    for index, target in enumerate(TARGET_COLUMNS, start=1):
        values[target] = np.full(row_count, float(index))
    return pd.DataFrame(values, columns=PROCESSED_FRAME_COLUMNS)


def test_stable_horizon_target_and_seed_contracts() -> None:
    assert SUPPORTED_HORIZONS == ("1d", "2d", "3d")
    assert dict(HORIZON_TARGETS) == {
        "1d": "target_1d",
        "2d": "target_2d",
        "3d": "target_3d",
    }
    assert PROJECT_RANDOM_SEED == 42


def test_exact_feature_and_processed_frame_contract() -> None:
    frame = processed_frame()

    validate_processed_frame(frame)
    features = extract_model_features(frame)

    assert len(MODEL_FEATURE_COLUMNS) == 56
    assert tuple(features.columns) == MODEL_FEATURE_COLUMNS
    assert tuple(frame.columns) == PROCESSED_FRAME_COLUMNS
    assert "location_id" not in features
    assert "timestamp_utc" not in features
    assert not set(TARGET_COLUMNS).intersection(features.columns)


@pytest.mark.parametrize("change", ["missing", "renamed", "reordered"])
def test_feature_schema_drift_is_rejected(change: str) -> None:
    frame = processed_frame()
    feature = MODEL_FEATURE_COLUMNS[10]
    if change == "missing":
        changed = frame.drop(columns=feature)
    elif change == "renamed":
        changed = frame.rename(columns={feature: "renamed_feature"})
    else:
        columns = list(frame.columns)
        first = columns.index(MODEL_FEATURE_COLUMNS[0])
        second = columns.index(MODEL_FEATURE_COLUMNS[1])
        columns[first], columns[second] = columns[second], columns[first]
        changed = frame.loc[:, columns]

    with pytest.raises(DatasetContractError, match="schema"):
        validate_processed_frame(changed)


def test_duplicated_columns_are_rejected() -> None:
    frame = processed_frame()
    duplicated = pd.concat([frame, frame[[MODEL_FEATURE_COLUMNS[0]]]], axis=1)

    with pytest.raises(DatasetContractError, match="Duplicate"):
        validate_processed_frame(duplicated)


def test_unexpected_source_column_is_rejected() -> None:
    frame = processed_frame()
    frame["unexpected"] = 1.0

    with pytest.raises(DatasetContractError, match="unexpected"):
        validate_processed_frame(frame)


def test_timestamp_must_be_utc_aware_and_chronological() -> None:
    naive = processed_frame()
    naive["timestamp_utc"] = naive["timestamp_utc"].dt.tz_localize(None)
    with pytest.raises(DatasetContractError, match="timezone-aware UTC"):
        validate_processed_frame(naive)

    non_utc = processed_frame()
    non_utc["timestamp_utc"] = non_utc["timestamp_utc"].dt.tz_convert("Asia/Karachi")
    with pytest.raises(DatasetContractError, match="UTC offsets"):
        validate_processed_frame(non_utc)

    unordered = processed_frame().iloc[[1, 0, 2, 3, 4, 5, 6, 7]]
    with pytest.raises(DatasetContractError, match="chronologically"):
        validate_processed_frame(unordered)


def test_processed_frame_requires_one_location_and_unique_timestamps() -> None:
    multiple_locations = processed_frame()
    multiple_locations.loc[1, "location_id"] = "another_location"
    with pytest.raises(DatasetContractError, match="one location"):
        validate_processed_frame(multiple_locations)

    duplicate_timestamp = processed_frame()
    duplicate_timestamp.loc[1, "timestamp_utc"] = duplicate_timestamp.loc[
        0, "timestamp_utc"
    ]
    with pytest.raises(DatasetContractError, match="unique"):
        validate_processed_frame(duplicate_timestamp)


def test_frozen_split_endpoints_are_reused() -> None:
    assert dict(TEMPORAL_SPLIT_RANGES) == SPLIT_RANGES
    assert TEMPORAL_SPLIT_RANGES["train"] == (
        "2021-01-01T00:00:00Z",
        "2023-12-28T23:00:00Z",
    )
    assert TEMPORAL_SPLIT_RANGES["validation"] == (
        "2024-01-01T00:00:00Z",
        "2024-12-28T23:00:00Z",
    )
    assert TEMPORAL_SPLIT_RANGES["test"] == (
        "2025-01-01T00:00:00Z",
        "2025-12-28T23:00:00Z",
    )


def test_purge_windows_are_exactly_72_hours_and_excluded() -> None:
    purge_1 = pd.date_range(*PURGE_RANGES["purge_1"], freq="h")
    purge_2 = pd.date_range(*PURGE_RANGES["purge_2"], freq="h")
    assert PURGE_RANGES["purge_1"] == (
        "2023-12-29T00:00:00Z",
        "2023-12-31T23:00:00Z",
    )
    assert PURGE_RANGES["purge_2"] == (
        "2024-12-29T00:00:00Z",
        "2024-12-31T23:00:00Z",
    )
    assert len(purge_1) == 72
    assert len(purge_2) == 72

    timestamps = [
        "2023-12-28T23:00:00Z",
        *(stamp.isoformat() for stamp in purge_1),
        "2024-01-01T00:00:00Z",
        "2024-12-28T23:00:00Z",
        *(stamp.isoformat() for stamp in purge_2),
        "2025-01-01T00:00:00Z",
    ]
    splits = chronological_ml_splits(processed_frame(timestamps))

    combined = pd.concat(splits.values(), ignore_index=True)
    purge_stamps = set(purge_1).union(purge_2)
    assert not set(combined["timestamp_utc"]).intersection(purge_stamps)
    assert splits["train"]["timestamp_utc"].is_monotonic_increasing
    assert splits["validation"]["timestamp_utc"].is_monotonic_increasing
    assert splits["test"]["timestamp_utc"].is_monotonic_increasing


def test_horizon_cohorts_keep_feature_nulls_but_never_missing_targets() -> None:
    frame = processed_frame()
    validation_rows = frame["timestamp_utc"].between(
        "2024-01-01T00:00:00Z", "2024-01-01T02:00:00Z"
    )
    indexes = frame.index[validation_rows].tolist()
    frame.loc[indexes[0], "target_2d"] = np.nan
    frame.loc[indexes[1], MODEL_FEATURE_COLUMNS[20]] = np.nan
    frame.loc[indexes[2], "openweather_aqi"] = np.nan

    learned = learned_cohort(frame, horizon="2d", split="validation")
    common = baseline_comparison_cohort(frame, horizon="2d", split="validation")

    assert isinstance(learned, LearnedCohort)
    assert isinstance(common, BaselineComparisonCohort)
    assert learned.target_name == "target_2d"
    assert learned.target.notna().all()
    assert len(learned.source) == 3
    assert learned.features.isna().any(axis=None)
    assert len(common.source) == 2
    assert common.target.notna().all()
    assert common.features["openweather_aqi"].notna().all()
    assert tuple(learned.features.columns) == MODEL_FEATURE_COLUMNS


def test_horizon_eligibility_uses_only_the_selected_target() -> None:
    frame = processed_frame()
    validation_index = frame.index[frame["timestamp_utc"] == "2024-01-01T00:00:00Z"][0]
    frame.loc[validation_index, "target_1d"] = np.nan
    frame.loc[validation_index, "target_3d"] = 4.0

    one_day = learned_cohort(frame, horizon="1d", split="validation")
    three_day = learned_cohort(frame, horizon="3d", split="validation")

    assert validation_index not in one_day.source.index
    assert validation_index in three_day.source.index
