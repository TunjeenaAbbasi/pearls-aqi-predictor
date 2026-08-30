from __future__ import annotations

from typing import cast

import numpy as np
import pandas as pd
import pytest

from src.features.aqi_features import MODEL_FEATURE_COLUMNS
from src.features.targets import TARGET_COLUMNS
from src.models.contracts import Horizon
from src.models.dataset import PROCESSED_FRAME_COLUMNS, DatasetContractError
from src.models.evaluation import RegressionMetrics
from src.models.persistence import (
    BASELINE_COHORT_IDENTITY,
    PERSISTENCE_FEATURE,
    PersistenceUnavailableError,
    evaluate_persistence,
    persistence_predictions,
)


def processed_frame() -> pd.DataFrame:
    timestamps = pd.to_datetime(
        [
            "2023-12-28T23:00:00Z",
            "2024-01-01T00:00:00Z",
            "2024-01-01T01:00:00Z",
            "2024-01-01T02:00:00Z",
            "2024-12-28T23:00:00Z",
            "2025-01-01T00:00:00Z",
        ],
        utc=True,
    )
    row_count = len(timestamps)
    values: dict[str, object] = {
        "location_id": ["lat_24.860700_lon_67.001100"] * row_count,
        "timestamp_utc": timestamps,
    }
    for index, feature in enumerate(MODEL_FEATURE_COLUMNS, start=1):
        values[feature] = np.full(row_count, float(index))
    for target in TARGET_COLUMNS:
        values[target] = np.full(row_count, 3.0)
    return pd.DataFrame(values, columns=PROCESSED_FRAME_COLUMNS)


@pytest.mark.parametrize("horizon", ["1d", "2d", "3d"])
def test_each_horizon_predicts_current_aqi_unchanged(horizon: Horizon) -> None:
    current = pd.Series([1.0, 3.0, 5.0], name=PERSISTENCE_FEATURE)

    prediction = persistence_predictions(current, horizon=horizon)

    pd.testing.assert_series_equal(
        prediction,
        current.rename(f"prediction_{horizon}"),
    )


def test_all_horizons_have_identical_numeric_predictions() -> None:
    current = pd.Series([2.0, 4.0], name=PERSISTENCE_FEATURE)

    predictions = [
        persistence_predictions(current, horizon=horizon)
        for horizon in cast(tuple[Horizon, ...], ("1d", "2d", "3d"))
    ]

    for prediction in predictions[1:]:
        pd.testing.assert_series_equal(
            prediction.rename(None), predictions[0].rename(None)
        )


def test_targets_cannot_change_persistence_predictions() -> None:
    frame = processed_frame()
    current = frame[PERSISTENCE_FEATURE]
    before = persistence_predictions(current, horizon="1d")

    frame.loc[:, list(TARGET_COLUMNS)] = [[5.0, 1.0, 4.0]] * len(frame)
    after = persistence_predictions(frame[PERSISTENCE_FEATURE], horizon="1d")

    pd.testing.assert_series_equal(before, after)


def test_changing_future_observation_cannot_change_prediction_at_t() -> None:
    frame = processed_frame()
    timestamp_t = frame.index[1]
    before = persistence_predictions(
        frame.loc[[timestamp_t], PERSISTENCE_FEATURE], horizon="3d"
    )

    frame.loc[frame.index[4], PERSISTENCE_FEATURE] = 5.0
    after = persistence_predictions(
        frame.loc[[timestamp_t], PERSISTENCE_FEATURE], horizon="3d"
    )

    pd.testing.assert_series_equal(before, after)


def test_missing_current_aqi_is_unavailable_without_substitution() -> None:
    current = pd.Series([np.nan], name=PERSISTENCE_FEATURE)

    with pytest.raises(PersistenceUnavailableError, match="unavailable"):
        persistence_predictions(current, horizon="1d")


def test_prediction_source_must_be_current_aqi_not_a_lag() -> None:
    lag = pd.Series([4.0], name="aqi_lag_24h")

    with pytest.raises(DatasetContractError, match="openweather_aqi"):
        persistence_predictions(lag, horizon="1d")


def test_prediction_is_not_rounded_clipped_or_rescaled() -> None:
    current = pd.Series([0.25, 2.75, 5.75], name=PERSISTENCE_FEATURE)

    prediction = persistence_predictions(current, horizon="2d")

    assert prediction.tolist() == [0.25, 2.75, 5.75]


def test_evaluation_uses_only_common_baseline_comparison_rows() -> None:
    frame = processed_frame()
    validation_indexes = frame.index[1:5]
    frame.loc[validation_indexes[0], "target_1d"] = np.nan
    frame.loc[validation_indexes[1], PERSISTENCE_FEATURE] = np.nan

    result = evaluate_persistence(frame, horizon="1d")

    assert result.cohort_identity == BASELINE_COHORT_IDENTITY
    assert result.row_count == 2
    assert result.target_name == "target_1d"


def test_evaluation_uses_the_horizon_specific_target() -> None:
    frame = processed_frame()
    validation_indexes = frame.index[1:5]
    frame.loc[validation_indexes, PERSISTENCE_FEATURE] = [1.0, 2.0, 3.0, 4.0]
    frame.loc[validation_indexes, "target_1d"] = [1.0, 2.0, 3.0, 4.0]
    frame.loc[validation_indexes, "target_2d"] = [2.0, 3.0, 4.0, 5.0]
    frame.loc[validation_indexes, "target_3d"] = [3.0, 4.0, 5.0, 6.0]

    one_day = evaluate_persistence(frame, horizon="1d")
    two_day = evaluate_persistence(frame, horizon="2d")
    three_day = evaluate_persistence(frame, horizon="3d")

    assert (one_day.target_name, one_day.rmse) == ("target_1d", 0.0)
    assert (two_day.target_name, two_day.rmse) == ("target_2d", 1.0)
    assert (three_day.target_name, three_day.rmse) == ("target_3d", 2.0)


def test_evaluation_reuses_existing_metric_helper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: dict[str, pd.Series] = {}

    def fake_metrics(target: pd.Series, prediction: pd.Series) -> RegressionMetrics:
        observed["target"] = target
        observed["prediction"] = prediction
        return RegressionMetrics(rmse=0.1, mae=0.2, r2=0.3)

    monkeypatch.setattr("src.models.persistence.regression_metrics", fake_metrics)

    result = evaluate_persistence(processed_frame(), horizon="2d")

    assert result.rmse == 0.1
    assert result.mae == 0.2
    assert result.r2 == 0.3
    assert observed["target"].index.equals(observed["prediction"].index)


def test_unsupported_horizon_is_rejected_by_existing_contract() -> None:
    current = pd.Series([3.0], name=PERSISTENCE_FEATURE)

    with pytest.raises(DatasetContractError, match="Unsupported forecast horizon"):
        persistence_predictions(current, horizon=cast(Horizon, "4d"))
