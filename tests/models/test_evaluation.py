from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.models.evaluation import (
    MetricContractError,
    coefficient_of_determination,
    mean_absolute_error,
    regression_metrics,
    root_mean_squared_error,
)


def test_hand_calculated_regression_metrics() -> None:
    target = pd.Series([1.0, 2.0, 3.0], index=[10, 11, 12])
    prediction = pd.Series([1.0, 3.0, 2.0], index=[10, 11, 12])

    assert root_mean_squared_error(target, prediction) == pytest.approx(
        math.sqrt(2.0 / 3.0)
    )
    assert mean_absolute_error(target, prediction) == pytest.approx(2.0 / 3.0)
    assert coefficient_of_determination(target, prediction) == pytest.approx(0.0)
    assert regression_metrics(target, prediction).rmse == pytest.approx(
        math.sqrt(2.0 / 3.0)
    )


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_non_finite_predictions_are_rejected(invalid: float) -> None:
    target = pd.Series([1.0, 2.0])
    prediction = pd.Series([1.0, invalid])

    with pytest.raises(MetricContractError, match="Predictions must be finite"):
        regression_metrics(target, prediction)


def test_missing_targets_must_be_filtered_before_metrics() -> None:
    target = pd.Series([1.0, np.nan])
    prediction = pd.Series([1.0, 2.0])

    with pytest.raises(MetricContractError, match="Targets must be finite"):
        regression_metrics(target, prediction)


def test_mismatched_lengths_and_indexes_are_rejected() -> None:
    with pytest.raises(MetricContractError, match="lengths"):
        regression_metrics(pd.Series([1.0, 2.0]), pd.Series([1.0]))

    target = pd.Series([1.0, 2.0], index=[0, 1])
    prediction = pd.Series([1.0, 2.0], index=[1, 0])
    with pytest.raises(MetricContractError, match="indexes"):
        regression_metrics(target, prediction)


def test_too_few_or_duplicated_observations_are_rejected() -> None:
    with pytest.raises(MetricContractError, match="At least two"):
        regression_metrics(pd.Series([1.0]), pd.Series([1.0]))

    target = pd.Series([1.0, 2.0], index=[0, 0])
    prediction = pd.Series([1.0, 2.0], index=[0, 0])
    with pytest.raises(MetricContractError, match="duplicates"):
        regression_metrics(target, prediction)


def test_zero_variance_r2_is_explicitly_undefined() -> None:
    target = pd.Series([3.0, 3.0, 3.0])
    prediction = pd.Series([2.0, 3.0, 4.0])

    metrics = regression_metrics(target, prediction)

    assert coefficient_of_determination(target, prediction) is None
    assert metrics.r2 is None
    assert metrics.rmse == pytest.approx(math.sqrt(2.0 / 3.0))
    assert metrics.mae == pytest.approx(2.0 / 3.0)


def test_metrics_do_not_round_clip_rescale_or_transform() -> None:
    target = pd.Series([1.0, 5.0])
    prediction = pd.Series([0.25, 5.75])

    metrics = regression_metrics(target, prediction)

    assert metrics.rmse == pytest.approx(0.75)
    assert metrics.mae == pytest.approx(0.75)
    assert metrics.r2 == pytest.approx(0.859375)
