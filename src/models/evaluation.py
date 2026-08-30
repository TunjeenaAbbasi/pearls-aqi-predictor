"""Native-scale regression metric contracts for AQI forecasts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd  # type: ignore[import-untyped]


class MetricContractError(ValueError):
    """Raised when metric inputs are invalid or not aligned."""


@dataclass(frozen=True)
class RegressionMetrics:
    """Regression metrics in the native OpenWeather AQI scale."""

    rmse: float
    mae: float
    r2: float | None


def _aligned_values(
    target: pd.Series, prediction: pd.Series
) -> tuple[np.ndarray, np.ndarray]:
    if len(target) != len(prediction):
        raise MetricContractError("Target and prediction lengths must match.")
    if not target.index.equals(prediction.index):
        raise MetricContractError("Target and prediction indexes must align exactly.")
    if len(target) < 2:
        raise MetricContractError("At least two aligned observations are required.")
    if target.index.has_duplicates:
        raise MetricContractError("Metric indexes must not contain duplicates.")

    try:
        target_values = np.asarray(target, dtype=float)
        prediction_values = np.asarray(prediction, dtype=float)
    except (TypeError, ValueError) as error:
        raise MetricContractError("Metric inputs must be numeric.") from error

    if not np.isfinite(target_values).all():
        raise MetricContractError(
            "Targets must be finite; missing targets must be filtered first."
        )
    if not np.isfinite(prediction_values).all():
        raise MetricContractError("Predictions must be finite.")
    return target_values, prediction_values


def root_mean_squared_error(target: pd.Series, prediction: pd.Series) -> float:
    """Return RMSE in native AQI-scale points without transformation."""

    target_values, prediction_values = _aligned_values(target, prediction)
    return float(np.sqrt(np.mean(np.square(target_values - prediction_values))))


def mean_absolute_error(target: pd.Series, prediction: pd.Series) -> float:
    """Return MAE in native AQI-scale points without transformation."""

    target_values, prediction_values = _aligned_values(target, prediction)
    return float(np.mean(np.abs(target_values - prediction_values)))


def coefficient_of_determination(
    target: pd.Series, prediction: pd.Series
) -> float | None:
    """Return dimensionless R-squared, or None for a constant target."""

    target_values, prediction_values = _aligned_values(target, prediction)
    denominator = float(np.sum(np.square(target_values - np.mean(target_values))))
    if denominator == 0.0:
        return None
    numerator = float(np.sum(np.square(target_values - prediction_values)))
    return 1.0 - numerator / denominator


def regression_metrics(target: pd.Series, prediction: pd.Series) -> RegressionMetrics:
    """Calculate all required metrics from one aligned native-scale cohort."""

    target_values, prediction_values = _aligned_values(target, prediction)
    errors = target_values - prediction_values
    rmse = float(np.sqrt(np.mean(np.square(errors))))
    mae = float(np.mean(np.abs(errors)))
    denominator = float(np.sum(np.square(target_values - np.mean(target_values))))
    r2 = None
    if denominator != 0.0:
        r2 = 1.0 - float(np.sum(np.square(errors))) / denominator
    return RegressionMetrics(rmse=rmse, mae=mae, r2=r2)
