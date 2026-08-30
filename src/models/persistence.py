"""Deterministic current-AQI persistence baseline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal

import pandas as pd  # type: ignore[import-untyped]

from src.models.contracts import HORIZON_TARGETS, Horizon, SplitName
from src.models.dataset import DatasetContractError, baseline_comparison_cohort
from src.models.evaluation import regression_metrics

PERSISTENCE_FEATURE: Final = "openweather_aqi"
BASELINE_COHORT_IDENTITY: Final = "common_baseline_comparison"
BaselineCohortIdentity = Literal["common_baseline_comparison"]


class PersistenceUnavailableError(ValueError):
    """Raised when persistence cannot use an observed current AQI."""


@dataclass(frozen=True)
class PersistenceEvaluation:
    """Horizon-specific persistence metrics on the common baseline cohort."""

    horizon: Horizon
    target_name: str
    cohort_identity: BaselineCohortIdentity
    row_count: int
    rmse: float
    mae: float
    r2: float | None


def persistence_predictions(current_aqi: pd.Series, *, horizon: Horizon) -> pd.Series:
    """Return AQI(T) unchanged as the forecast for a supported horizon."""

    if horizon not in HORIZON_TARGETS:
        raise DatasetContractError(f"Unsupported forecast horizon: {horizon}")
    if current_aqi.name != PERSISTENCE_FEATURE:
        raise DatasetContractError(
            f"Persistence requires only the {PERSISTENCE_FEATURE!r} feature."
        )
    if current_aqi.isna().any():
        raise PersistenceUnavailableError(
            "Persistence is unavailable when current AQI is missing."
        )
    return current_aqi.copy().rename(f"prediction_{horizon}")


def evaluate_persistence(
    frame: pd.DataFrame, *, horizon: Horizon, split: SplitName = "validation"
) -> PersistenceEvaluation:
    """Evaluate persistence on the existing common baseline cohort."""

    cohort = baseline_comparison_cohort(frame, horizon=horizon, split=split)
    prediction = persistence_predictions(
        cohort.features[PERSISTENCE_FEATURE], horizon=horizon
    )
    metrics = regression_metrics(cohort.target, prediction)
    return PersistenceEvaluation(
        horizon=horizon,
        target_name=cohort.target_name,
        cohort_identity=BASELINE_COHORT_IDENTITY,
        row_count=len(cohort.source),
        rmse=metrics.rmse,
        mae=metrics.mae,
        r2=metrics.r2,
    )
