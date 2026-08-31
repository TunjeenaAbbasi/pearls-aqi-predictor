"""Cohort-safe validation comparison and senior-review diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypeAlias

import numpy as np
import pandas as pd  # type: ignore[import-untyped]

from src.features.aqi_features import MODEL_FEATURE_COLUMNS
from src.models.contracts import Horizon
from src.models.dataset import learned_cohort
from src.models.evaluation import regression_metrics
from src.models.persistence import (
    BASELINE_COHORT_IDENTITY,
    PersistenceEvaluation,
)
from src.models.random_forest import (
    RandomForestEvaluation,
    predict_random_forest,
)
from src.models.ridge import (
    LEARNED_VALIDATION_COHORT,
    RidgeEvaluation,
    predict_ridge,
)

ModelFamily: TypeAlias = Literal["Persistence", "Ridge", "Random Forest"]
SeniorReviewStatus: TypeAlias = Literal[
    "APPROVE NUMERIC NOMINEE",
    "REJECT NUMERIC NOMINEE - BLOCKER REQUIRES REVIEW",
]
LearnedEvaluation: TypeAlias = RidgeEvaluation | RandomForestEvaluation


class ComparisonContractError(ValueError):
    """Raised when comparison inputs mix horizons or validation cohorts."""


@dataclass(frozen=True)
class ModelComparisonRow:
    """One explicitly labeled row in a validation comparison view."""

    horizon: Horizon
    family: ModelFamily
    configuration: str
    cohort_identity: Literal["learned_validation", "common_baseline_comparison"]
    row_count: int
    rmse: float
    mae: float
    r2: float | None
    rmse_difference: float
    relative_rmse_difference: float
    fit_seconds: float | None
    prediction_seconds: float | None


@dataclass(frozen=True)
class NumericValidationNominee:
    """Lowest-RMSE learned-model nominee, not a final production model."""

    horizon: Horizon
    family: Literal["Ridge", "Random Forest"]
    configuration: str
    validation_rmse: float
    validation_mae: float
    validation_r2: float | None
    source_evaluation: LearnedEvaluation


@dataclass(frozen=True)
class TemporalStabilitySummary:
    """Native-scale RMSE range across available temporal periods."""

    period_count: int
    minimum_rmse: float
    maximum_rmse: float
    mean_rmse: float


@dataclass(frozen=True)
class ResidualSummary:
    """Concentration and bias diagnostics for validation residuals."""

    mean_error: float
    median_absolute_error: float
    p95_absolute_error: float
    maximum_absolute_error: float


@dataclass(frozen=True)
class SeniorReviewResult:
    """Approval-gate diagnostics for a numeric validation nominee."""

    horizon: Horizon
    family: Literal["Ridge", "Random Forest"]
    configuration: str
    status: SeniorReviewStatus
    reason: str
    train_rmse: float
    validation_rmse: float
    train_validation_rmse_difference: float
    validation_mae: float
    validation_r2: float | None
    monthly: TemporalStabilitySummary
    quarterly: TemporalStabilitySummary
    residuals: ResidualSummary
    reproducible_predictions: bool
    exact_feature_schema: bool
    operational_assessment: str


def _ridge_configuration(evaluation: RidgeEvaluation) -> str:
    return f"alpha={evaluation.alpha:g}"


def _rf_configuration(evaluation: RandomForestEvaluation) -> str:
    return evaluation.configuration.name


def build_learned_model_comparison(
    ridge: RidgeEvaluation,
    random_forest: RandomForestEvaluation,
) -> tuple[ModelComparisonRow, ModelComparisonRow]:
    """Compare best Ridge and RF on the full learned-validation cohort."""

    if ridge.horizon != random_forest.horizon:
        raise ComparisonContractError("Learned comparison requires one horizon.")
    if {
        ridge.cohort_identity,
        random_forest.cohort_identity,
    } != {LEARNED_VALIDATION_COHORT}:
        raise ComparisonContractError(
            "Learned comparison requires learned-validation metrics only."
        )
    if ridge.row_count != random_forest.row_count:
        raise ComparisonContractError(
            "Learned comparison requires identical eligible row counts."
        )
    leader_rmse = min(ridge.rmse, random_forest.rmse)

    def row(
        family: Literal["Ridge", "Random Forest"],
        configuration: str,
        evaluation: RidgeEvaluation | RandomForestEvaluation,
    ) -> ModelComparisonRow:
        difference = evaluation.rmse - leader_rmse
        fit_seconds = None
        prediction_seconds = None
        if isinstance(evaluation, RandomForestEvaluation):
            fit_seconds = evaluation.fit_seconds
            prediction_seconds = evaluation.prediction_seconds
        return ModelComparisonRow(
            horizon=evaluation.horizon,
            family=family,
            configuration=configuration,
            cohort_identity=LEARNED_VALIDATION_COHORT,
            row_count=evaluation.row_count,
            rmse=evaluation.rmse,
            mae=evaluation.mae,
            r2=evaluation.r2,
            rmse_difference=difference,
            relative_rmse_difference=difference / leader_rmse,
            fit_seconds=fit_seconds,
            prediction_seconds=prediction_seconds,
        )

    rows = (
        row("Ridge", _ridge_configuration(ridge), ridge),
        row("Random Forest", _rf_configuration(random_forest), random_forest),
    )
    return tuple(sorted(rows, key=lambda item: item.rmse))  # type: ignore[return-value]


def build_common_baseline_comparison(
    persistence: PersistenceEvaluation,
    ridge: RidgeEvaluation,
    random_forest: RandomForestEvaluation,
) -> tuple[ModelComparisonRow, ModelComparisonRow, ModelComparisonRow]:
    """Compare all families on identical common validation timestamps.

    Positive RMSE differences mean improvement relative to Persistence.
    """

    if len({persistence.horizon, ridge.horizon, random_forest.horizon}) != 1:
        raise ComparisonContractError("Common comparison requires one horizon.")
    if {
        persistence.cohort_identity,
        ridge.cohort_identity,
        random_forest.cohort_identity,
    } != {BASELINE_COHORT_IDENTITY}:
        raise ComparisonContractError(
            "Common comparison requires common-baseline metrics only."
        )
    if len({persistence.row_count, ridge.row_count, random_forest.row_count}) != 1:
        raise ComparisonContractError(
            "Common comparison requires identical eligible row counts."
        )
    baseline_rmse = persistence.rmse

    def row(
        family: ModelFamily,
        configuration: str,
        evaluation: PersistenceEvaluation | RidgeEvaluation | RandomForestEvaluation,
    ) -> ModelComparisonRow:
        difference = baseline_rmse - evaluation.rmse
        fit_seconds = None
        prediction_seconds = None
        if isinstance(evaluation, RandomForestEvaluation):
            fit_seconds = evaluation.fit_seconds
            prediction_seconds = evaluation.prediction_seconds
        return ModelComparisonRow(
            horizon=evaluation.horizon,
            family=family,
            configuration=configuration,
            cohort_identity=BASELINE_COHORT_IDENTITY,
            row_count=evaluation.row_count,
            rmse=evaluation.rmse,
            mae=evaluation.mae,
            r2=evaluation.r2,
            rmse_difference=difference,
            relative_rmse_difference=difference / baseline_rmse,
            fit_seconds=fit_seconds,
            prediction_seconds=prediction_seconds,
        )

    return (
        row("Persistence", "AQI(T)", persistence),
        row("Ridge", _ridge_configuration(ridge), ridge),
        row(
            "Random Forest",
            _rf_configuration(random_forest),
            random_forest,
        ),
    )


def select_numeric_validation_nominee(
    ridge: RidgeEvaluation,
    random_forest: RandomForestEvaluation,
) -> NumericValidationNominee:
    """Select lowest learned-validation RMSE without production approval."""

    rows = build_learned_model_comparison(ridge, random_forest)
    winner = rows[0]
    source: LearnedEvaluation
    family: Literal["Ridge", "Random Forest"]
    if winner.family == "Ridge":
        source = ridge
        family = "Ridge"
    elif winner.family == "Random Forest":
        source = random_forest
        family = "Random Forest"
    else:
        raise ComparisonContractError(
            "Persistence cannot be a learned-model numeric nominee."
        )
    return NumericValidationNominee(
        horizon=winner.horizon,
        family=family,
        configuration=winner.configuration,
        validation_rmse=winner.rmse,
        validation_mae=winner.mae,
        validation_r2=winner.r2,
        source_evaluation=source,
    )


def _temporal_summary(
    timestamps: pd.Series,
    target: pd.Series,
    prediction: pd.Series,
    *,
    period: Literal["month", "quarter"],
) -> TemporalStabilitySummary:
    keys = timestamps.dt.month if period == "month" else timestamps.dt.quarter
    errors = pd.Series(
        np.asarray(target, dtype=float) - np.asarray(prediction, dtype=float),
        index=target.index,
    )
    values = [
        float(np.sqrt(np.mean(np.square(errors.loc[index]))))
        for index in keys.groupby(keys).groups.values()
    ]
    return TemporalStabilitySummary(
        period_count=len(values),
        minimum_rmse=min(values),
        maximum_rmse=max(values),
        mean_rmse=float(np.mean(values)),
    )


def review_numeric_validation_nominee(
    frame: pd.DataFrame,
    *,
    nominee: NumericValidationNominee,
) -> SeniorReviewResult:
    """Run validation-only diagnostics and approve or reject the numeric nominee."""

    train = learned_cohort(frame, horizon=nominee.horizon, split="train")
    validation = learned_cohort(frame, horizon=nominee.horizon, split="validation")
    evaluation = nominee.source_evaluation
    if isinstance(evaluation, RidgeEvaluation):
        train_prediction = predict_ridge(evaluation.model, train)
        validation_prediction = predict_ridge(evaluation.model, validation)
        repeated_prediction = predict_ridge(evaluation.model, validation)
        operational = (
            "Low-cost linear pipeline with 56-feature median imputation and scaling."
        )
    else:
        train_prediction, _ = predict_random_forest(evaluation.model, train)
        validation_prediction, _ = predict_random_forest(evaluation.model, validation)
        repeated_prediction, _ = predict_random_forest(evaluation.model, validation)
        operational = (
            "Deterministic 300-tree single-thread ensemble; higher inference and "
            "maintenance cost than Ridge but compatible with the frozen schema."
        )

    train_metrics = regression_metrics(train.target, train_prediction)
    validation_metrics = regression_metrics(validation.target, validation_prediction)
    exact_schema = tuple(validation.features.columns) == MODEL_FEATURE_COLUMNS
    reproducible = np.array_equal(
        np.asarray(validation_prediction), np.asarray(repeated_prediction)
    )
    metric_matches = np.isclose(
        validation_metrics.rmse,
        nominee.validation_rmse,
        rtol=1e-12,
        atol=1e-12,
    )
    blockers = []
    if not exact_schema:
        blockers.append("feature schema mismatch")
    if not reproducible:
        blockers.append("non-reproducible validation predictions")
    if not metric_matches:
        blockers.append("validation metric does not match numeric nomination")

    status: SeniorReviewStatus
    if blockers:
        status = "REJECT NUMERIC NOMINEE - BLOCKER REQUIRES REVIEW"
        reason = "; ".join(blockers)
    else:
        status = "APPROVE NUMERIC NOMINEE"
        reason = (
            "No technical disqualification detected: schema, deterministic "
            "predictions, and validation metrics are consistent."
        )

    errors = np.asarray(validation_prediction) - np.asarray(validation.target)
    absolute_errors = np.abs(errors)
    return SeniorReviewResult(
        horizon=nominee.horizon,
        family=nominee.family,
        configuration=nominee.configuration,
        status=status,
        reason=reason,
        train_rmse=train_metrics.rmse,
        validation_rmse=validation_metrics.rmse,
        train_validation_rmse_difference=(validation_metrics.rmse - train_metrics.rmse),
        validation_mae=validation_metrics.mae,
        validation_r2=validation_metrics.r2,
        monthly=_temporal_summary(
            validation.source["timestamp_utc"],
            validation.target,
            validation_prediction,
            period="month",
        ),
        quarterly=_temporal_summary(
            validation.source["timestamp_utc"],
            validation.target,
            validation_prediction,
            period="quarter",
        ),
        residuals=ResidualSummary(
            mean_error=float(np.mean(errors)),
            median_absolute_error=float(np.median(absolute_errors)),
            p95_absolute_error=float(np.quantile(absolute_errors, 0.95)),
            maximum_absolute_error=float(np.max(absolute_errors)),
        ),
        reproducible_predictions=reproducible,
        exact_feature_schema=exact_schema,
        operational_assessment=operational,
    )
