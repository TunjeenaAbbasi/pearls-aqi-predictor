"""Train-only Ridge pipelines and validation-only candidate evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal, TypeAlias

import pandas as pd  # type: ignore[import-untyped]
from sklearn.impute import SimpleImputer  # type: ignore[import-untyped]
from sklearn.linear_model import Ridge  # type: ignore[import-untyped]
from sklearn.pipeline import Pipeline  # type: ignore[import-untyped]
from sklearn.preprocessing import StandardScaler  # type: ignore[import-untyped]

from src.features.aqi_features import MODEL_FEATURE_COLUMNS
from src.models.contracts import HORIZON_TARGETS, Horizon
from src.models.dataset import (
    BaselineComparisonCohort,
    LearnedCohort,
    baseline_comparison_cohort,
    learned_cohort,
)
from src.models.evaluation import regression_metrics
from src.models.persistence import BASELINE_COHORT_IDENTITY

RIDGE_ALPHAS: Final[tuple[float, ...]] = (0.1, 1.0, 10.0, 100.0)
LEARNED_VALIDATION_COHORT: Final = "learned_validation"
RidgeCohortIdentity: TypeAlias = Literal[
    "learned_validation", "common_baseline_comparison"
]
RidgeCohort: TypeAlias = LearnedCohort | BaselineComparisonCohort


class RidgeContractError(ValueError):
    """Raised when Ridge inputs or candidate configuration are invalid."""


@dataclass(frozen=True)
class FittedRidge:
    """A train-fitted horizon-specific Ridge pipeline."""

    horizon: Horizon
    target_name: str
    alpha: float
    pipeline: Pipeline


@dataclass(frozen=True)
class RidgeEvaluation:
    """Metrics for one Ridge alpha on one explicitly identified cohort."""

    model: FittedRidge
    horizon: Horizon
    target_name: str
    alpha: float
    cohort_identity: RidgeCohortIdentity
    row_count: int
    rmse: float
    mae: float
    r2: float | None


def _validate_cohort(cohort: RidgeCohort) -> None:
    expected_target = HORIZON_TARGETS.get(cohort.horizon)
    if expected_target is None or cohort.target_name != expected_target:
        raise RidgeContractError("Cohort horizon and target contract do not match.")
    if tuple(cohort.features.columns) != MODEL_FEATURE_COLUMNS:
        raise RidgeContractError("Ridge requires the exact ordered 56-feature matrix.")
    if cohort.features.shape[1] != 56:
        raise RidgeContractError("Ridge requires exactly 56 model features.")
    if cohort.target.isna().any():
        raise RidgeContractError("Missing targets must be excluded, never imputed.")


def validate_ridge_training_inputs(cohort: LearnedCohort) -> None:
    """Validate a horizon-specific eligible training cohort before fitting."""

    _validate_cohort(cohort)
    if cohort.split != "train":
        raise RidgeContractError("Ridge fitting is permitted on the train split only.")
    all_null = cohort.features.columns[cohort.features.isna().all()].tolist()
    if all_null:
        raise RidgeContractError(
            f"Eligible train features must not be entirely null: {all_null}"
        )


def build_ridge_pipeline(alpha: float) -> Pipeline:
    """Build the frozen median-imputer, scaler, and Ridge step sequence."""

    if alpha not in RIDGE_ALPHAS:
        raise RidgeContractError(
            f"Unsupported Ridge alpha {alpha}; expected one of {RIDGE_ALPHAS}."
        )
    return Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                    add_indicator=False,
                    keep_empty_features=True,
                ),
            ),
            ("scaler", StandardScaler()),
            (
                "ridge",
                Ridge(alpha=alpha, fit_intercept=True, solver="lsqr"),
            ),
        ]
    )


def fit_ridge(train_cohort: LearnedCohort, *, alpha: float) -> FittedRidge:
    """Fit all learned Ridge state exclusively on an eligible train cohort."""

    validate_ridge_training_inputs(train_cohort)
    pipeline = build_ridge_pipeline(alpha)
    pipeline.fit(train_cohort.features, train_cohort.target)
    transformed = pipeline[:-1].transform(train_cohort.features)
    if transformed.shape[1] != 56:
        raise RidgeContractError(
            "Train-fitted preprocessing must preserve 56 features."
        )
    return FittedRidge(
        horizon=train_cohort.horizon,
        target_name=train_cohort.target_name,
        alpha=alpha,
        pipeline=pipeline,
    )


def predict_ridge(model: FittedRidge, cohort: RidgeCohort) -> pd.Series:
    """Predict with frozen train-fitted preprocessing without refitting."""

    _validate_cohort(cohort)
    if (cohort.horizon, cohort.target_name) != (model.horizon, model.target_name):
        raise RidgeContractError(
            "Fitted Ridge model and prediction cohort do not match."
        )
    prediction = model.pipeline.predict(cohort.features)
    return pd.Series(
        prediction,
        index=cohort.target.index,
        name=f"prediction_{model.horizon}",
    )


def _evaluate_ridge(
    model: FittedRidge,
    cohort: RidgeCohort,
    *,
    cohort_identity: RidgeCohortIdentity,
) -> RidgeEvaluation:
    prediction = predict_ridge(model, cohort)
    metrics = regression_metrics(cohort.target, prediction)
    return RidgeEvaluation(
        model=model,
        horizon=model.horizon,
        target_name=model.target_name,
        alpha=model.alpha,
        cohort_identity=cohort_identity,
        row_count=len(cohort.source),
        rmse=metrics.rmse,
        mae=metrics.mae,
        r2=metrics.r2,
    )


def evaluate_ridge_candidates(
    frame: pd.DataFrame, *, horizon: Horizon
) -> tuple[RidgeEvaluation, ...]:
    """Fit every bounded alpha on train and evaluate on learned validation."""

    train = learned_cohort(frame, horizon=horizon, split="train")
    validation = learned_cohort(frame, horizon=horizon, split="validation")
    return tuple(
        _evaluate_ridge(
            fit_ridge(train, alpha=alpha),
            validation,
            cohort_identity=LEARNED_VALIDATION_COHORT,
        )
        for alpha in RIDGE_ALPHAS
    )


def select_best_ridge_candidate(
    candidates: tuple[RidgeEvaluation, ...],
) -> RidgeEvaluation:
    """Return the same-horizon Ridge candidate with lowest validation RMSE."""

    if not candidates:
        raise RidgeContractError("At least one Ridge candidate is required.")
    horizons = {candidate.horizon for candidate in candidates}
    cohort_identities = {candidate.cohort_identity for candidate in candidates}
    if len(horizons) != 1 or cohort_identities != {LEARNED_VALIDATION_COHORT}:
        raise RidgeContractError(
            "Ridge selection requires one horizon on learned validation only."
        )
    return min(candidates, key=lambda candidate: candidate.rmse)


def evaluate_ridge_on_common_validation(
    frame: pd.DataFrame, *, candidate: RidgeEvaluation
) -> RidgeEvaluation:
    """Evaluate a validation-selected Ridge model on the common validation cohort."""

    if candidate.cohort_identity != LEARNED_VALIDATION_COHORT:
        raise RidgeContractError(
            "The Ridge candidate must come from learned validation."
        )
    common = baseline_comparison_cohort(
        frame, horizon=candidate.horizon, split="validation"
    )
    return _evaluate_ridge(
        candidate.model,
        common,
        cohort_identity=BASELINE_COHORT_IDENTITY,
    )
