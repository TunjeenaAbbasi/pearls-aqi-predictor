"""Train-only Random Forest pipelines and validation-only evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Final, Literal, TypeAlias

import pandas as pd  # type: ignore[import-untyped]
from sklearn.ensemble import RandomForestRegressor  # type: ignore[import-untyped]
from sklearn.impute import SimpleImputer  # type: ignore[import-untyped]
from sklearn.pipeline import Pipeline  # type: ignore[import-untyped]

from src.features.aqi_features import MODEL_FEATURE_COLUMNS
from src.models.contracts import HORIZON_TARGETS, PROJECT_RANDOM_SEED, Horizon
from src.models.dataset import (
    BaselineComparisonCohort,
    LearnedCohort,
    baseline_comparison_cohort,
    learned_cohort,
)
from src.models.evaluation import regression_metrics
from src.models.persistence import BASELINE_COHORT_IDENTITY
from src.models.ridge import LEARNED_VALIDATION_COHORT

RandomForestConfigName: TypeAlias = Literal["RF-A", "RF-B", "RF-C"]
RandomForestMaxFeatures: TypeAlias = float | Literal["sqrt"]
RandomForestCohort: TypeAlias = LearnedCohort | BaselineComparisonCohort


@dataclass(frozen=True)
class RandomForestConfiguration:
    """One frozen bounded Random Forest candidate configuration."""

    name: RandomForestConfigName
    n_estimators: int
    max_depth: int | None
    min_samples_leaf: int
    max_features: RandomForestMaxFeatures


RANDOM_FOREST_CONFIGURATIONS: Final = (
    RandomForestConfiguration("RF-A", 300, None, 1, 1.0),
    RandomForestConfiguration("RF-B", 300, 16, 2, 0.75),
    RandomForestConfiguration("RF-C", 300, 10, 5, "sqrt"),
)


class RandomForestContractError(ValueError):
    """Raised when Random Forest inputs or configuration are invalid."""


@dataclass(frozen=True)
class FittedRandomForest:
    """A train-fitted horizon-specific Random Forest pipeline."""

    horizon: Horizon
    target_name: str
    configuration: RandomForestConfiguration
    pipeline: Pipeline
    fit_seconds: float


@dataclass(frozen=True)
class RandomForestEvaluation:
    """Metrics and runtime for one RF configuration on a labeled cohort."""

    model: FittedRandomForest
    horizon: Horizon
    target_name: str
    configuration: RandomForestConfiguration
    cohort_identity: Literal["learned_validation", "common_baseline_comparison"]
    row_count: int
    rmse: float
    mae: float
    r2: float | None
    fit_seconds: float
    prediction_seconds: float


def _validate_cohort(cohort: RandomForestCohort) -> None:
    expected_target = HORIZON_TARGETS.get(cohort.horizon)
    if expected_target is None or cohort.target_name != expected_target:
        raise RandomForestContractError(
            "Cohort horizon and target contract do not match."
        )
    if tuple(cohort.features.columns) != MODEL_FEATURE_COLUMNS:
        raise RandomForestContractError(
            "Random Forest requires the exact ordered 56-feature matrix."
        )
    if cohort.features.shape[1] != 56:
        raise RandomForestContractError(
            "Random Forest requires exactly 56 model features."
        )
    if cohort.target.isna().any():
        raise RandomForestContractError(
            "Missing targets must be excluded, never imputed."
        )


def validate_random_forest_training_inputs(cohort: LearnedCohort) -> None:
    """Validate an eligible train cohort before fitting Random Forest."""

    _validate_cohort(cohort)
    if cohort.split != "train":
        raise RandomForestContractError(
            "Random Forest fitting is permitted on the train split only."
        )
    all_null = cohort.features.columns[cohort.features.isna().all()].tolist()
    if all_null:
        raise RandomForestContractError(
            f"Eligible train features must not be entirely null: {all_null}"
        )


def build_random_forest_pipeline(configuration: RandomForestConfiguration) -> Pipeline:
    """Build the frozen median-imputer and Random Forest step sequence."""

    if configuration not in RANDOM_FOREST_CONFIGURATIONS:
        raise RandomForestContractError(
            f"Unsupported Random Forest configuration: {configuration}"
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
            (
                "random_forest",
                RandomForestRegressor(
                    n_estimators=configuration.n_estimators,
                    max_depth=configuration.max_depth,
                    min_samples_leaf=configuration.min_samples_leaf,
                    max_features=configuration.max_features,
                    criterion="squared_error",
                    bootstrap=True,
                    random_state=PROJECT_RANDOM_SEED,
                    n_jobs=1,
                ),
            ),
        ]
    )


def fit_random_forest(
    train_cohort: LearnedCohort,
    *,
    configuration: RandomForestConfiguration,
) -> FittedRandomForest:
    """Fit imputer and RF exclusively on an eligible train cohort."""

    validate_random_forest_training_inputs(train_cohort)
    pipeline = build_random_forest_pipeline(configuration)
    started = perf_counter()
    pipeline.fit(train_cohort.features, train_cohort.target)
    fit_seconds = perf_counter() - started
    transformed = pipeline[:-1].transform(train_cohort.features)
    if transformed.shape[1] != 56:
        raise RandomForestContractError(
            "Train-fitted preprocessing must preserve 56 features."
        )
    return FittedRandomForest(
        horizon=train_cohort.horizon,
        target_name=train_cohort.target_name,
        configuration=configuration,
        pipeline=pipeline,
        fit_seconds=fit_seconds,
    )


def predict_random_forest(
    model: FittedRandomForest, cohort: RandomForestCohort
) -> tuple[pd.Series, float]:
    """Predict with frozen train-fitted preprocessing without refitting."""

    _validate_cohort(cohort)
    if (cohort.horizon, cohort.target_name) != (model.horizon, model.target_name):
        raise RandomForestContractError(
            "Fitted Random Forest and prediction cohort do not match."
        )
    started = perf_counter()
    values = model.pipeline.predict(cohort.features)
    prediction_seconds = perf_counter() - started
    return (
        pd.Series(
            values,
            index=cohort.target.index,
            name=f"prediction_{model.horizon}",
        ),
        prediction_seconds,
    )


def _evaluate_random_forest(
    model: FittedRandomForest,
    cohort: RandomForestCohort,
    *,
    cohort_identity: Literal["learned_validation", "common_baseline_comparison"],
) -> RandomForestEvaluation:
    prediction, prediction_seconds = predict_random_forest(model, cohort)
    metrics = regression_metrics(cohort.target, prediction)
    return RandomForestEvaluation(
        model=model,
        horizon=model.horizon,
        target_name=model.target_name,
        configuration=model.configuration,
        cohort_identity=cohort_identity,
        row_count=len(cohort.source),
        rmse=metrics.rmse,
        mae=metrics.mae,
        r2=metrics.r2,
        fit_seconds=model.fit_seconds,
        prediction_seconds=prediction_seconds,
    )


def evaluate_random_forest_candidates(
    frame: pd.DataFrame, *, horizon: Horizon
) -> tuple[RandomForestEvaluation, ...]:
    """Fit the fixed RF grid on train and evaluate learned validation."""

    train = learned_cohort(frame, horizon=horizon, split="train")
    validation = learned_cohort(frame, horizon=horizon, split="validation")
    return tuple(
        _evaluate_random_forest(
            fit_random_forest(train, configuration=configuration),
            validation,
            cohort_identity=LEARNED_VALIDATION_COHORT,
        )
        for configuration in RANDOM_FOREST_CONFIGURATIONS
    )


def select_best_random_forest_candidate(
    candidates: tuple[RandomForestEvaluation, ...],
) -> RandomForestEvaluation:
    """Return the same-horizon RF candidate with lowest validation RMSE."""

    if not candidates:
        raise RandomForestContractError(
            "At least one Random Forest candidate is required."
        )
    horizons = {candidate.horizon for candidate in candidates}
    cohort_identities = {candidate.cohort_identity for candidate in candidates}
    if len(horizons) != 1 or cohort_identities != {LEARNED_VALIDATION_COHORT}:
        raise RandomForestContractError(
            "RF selection requires one horizon on learned validation only."
        )
    return min(candidates, key=lambda candidate: candidate.rmse)


def evaluate_random_forest_on_common_validation(
    frame: pd.DataFrame, *, candidate: RandomForestEvaluation
) -> RandomForestEvaluation:
    """Evaluate a validation-selected RF on the common validation cohort."""

    if candidate.cohort_identity != LEARNED_VALIDATION_COHORT:
        raise RandomForestContractError(
            "The RF candidate must come from learned validation."
        )
    common = baseline_comparison_cohort(
        frame, horizon=candidate.horizon, split="validation"
    )
    return _evaluate_random_forest(
        candidate.model,
        common,
        cohort_identity=BASELINE_COHORT_IDENTITY,
    )
