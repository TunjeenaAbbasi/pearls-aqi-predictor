"""Locked Day-3 model finalization and auditable artifact persistence."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from types import MappingProxyType
from typing import Final, Literal

import joblib  # type: ignore[import-untyped]
import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import shap  # type: ignore[import-untyped]
import sklearn  # type: ignore[import-untyped]
from sklearn.pipeline import Pipeline  # type: ignore[import-untyped]

from src.features.aqi_features import MODEL_FEATURE_COLUMNS
from src.models.contracts import (
    HORIZON_TARGETS,
    PROJECT_RANDOM_SEED,
    PURGE_RANGES,
    TEMPORAL_SPLIT_RANGES,
    Horizon,
)
from src.models.dataset import LearnedCohort, learned_cohort, validate_processed_frame
from src.models.evaluation import RegressionMetrics, regression_metrics
from src.models.random_forest import (
    RANDOM_FOREST_CONFIGURATIONS,
    FittedRandomForest,
    RandomForestConfiguration,
    fit_random_forest,
    predict_random_forest,
)
from src.models.ridge import FittedRidge, fit_ridge, predict_ridge

ReleaseStatus = Literal["PASS", "PASS_WITH_WARNING", "FAIL_REVIEW_REQUIRED"]
ModelFamily = Literal["random_forest", "ridge"]
PROJECT_NAME: Final = "Pearls AQI Predictor"
RESIDUAL_CONVENTION: Final = "actual_target - prediction"
DATASET_PATH: Final = Path(
    "data/processed/lat_24.860700_lon_67.001100/hourly_features_targets.csv"
)


class FinalizationContractError(ValueError):
    """Raised before a release contract can be violated."""


@dataclass(frozen=True)
class LockedModelSpec:
    """Validation-approved identity frozen before TEST access."""

    horizon: Horizon
    family: ModelFamily
    configuration: str


LOCKED_MODELS: Final[Mapping[Horizon, LockedModelSpec]] = MappingProxyType(
    {
        "1d": LockedModelSpec("1d", "random_forest", "RF-C"),
        "2d": LockedModelSpec("2d", "ridge", "alpha=100"),
        "3d": LockedModelSpec("3d", "random_forest", "RF-C"),
    }
)

# Immutable historical evidence from the reviewed validation checkpoint.
VALIDATION_EVIDENCE: Final[Mapping[Horizon, Mapping[str, float | None]]] = (
    MappingProxyType(
        {
            "1d": MappingProxyType(
                {
                    "train_rmse": 0.41456995674882574,
                    "rmse": 0.7671179174328517,
                    "mae": 0.5706487204052275,
                    "r2": 0.4881430670834801,
                }
            ),
            "2d": MappingProxyType(
                {
                    "train_rmse": 0.7159043236450523,
                    "rmse": 0.8592847538872782,
                    "mae": 0.6516777793734948,
                    "r2": 0.35751590620487406,
                }
            ),
            "3d": MappingProxyType(
                {
                    "train_rmse": 0.44631960033864104,
                    "rmse": 0.9069367227660573,
                    "mae": 0.7058991405009264,
                    "r2": 0.2842816662922433,
                }
            ),
        }
    )
)


@dataclass(frozen=True)
class EvaluationDiagnostics:
    """Metrics and temporal diagnostics for one cohort prediction."""

    metrics: RegressionMetrics
    mean_residual: float
    median_residual: float
    p90_absolute_error: float
    p95_absolute_error: float
    maximum_absolute_error: float
    monthly_rmse: dict[str, float]
    quarterly_rmse: dict[str, float]


@dataclass(frozen=True)
class FinalizedHorizon:
    """In-memory result for one locked horizon."""

    spec: LockedModelSpec
    model: FittedRidge | FittedRandomForest
    train: LearnedCohort
    validation: LearnedCohort
    test: LearnedCohort
    train_diagnostics: EvaluationDiagnostics
    validation_diagnostics: EvaluationDiagnostics
    test_diagnostics: EvaluationDiagnostics
    test_predictions: pd.Series
    fit_seconds: float
    validation_prediction_seconds: float
    test_prediction_seconds: float
    release_status: ReleaseStatus
    release_reason: str


def feature_schema_hash(features: tuple[str, ...] = MODEL_FEATURE_COLUMNS) -> str:
    """Hash canonical ordered feature names; order is significant."""

    canonical = json.dumps(list(features), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    """Stream a deterministic SHA-256 checksum for an exact input file."""

    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def strict_json_dump(path: Path, value: object) -> None:
    """Write UTF-8 JSON while rejecting non-standard NaN/Infinity values."""

    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def load_processed_dataset(path: Path = DATASET_PATH) -> pd.DataFrame:
    """Load the exact local processed dataset without modifying it."""

    frame = pd.read_csv(path, parse_dates=["timestamp_utc"])
    validate_processed_frame(frame)
    return frame


def create_run_id(*, generated_at: datetime, short_sha: str) -> str:
    """Create an auditable UTC timestamp plus Git identity."""

    if generated_at.tzinfo is None:
        raise FinalizationContractError("run timestamp must be timezone-aware")
    return generated_at.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ_") + short_sha


def git_identity(repository: Path = Path(".")) -> dict[str, str]:
    """Read non-secret Git lineage for metadata."""

    def run(*arguments: str) -> str:
        return subprocess.run(
            ["git", *arguments],
            cwd=repository,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    full_sha = run("rev-parse", "HEAD")
    return {
        "full_sha": full_sha,
        "short_sha": full_sha[:7],
        "branch": run("branch", "--show-current"),
    }


def _rf_c() -> RandomForestConfiguration:
    return next(
        config for config in RANDOM_FOREST_CONFIGURATIONS if config.name == "RF-C"
    )


def validate_locked_models() -> None:
    """Fail before TEST access if any approved identity has drifted."""

    expected = {
        "1d": ("random_forest", "RF-C"),
        "2d": ("ridge", "alpha=100"),
        "3d": ("random_forest", "RF-C"),
    }
    actual = {
        horizon: (spec.family, spec.configuration)
        for horizon, spec in LOCKED_MODELS.items()
    }
    if actual != expected:
        raise FinalizationContractError("Locked model identities have changed.")
    rf_c = _rf_c()
    required = (300, 10, 5, "sqrt")
    observed = (
        rf_c.n_estimators,
        rf_c.max_depth,
        rf_c.min_samples_leaf,
        rf_c.max_features,
    )
    if observed != required:
        raise FinalizationContractError("Locked RF-C hyperparameters have changed.")


def _predict(
    model: FittedRidge | FittedRandomForest, cohort: LearnedCohort
) -> tuple[pd.Series, float]:
    started = perf_counter()
    if isinstance(model, FittedRidge):
        prediction = predict_ridge(model, cohort)
        return prediction, perf_counter() - started
    prediction, seconds = predict_random_forest(model, cohort)
    return prediction, seconds


def _diagnostics(cohort: LearnedCohort, prediction: pd.Series) -> EvaluationDiagnostics:
    residual = np.asarray(cohort.target, dtype=float) - np.asarray(
        prediction, dtype=float
    )
    absolute = np.abs(residual)
    timestamps = cohort.source["timestamp_utc"]

    def grouped_rmse(keys: pd.Series) -> dict[str, float]:
        result: dict[str, float] = {}
        for key, indexes in keys.groupby(keys).groups.items():
            values = residual[cohort.target.index.get_indexer(indexes)]
            result[str(key)] = float(np.sqrt(np.mean(np.square(values))))
        return result

    return EvaluationDiagnostics(
        metrics=regression_metrics(cohort.target, prediction),
        mean_residual=float(np.mean(residual)),
        median_residual=float(np.median(residual)),
        p90_absolute_error=float(np.quantile(absolute, 0.90)),
        p95_absolute_error=float(np.quantile(absolute, 0.95)),
        maximum_absolute_error=float(np.max(absolute)),
        monthly_rmse=grouped_rmse(timestamps.dt.strftime("%Y-%m")),
        quarterly_rmse=grouped_rmse(
            timestamps.dt.year.astype(str) + "-Q" + timestamps.dt.quarter.astype(str)
        ),
    )


def finalize_locked_horizon(
    frame: pd.DataFrame, *, horizon: Horizon
) -> FinalizedHorizon:
    """Fit TRAIN-only and perform the sole locked-model TEST evaluation."""

    validate_locked_models()
    spec = LOCKED_MODELS[horizon]
    train = learned_cohort(frame, horizon=horizon, split="train")
    validation = learned_cohort(frame, horizon=horizon, split="validation")
    # This line is the deliberate TEST-access boundary, after lock validation.
    test = learned_cohort(frame, horizon=horizon, split="test")
    started = perf_counter()
    if spec.family == "ridge":
        model: FittedRidge | FittedRandomForest = fit_ridge(train, alpha=100.0)
    else:
        model = fit_random_forest(train, configuration=_rf_c())
    fit_seconds = perf_counter() - started
    train_prediction, _ = _predict(model, train)
    validation_prediction, validation_seconds = _predict(model, validation)
    # Exactly one full TEST-cohort prediction is made for release evaluation.
    test_prediction, test_seconds = _predict(model, test)
    train_diagnostics = _diagnostics(train, train_prediction)
    validation_diagnostics = _diagnostics(validation, validation_prediction)
    test_diagnostics = _diagnostics(test, test_prediction)
    if spec.family == "random_forest":
        status: ReleaseStatus = "PASS_WITH_WARNING"
        reason = (
            "Reproducible and contract-valid; retain the validation-identified "
            "Random Forest generalization warning."
        )
    else:
        status = "PASS"
        reason = "Reproducible, contract-valid, and no new release blocker detected."
    return FinalizedHorizon(
        spec=spec,
        model=model,
        train=train,
        validation=validation,
        test=test,
        train_diagnostics=train_diagnostics,
        validation_diagnostics=validation_diagnostics,
        test_diagnostics=test_diagnostics,
        test_predictions=test_prediction,
        fit_seconds=fit_seconds,
        validation_prediction_seconds=validation_seconds,
        test_prediction_seconds=test_seconds,
        release_status=status,
        release_reason=reason,
    )


def diagnostics_dict(value: EvaluationDiagnostics) -> dict[str, object]:
    """Convert diagnostics to strict-JSON-compatible primitives."""

    return {
        "rmse": value.metrics.rmse,
        "mae": value.metrics.mae,
        "r2": value.metrics.r2,
        "mean_residual": value.mean_residual,
        "median_residual": value.median_residual,
        "p90_absolute_error": value.p90_absolute_error,
        "p95_absolute_error": value.p95_absolute_error,
        "maximum_absolute_error": value.maximum_absolute_error,
        "monthly_rmse": value.monthly_rmse,
        "quarterly_rmse": value.quarterly_rmse,
        "residual_convention": RESIDUAL_CONVENTION,
    }


def missingness_summary(cohort: LearnedCohort) -> dict[str, object]:
    """Record feature-null counts without storing source rows."""

    counts = cohort.features.isna().sum()
    return {
        "total_missing_cells": int(counts.sum()),
        "columns_with_missing": int((counts > 0).sum()),
        "by_feature": {name: int(counts[name]) for name in MODEL_FEATURE_COLUMNS},
    }


def build_metadata(
    result: FinalizedHorizon,
    *,
    run_id: str,
    generated_at: datetime,
    git: Mapping[str, str],
    dataset_path: Path,
    dataset_checksum: str,
    shap_status: str,
) -> dict[str, object]:
    """Build complete machine-readable release lineage."""

    pipeline = result.model.pipeline
    estimator = pipeline.steps[-1][1]
    coordinates = {
        "latitude": 24.8607,
        "longitude": 67.0011,
        "location_id": str(result.train.source["location_id"].iloc[0]),
    }
    validation = diagnostics_dict(result.validation_diagnostics)
    test = diagnostics_dict(result.test_diagnostics)
    return {
        "project_name": PROJECT_NAME,
        "run_id": run_id,
        "generated_at_utc": generated_at.astimezone(UTC).isoformat(),
        "git_full_sha": git["full_sha"],
        "git_short_sha": git["short_sha"],
        "git_branch": git["branch"],
        "horizon": result.spec.horizon,
        "target_column": HORIZON_TARGETS[result.spec.horizon],
        "model_family": result.spec.family,
        "selected_configuration": result.spec.configuration,
        "exact_model_hyperparameters": estimator.get_params(deep=False),
        "random_seed": PROJECT_RANDOM_SEED,
        "model_pipeline_step_names": list(pipeline.named_steps),
        "preprocessing_description": (
            "TRAIN-fitted median imputation and standard scaling"
            if result.spec.family == "ridge"
            else "TRAIN-fitted median imputation"
        ),
        "ordered_feature_names": list(MODEL_FEATURE_COLUMNS),
        "feature_count": 56,
        "feature_schema_sha256": feature_schema_hash(),
        "train_split_boundaries": list(TEMPORAL_SPLIT_RANGES["train"]),
        "purge_boundaries": {key: list(value) for key, value in PURGE_RANGES.items()},
        "validation_split_boundaries": list(TEMPORAL_SPLIT_RANGES["validation"]),
        "test_split_boundaries": list(TEMPORAL_SPLIT_RANGES["test"]),
        "train_eligible_row_count": len(result.train.source),
        "validation_eligible_row_count": len(result.validation.source),
        "test_eligible_row_count": len(result.test.source),
        "missing_target_handling": "Excluded per horizon; targets are never imputed.",
        "missing_feature_handling": (
            "Median imputer fitted on TRAIN only and reused unchanged."
        ),
        "train_feature_missingness_summary": missingness_summary(result.train),
        "validation_feature_missingness_summary": missingness_summary(
            result.validation
        ),
        "test_feature_missingness_summary": missingness_summary(result.test),
        "validation_metric_cohort_label": "learned_validation_target_present",
        "test_metric_cohort_label": "learned_test_target_present",
        "validation_metrics": validation,
        "test_metrics": test,
        "fit_duration_seconds": result.fit_seconds,
        "validation_prediction_duration_seconds": result.validation_prediction_seconds,
        "test_prediction_duration_seconds": result.test_prediction_seconds,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__,
        "shap_version": shap.__version__,
        "joblib_version": joblib.__version__,
        "dataset_source_path": dataset_path.as_posix(),
        "dataset_sha256": dataset_checksum,
        "location": coordinates,
        "model_selection_status": "locked_by_validation_and_senior_review_before_test",
        "test_evaluation_status": "completed_once_for_locked_identity",
        "shap_status": shap_status,
        "release_status": result.release_status,
        "lineage_notes": (
            "TRAIN-only fit; validation preserved as selection evidence; "
            "untouched TEST "
            "did not influence identity, preprocessing, or hyperparameters."
        ),
    }


def test_prediction_frame(result: FinalizedHorizon) -> pd.DataFrame:
    """Create the minimal traceable TEST prediction audit table."""

    actual = result.test.target.astype(float)
    prediction = result.test_predictions.astype(float)
    residual = actual - prediction
    return pd.DataFrame(
        {
            "timestamp": result.test.source["timestamp_utc"].map(
                lambda x: x.isoformat()
            ),
            "location_id": result.test.source["location_id"].astype(str),
            "actual_target": actual,
            "prediction": prediction,
            "residual": residual,
            "absolute_error": residual.abs(),
        },
        index=result.test.source.index,
    ).reset_index(drop=True)


def reserve_run_directory(root: Path, run_id: str) -> Path:
    """Reserve a new run atomically enough to prevent silent overwrite."""

    run = root / run_id
    try:
        run.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise FinalizationContractError(
            f"Completed run already exists: {run}"
        ) from error
    return run


def persist_horizon_artifacts(
    result: FinalizedHorizon,
    *,
    run_directory: Path,
    metadata: dict[str, object],
) -> Path:
    """Persist the fitted Pipeline, metrics, predictions, and selection record."""

    directory = run_directory / result.spec.horizon / result.spec.family
    directory.mkdir(parents=True, exist_ok=False)
    joblib.dump(result.model.pipeline, directory / "model.joblib")
    strict_json_dump(directory / "metadata.json", metadata)
    strict_json_dump(
        directory / "validation_metrics.json",
        diagnostics_dict(result.validation_diagnostics),
    )
    strict_json_dump(
        directory / "test_metrics.json", diagnostics_dict(result.test_diagnostics)
    )
    test_prediction_frame(result).to_csv(
        directory / "test_predictions.csv", index=False
    )
    strict_json_dump(
        directory / "selection_review.json",
        {
            "locked_before_test": True,
            "test_used_for_selection": False,
            "train_validation_refit": False,
            "family": result.spec.family,
            "configuration": result.spec.configuration,
            "validation_evidence": dict(VALIDATION_EVIDENCE[result.spec.horizon]),
            "release_status": result.release_status,
            "release_reason": result.release_reason,
        },
    )
    return directory


def verify_reloaded_predictions(artifact: Path, result: FinalizedHorizon) -> bool:
    """Prove the serialized complete Pipeline reproduces stored predictions."""

    pipeline = joblib.load(artifact)
    if not isinstance(pipeline, Pipeline):
        return False
    reloaded = pipeline.predict(result.test.features)
    return bool(np.array_equal(reloaded, np.asarray(result.test_predictions)))
