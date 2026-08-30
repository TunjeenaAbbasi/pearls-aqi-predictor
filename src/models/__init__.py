"""Shared contracts for horizon-specific AQI forecasting models."""

from src.models.contracts import (
    HORIZON_TARGETS,
    PROJECT_RANDOM_SEED,
    PURGE_RANGES,
    SUPPORTED_HORIZONS,
    TEMPORAL_SPLIT_RANGES,
    Horizon,
    PurgeName,
    SplitName,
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
from src.models.evaluation import (
    MetricContractError,
    RegressionMetrics,
    coefficient_of_determination,
    mean_absolute_error,
    regression_metrics,
    root_mean_squared_error,
)

__all__ = [
    "HORIZON_TARGETS",
    "PROJECT_RANDOM_SEED",
    "PROCESSED_FRAME_COLUMNS",
    "PURGE_RANGES",
    "SUPPORTED_HORIZONS",
    "TEMPORAL_SPLIT_RANGES",
    "BaselineComparisonCohort",
    "DatasetContractError",
    "Horizon",
    "LearnedCohort",
    "MetricContractError",
    "PurgeName",
    "RegressionMetrics",
    "SplitName",
    "baseline_comparison_cohort",
    "chronological_ml_splits",
    "coefficient_of_determination",
    "extract_model_features",
    "learned_cohort",
    "mean_absolute_error",
    "regression_metrics",
    "root_mean_squared_error",
    "validate_processed_frame",
]
