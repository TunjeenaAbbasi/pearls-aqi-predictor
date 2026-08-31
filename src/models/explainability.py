"""Genuine model-appropriate SHAP explanations for locked release models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import shap  # type: ignore[import-untyped]

from src.features.aqi_features import MODEL_FEATURE_COLUMNS
from src.models.finalization import FinalizedHorizon, strict_json_dump
from src.models.random_forest import FittedRandomForest
from src.models.ridge import FittedRidge


class ExplainabilityContractError(ValueError):
    """Raised when SHAP cannot preserve the frozen model contract."""


@dataclass(frozen=True)
class ShapResult:
    """Auditable estimator-space SHAP result with original feature names."""

    explainer_family: Literal["TreeExplainer", "LinearExplainer"]
    timestamps: pd.Series
    sample_positions: np.ndarray
    values: np.ndarray
    base_values: np.ndarray
    predictions: np.ndarray
    global_importance: pd.DataFrame
    local_explanations: list[dict[str, object]]
    background_source: str | None
    additive: bool


def deterministic_positions(row_count: int, *, maximum: int = 256) -> np.ndarray:
    """Return chronological, evenly spaced, deterministic row positions."""

    if row_count <= 0 or maximum <= 0:
        raise ExplainabilityContractError("SHAP sampling requires positive sizes.")
    return np.linspace(0, row_count - 1, num=min(row_count, maximum), dtype=int)


def _transform(
    model: FittedRidge | FittedRandomForest, features: pd.DataFrame
) -> np.ndarray:
    transformed = np.asarray(model.pipeline[:-1].transform(features), dtype=float)
    if transformed.shape[1] != len(MODEL_FEATURE_COLUMNS):
        raise ExplainabilityContractError("SHAP estimator matrix must have 56 columns.")
    if not np.isfinite(transformed).all():
        raise ExplainabilityContractError("SHAP estimator matrix must be finite.")
    return transformed


def _base_array(base_values: object, row_count: int) -> np.ndarray:
    values = np.asarray(base_values, dtype=float)
    if values.ndim == 0:
        return np.full(row_count, float(values))
    flattened = values.reshape(-1)
    if len(flattened) == 1:
        return np.full(row_count, float(flattened[0]))
    if len(flattened) != row_count:
        raise ExplainabilityContractError("Unexpected SHAP base-value shape.")
    return flattened


def explain_locked_model(
    result: FinalizedHorizon,
    *,
    maximum_rows: int = 256,
    maximum_background_rows: int = 256,
) -> ShapResult:
    """Explain a deterministic TEST sample using TRAIN-fitted preprocessing."""

    if tuple(result.test.features.columns) != MODEL_FEATURE_COLUMNS:
        raise ExplainabilityContractError("Original ordered feature names were lost.")
    positions = deterministic_positions(len(result.test.source), maximum=maximum_rows)
    sample_matrix = _transform(result.model, result.test.features.iloc[positions])
    estimator = result.model.pipeline.steps[-1][1]
    background_source: str | None = None
    if isinstance(result.model, FittedRandomForest):
        family: Literal["TreeExplainer", "LinearExplainer"] = "TreeExplainer"
        explanation = shap.TreeExplainer(estimator)(
            sample_matrix, check_additivity=True
        )
    elif isinstance(result.model, FittedRidge):
        family = "LinearExplainer"
        background_positions = deterministic_positions(
            len(result.train.source), maximum=maximum_background_rows
        )
        background = _transform(
            result.model, result.train.features.iloc[background_positions]
        )
        background_source = "deterministic_train_only_evenly_spaced"
        explanation = shap.LinearExplainer(estimator, background)(sample_matrix)
    else:
        raise ExplainabilityContractError("Unsupported locked model type.")

    values = np.asarray(explanation.values, dtype=float)
    expected_shape = (len(positions), len(MODEL_FEATURE_COLUMNS))
    if values.shape != expected_shape or not np.isfinite(values).all():
        raise ExplainabilityContractError(
            "SHAP values must be finite sample_rows x 56."
        )
    base_values = _base_array(explanation.base_values, len(positions))
    predictions = np.asarray(result.test_predictions.iloc[positions], dtype=float)
    additive = bool(
        np.allclose(base_values + values.sum(axis=1), predictions, rtol=1e-5, atol=1e-6)
    )
    if not additive:
        raise ExplainabilityContractError(
            "SHAP additivity does not reproduce stored model predictions."
        )

    global_importance = pd.DataFrame(
        {
            "feature": MODEL_FEATURE_COLUMNS,
            "mean_abs_shap": np.mean(np.abs(values), axis=0),
        }
    ).sort_values("mean_abs_shap", ascending=False, kind="stable", ignore_index=True)
    global_importance["rank"] = np.arange(1, len(global_importance) + 1)
    timestamps = (
        result.test.source["timestamp_utc"].iloc[positions].reset_index(drop=True)
    )
    local: list[dict[str, object]] = []
    for sample_position in sorted({0, len(positions) // 2, len(positions) - 1}):
        contributions = list(
            zip(MODEL_FEATURE_COLUMNS, values[sample_position], strict=True)
        )
        positive = sorted(
            (item for item in contributions if item[1] > 0),
            key=lambda item: item[1],
            reverse=True,
        )[:5]
        negative = sorted(
            (item for item in contributions if item[1] < 0), key=lambda item: item[1]
        )[:5]
        local.append(
            {
                "timestamp": timestamps.iloc[sample_position].isoformat(),
                "prediction": float(predictions[sample_position]),
                "expected_base_value": float(base_values[sample_position]),
                "top_positive_contributors": [
                    {"feature": name, "shap_value": float(value)}
                    for name, value in positive
                ],
                "top_negative_contributors": [
                    {"feature": name, "shap_value": float(value)}
                    for name, value in negative
                ],
            }
        )
    return ShapResult(
        explainer_family=family,
        timestamps=timestamps,
        sample_positions=positions,
        values=values,
        base_values=base_values,
        predictions=predictions,
        global_importance=global_importance,
        local_explanations=local,
        background_source=background_source,
        additive=additive,
    )


def persist_shap_artifacts(result: ShapResult, *, model_directory: Path) -> Path:
    """Persist named SHAP matrices, ranked importance, and local examples."""

    directory = model_directory / "shap"
    directory.mkdir(parents=False, exist_ok=False)
    matrix = pd.DataFrame(
        result.values, columns=[f"shap__{name}" for name in MODEL_FEATURE_COLUMNS]
    )
    matrix.insert(
        0, "timestamp", result.timestamps.map(lambda value: value.isoformat())
    )
    matrix.to_csv(directory / "shap_values.csv", index=False)
    result.global_importance.to_csv(directory / "global_importance.csv", index=False)
    strict_json_dump(
        directory / "local_explanations.json",
        {
            "explainer_family": result.explainer_family,
            "sample_strategy": "evenly_spaced_chronological_test_positions",
            "sample_size": len(result.sample_positions),
            "first_sampled_timestamp": result.timestamps.iloc[0].isoformat(),
            "last_sampled_timestamp": result.timestamps.iloc[-1].isoformat(),
            "ridge_background_source": result.background_source,
            "additivity_verified": result.additive,
            "examples": result.local_explanations,
        },
    )
    return directory
