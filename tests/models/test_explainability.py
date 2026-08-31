from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features.aqi_features import MODEL_FEATURE_COLUMNS
from src.models.dataset import PROCESSED_FRAME_COLUMNS
from src.models.explainability import (
    ExplainabilityContractError,
    deterministic_positions,
    explain_locked_model,
    persist_shap_artifacts,
)
from src.models.finalization import finalize_locked_horizon


def processed_frame() -> pd.DataFrame:
    timestamps = pd.to_datetime(
        [
            *(f"2021-01-01T{hour:02d}:00:00Z" for hour in range(10)),
            *(f"2024-01-01T{hour:02d}:00:00Z" for hour in range(6)),
            *(f"2025-01-01T{hour:02d}:00:00Z" for hour in range(8)),
        ],
        utc=True,
    )
    signal = np.arange(len(timestamps), dtype=float)
    values: dict[str, object] = {
        "location_id": ["lat_24.860700_lon_67.001100"] * len(timestamps),
        "timestamp_utc": timestamps,
    }
    for index, feature in enumerate(MODEL_FEATURE_COLUMNS):
        values[feature] = np.sin(signal / 3 + index / 7) + index
    values["target_1d"] = 2.0 + np.sin(signal / 4)
    values["target_2d"] = 2.2 + np.cos(signal / 5)
    values["target_3d"] = 2.4 + np.sin(signal / 6)
    return pd.DataFrame(values, columns=PROCESSED_FRAME_COLUMNS)


def test_sampling_is_deterministic_bounded_and_spans_chronology() -> None:
    first = deterministic_positions(1000)
    second = deterministic_positions(1000)
    np.testing.assert_array_equal(first, second)
    assert len(first) == 256
    assert (first[0], first[-1]) == (0, 999)
    with pytest.raises(ExplainabilityContractError):
        deterministic_positions(0)


@pytest.mark.parametrize(
    ("horizon", "family"),
    [("1d", "TreeExplainer"), ("2d", "LinearExplainer"), ("3d", "TreeExplainer")],
)
def test_locked_models_use_genuine_expected_explainer_and_preserve_schema(
    horizon: str, family: str
) -> None:
    source = processed_frame()
    original = source.copy(deep=True)
    result = finalize_locked_horizon(source, horizon=horizon)  # type: ignore[arg-type]
    before = result.model.pipeline.predict(result.test.features)
    explained = explain_locked_model(result, maximum_rows=5, maximum_background_rows=6)
    after = result.model.pipeline.predict(result.test.features)
    assert explained.explainer_family == family
    assert explained.values.shape == (5, 56)
    assert len(explained.sample_positions) <= 256
    assert explained.additive
    assert np.isfinite(explained.values).all()
    assert explained.global_importance["feature"].isin(MODEL_FEATURE_COLUMNS).all()
    assert explained.global_importance["mean_abs_shap"].is_monotonic_decreasing
    assert "target_1d" not in explained.global_importance["feature"].tolist()
    assert "timestamp_utc" not in explained.global_importance["feature"].tolist()
    if horizon == "2d":
        assert explained.background_source == "deterministic_train_only_evenly_spaced"
    np.testing.assert_array_equal(before, after)
    pd.testing.assert_frame_equal(source, original)


def test_shap_outputs_are_named_traceable_and_strict_json(tmp_path: Path) -> None:
    result = finalize_locked_horizon(processed_frame(), horizon="2d")
    explained = explain_locked_model(result, maximum_rows=5)
    directory = persist_shap_artifacts(explained, model_directory=tmp_path)
    matrix = pd.read_csv(directory / "shap_values.csv")
    importance = pd.read_csv(directory / "global_importance.csv")
    local = json.loads((directory / "local_explanations.json").read_text())
    assert matrix.columns[0] == "timestamp"
    assert tuple(matrix.columns[1:]) == tuple(
        f"shap__{feature}" for feature in MODEL_FEATURE_COLUMNS
    )
    assert importance.columns.tolist() == ["feature", "mean_abs_shap", "rank"]
    assert importance["rank"].tolist() == list(range(1, 57))
    assert len(local["examples"]) == 3
    assert local["first_sampled_timestamp"] == matrix["timestamp"].iloc[0]
    assert local["last_sampled_timestamp"] == matrix["timestamp"].iloc[-1]
