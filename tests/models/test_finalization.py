from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src.features.aqi_features import MODEL_FEATURE_COLUMNS
from src.models.dataset import PROCESSED_FRAME_COLUMNS
from src.models.finalization import (
    LOCKED_MODELS,
    FinalizationContractError,
    build_metadata,
    create_run_id,
    feature_schema_hash,
    file_sha256,
    finalize_locked_horizon,
    persist_horizon_artifacts,
    reserve_run_directory,
    strict_json_dump,
    validate_locked_models,
    verify_reloaded_predictions,
)
from src.models.finalization import (
    test_prediction_frame as prediction_frame,
)


def processed_frame() -> pd.DataFrame:
    timestamps = pd.to_datetime(
        [
            *(f"2021-01-01T{hour:02d}:00:00Z" for hour in range(8)),
            *(f"2024-01-01T{hour:02d}:00:00Z" for hour in range(5)),
            *(f"2025-01-01T{hour:02d}:00:00Z" for hour in range(6)),
        ],
        utc=True,
    )
    signal = np.arange(len(timestamps), dtype=float)
    values: dict[str, object] = {
        "location_id": ["lat_24.860700_lon_67.001100"] * len(timestamps),
        "timestamp_utc": timestamps,
    }
    for index, feature in enumerate(MODEL_FEATURE_COLUMNS):
        values[feature] = signal * (0.01 + index / 1000) + index
    values["target_1d"] = 1.0 + signal * 0.10
    values["target_2d"] = 1.2 + signal * 0.08
    values["target_3d"] = 1.4 + signal * 0.06
    frame = pd.DataFrame(values, columns=PROCESSED_FRAME_COLUMNS)
    frame.loc[1, MODEL_FEATURE_COLUMNS[3]] = np.nan
    frame.loc[15, MODEL_FEATURE_COLUMNS[3]] = np.nan
    return frame


def test_locked_mapping_is_exact_and_immutable() -> None:
    validate_locked_models()
    assert [
        (item.horizon, item.family, item.configuration)
        for item in LOCKED_MODELS.values()
    ] == [
        ("1d", "random_forest", "RF-C"),
        ("2d", "ridge", "alpha=100"),
        ("3d", "random_forest", "RF-C"),
    ]
    with pytest.raises(TypeError):
        LOCKED_MODELS["1d"] = LOCKED_MODELS["2d"]  # type: ignore[index]


def test_feature_hash_is_ordered_and_dataset_checksum_is_deterministic(
    tmp_path: Path,
) -> None:
    first = feature_schema_hash()
    reordered = list(MODEL_FEATURE_COLUMNS)
    reordered[0], reordered[1] = reordered[1], reordered[0]
    assert first == feature_schema_hash()
    assert first != feature_schema_hash(tuple(reordered))
    source = tmp_path / "dataset.csv"
    source.write_bytes(b"exact bytes\n")
    assert file_sha256(source) == file_sha256(source)


def test_run_id_is_utc_auditable_and_existing_run_is_not_overwritten(
    tmp_path: Path,
) -> None:
    run_id = create_run_id(
        generated_at=datetime(2026, 8, 31, 12, 34, 56, tzinfo=UTC),
        short_sha="f8d0c39",
    )
    assert run_id == "20260831T123456Z_f8d0c39"
    reserve_run_directory(tmp_path, run_id)
    with pytest.raises(FinalizationContractError, match="already exists"):
        reserve_run_directory(tmp_path, run_id)


def test_strict_json_rejects_non_finite_values(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        strict_json_dump(tmp_path / "invalid.json", {"metric": float("nan")})


def test_finalization_uses_exact_target_present_cohort_and_train_fitted_pipeline() -> (
    None
):
    frame = processed_frame()
    frame.loc[14, "target_2d"] = np.nan
    result = finalize_locked_horizon(frame, horizon="2d")
    assert result.spec.configuration == "alpha=100"
    assert result.model.target_name == "target_2d"
    assert len(result.test.source) == 5
    assert result.test.target.notna().all()
    assert list(result.model.pipeline.named_steps) == ["imputer", "scaler", "ridge"]
    assert result.model.pipeline.named_steps["imputer"].statistics_[3] < 100


def test_prediction_audit_residual_convention_is_exact() -> None:
    result = finalize_locked_horizon(processed_frame(), horizon="2d")
    audit = prediction_frame(result)
    expected = audit["actual_target"] - audit["prediction"]
    np.testing.assert_allclose(audit["residual"], expected)
    np.testing.assert_allclose(audit["absolute_error"], np.abs(expected))
    assert audit["timestamp"].str.contains("2025-01-01").all()


def test_metadata_and_artifacts_are_complete_strict_and_reloadable(
    tmp_path: Path,
) -> None:
    result = finalize_locked_horizon(processed_frame(), horizon="2d")
    generated = datetime(2026, 8, 31, 12, 0, tzinfo=UTC)
    metadata = build_metadata(
        result,
        run_id="20260831T120000Z_f8d0c39",
        generated_at=generated,
        git={"full_sha": "f" * 40, "short_sha": "f8d0c39", "branch": "main"},
        dataset_path=Path("data/processed/example.csv"),
        dataset_checksum="a" * 64,
        shap_status="completed",
    )
    assert metadata["feature_count"] == 56
    assert metadata["ordered_feature_names"] == list(MODEL_FEATURE_COLUMNS)
    assert metadata["test_evaluation_status"] == "completed_once_for_locked_identity"
    assert metadata["train_split_boundaries"][0].startswith("2021-01-01")  # type: ignore[index,union-attr]
    json.dumps(metadata, allow_nan=False)

    run = reserve_run_directory(tmp_path, "20260831T120000Z_f8d0c39")
    directory = persist_horizon_artifacts(result, run_directory=run, metadata=metadata)
    required = {
        "model.joblib",
        "metadata.json",
        "validation_metrics.json",
        "test_metrics.json",
        "test_predictions.csv",
        "selection_review.json",
    }
    assert required == {path.name for path in directory.iterdir()}
    loaded = joblib.load(directory / "model.joblib")
    assert isinstance(loaded, Pipeline)
    assert list(loaded.named_steps) == ["imputer", "scaler", "ridge"]
    assert verify_reloaded_predictions(directory / "model.joblib", result)
    assert json.loads((directory / "metadata.json").read_text())["feature_count"] == 56
