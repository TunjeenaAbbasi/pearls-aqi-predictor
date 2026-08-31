from __future__ import annotations

from dataclasses import replace
from typing import cast

import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features.aqi_features import MODEL_FEATURE_COLUMNS
from src.features.targets import TARGET_COLUMNS
from src.models.contracts import HORIZON_TARGETS, Horizon
from src.models.dataset import (
    PROCESSED_FRAME_COLUMNS,
    LearnedCohort,
    baseline_comparison_cohort,
    learned_cohort,
)
from src.models.evaluation import RegressionMetrics
from src.models.ridge import (
    LEARNED_VALIDATION_COHORT,
    RIDGE_ALPHAS,
    FittedRidge,
    RidgeContractError,
    build_ridge_pipeline,
    evaluate_ridge_candidates,
    evaluate_ridge_on_common_validation,
    fit_ridge,
    predict_ridge,
    select_best_ridge_candidate,
)


def processed_frame() -> pd.DataFrame:
    timestamps = pd.to_datetime(
        [
            "2021-01-01T00:00:00Z",
            "2021-01-01T01:00:00Z",
            "2021-01-01T02:00:00Z",
            "2021-01-01T03:00:00Z",
            "2024-01-01T00:00:00Z",
            "2024-01-01T01:00:00Z",
            "2024-01-01T02:00:00Z",
            "2024-01-01T03:00:00Z",
            "2025-01-01T00:00:00Z",
        ],
        utc=True,
    )
    row_count = len(timestamps)
    values: dict[str, object] = {
        "location_id": ["lat_24.860700_lon_67.001100"] * row_count,
        "timestamp_utc": timestamps,
    }
    row_signal = np.arange(row_count, dtype=float)
    for index, feature in enumerate(MODEL_FEATURE_COLUMNS, start=1):
        values[feature] = row_signal + float(index)
    values["target_1d"] = row_signal * 0.5 + 1.0
    values["target_2d"] = row_signal * 0.75 + 1.0
    values["target_3d"] = row_signal + 1.0
    return pd.DataFrame(values, columns=PROCESSED_FRAME_COLUMNS)


def test_pipeline_has_exact_frozen_steps_and_configuration() -> None:
    pipeline = build_ridge_pipeline(10.0)

    assert list(pipeline.named_steps) == ["imputer", "scaler", "ridge"]
    imputer = pipeline.named_steps["imputer"]
    scaler = pipeline.named_steps["scaler"]
    ridge = pipeline.named_steps["ridge"]
    assert isinstance(imputer, SimpleImputer)
    assert imputer.strategy == "median"
    assert imputer.add_indicator is False
    assert imputer.keep_empty_features is True
    assert isinstance(scaler, StandardScaler)
    assert isinstance(ridge, Ridge)
    assert ridge.alpha == 10.0
    assert ridge.fit_intercept is True
    assert ridge.solver == "lsqr"


def test_supported_alpha_grid_is_exact_and_other_alphas_are_rejected() -> None:
    assert RIDGE_ALPHAS == (0.1, 1.0, 10.0, 100.0)

    with pytest.raises(RidgeContractError, match="Unsupported Ridge alpha"):
        build_ridge_pipeline(0.01)


def test_only_frozen_features_enter_x_and_target_is_separate() -> None:
    cohort = learned_cohort(processed_frame(), horizon="2d", split="train")

    assert tuple(cohort.features.columns) == MODEL_FEATURE_COLUMNS
    assert cohort.features.shape[1] == 56
    assert not set(TARGET_COLUMNS).intersection(cohort.features.columns)
    assert cohort.target.name == "target_2d"


def test_missing_targets_are_excluded_and_feature_nulls_are_accepted() -> None:
    frame = processed_frame()
    frame.loc[0, "target_1d"] = np.nan
    frame.loc[1, MODEL_FEATURE_COLUMNS[10]] = np.nan
    cohort = learned_cohort(frame, horizon="1d", split="train")

    model = fit_ridge(cohort, alpha=1.0)

    assert len(cohort.target) == 3
    assert cohort.target.notna().all()
    assert cohort.features.isna().any(axis=None)
    assert isinstance(model.pipeline.named_steps["imputer"], SimpleImputer)


def test_imputer_and_scaler_learn_only_from_train() -> None:
    frame = processed_frame()
    feature = MODEL_FEATURE_COLUMNS[0]
    frame.loc[0, feature] = np.nan
    train = learned_cohort(frame, horizon="1d", split="train")
    validation = learned_cohort(frame, horizon="1d", split="validation")
    model = fit_ridge(train, alpha=1.0)
    imputer = model.pipeline.named_steps["imputer"]
    scaler = model.pipeline.named_steps["scaler"]
    imputer_before = imputer.statistics_.copy()
    mean_before = scaler.mean_.copy()
    scale_before = scaler.scale_.copy()

    validation.features.loc[:, :] = 1_000_000.0
    predict_ridge(model, validation)

    np.testing.assert_array_equal(imputer.statistics_, imputer_before)
    np.testing.assert_array_equal(scaler.mean_, mean_before)
    np.testing.assert_array_equal(scaler.scale_, scale_before)
    assert imputer.statistics_[0] == pytest.approx(3.0)


def test_all_null_train_feature_fails_before_fit() -> None:
    frame = processed_frame()
    train_rows = frame["timestamp_utc"].dt.year == 2021
    frame.loc[train_rows, MODEL_FEATURE_COLUMNS[4]] = np.nan
    train = learned_cohort(frame, horizon="1d", split="train")

    with pytest.raises(RidgeContractError, match="entirely null"):
        fit_ridge(train, alpha=1.0)


def test_preprocessing_preserves_exactly_56_features() -> None:
    train = learned_cohort(processed_frame(), horizon="1d", split="train")
    model = fit_ridge(train, alpha=1.0)

    transformed = model.pipeline[:-1].transform(train.features)

    assert transformed.shape == (len(train.source), 56)


def test_fit_rejects_non_train_cohort() -> None:
    validation = learned_cohort(processed_frame(), horizon="1d", split="validation")

    with pytest.raises(RidgeContractError, match="train split only"):
        fit_ridge(validation, alpha=1.0)


def test_repeated_fits_are_deterministic() -> None:
    frame = processed_frame()
    train = learned_cohort(frame, horizon="3d", split="train")
    validation = learned_cohort(frame, horizon="3d", split="validation")

    first = predict_ridge(fit_ridge(train, alpha=10.0), validation)
    second = predict_ridge(fit_ridge(train, alpha=10.0), validation)

    np.testing.assert_allclose(first, second, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("horizon", ["1d", "2d", "3d"])
def test_each_horizon_uses_its_exact_target(horizon: Horizon) -> None:
    result = evaluate_ridge_candidates(processed_frame(), horizon=horizon)[0]

    assert result.horizon == horizon
    assert result.target_name == HORIZON_TARGETS[horizon]
    assert result.cohort_identity == LEARNED_VALIDATION_COHORT
    assert result.row_count == 4


def test_candidate_evaluation_uses_learned_not_baseline_cohort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_baseline(*args: object, **kwargs: object) -> None:
        raise AssertionError("baseline cohort must not select Ridge alpha")

    monkeypatch.setattr(
        "src.models.ridge.baseline_comparison_cohort", unexpected_baseline
    )

    results = evaluate_ridge_candidates(processed_frame(), horizon="1d")

    assert len(results) == len(RIDGE_ALPHAS)


def test_candidate_evaluation_reuses_existing_metric_helper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def fake_metrics(target: pd.Series, prediction: pd.Series) -> RegressionMetrics:
        nonlocal calls
        calls += 1
        assert target.index.equals(prediction.index)
        return RegressionMetrics(rmse=float(calls), mae=0.2, r2=0.3)

    monkeypatch.setattr("src.models.ridge.regression_metrics", fake_metrics)

    results = evaluate_ridge_candidates(processed_frame(), horizon="2d")

    assert calls == 4
    assert [result.rmse for result in results] == [1.0, 2.0, 3.0, 4.0]


def test_lowest_validation_rmse_identifies_best_alpha() -> None:
    results = evaluate_ridge_candidates(processed_frame(), horizon="1d")
    adjusted = tuple(
        replace(result, rmse=rmse)
        for result, rmse in zip(results, (0.8, 0.4, 0.6, 0.9), strict=True)
    )

    best = select_best_ridge_candidate(adjusted)

    assert best.alpha == 1.0
    assert best.rmse == 0.4


def test_candidate_evaluation_never_requests_test_split(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed_splits: list[str] = []
    original = learned_cohort

    def observed_cohort(
        frame: pd.DataFrame, *, horizon: Horizon, split: str
    ) -> LearnedCohort:
        observed_splits.append(split)
        return original(frame, horizon=horizon, split=cast(object, split))

    monkeypatch.setattr("src.models.ridge.learned_cohort", observed_cohort)

    evaluate_ridge_candidates(processed_frame(), horizon="1d")

    assert observed_splits == ["train", "validation"]
    assert "test" not in observed_splits


def test_common_evaluation_is_separate_from_alpha_selection() -> None:
    frame = processed_frame()
    frame.loc[4, "openweather_aqi"] = np.nan
    candidates = evaluate_ridge_candidates(frame, horizon="1d")
    best = select_best_ridge_candidate(candidates)

    common_result = evaluate_ridge_on_common_validation(frame, candidate=best)
    common = baseline_comparison_cohort(frame, horizon="1d", split="validation")

    assert best.row_count == 4
    assert common_result.row_count == 3
    assert common_result.cohort_identity == "common_baseline_comparison"
    assert common_result.target_name == "target_1d"
    assert common_result.row_count == len(common.source)


def test_prediction_wrapper_does_not_round_clip_or_rescale() -> None:
    validation = learned_cohort(processed_frame(), horizon="1d", split="validation")

    class UnboundedPipeline:
        def predict(self, features: pd.DataFrame) -> np.ndarray:
            assert features.shape[1] == 56
            return np.array([0.25, 2.75, 5.75, 6.125])

    model = FittedRidge(
        horizon="1d",
        target_name="target_1d",
        alpha=1.0,
        pipeline=cast(Pipeline, UnboundedPipeline()),
    )

    prediction = predict_ridge(model, validation)

    assert prediction.tolist() == [0.25, 2.75, 5.75, 6.125]


def test_fitting_does_not_mutate_the_processed_source_frame() -> None:
    frame = processed_frame()
    original = frame.copy(deep=True)
    train = learned_cohort(frame, horizon="1d", split="train")

    fit_ridge(train, alpha=1.0)

    pd.testing.assert_frame_equal(frame, original)
