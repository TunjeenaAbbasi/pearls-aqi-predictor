from __future__ import annotations

from dataclasses import replace
from typing import cast

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features.aqi_features import MODEL_FEATURE_COLUMNS
from src.features.targets import TARGET_COLUMNS
from src.models.contracts import HORIZON_TARGETS, PROJECT_RANDOM_SEED, Horizon
from src.models.dataset import (
    PROCESSED_FRAME_COLUMNS,
    LearnedCohort,
    baseline_comparison_cohort,
    learned_cohort,
)
from src.models.evaluation import RegressionMetrics
from src.models.random_forest import (
    RANDOM_FOREST_CONFIGURATIONS,
    FittedRandomForest,
    RandomForestConfiguration,
    RandomForestContractError,
    build_random_forest_pipeline,
    evaluate_random_forest_candidates,
    evaluate_random_forest_on_common_validation,
    fit_random_forest,
    predict_random_forest,
    select_best_random_forest_candidate,
)


def processed_frame() -> pd.DataFrame:
    timestamps = pd.to_datetime(
        [
            "2021-01-01T00:00:00Z",
            "2021-01-01T01:00:00Z",
            "2021-01-01T02:00:00Z",
            "2021-01-01T03:00:00Z",
            "2021-01-01T04:00:00Z",
            "2021-01-01T05:00:00Z",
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


def configuration(name: str) -> RandomForestConfiguration:
    return next(item for item in RANDOM_FOREST_CONFIGURATIONS if item.name == name)


def test_pipeline_has_exact_steps_without_scaling() -> None:
    pipeline = build_random_forest_pipeline(configuration("RF-B"))

    assert list(pipeline.named_steps) == ["imputer", "random_forest"]
    assert isinstance(pipeline.named_steps["imputer"], SimpleImputer)
    assert isinstance(pipeline.named_steps["random_forest"], RandomForestRegressor)
    assert not any(isinstance(step, StandardScaler) for _, step in pipeline.steps)
    imputer = pipeline.named_steps["imputer"]
    assert imputer.strategy == "median"
    assert imputer.add_indicator is False
    assert imputer.keep_empty_features is True


def test_candidate_set_and_common_configuration_are_exact() -> None:
    assert RANDOM_FOREST_CONFIGURATIONS == (
        RandomForestConfiguration("RF-A", 300, None, 1, 1.0),
        RandomForestConfiguration("RF-B", 300, 16, 2, 0.75),
        RandomForestConfiguration("RF-C", 300, 10, 5, "sqrt"),
    )
    for candidate in RANDOM_FOREST_CONFIGURATIONS:
        estimator = build_random_forest_pipeline(candidate).named_steps["random_forest"]
        assert estimator.n_estimators == 300
        assert estimator.max_depth == candidate.max_depth
        assert estimator.min_samples_leaf == candidate.min_samples_leaf
        assert estimator.max_features == candidate.max_features
        assert estimator.criterion == "squared_error"
        assert estimator.bootstrap is True
        assert estimator.random_state == PROJECT_RANDOM_SEED
        assert estimator.n_jobs == 1


def test_unapproved_configuration_is_rejected() -> None:
    unapproved = RandomForestConfiguration("RF-A", 10, None, 1, 1.0)

    with pytest.raises(RandomForestContractError, match="Unsupported"):
        build_random_forest_pipeline(unapproved)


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
    train = learned_cohort(frame, horizon="1d", split="train")

    model = fit_random_forest(train, configuration=configuration("RF-C"))

    assert len(train.target) == 5
    assert train.target.notna().all()
    assert train.features.isna().any(axis=None)
    assert isinstance(model.pipeline.named_steps["imputer"], SimpleImputer)


def test_imputer_learns_only_from_train() -> None:
    frame = processed_frame()
    feature = MODEL_FEATURE_COLUMNS[0]
    frame.loc[0, feature] = np.nan
    train = learned_cohort(frame, horizon="1d", split="train")
    validation = learned_cohort(frame, horizon="1d", split="validation")
    model = fit_random_forest(train, configuration=configuration("RF-C"))
    imputer = model.pipeline.named_steps["imputer"]
    before = imputer.statistics_.copy()

    validation.features.loc[:, :] = 1_000_000.0
    predict_random_forest(model, validation)

    np.testing.assert_array_equal(imputer.statistics_, before)
    assert imputer.statistics_[0] == pytest.approx(4.0)


def test_all_null_train_feature_fails_before_fit() -> None:
    frame = processed_frame()
    train_rows = frame["timestamp_utc"].dt.year == 2021
    frame.loc[train_rows, MODEL_FEATURE_COLUMNS[4]] = np.nan
    train = learned_cohort(frame, horizon="1d", split="train")

    with pytest.raises(RandomForestContractError, match="entirely null"):
        fit_random_forest(train, configuration=configuration("RF-C"))


def test_preprocessing_preserves_56_features_and_fit_requires_train() -> None:
    frame = processed_frame()
    train = learned_cohort(frame, horizon="1d", split="train")
    model = fit_random_forest(train, configuration=configuration("RF-C"))

    transformed = model.pipeline[:-1].transform(train.features)
    assert transformed.shape == (len(train.source), 56)

    validation = learned_cohort(frame, horizon="1d", split="validation")
    with pytest.raises(RandomForestContractError, match="train split only"):
        fit_random_forest(validation, configuration=configuration("RF-C"))


def test_repeated_fits_and_predictions_are_deterministic() -> None:
    frame = processed_frame()
    train = learned_cohort(frame, horizon="3d", split="train")
    validation = learned_cohort(frame, horizon="3d", split="validation")

    first, _ = predict_random_forest(
        fit_random_forest(train, configuration=configuration("RF-C")),
        validation,
    )
    second, _ = predict_random_forest(
        fit_random_forest(train, configuration=configuration("RF-C")),
        validation,
    )

    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("horizon", ["1d", "2d", "3d"])
def test_each_horizon_uses_exact_target(horizon: Horizon) -> None:
    train = learned_cohort(processed_frame(), horizon=horizon, split="train")
    model = fit_random_forest(train, configuration=configuration("RF-C"))

    assert model.horizon == horizon
    assert model.target_name == HORIZON_TARGETS[horizon]


def test_tuning_uses_learned_validation_and_never_test(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed_splits: list[str] = []
    original = learned_cohort

    def observed_cohort(
        frame: pd.DataFrame, *, horizon: Horizon, split: str
    ) -> LearnedCohort:
        observed_splits.append(split)
        return original(frame, horizon=horizon, split=cast(object, split))

    monkeypatch.setattr("src.models.random_forest.learned_cohort", observed_cohort)
    results = evaluate_random_forest_candidates(processed_frame(), horizon="1d")

    assert [result.configuration.name for result in results] == [
        "RF-A",
        "RF-B",
        "RF-C",
    ]
    assert {result.cohort_identity for result in results} == {"learned_validation"}
    assert observed_splits == ["train", "validation"]
    assert "test" not in observed_splits


def test_metric_helper_is_reused_and_lowest_rmse_selects_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def fake_metrics(target: pd.Series, prediction: pd.Series) -> RegressionMetrics:
        nonlocal calls
        calls += 1
        assert target.index.equals(prediction.index)
        return RegressionMetrics(rmse=float(4 - calls), mae=9.0, r2=-9.0)

    monkeypatch.setattr("src.models.random_forest.regression_metrics", fake_metrics)
    results = evaluate_random_forest_candidates(processed_frame(), horizon="2d")

    best = select_best_random_forest_candidate(results)

    assert calls == 3
    assert best.configuration.name == "RF-C"
    assert best.rmse == 1.0


def test_common_cohort_evaluation_is_separate_from_tuning() -> None:
    frame = processed_frame()
    frame.loc[6, "openweather_aqi"] = np.nan
    candidates = evaluate_random_forest_candidates(frame, horizon="1d")
    best = select_best_random_forest_candidate(candidates)

    common_result = evaluate_random_forest_on_common_validation(frame, candidate=best)
    common = baseline_comparison_cohort(frame, horizon="1d", split="validation")

    assert best.row_count == 4
    assert common_result.row_count == 3
    assert common_result.cohort_identity == "common_baseline_comparison"
    assert common_result.row_count == len(common.source)


def test_prediction_wrapper_does_not_round_clip_or_rescale() -> None:
    validation = learned_cohort(processed_frame(), horizon="1d", split="validation")

    class UnboundedPipeline:
        def predict(self, features: pd.DataFrame) -> np.ndarray:
            assert features.shape[1] == 56
            return np.array([0.25, 2.75, 5.75, 6.125])

    model = FittedRandomForest(
        horizon="1d",
        target_name="target_1d",
        configuration=configuration("RF-A"),
        pipeline=cast(Pipeline, UnboundedPipeline()),
        fit_seconds=0.0,
    )

    prediction, _ = predict_random_forest(model, validation)

    assert prediction.tolist() == [0.25, 2.75, 5.75, 6.125]


def test_fitting_does_not_mutate_source_frame() -> None:
    frame = processed_frame()
    original = frame.copy(deep=True)
    train = learned_cohort(frame, horizon="1d", split="train")

    fit_random_forest(train, configuration=configuration("RF-C"))

    pd.testing.assert_frame_equal(frame, original)


def test_selection_rejects_mixed_cohorts() -> None:
    results = evaluate_random_forest_candidates(processed_frame(), horizon="1d")
    mixed = (replace(results[0], cohort_identity="common_baseline_comparison"),)

    with pytest.raises(RandomForestContractError, match="learned validation"):
        select_best_random_forest_candidate(mixed)
