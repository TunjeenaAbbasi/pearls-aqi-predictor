from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.aqi_features import MODEL_FEATURE_COLUMNS
from src.models.comparison import (
    ComparisonContractError,
    build_common_baseline_comparison,
    build_learned_model_comparison,
    review_numeric_validation_nominee,
    select_numeric_validation_nominee,
)
from src.models.dataset import PROCESSED_FRAME_COLUMNS, LearnedCohort, learned_cohort
from src.models.persistence import PersistenceEvaluation
from src.models.random_forest import (
    RANDOM_FOREST_CONFIGURATIONS,
    FittedRandomForest,
    RandomForestEvaluation,
)
from src.models.ridge import (
    FittedRidge,
    RidgeEvaluation,
    evaluate_ridge_candidates,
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
            "2024-02-01T00:00:00Z",
            "2024-04-01T00:00:00Z",
            "2024-07-01T00:00:00Z",
            "2025-01-01T00:00:00Z",
        ],
        utc=True,
    )
    row_count = len(timestamps)
    values: dict[str, object] = {
        "location_id": ["lat_24.860700_lon_67.001100"] * row_count,
        "timestamp_utc": timestamps,
    }
    signal = np.arange(row_count, dtype=float)
    for index, feature in enumerate(MODEL_FEATURE_COLUMNS, start=1):
        values[feature] = signal + float(index)
    values["target_1d"] = signal * 0.5 + 1.0
    values["target_2d"] = signal * 0.75 + 1.0
    values["target_3d"] = signal + 1.0
    return pd.DataFrame(values, columns=PROCESSED_FRAME_COLUMNS)


def ridge_evaluation(
    *,
    horizon: str = "1d",
    cohort: str = "learned_validation",
    rows: int = 10,
    rmse: float = 0.8,
    mae: float = 0.6,
    r2: float = 0.4,
) -> RidgeEvaluation:
    model = FittedRidge(
        horizon=horizon,  # type: ignore[arg-type]
        target_name=f"target_{horizon}",
        alpha=10.0,
        pipeline=None,  # type: ignore[arg-type]
    )
    return RidgeEvaluation(
        model=model,
        horizon=horizon,  # type: ignore[arg-type]
        target_name=f"target_{horizon}",
        alpha=10.0,
        cohort_identity=cohort,  # type: ignore[arg-type]
        row_count=rows,
        rmse=rmse,
        mae=mae,
        r2=r2,
    )


def rf_evaluation(
    *,
    horizon: str = "1d",
    cohort: str = "learned_validation",
    rows: int = 10,
    rmse: float = 0.7,
    mae: float = 0.65,
    r2: float = 0.35,
) -> RandomForestEvaluation:
    configuration = RANDOM_FOREST_CONFIGURATIONS[1]
    model = FittedRandomForest(
        horizon=horizon,  # type: ignore[arg-type]
        target_name=f"target_{horizon}",
        configuration=configuration,
        pipeline=None,  # type: ignore[arg-type]
        fit_seconds=2.0,
    )
    return RandomForestEvaluation(
        model=model,
        horizon=horizon,  # type: ignore[arg-type]
        target_name=f"target_{horizon}",
        configuration=configuration,
        cohort_identity=cohort,  # type: ignore[arg-type]
        row_count=rows,
        rmse=rmse,
        mae=mae,
        r2=r2,
        fit_seconds=2.0,
        prediction_seconds=0.2,
    )


def persistence_evaluation(
    *, horizon: str = "1d", rows: int = 10, rmse: float = 1.0
) -> PersistenceEvaluation:
    return PersistenceEvaluation(
        horizon=horizon,  # type: ignore[arg-type]
        target_name=f"target_{horizon}",
        cohort_identity="common_baseline_comparison",
        row_count=rows,
        rmse=rmse,
        mae=0.8,
        r2=0.1,
    )


def test_learned_comparison_is_labeled_ranked_and_reports_exact_differences() -> None:
    rows = build_learned_model_comparison(
        ridge_evaluation(rmse=0.8), rf_evaluation(rmse=0.7)
    )

    assert [row.family for row in rows] == ["Random Forest", "Ridge"]
    assert {row.cohort_identity for row in rows} == {"learned_validation"}
    assert rows[0].rmse_difference == 0.0
    assert rows[1].rmse_difference == pytest.approx(0.1)
    assert rows[1].relative_rmse_difference == pytest.approx(0.1 / 0.7)


def test_learned_comparison_rejects_mixed_cohorts_or_rows() -> None:
    with pytest.raises(ComparisonContractError, match="learned-validation"):
        build_learned_model_comparison(
            ridge_evaluation(),
            rf_evaluation(cohort="common_baseline_comparison"),
        )

    with pytest.raises(ComparisonContractError, match="row counts"):
        build_learned_model_comparison(ridge_evaluation(rows=10), rf_evaluation(rows=9))


def test_common_comparison_uses_persistence_reference_and_identical_rows() -> None:
    rows = build_common_baseline_comparison(
        persistence_evaluation(rmse=1.0),
        ridge_evaluation(cohort="common_baseline_comparison", rmse=0.8),
        rf_evaluation(cohort="common_baseline_comparison", rmse=0.7),
    )

    assert [row.family for row in rows] == [
        "Persistence",
        "Ridge",
        "Random Forest",
    ]
    assert {row.cohort_identity for row in rows} == {"common_baseline_comparison"}
    assert rows[0].rmse_difference == 0.0
    assert rows[1].rmse_difference == pytest.approx(0.2)
    assert rows[2].relative_rmse_difference == pytest.approx(0.3)


def test_common_comparison_rejects_metrics_from_other_cohort() -> None:
    with pytest.raises(ComparisonContractError, match="common-baseline"):
        build_common_baseline_comparison(
            persistence_evaluation(),
            ridge_evaluation(cohort="common_baseline_comparison"),
            rf_evaluation(cohort="learned_validation"),
        )


def test_numeric_nominee_uses_exact_rmse_without_one_percent_rule() -> None:
    ridge = ridge_evaluation(rmse=1.0, mae=0.9, r2=0.1)
    random_forest = rf_evaluation(rmse=1.001, mae=0.1, r2=0.9)

    nominee = select_numeric_validation_nominee(ridge, random_forest)

    assert nominee.family == "Ridge"
    assert nominee.validation_rmse == 1.0
    assert nominee.validation_mae == 0.9


def test_horizon_specific_numeric_nominees_may_differ() -> None:
    one_day = select_numeric_validation_nominee(
        ridge_evaluation(horizon="1d", rmse=0.7),
        rf_evaluation(horizon="1d", rmse=0.8),
    )
    two_day = select_numeric_validation_nominee(
        ridge_evaluation(horizon="2d", rmse=0.9),
        rf_evaluation(horizon="2d", rmse=0.8),
    )

    assert one_day.family == "Ridge"
    assert two_day.family == "Random Forest"


def actual_ridge_nominee() -> tuple[pd.DataFrame, object]:
    frame = processed_frame()
    best = select_best_ridge_candidate(evaluate_ridge_candidates(frame, horizon="1d"))
    return frame, select_numeric_validation_nominee(
        best,
        rf_evaluation(
            horizon="1d",
            rows=best.row_count,
            rmse=best.rmse + 1.0,
        ),
    )


def test_senior_review_is_separate_approval_gate_with_diagnostics() -> None:
    frame, nominee = actual_ridge_nominee()

    review = review_numeric_validation_nominee(frame, nominee=nominee)  # type: ignore[arg-type]

    assert review.status == "APPROVE NUMERIC NOMINEE"
    assert review.reproducible_predictions is True
    assert review.exact_feature_schema is True
    assert review.monthly.period_count == 4
    assert review.quarterly.period_count == 3
    assert review.residuals.maximum_absolute_error >= 0.0
    assert not hasattr(review, "final_production_model")


def test_senior_review_never_accesses_test_split(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame, nominee = actual_ridge_nominee()
    observed_splits: list[str] = []
    original = learned_cohort

    def observed_cohort(
        source: pd.DataFrame, *, horizon: str, split: str
    ) -> LearnedCohort:
        observed_splits.append(split)
        return original(
            source,
            horizon=horizon,  # type: ignore[arg-type]
            split=split,  # type: ignore[arg-type]
        )

    monkeypatch.setattr("src.models.comparison.learned_cohort", observed_cohort)

    review_numeric_validation_nominee(frame, nominee=nominee)  # type: ignore[arg-type]

    assert observed_splits == ["train", "validation"]
    assert "test" not in observed_splits


def test_rejected_nominee_is_not_silently_replaced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame, nominee = actual_ridge_nominee()
    from src.models.comparison import predict_ridge as original_predict

    validation_calls = 0

    def unstable_prediction(model: object, cohort: LearnedCohort) -> pd.Series:
        nonlocal validation_calls
        prediction = original_predict(model, cohort)  # type: ignore[arg-type]
        if cohort.split == "validation":
            validation_calls += 1
            if validation_calls == 2:
                prediction.iloc[0] += 1.0
        return prediction

    monkeypatch.setattr("src.models.comparison.predict_ridge", unstable_prediction)

    review = review_numeric_validation_nominee(frame, nominee=nominee)  # type: ignore[arg-type]

    assert review.status == ("REJECT NUMERIC NOMINEE - BLOCKER REQUIRES REVIEW")
    assert review.family == nominee.family  # type: ignore[union-attr]
    assert "non-reproducible" in review.reason
