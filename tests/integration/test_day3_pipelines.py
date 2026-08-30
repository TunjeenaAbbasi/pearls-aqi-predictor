"""Offline integration coverage for both Day-3 feature-producing paths."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from pipelines.backfill_pipeline import run_backfill_pipeline
from pipelines.feature_pipeline import (
    build_incremental_feature_row,
    run_incremental_feature_pipeline,
)
from src.features.aqi_features import FEATURE_FRAME_COLUMNS, build_features
from src.features.targets import TARGET_COLUMNS
from src.ingestion.historical import MERGED_COLUMNS
from src.ingestion.models import Location
from src.preprocessing.historical_cleaning import clean_historical_frame
from src.preprocessing.prepare_historical import build_processed


def historical_frame(periods: int = 300) -> pd.DataFrame:
    stamps = pd.date_range("2024-01-01", periods=periods, freq="h", tz="UTC")
    data: dict[str, object] = {column: [None] * periods for column in MERGED_COLUMNS}
    data.update(
        {
            "location_id": ["lat_24.860700_lon_67.001100"] * periods,
            "latitude": [24.8607] * periods,
            "longitude": [67.0011] * periods,
            "timestamp_utc": stamps,
            "openweather_aqi": [(index % 5) + 1 for index in range(periods)],
            "openweather_aqi_scale": ["openweather_1_5"] * periods,
        }
    )
    for offset, name in enumerate(
        ("co", "no", "no2", "o3", "so2", "pm2_5", "pm10", "nh3"), start=1
    ):
        data[f"openweather_{name}_ug_m3"] = [
            float(index + offset) for index in range(periods)
        ]
    return pd.DataFrame(data)


class FakeHistoricalService:
    def __init__(self, source_path: Path) -> None:
        self.source_path = source_path
        self.calls: list[tuple[Location, date, date]] = []

    def run(self, location: Location, start_date: date, end_date: date):
        self.calls.append((location, start_date, end_date))
        return SimpleNamespace(
            output_path=self.source_path,
            merged_row_count=len(pd.read_csv(self.source_path)),
        )


def test_backfill_pipeline_orchestrates_existing_components_without_network(tmp_path):
    source_path = tmp_path / "historical.csv"
    processed_path = tmp_path / "processed.csv"
    report_path = tmp_path / "report.json"
    historical_frame().to_csv(source_path, index=False)
    service = FakeHistoricalService(source_path)
    location = Location(24.8607, 67.0011)

    result = run_backfill_pipeline(
        service,  # type: ignore[arg-type]
        location,
        date(2024, 1, 1),
        date(2024, 1, 13),
        processed_path=processed_path,
        report_path=report_path,
    )

    assert service.calls == [(location, date(2024, 1, 1), date(2024, 1, 13))]
    assert result.processed_rows == 300
    assert processed_path.exists()
    assert report_path.exists()
    assert tuple(pd.read_csv(processed_path).columns) == (
        *FEATURE_FRAME_COLUMNS,
        *TARGET_COLUMNS,
    )


def test_incremental_and_historical_paths_have_identical_feature_row():
    frame = historical_frame()
    prediction_time = "2024-01-08T00:00:00Z"
    incremental = build_incremental_feature_row(frame, prediction_time)
    historical = build_features(clean_historical_frame(frame))
    historical_row = historical.loc[
        historical["timestamp_utc"].eq(pd.Timestamp(prediction_time)), :
    ].reset_index(drop=True)

    assert tuple(incremental.columns) == FEATURE_FRAME_COLUMNS
    assert_frame_equal(incremental, historical_row)


def test_incremental_pipeline_persists_only_the_requested_feature_row(tmp_path):
    input_path = tmp_path / "validated_history.csv"
    output_path = tmp_path / "incremental_features.csv"
    historical_frame().to_csv(input_path, index=False)

    result = run_incremental_feature_pipeline(
        input_path, output_path, "2024-01-08T00:00:00Z"
    )

    persisted = pd.read_csv(output_path)
    assert len(result) == 1
    assert tuple(result.columns) == FEATURE_FRAME_COLUMNS
    assert tuple(persisted.columns) == FEATURE_FRAME_COLUMNS
    assert not any(column.startswith("target_") for column in persisted.columns)


def test_incremental_features_are_isolated_from_future_observation_changes():
    frame = historical_frame()
    changed = frame.copy()
    prediction_time = "2024-01-08T00:00:00Z"
    future = pd.to_datetime(changed["timestamp_utc"], utc=True) > pd.Timestamp(
        prediction_time
    )
    changed.loc[future, "openweather_aqi"] = 5
    changed.loc[future, "openweather_pm2_5_ug_m3"] = 999999

    original_row = build_incremental_feature_row(frame, prediction_time)
    changed_row = build_incremental_feature_row(changed, prediction_time)

    assert_frame_equal(original_row, changed_row)


def test_incremental_path_requires_full_history_and_uses_exact_targets():
    frame = historical_frame()
    prediction_time = "2024-01-08T00:00:00Z"

    with pytest.raises(ValueError, match="T-168h through T"):
        build_incremental_feature_row(frame.iloc[1:], prediction_time)

    result = build_incremental_feature_row(frame, prediction_time, include_targets=True)
    source = frame.set_index(pd.to_datetime(frame["timestamp_utc"], utc=True))
    prediction = pd.Timestamp(prediction_time)
    assert (
        result.loc[0, "target_1d"]
        == source.loc[prediction + pd.Timedelta(days=1), "openweather_aqi"]
    )
    assert (
        result.loc[0, "target_2d"]
        == source.loc[prediction + pd.Timedelta(days=2), "openweather_aqi"]
    )
    assert (
        result.loc[0, "target_3d"]
        == source.loc[prediction + pd.Timedelta(days=3), "openweather_aqi"]
    )


def test_processed_report_counts_actual_negative_pollutant_cells(tmp_path):
    frame = historical_frame(200)
    frame.loc[3, "openweather_co_ug_m3"] = -1
    frame.loc[7, "openweather_pm10_ug_m3"] = -9999
    source_path = tmp_path / "historical.csv"
    output_path = tmp_path / "processed.csv"
    report_path = tmp_path / "report.json"
    frame.to_csv(source_path, index=False)

    result = build_processed(source_path, output_path, report_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert report["negative_pollutants_cleaned"] == 2
    assert pd.isna(result.loc[3, "openweather_co_ug_m3"])
    assert pd.isna(result.loc[7, "openweather_pm10_ug_m3"])
