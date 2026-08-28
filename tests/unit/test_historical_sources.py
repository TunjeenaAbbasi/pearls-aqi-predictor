"""Offline coverage for Day 2 historical source acquisition and alignment."""

from __future__ import annotations

import csv
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime

import pytest
import requests

from src.ingestion.historical import HistoricalSourceBackfill, _date_chunks
from src.ingestion.models import (
    AQIObservation,
    HistoricalWeatherObservation,
    Location,
    ProviderRequestError,
    ProviderResponseError,
    RetryExhaustedError,
)
from src.ingestion.open_meteo import OpenMeteoHistoricalClient
from src.ingestion.openweather import OpenWeatherClient
from src.storage.raw_storage import RawStorage

REQUEST_TIME = datetime(2026, 8, 28, 12, tzinfo=UTC)
LOCATION = Location(24.8607, 67.0011)


@dataclass
class FakeResponse:
    status_code: int
    payload: object = field(default_factory=dict)
    headers: Mapping[str, str] = field(default_factory=dict)
    json_error: ValueError | None = None

    def json(self) -> object:
        if self.json_error:
            raise self.json_error
        return self.payload


class SequenceGet:
    def __init__(
        self, outcomes: list[FakeResponse | requests.RequestException]
    ) -> None:
        self.outcomes = outcomes
        self.calls: list[dict[str, object]] = []

    def __call__(self, url: str, **kwargs: object) -> FakeResponse:
        self.calls.append({"url": url, **kwargs})
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, requests.RequestException):
            raise outcome
        return outcome


def air_history_payload() -> dict[str, object]:
    component = {
        "co": 1.0,
        "no": 2.0,
        "no2": 3.0,
        "o3": 4.0,
        "so2": 5.0,
        "pm2_5": 6.0,
        "pm10": 7.0,
        "nh3": 8.0,
    }
    return {
        "coord": {"lon": 67.0011, "lat": 24.8607},
        "list": [
            {"dt": 1609459200, "main": {"aqi": 3}, "components": component},
            {"dt": 1609462800, "main": {"aqi": 4}, "components": component},
        ],
    }


def open_meteo_payload() -> dict[str, object]:
    values = [20.0, 21.0]
    return {
        "latitude": 24.8607,
        "longitude": 67.0011,
        "timezone": "GMT",
        "utc_offset_seconds": 0,
        "hourly_units": {
            "temperature_2m": "°C",
            "relative_humidity_2m": "%",
            "surface_pressure": "hPa",
            "cloud_cover": "%",
            "wind_speed_10m": "m/s",
            "wind_direction_10m": "°",
            "precipitation": "mm",
        },
        "hourly": {
            "time": ["2021-01-01T00:00", "2021-01-01T01:00"],
            "temperature_2m": values,
            "relative_humidity_2m": [60, 61],
            "surface_pressure": [1010, 1011],
            "cloud_cover": [25, 30],
            "wind_speed_10m": [2.0, 3.0],
            "wind_direction_10m": [180, 190],
            "precipitation": [0.0, None],
        },
    }


def test_historical_air_pollution_is_hourly_utc_and_keeps_provider_scale() -> None:
    http_get = SequenceGet([FakeResponse(200, air_history_payload())])
    client = OpenWeatherClient(
        "TEST_SECRET_123", http_get=http_get, clock=lambda: REQUEST_TIME
    )

    observations, _, request_time = client.fetch_historical_air_pollution(
        LOCATION,
        datetime(2021, 1, 1, tzinfo=UTC),
        datetime(2021, 1, 1, 23, 59, 59, tzinfo=UTC),
    )

    assert len(observations) == 2
    assert observations[0].endpoint_type == "air_pollution_history"
    assert observations[0].aqi_scale == "openweather_1_5"
    assert observations[0].source_timestamp_utc.tzinfo is UTC
    assert request_time is REQUEST_TIME
    assert http_get.calls[0]["params"] == {
        "lat": 24.8607,
        "lon": 67.0011,
        "start": 1609459200,
        "end": 1609545599,
        "appid": "TEST_SECRET_123",
    }


def test_open_meteo_response_preserves_units_utc_and_missing_optional_value() -> None:
    http_get = SequenceGet([FakeResponse(200, open_meteo_payload())])
    client = OpenMeteoHistoricalClient(http_get=http_get, clock=lambda: REQUEST_TIME)

    observations, _, _ = client.fetch_hourly(
        LOCATION, date(2021, 1, 1), date(2021, 1, 1)
    )

    assert len(observations) == 2
    assert observations[0].temperature_2m_c == 20.0
    assert observations[1].precipitation_mm is None
    assert observations[0].source_timestamp_utc.tzinfo is UTC
    assert http_get.calls[0]["params"]["timezone"] == "GMT"
    assert "TEST_SECRET_123" not in str(http_get.calls[0])


def test_open_meteo_malformed_retry_and_nonretryable_failures_are_safe() -> None:
    malformed = OpenMeteoHistoricalClient(
        http_get=SequenceGet([FakeResponse(200, json_error=ValueError("bad"))]),
        clock=lambda: REQUEST_TIME,
    )
    with pytest.raises(ProviderResponseError, match="malformed JSON"):
        malformed.fetch_hourly(LOCATION, date(2021, 1, 1), date(2021, 1, 1))

    no_retry_get = SequenceGet([FakeResponse(400)])
    no_retry = OpenMeteoHistoricalClient(
        http_get=no_retry_get, clock=lambda: REQUEST_TIME
    )
    with pytest.raises(ProviderRequestError, match="400"):
        no_retry.fetch_hourly(LOCATION, date(2021, 1, 1), date(2021, 1, 1))
    assert len(no_retry_get.calls) == 1

    retry_get = SequenceGet(
        [requests.Timeout(), requests.Timeout(), requests.Timeout()]
    )
    retry = OpenMeteoHistoricalClient(
        http_get=retry_get, clock=lambda: REQUEST_TIME, sleep=lambda _: None
    )
    with pytest.raises(RetryExhaustedError):
        retry.fetch_hourly(LOCATION, date(2021, 1, 1), date(2021, 1, 1))
    assert len(retry_get.calls) == 3


def test_chunk_boundaries_are_non_overlapping() -> None:
    chunks = _date_chunks(date(2021, 1, 1), date(2021, 2, 2))
    assert chunks == [
        (date(2021, 1, 1), date(2021, 1, 31)),
        (date(2021, 2, 1), date(2021, 2, 2)),
    ]


def _aqi(timestamp: datetime) -> AQIObservation:
    return AQIObservation(
        provider="openweather",
        endpoint_type="air_pollution_history",
        location_id=LOCATION.location_id,
        latitude=LOCATION.latitude,
        longitude=LOCATION.longitude,
        source_timestamp_utc=timestamp,
        request_timestamp_utc=REQUEST_TIME,
        aqi=3,
        aqi_scale="openweather_1_5",
        co=1,
        no=2,
        no2=3,
        o3=4,
        so2=5,
        pm2_5=6,
        pm10=7,
        nh3=8,
    )


def _weather(timestamp: datetime) -> HistoricalWeatherObservation:
    return HistoricalWeatherObservation(
        provider="open_meteo",
        endpoint_type="historical_weather",
        location_id=LOCATION.location_id,
        latitude=LOCATION.latitude,
        longitude=LOCATION.longitude,
        source_timestamp_utc=timestamp,
        request_timestamp_utc=REQUEST_TIME,
        temperature_2m_c=20,
        relative_humidity_2m_percent=60,
        surface_pressure_hpa=1010,
        cloud_cover_percent=25,
        wind_speed_10m_mps=2,
        wind_direction_10m_deg=180,
        precipitation_mm=None,
        timezone="GMT",
        utc_offset_seconds=0,
        source_dataset=None,
    )


class FakeHistoricalAir:
    def fetch_historical_air_pollution_payload(self, location, start, end):
        return air_history_payload(), REQUEST_TIME


class FakeHistoricalWeather:
    def fetch_hourly(self, location, start, end):
        timestamp = datetime.combine(start, datetime.min.time(), tzinfo=UTC)
        return (
            [_weather(timestamp)],
            {"hourly": {"time": [timestamp.isoformat()]}},
            REQUEST_TIME,
        )


class FakeHistoricalAirWithFractionalAqi:
    def fetch_historical_air_pollution_payload(self, location, start, end):
        payload = air_history_payload()
        payload["list"][1]["main"]["aqi"] = 3.333331823348999
        return payload, REQUEST_TIME


def test_backfill_is_idempotent_and_writes_outer_source_alignment(tmp_path) -> None:
    service = HistoricalSourceBackfill(
        FakeHistoricalAir(),  # type: ignore[arg-type]
        FakeHistoricalWeather(),  # type: ignore[arg-type]
        RawStorage(tmp_path / "raw" / "openweather"),
        RawStorage(tmp_path / "raw" / "open_meteo"),
        tmp_path / "historical",
    )

    first = service.run(LOCATION, date(2021, 1, 1), date(2021, 1, 1))
    second = service.run(LOCATION, date(2021, 1, 1), date(2021, 1, 1))

    with first.output_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert first.merged_row_count == 2
    assert first.aqi_duplicate_timestamps == 0
    assert second.aqi_batches[0].duplicate is True
    assert rows[0]["openweather_aqi_scale"] == "openweather_1_5"
    assert rows[0]["open_meteo_surface_pressure_hpa"] == "1010"
    assert rows[0]["openweather_raw_payload_sha256"]
    assert rows[0]["open_meteo_raw_payload_sha256"]
    assert first.quality_report_path.exists()


def test_fractional_aqi_is_archived_rejected_and_does_not_stop_backfill(
    tmp_path,
) -> None:
    service = HistoricalSourceBackfill(
        FakeHistoricalAirWithFractionalAqi(),  # type: ignore[arg-type]
        FakeHistoricalWeather(),  # type: ignore[arg-type]
        RawStorage(tmp_path / "raw" / "openweather"),
        RawStorage(tmp_path / "raw" / "open_meteo"),
        tmp_path / "historical",
    )

    result = service.run(LOCATION, date(2021, 1, 1), date(2021, 1, 1))

    raw_file = next(
        path
        for path in (tmp_path / "raw" / "openweather").rglob("*.jsonl")
        if path.name != "validation.jsonl"
    )
    assert "3.333331823348999" in raw_file.read_text(encoding="utf-8")
    assert result.aqi_observation_count == 1
    assert len(result.rejected_aqi) == 1
    assert result.rejected_aqi[0]["timestamp_utc"] == "2021-01-01T01:00:00+00:00"
    assert "1 through 5" in result.rejected_aqi[0]["reason"]
