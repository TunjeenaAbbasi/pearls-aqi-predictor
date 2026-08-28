"""Mocked cross-component coverage for the Day 2 ingestion path."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime

from src.ingestion.models import Location
from src.ingestion.openweather import OpenWeatherClient
from src.ingestion.service import OpenWeatherIngestionService
from src.storage.raw_storage import RawStorage


@dataclass
class MockResponse:
    payload: dict[str, object]
    status_code: int = 200
    headers: Mapping[str, str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.headers is None:
            object.__setattr__(self, "headers", {})

    def json(self) -> object:
        return self.payload


def test_mocked_openweather_ingestion_writes_traceable_raw_records(tmp_path) -> None:
    air_payload = {
        "coord": [67.0011, 24.8607],
        "list": [
            {
                "dt": 1724846400,
                "main": {"aqi": 3},
                "components": {
                    "co": 1.0,
                    "no": 2.0,
                    "no2": 3.0,
                    "o3": 4.0,
                    "so2": 5.0,
                    "pm2_5": 6.0,
                    "pm10": 7.0,
                    "nh3": 8.0,
                },
            }
        ],
    }
    weather_payload = {
        "coord": {"lat": 24.8607, "lon": 67.0011},
        "dt": 1724846400,
        "main": {"temp": 31.5, "pressure": 1008, "humidity": 65},
        "sys": {"country": "PK"},
        "name": "Karachi",
    }

    def mocked_get(url: str, **_: object) -> MockResponse:
        return MockResponse(
            air_payload if url.endswith("air_pollution") else weather_payload
        )

    request_time = datetime(2026, 8, 28, 12, tzinfo=UTC)
    client = OpenWeatherClient(
        "TEST_SECRET_123", http_get=mocked_get, clock=lambda: request_time
    )
    service = OpenWeatherIngestionService(client, RawStorage(tmp_path))

    result = service.ingest_current(Location(24.8607, 67.0011))

    raw_record = json.loads(
        result.aqi_raw_record.path.read_text(encoding="utf-8").splitlines()[0]
    )
    canonical = json.dumps(air_payload, sort_keys=True, separators=(",", ":"))
    assert raw_record["raw_payload"] == air_payload
    assert (
        raw_record["raw_payload_sha256"]
        == hashlib.sha256(canonical.encode()).hexdigest()
    )
    assert raw_record["normalized_record"]["aqi_scale"] == "openweather_1_5"
    assert raw_record["normalized_record"]["location_id"] == result.aqi.location_id
    assert raw_record["source_timestamp_utc"] == "2024-08-28T12:00:00+00:00"
    assert result.weather_raw_record.path.exists()
