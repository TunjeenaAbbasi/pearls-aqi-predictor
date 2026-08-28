"""Offline tests for append-only auditable raw JSONL storage."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

from src.ingestion.models import AQIObservation
from src.storage.raw_storage import RawStorage


def observation(request_time: datetime) -> AQIObservation:
    return AQIObservation(
        provider="openweather",
        endpoint_type="air_pollution",
        location_id="lat_24.860700_lon_67.001100",
        latitude=24.8607,
        longitude=67.0011,
        source_timestamp_utc=datetime(2026, 8, 28, 12, tzinfo=UTC),
        request_timestamp_utc=request_time,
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


def test_raw_storage_preserves_payload_and_deduplicates_exact_observations(
    tmp_path,
) -> None:
    storage = RawStorage(tmp_path)
    payload = {"coord": [67.0011, 24.8607], "list": [{"value": 1}]}
    first = storage.store(observation(datetime(2026, 8, 28, 12, tzinfo=UTC)), payload)
    duplicate = storage.store(
        observation(datetime(2026, 8, 28, 13, tzinfo=UTC)),
        dict(reversed(payload.items())),
    )

    records = [
        json.loads(line) for line in first.path.read_text(encoding="utf-8").splitlines()
    ]
    assert first.path.name == "2026-08-28.jsonl"
    assert first.payload_hash == duplicate.payload_hash
    assert duplicate.duplicate is True
    assert len(records) == 1
    assert records[0]["raw_payload"] == payload
    assert records[0]["normalized_record"]["aqi_scale"] == "openweather_1_5"
    assert len(records[0]["raw_payload_sha256"]) == 64


def test_raw_storage_appends_changed_payload_for_same_source_observation(
    tmp_path,
) -> None:
    storage = RawStorage(tmp_path)
    first = storage.store(
        observation(datetime(2026, 8, 28, 12, tzinfo=UTC)), {"value": 1}
    )
    second = storage.store(
        observation(datetime(2026, 8, 28, 12, tzinfo=UTC) + timedelta(minutes=1)),
        {"value": 2},
    )

    records = first.path.read_text(encoding="utf-8").splitlines()
    assert second.duplicate is False
    assert first.payload_hash != second.payload_hash
    assert len(records) == 2
