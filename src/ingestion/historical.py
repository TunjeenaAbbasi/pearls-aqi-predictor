"""Historical source acquisition and UTC-only source alignment for Day 2."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import TypeVar

from src.ingestion.models import AQIObservation, HistoricalWeatherObservation, Location
from src.ingestion.open_meteo import OpenMeteoHistoricalClient
from src.ingestion.openweather import OpenWeatherClient, parse_historical_air_pollution
from src.storage.raw_storage import RawStorage, StoredRawBatch

LOGGER = logging.getLogger(__name__)
ObservationT = TypeVar("ObservationT", AQIObservation, HistoricalWeatherObservation)

CHUNK_DAYS = 31
MERGED_COLUMNS = (
    "location_id",
    "latitude",
    "longitude",
    "timestamp_utc",
    "openweather_aqi",
    "openweather_aqi_scale",
    "openweather_co_ug_m3",
    "openweather_no_ug_m3",
    "openweather_no2_ug_m3",
    "openweather_o3_ug_m3",
    "openweather_so2_ug_m3",
    "openweather_pm2_5_ug_m3",
    "openweather_pm10_ug_m3",
    "openweather_nh3_ug_m3",
    "openweather_raw_payload_sha256",
    "open_meteo_temperature_2m_c",
    "open_meteo_relative_humidity_2m_percent",
    "open_meteo_surface_pressure_hpa",
    "open_meteo_cloud_cover_percent",
    "open_meteo_wind_speed_10m_mps",
    "open_meteo_wind_direction_10m_deg",
    "open_meteo_precipitation_mm",
    "open_meteo_timezone",
    "open_meteo_utc_offset_seconds",
    "open_meteo_source_dataset",
    "open_meteo_raw_payload_sha256",
)


@dataclass(frozen=True)
class HistoricalBackfillResult:
    """Counts and output location for one deterministic raw-source acquisition."""

    output_path: Path
    aqi_observation_count: int
    weather_observation_count: int
    merged_row_count: int
    unmatched_aqi_count: int
    unmatched_weather_count: int
    aqi_duplicate_timestamps: int
    weather_duplicate_timestamps: int
    aqi_batches: tuple[StoredRawBatch, ...]
    weather_batches: tuple[StoredRawBatch, ...]
    rejected_aqi: tuple[dict[str, str | None], ...]
    quality_report_path: Path


class HistoricalSourceBackfill:
    """Acquire raw historical sources without cleaning, features, or targets."""

    def __init__(
        self,
        openweather: OpenWeatherClient,
        open_meteo: OpenMeteoHistoricalClient,
        openweather_storage: RawStorage,
        open_meteo_storage: RawStorage,
        output_root: Path = Path("data/historical"),
    ) -> None:
        self._openweather = openweather
        self._open_meteo = open_meteo
        self._openweather_storage = openweather_storage
        self._open_meteo_storage = open_meteo_storage
        self._output_root = output_root

    def run(
        self, location: Location, start_date: date, end_date: date
    ) -> HistoricalBackfillResult:
        """Retrieve inclusive UTC dates and write an outer, exact-hour source join."""

        if start_date > end_date:
            raise ValueError("start_date must be on or before end_date.")
        aqi_by_timestamp: dict[datetime, tuple[AQIObservation, str]] = {}
        weather_by_timestamp: dict[
            datetime, tuple[HistoricalWeatherObservation, str]
        ] = {}
        aqi_duplicates = 0
        weather_duplicates = 0
        aqi_batches: list[StoredRawBatch] = []
        weather_batches: list[StoredRawBatch] = []
        rejected_aqi: list[dict[str, str | None]] = []
        for chunk_start, chunk_end in _date_chunks(start_date, end_date):
            start_utc = datetime.combine(chunk_start, time.min, tzinfo=UTC)
            end_utc = datetime.combine(chunk_end, time.max, tzinfo=UTC)
            aqi_payload, aqi_request_time = (
                self._openweather.fetch_historical_air_pollution_payload(
                    location, start_utc, end_utc
                )
            )
            aqi_batch = self._openweather_storage.store_historical_batch(
                provider="openweather",
                endpoint_type="air_pollution_history",
                location_id=location.location_id,
                latitude=location.latitude,
                longitude=location.longitude,
                request_timestamp_utc=aqi_request_time,
                range_start_utc=start_utc,
                range_end_utc=end_utc,
                raw_payload=aqi_payload,
            )
            aqi_batches.append(aqi_batch)
            try:
                aqi, rejected = parse_historical_air_pollution(
                    aqi_payload, location, aqi_request_time
                )
            except Exception as error:
                self._openweather_storage.store_historical_validation(
                    provider="openweather",
                    endpoint_type="air_pollution_history",
                    location_id=location.location_id,
                    payload_hash=aqi_batch.payload_hash,
                    source_timestamp_utc=None,
                    reason=str(error),
                    request_timestamp_utc=aqi_request_time,
                )
                aqi = []
                rejected = []
            for item in rejected:
                self._openweather_storage.store_historical_validation(
                    provider="openweather",
                    endpoint_type="air_pollution_history",
                    location_id=location.location_id,
                    payload_hash=aqi_batch.payload_hash,
                    source_timestamp_utc=item.source_timestamp_utc,
                    reason=item.reason,
                    request_timestamp_utc=aqi_request_time,
                )
                rejected_aqi.append(
                    {
                        "timestamp_utc": (
                            item.source_timestamp_utc.isoformat()
                            if item.source_timestamp_utc
                            else None
                        ),
                        "reason": item.reason,
                    }
                )
            aqi_duplicates += _add_observations(
                aqi_by_timestamp, aqi, aqi_batch.payload_hash, start_utc, end_utc
            )
            weather, weather_payload, weather_request_time = (
                self._open_meteo.fetch_hourly(location, chunk_start, chunk_end)
            )
            weather_batch = self._open_meteo_storage.store_historical_batch(
                provider="open_meteo",
                endpoint_type="historical_weather",
                location_id=location.location_id,
                latitude=location.latitude,
                longitude=location.longitude,
                request_timestamp_utc=weather_request_time,
                range_start_utc=start_utc,
                range_end_utc=end_utc,
                raw_payload=weather_payload,
            )
            weather_batches.append(weather_batch)
            weather_duplicates += _add_observations(
                weather_by_timestamp,
                weather,
                weather_batch.payload_hash,
                start_utc,
                end_utc,
            )
        output_path, merged_count, unmatched_aqi, unmatched_weather = _write_merged_csv(
            self._output_root,
            location,
            start_date,
            end_date,
            aqi_by_timestamp,
            weather_by_timestamp,
        )
        quality_report_path = _write_quality_report(
            self._output_root,
            location,
            start_date,
            end_date,
            aqi_by_timestamp,
            weather_by_timestamp,
            rejected_aqi,
            aqi_duplicates,
            weather_duplicates,
            merged_count,
            unmatched_aqi,
            unmatched_weather,
        )
        return HistoricalBackfillResult(
            output_path=output_path,
            aqi_observation_count=len(aqi_by_timestamp),
            weather_observation_count=len(weather_by_timestamp),
            merged_row_count=merged_count,
            unmatched_aqi_count=unmatched_aqi,
            unmatched_weather_count=unmatched_weather,
            aqi_duplicate_timestamps=aqi_duplicates,
            weather_duplicate_timestamps=weather_duplicates,
            aqi_batches=tuple(aqi_batches),
            weather_batches=tuple(weather_batches),
            rejected_aqi=tuple(rejected_aqi),
            quality_report_path=quality_report_path,
        )


def _date_chunks(start_date: date, end_date: date) -> list[tuple[date, date]]:
    chunks: list[tuple[date, date]] = []
    chunk_start = start_date
    while chunk_start <= end_date:
        chunk_end = min(chunk_start + timedelta(days=CHUNK_DAYS - 1), end_date)
        chunks.append((chunk_start, chunk_end))
        chunk_start = chunk_end + timedelta(days=1)
    return chunks


def _add_observations(
    target: dict[datetime, tuple[ObservationT, str]],
    observations: list[ObservationT],
    payload_hash: str,
    start_utc: datetime,
    end_utc: datetime,
) -> int:
    duplicates = 0
    for observation in observations:
        timestamp = observation.source_timestamp_utc
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise ValueError("Historical source timestamp must be timezone-aware.")
        timestamp = timestamp.astimezone(UTC)
        if timestamp.minute or timestamp.second or timestamp.microsecond:
            raise ValueError("Historical source timestamp must be an exact UTC hour.")
        if not start_utc <= timestamp <= end_utc:
            raise ValueError(
                "Historical source timestamp is outside its requested range."
            )
        existing = target.get(timestamp)
        if existing is None:
            target[timestamp] = (observation, payload_hash)
            continue
        if _observation_digest(existing[0]) != _observation_digest(observation):
            raise ValueError("Conflicting duplicate historical source timestamp.")
        duplicates += 1
    return duplicates


def _observation_digest(
    observation: AQIObservation | HistoricalWeatherObservation,
) -> str:
    record = observation.to_dict()
    record.pop("request_timestamp_utc")
    canonical = json.dumps(record, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _write_merged_csv(
    output_root: Path,
    location: Location,
    start_date: date,
    end_date: date,
    aqi_by_timestamp: dict[datetime, tuple[AQIObservation, str]],
    weather_by_timestamp: dict[datetime, tuple[HistoricalWeatherObservation, str]],
) -> tuple[Path, int, int, int]:
    path = (
        output_root
        / location.location_id
        / (f"{start_date.isoformat()}_to_{end_date.isoformat()}_utc.csv")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    timestamps = sorted(set(aqi_by_timestamp) | set(weather_by_timestamp))
    temporary_path = path.with_suffix(".tmp")
    with temporary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MERGED_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for timestamp in timestamps:
            aqi_entry = aqi_by_timestamp.get(timestamp)
            weather_entry = weather_by_timestamp.get(timestamp)
            writer.writerow(_merged_row(location, timestamp, aqi_entry, weather_entry))
    temporary_path.replace(path)
    unmatched_aqi = sum(
        timestamp not in weather_by_timestamp for timestamp in aqi_by_timestamp
    )
    unmatched_weather = sum(
        timestamp not in aqi_by_timestamp for timestamp in weather_by_timestamp
    )
    return path, len(timestamps), unmatched_aqi, unmatched_weather


def _write_quality_report(
    output_root: Path,
    location: Location,
    start_date: date,
    end_date: date,
    aqi_by_timestamp: dict[datetime, tuple[AQIObservation, str]],
    weather_by_timestamp: dict[datetime, tuple[HistoricalWeatherObservation, str]],
    rejected_aqi: list[dict[str, str | None]],
    aqi_duplicates: int,
    weather_duplicates: int,
    merged_count: int,
    unmatched_aqi: int,
    unmatched_weather: int,
) -> Path:
    """Write deterministic source-quality facts without imputing observations."""

    expected = _hourly_range(start_date, end_date)
    missing = [stamp for stamp in expected if stamp not in aqi_by_timestamp]
    merged_timestamps = sorted(set(aqi_by_timestamp) | set(weather_by_timestamp))
    null_counts = {column: 0 for column in MERGED_COLUMNS}
    for timestamp in merged_timestamps:
        for column, value in _merged_row(
            location,
            timestamp,
            aqi_by_timestamp.get(timestamp),
            weather_by_timestamp.get(timestamp),
        ).items():
            if value is None:
                null_counts[column] += 1
    report = {
        "requested_start_date": start_date.isoformat(),
        "requested_end_date": end_date.isoformat(),
        "expected_hourly_count": len(expected),
        "aqi_valid_observation_count": len(aqi_by_timestamp),
        "weather_observation_count": len(weather_by_timestamp),
        "invalid_rejected_aqi_count": len(rejected_aqi),
        "rejected_aqi": rejected_aqi,
        "missing_aqi_hour_count": len(missing),
        "missing_aqi_timestamps_utc": [stamp.isoformat() for stamp in missing],
        "missing_aqi_gap_groups": _gap_groups(missing),
        "aqi_only_timestamps": unmatched_aqi,
        "weather_only_timestamps": unmatched_weather,
        "duplicate_counts": {"aqi": aqi_duplicates, "weather": weather_duplicates},
        "merged_shape": [merged_count, len(MERGED_COLUMNS)],
        "earliest_merged_timestamp_utc": (
            merged_timestamps[0].isoformat() if merged_timestamps else None
        ),
        "latest_merged_timestamp_utc": (
            merged_timestamps[-1].isoformat() if merged_timestamps else None
        ),
        "null_counts_per_merged_column": null_counts,
    }
    path = (
        output_root
        / location.location_id
        / (f"{start_date.isoformat()}_to_{end_date.isoformat()}_quality_report.json")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return path


def _hourly_range(start_date: date, end_date: date) -> list[datetime]:
    start = datetime.combine(start_date, time.min, tzinfo=UTC)
    end = datetime.combine(end_date, time.max, tzinfo=UTC).replace(microsecond=0)
    timestamps: list[datetime] = []
    while start <= end:
        timestamps.append(start)
        start += timedelta(hours=1)
    return timestamps


def _gap_groups(timestamps: list[datetime]) -> list[dict[str, object]]:
    groups: list[list[datetime]] = []
    for timestamp in timestamps:
        if not groups or timestamp != groups[-1][-1] + timedelta(hours=1):
            groups.append([timestamp])
        else:
            groups[-1].append(timestamp)
    return [
        {
            "start_utc": group[0].isoformat(),
            "end_utc": group[-1].isoformat(),
            "hours": len(group),
        }
        for group in groups
    ]


def _merged_row(
    location: Location,
    timestamp: datetime,
    aqi_entry: tuple[AQIObservation, str] | None,
    weather_entry: tuple[HistoricalWeatherObservation, str] | None,
) -> dict[str, object | None]:
    row: dict[str, object | None] = {
        "location_id": location.location_id,
        "latitude": location.latitude,
        "longitude": location.longitude,
        "timestamp_utc": timestamp.isoformat(),
    }
    aqi, aqi_hash = aqi_entry if aqi_entry else (None, None)
    weather, weather_hash = weather_entry if weather_entry else (None, None)
    row.update(
        {
            "openweather_aqi": aqi.aqi if aqi else None,
            "openweather_aqi_scale": aqi.aqi_scale if aqi else None,
            "openweather_co_ug_m3": aqi.co if aqi else None,
            "openweather_no_ug_m3": aqi.no if aqi else None,
            "openweather_no2_ug_m3": aqi.no2 if aqi else None,
            "openweather_o3_ug_m3": aqi.o3 if aqi else None,
            "openweather_so2_ug_m3": aqi.so2 if aqi else None,
            "openweather_pm2_5_ug_m3": aqi.pm2_5 if aqi else None,
            "openweather_pm10_ug_m3": aqi.pm10 if aqi else None,
            "openweather_nh3_ug_m3": aqi.nh3 if aqi else None,
            "openweather_raw_payload_sha256": aqi_hash,
            "open_meteo_temperature_2m_c": weather.temperature_2m_c
            if weather
            else None,
            "open_meteo_relative_humidity_2m_percent": (
                weather.relative_humidity_2m_percent if weather else None
            ),
            "open_meteo_surface_pressure_hpa": weather.surface_pressure_hpa
            if weather
            else None,
            "open_meteo_cloud_cover_percent": weather.cloud_cover_percent
            if weather
            else None,
            "open_meteo_wind_speed_10m_mps": weather.wind_speed_10m_mps
            if weather
            else None,
            "open_meteo_wind_direction_10m_deg": weather.wind_direction_10m_deg
            if weather
            else None,
            "open_meteo_precipitation_mm": weather.precipitation_mm
            if weather
            else None,
            "open_meteo_timezone": weather.timezone if weather else None,
            "open_meteo_utc_offset_seconds": weather.utc_offset_seconds
            if weather
            else None,
            "open_meteo_source_dataset": weather.source_dataset if weather else None,
            "open_meteo_raw_payload_sha256": weather_hash,
        }
    )
    return row


def main() -> None:
    """Run the explicit historical source-acquisition command, never under pytest."""

    parser = argparse.ArgumentParser(
        description="Acquire auditable historical AQI/weather sources."
    )
    parser.add_argument("--start-date", type=date.fromisoformat, required=True)
    parser.add_argument("--end-date", type=date.fromisoformat, required=True)
    parser.add_argument("--latitude", type=float, default=24.8607)
    parser.add_argument("--longitude", type=float, default=67.0011)
    arguments = parser.parse_args()
    location = Location(arguments.latitude, arguments.longitude)
    service = HistoricalSourceBackfill(
        OpenWeatherClient.from_environment(),
        OpenMeteoHistoricalClient(),
        RawStorage(Path("data/raw/openweather")),
        RawStorage(Path("data/raw/open_meteo")),
    )
    result = service.run(location, arguments.start_date, arguments.end_date)
    LOGGER.info(
        "Historical source acquisition complete: "
        "location=%s aqi=%d weather=%d merged=%d",
        location.location_id,
        result.aqi_observation_count,
        result.weather_observation_count,
        result.merged_row_count,
    )
    print(
        json.dumps(
            {
                "location_id": location.location_id,
                "aqi_observations": result.aqi_observation_count,
                "weather_observations": result.weather_observation_count,
                "merged_rows": result.merged_row_count,
                "output_path": str(result.output_path),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
