"""Open-Meteo Historical Weather client used only for source acquisition."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping
from datetime import UTC, date, datetime
from typing import Protocol

import requests

from src.ingestion.models import (
    HistoricalWeatherObservation,
    IngestionError,
    Location,
    ProviderRequestError,
    ProviderResponseError,
    RetryExhaustedError,
)
from src.ingestion.openweather import MAX_RETRIES, TIMEOUT_SECONDS

LOGGER = logging.getLogger(__name__)
BASE_URL = "https://archive-api.open-meteo.com/v1/archive"
HOURLY_FIELDS = (
    "temperature_2m",
    "relative_humidity_2m",
    "surface_pressure",
    "cloud_cover",
    "wind_speed_10m",
    "wind_direction_10m",
    "precipitation",
)


class Response(Protocol):
    status_code: int
    headers: Mapping[str, str]

    def json(self) -> object: ...


HttpGet = Callable[..., Response]
Clock = Callable[[], datetime]
Sleep = Callable[[float], None]


class OpenMeteoHistoricalClient:
    """Small injectable, credential-free client for the public archive API."""

    def __init__(
        self,
        http_get: HttpGet | None = None,
        clock: Clock | None = None,
        sleep: Sleep | None = None,
    ) -> None:
        self._http_get = http_get or requests.get
        self._clock = clock or (lambda: datetime.now(UTC))
        self._sleep = sleep or time.sleep

    def fetch_hourly(
        self, location: Location, start_date: date, end_date: date
    ) -> tuple[list[HistoricalWeatherObservation], dict[str, object], datetime]:
        if start_date > end_date:
            raise ProviderResponseError("Historical weather range is invalid.")
        params: dict[str, str | float] = {
            "latitude": location.latitude,
            "longitude": location.longitude,
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "hourly": ",".join(HOURLY_FIELDS),
            "timezone": "GMT",
            "temperature_unit": "celsius",
            "wind_speed_unit": "ms",
            "precipitation_unit": "mm",
            "timeformat": "iso8601",
        }
        request_timestamp = _utc_timestamp(self._clock())
        LOGGER.info("Open-Meteo historical ingestion started: %s", location.location_id)
        for attempt in range(MAX_RETRIES + 1):
            try:
                response = self._http_get(
                    BASE_URL, params=params, timeout=TIMEOUT_SECONDS
                )
            except requests.RequestException as error:
                if attempt == MAX_RETRIES:
                    raise RetryExhaustedError(
                        "Open-Meteo connection failed after retries."
                    ) from error
                self._retry(attempt, None, location.location_id)
                continue
            if response.status_code == 200:
                try:
                    payload = response.json()
                except ValueError as error:
                    LOGGER.error(
                        "Open-Meteo returned malformed JSON: %s", location.location_id
                    )
                    raise ProviderResponseError(
                        "Open-Meteo returned malformed JSON."
                    ) from error
                if not isinstance(payload, dict):
                    raise ProviderResponseError(
                        "Open-Meteo JSON response must be an object."
                    )
                return (
                    _parse_hourly(payload, location, request_timestamp),
                    payload,
                    request_timestamp,
                )
            if response.status_code in {400, 401, 403, 404}:
                raise ProviderRequestError(
                    f"Open-Meteo returned non-retryable HTTP {response.status_code}."
                )
            if response.status_code in {429, 500, 502, 503, 504}:
                if attempt == MAX_RETRIES:
                    raise RetryExhaustedError(
                        f"Open-Meteo HTTP {response.status_code} exhausted retries."
                    )
                retry_after = (
                    response.headers.get("Retry-After")
                    if response.status_code == 429
                    else None
                )
                self._retry(attempt, retry_after, location.location_id)
                continue
            raise ProviderRequestError(
                f"Open-Meteo returned unexpected HTTP {response.status_code}."
            )
        raise IngestionError("Open-Meteo request loop ended unexpectedly.")

    def _retry(self, attempt: int, retry_after: str | None, location_id: str) -> None:
        delay = _retry_delay(attempt, retry_after)
        LOGGER.warning("Retrying Open-Meteo historical request: %s", location_id)
        self._sleep(delay)


def _parse_hourly(
    payload: Mapping[str, object], location: Location, request_timestamp: datetime
) -> list[HistoricalWeatherObservation]:
    if payload.get("timezone") != "GMT" or payload.get("utc_offset_seconds") != 0:
        raise ProviderResponseError(
            "Open-Meteo historical response must use GMT (UTC)."
        )
    latitude = _number(payload.get("latitude"), "latitude")
    longitude = _number(payload.get("longitude"), "longitude")
    if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
        raise ProviderResponseError("Open-Meteo response contains invalid coordinates.")
    hourly = payload.get("hourly")
    units = payload.get("hourly_units")
    if not isinstance(hourly, dict) or not isinstance(units, dict):
        raise ProviderResponseError(
            "Open-Meteo response requires hourly data and units."
        )
    if not isinstance(hourly.get("time"), list):
        raise ProviderResponseError("Open-Meteo response requires hourly time values.")
    _validate_units(units)
    times = hourly["time"]
    for field in HOURLY_FIELDS:
        values = hourly.get(field)
        if not isinstance(values, list) or len(values) != len(times):
            raise ProviderResponseError(
                f"Open-Meteo response requires aligned hourly '{field}' values."
            )
    observations: list[HistoricalWeatherObservation] = []
    for index, raw_time in enumerate(times):
        if not isinstance(raw_time, str):
            raise ProviderResponseError("Open-Meteo hourly timestamp must be a string.")
        try:
            timestamp = datetime.fromisoformat(raw_time).replace(tzinfo=UTC)
        except ValueError as error:
            raise ProviderResponseError(
                "Open-Meteo response contains invalid timestamp."
            ) from error
        values = {
            field: _optional_number(hourly[field][index], field)
            for field in HOURLY_FIELDS
        }
        observations.append(
            HistoricalWeatherObservation(
                provider="open_meteo",
                endpoint_type="historical_weather",
                location_id=location.location_id,
                latitude=latitude,
                longitude=longitude,
                source_timestamp_utc=timestamp,
                request_timestamp_utc=request_timestamp,
                temperature_2m_c=values["temperature_2m"],
                relative_humidity_2m_percent=values["relative_humidity_2m"],
                surface_pressure_hpa=values["surface_pressure"],
                cloud_cover_percent=values["cloud_cover"],
                wind_speed_10m_mps=values["wind_speed_10m"],
                wind_direction_10m_deg=values["wind_direction_10m"],
                precipitation_mm=values["precipitation"],
                timezone="GMT",
                utc_offset_seconds=0,
                source_dataset=_optional_string(payload.get("model")),
            )
        )
    return observations


def _validate_units(units: Mapping[str, object]) -> None:
    expected = {
        "temperature_2m": "°C",
        "relative_humidity_2m": "%",
        "surface_pressure": "hPa",
        "cloud_cover": "%",
        "wind_speed_10m": "m/s",
        "wind_direction_10m": "°",
        "precipitation": "mm",
    }
    for field, unit in expected.items():
        if units.get(field) != unit:
            raise ProviderResponseError(f"Open-Meteo unit for '{field}' is invalid.")


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProviderResponseError(f"Open-Meteo response requires numeric '{name}'.")
    return float(value)


def _optional_number(value: object, name: str) -> float | None:
    if value is None:
        return None
    return _number(value, name)


def _optional_string(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ProviderResponseError("Open-Meteo model metadata must be a string.")
    return value


def _utc_timestamp(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise IngestionError("Ingestion clock must return a timezone-aware timestamp.")
    return value.astimezone(UTC)


def _retry_delay(attempt: int, retry_after: str | None) -> float:
    if retry_after:
        try:
            return min(max(float(retry_after), 0), 30)
        except ValueError:
            pass
    return min(2**attempt, 4)
