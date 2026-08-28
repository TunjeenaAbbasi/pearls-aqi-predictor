"""OpenWeather HTTP client and response validation for Day 2 ingestion."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import Protocol

import requests

from src.config import ConfigurationError, load_openweather_api_key
from src.ingestion.models import (
    AQIObservation,
    CredentialError,
    IngestionError,
    Location,
    ProviderRequestError,
    ProviderResponseError,
    RejectedObservation,
    RetryExhaustedError,
    WeatherObservation,
)

LOGGER = logging.getLogger(__name__)
BASE_URL = "https://api.openweathermap.org/data/2.5"
TIMEOUT_SECONDS = 10
MAX_RETRIES = 2


class Response(Protocol):
    status_code: int
    headers: Mapping[str, str]

    def json(self) -> object: ...


HttpGet = Callable[..., Response]
Clock = Callable[[], datetime]
Sleep = Callable[[float], None]


class OpenWeatherClient:
    """Small, injectable OpenWeather client with bounded retries."""

    def __init__(
        self,
        api_key: str,
        http_get: HttpGet | None = None,
        clock: Clock | None = None,
        sleep: Sleep | None = None,
    ) -> None:
        if not api_key.strip():
            raise CredentialError("OPENWEATHER_API_KEY is required for ingestion.")
        self._api_key = api_key
        self._http_get = http_get or requests.get
        self._clock = clock or (lambda: datetime.now(UTC))
        self._sleep = sleep or time.sleep

    @classmethod
    def from_environment(cls) -> OpenWeatherClient:
        try:
            return cls(load_openweather_api_key())
        except ConfigurationError as error:
            raise CredentialError(str(error)) from error

    def fetch_air_pollution(
        self, location: Location
    ) -> tuple[AQIObservation, dict[str, object]]:
        payload, request_timestamp = self._get_json(
            "air_pollution",
            location,
            {"lat": location.latitude, "lon": location.longitude},
        )
        return _parse_air_pollution(payload, location, request_timestamp), payload

    def fetch_current_weather(
        self, location: Location
    ) -> tuple[WeatherObservation, dict[str, object]]:
        payload, request_timestamp = self._get_json(
            "weather",
            location,
            {"lat": location.latitude, "lon": location.longitude, "units": "metric"},
        )
        return _parse_current_weather(payload, location, request_timestamp), payload

    def fetch_historical_air_pollution(
        self, location: Location, start_utc: datetime, end_utc: datetime
    ) -> tuple[list[AQIObservation], dict[str, object], datetime]:
        """Fetch validated hourly air-pollution records for one UTC range."""

        payload, request_timestamp = self.fetch_historical_air_pollution_payload(
            location, start_utc, end_utc
        )
        observations, rejected = parse_historical_air_pollution(
            payload, location, request_timestamp
        )
        if rejected:
            raise ProviderResponseError(rejected[0].reason)
        return observations, payload, request_timestamp

    def fetch_historical_air_pollution_payload(
        self, location: Location, start_utc: datetime, end_utc: datetime
    ) -> tuple[dict[str, object], datetime]:
        """Retrieve a historical payload without semantic normalization."""

        start = _utc_timestamp(start_utc)
        end = _utc_timestamp(end_utc)
        if start > end:
            raise ProviderResponseError("Historical air-pollution range is invalid.")
        return self._get_json(
            "air_pollution/history",
            location,
            {
                "lat": location.latitude,
                "lon": location.longitude,
                "start": int(start.timestamp()),
                "end": int(end.timestamp()),
            },
        )

    def _get_json(
        self,
        endpoint: str,
        location: Location,
        params: dict[str, str | float | int],
    ) -> tuple[dict[str, object], datetime]:
        safe_params = {**params, "appid": self._api_key}
        url = f"{BASE_URL}/{endpoint}"
        correlation_id = f"{location.location_id}:{endpoint}"
        LOGGER.info("OpenWeather ingestion started: %s", correlation_id)

        for attempt in range(MAX_RETRIES + 1):
            request_timestamp = _utc_timestamp(self._clock())
            try:
                response = self._http_get(
                    url, params=safe_params, timeout=TIMEOUT_SECONDS
                )
            except requests.RequestException as error:
                if attempt == MAX_RETRIES:
                    raise RetryExhaustedError(
                        f"OpenWeather connection failed after retries for {endpoint}."
                    ) from error
                self._retry(attempt, None, correlation_id)
                continue

            if response.status_code == 200:
                try:
                    payload = response.json()
                except ValueError as error:
                    LOGGER.error(
                        "OpenWeather returned malformed JSON: %s", correlation_id
                    )
                    raise ProviderResponseError(
                        "OpenWeather returned malformed JSON."
                    ) from error
                if not isinstance(payload, dict):
                    raise ProviderResponseError(
                        "OpenWeather JSON response must be an object."
                    )
                return payload, request_timestamp

            if response.status_code in {400, 401, 403, 404}:
                raise ProviderRequestError(
                    "OpenWeather returned non-retryable HTTP "
                    f"{response.status_code} for {endpoint}."
                )
            if response.status_code in {429, 500, 502, 503, 504}:
                if attempt == MAX_RETRIES:
                    raise RetryExhaustedError(
                        f"OpenWeather HTTP {response.status_code} exhausted "
                        f"retries for {endpoint}."
                    )
                retry_after = (
                    response.headers.get("Retry-After")
                    if response.status_code == 429
                    else None
                )
                self._retry(attempt, retry_after, correlation_id)
                continue
            raise ProviderRequestError(
                "OpenWeather returned unexpected HTTP "
                f"{response.status_code} for {endpoint}."
            )

        raise IngestionError("OpenWeather request loop ended unexpectedly.")

    def _retry(
        self, attempt: int, retry_after: str | None, correlation_id: str
    ) -> None:
        delay = _retry_delay(attempt, retry_after)
        LOGGER.warning("Retrying OpenWeather request: %s", correlation_id)
        self._sleep(delay)


def _parse_air_pollution(
    payload: Mapping[str, object], location: Location, request_timestamp: datetime
) -> AQIObservation:
    longitude, latitude = _air_coordinates(payload.get("coord"))
    entries = payload.get("list")
    if not isinstance(entries, list) or not entries or not isinstance(entries[0], dict):
        raise ProviderResponseError("Air-pollution response requires a non-empty list.")
    entry = entries[0]
    return _parse_air_pollution_entry(
        entry,
        location,
        request_timestamp,
        latitude,
        longitude,
        "air_pollution",
    )


def parse_historical_air_pollution(
    payload: Mapping[str, object], location: Location, request_timestamp: datetime
) -> tuple[list[AQIObservation], list[RejectedObservation]]:
    longitude, latitude = _air_coordinates(payload.get("coord"))
    _validate_coordinates(latitude, longitude)
    entries = payload.get("list")
    if not isinstance(entries, list) or not entries:
        raise ProviderResponseError("Air-pollution response requires a non-empty list.")
    observations: list[AQIObservation] = []
    rejected: list[RejectedObservation] = []
    for entry in entries:
        if not isinstance(entry, dict):
            rejected.append(
                RejectedObservation(
                    source_timestamp_utc=None,
                    reason="Air-pollution response list entry must be an object.",
                )
            )
            continue
        try:
            observations.append(
                _parse_air_pollution_entry(
                    entry,
                    location,
                    request_timestamp,
                    latitude,
                    longitude,
                    "air_pollution_history",
                )
            )
        except ProviderResponseError as error:
            rejected.append(
                RejectedObservation(
                    source_timestamp_utc=_rejection_timestamp(entry.get("dt")),
                    reason=str(error),
                )
            )
    return observations, rejected


def _rejection_timestamp(value: object) -> datetime | None:
    try:
        return _parse_timestamp(value)
    except ProviderResponseError:
        return None


def _parse_air_pollution_entry(
    entry: Mapping[str, object],
    location: Location,
    request_timestamp: datetime,
    latitude: float,
    longitude: float,
    endpoint_type: str,
) -> AQIObservation:
    source_timestamp = _parse_timestamp(entry.get("dt"))
    main = _required_object(entry, "main")
    aqi = _required_number(main, "aqi")
    if int(aqi) != aqi or int(aqi) not in {1, 2, 3, 4, 5}:
        raise ProviderResponseError(
            "OpenWeather AQI must be an integer from 1 through 5."
        )
    components = _required_object(entry, "components")
    pollutants = {name: _required_number(components, name) for name in _POLLUTANTS}
    _validate_coordinates(latitude, longitude)
    return AQIObservation(
        provider="openweather",
        endpoint_type=endpoint_type,  # type: ignore[arg-type]
        location_id=location.location_id,
        latitude=latitude,
        longitude=longitude,
        source_timestamp_utc=source_timestamp,
        request_timestamp_utc=request_timestamp,
        aqi=int(aqi),
        aqi_scale="openweather_1_5",
        co=pollutants["co"],
        no=pollutants["no"],
        no2=pollutants["no2"],
        o3=pollutants["o3"],
        so2=pollutants["so2"],
        pm2_5=pollutants["pm2_5"],
        pm10=pollutants["pm10"],
        nh3=pollutants["nh3"],
    )


def _parse_current_weather(
    payload: Mapping[str, object], location: Location, request_timestamp: datetime
) -> WeatherObservation:
    coordinates = _weather_coordinates(payload.get("coord"))
    _validate_coordinates(*coordinates)
    main = _required_object(payload, "main")
    humidity = _required_number(main, "humidity")
    if not 0 <= humidity <= 100:
        raise ProviderResponseError("Weather humidity must be between 0 and 100.")
    wind = _optional_object(payload, "wind")
    clouds = _optional_object(payload, "clouds")
    rain = _optional_object(payload, "rain")
    system = _optional_object(payload, "sys")
    timezone_offset = _optional_integer(payload, "timezone")
    return WeatherObservation(
        provider="openweather",
        endpoint_type="current_weather",
        location_id=location.location_id,
        latitude=coordinates[0],
        longitude=coordinates[1],
        source_timestamp_utc=_parse_timestamp(payload.get("dt")),
        request_timestamp_utc=request_timestamp,
        temperature_c=_required_number(main, "temp"),
        pressure_hpa=_required_number(main, "pressure"),
        humidity_percent=humidity,
        provider_location_name=_optional_string(payload, "name"),
        country_code=_optional_string(system, "country"),
        timezone_offset_seconds=timezone_offset,
        feels_like_c=_optional_number(main, "feels_like"),
        temp_min_c=_optional_number(main, "temp_min"),
        temp_max_c=_optional_number(main, "temp_max"),
        visibility_m=_optional_number(payload, "visibility"),
        wind_speed_mps=_optional_number(wind, "speed"),
        wind_direction_deg=_optional_number(wind, "deg"),
        cloud_percent=_optional_number(clouds, "all"),
        rain_1h_mm=_optional_number(rain, "1h"),
    )


_POLLUTANTS = ("co", "no", "no2", "o3", "so2", "pm2_5", "pm10", "nh3")


def _required_object(container: Mapping[str, object], name: str) -> dict[str, object]:
    value = container.get(name)
    if not isinstance(value, dict):
        raise ProviderResponseError(f"OpenWeather response requires object '{name}'.")
    return value


def _optional_object(container: Mapping[str, object], name: str) -> dict[str, object]:
    value = container.get(name)
    return value if isinstance(value, dict) else {}


def _required_number(container: Mapping[str, object], name: str) -> float:
    value = container.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProviderResponseError(f"OpenWeather response requires numeric '{name}'.")
    return float(value)


def _optional_number(container: Mapping[str, object], name: str) -> float | None:
    if name not in container:
        return None
    return _required_number(container, name)


def _optional_integer(container: Mapping[str, object], name: str) -> int | None:
    value = container.get(name)
    if value is None:
        return None
    number = _required_number(container, name)
    if int(number) != number:
        raise ProviderResponseError(f"OpenWeather response requires integer '{name}'.")
    return int(number)


def _optional_string(container: Mapping[str, object], name: str) -> str | None:
    value = container.get(name)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ProviderResponseError(f"OpenWeather response requires string '{name}'.")
    return value


def _air_coordinates(value: object) -> tuple[float, float]:
    if isinstance(value, list) and len(value) == 2:
        return _number(value[0], "coord[0]"), _number(value[1], "coord[1]")
    if isinstance(value, dict):
        return _required_number(value, "lon"), _required_number(value, "lat")
    raise ProviderResponseError(
        "Air-pollution response requires coordinates as [lon, lat] or {lon, lat}."
    )


def _weather_coordinates(value: object) -> tuple[float, float]:
    if not isinstance(value, dict):
        raise ProviderResponseError("Weather response requires coordinate object.")
    return _required_number(value, "lat"), _required_number(value, "lon")


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProviderResponseError(f"OpenWeather response requires numeric '{name}'.")
    return float(value)


def _validate_coordinates(latitude: float, longitude: float) -> None:
    if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
        raise ProviderResponseError(
            "OpenWeather response contains invalid coordinates."
        )


def _parse_timestamp(value: object) -> datetime:
    timestamp = _number(value, "dt")
    try:
        return datetime.fromtimestamp(timestamp, tz=UTC)
    except (OverflowError, OSError, ValueError) as error:
        raise ProviderResponseError(
            "OpenWeather response contains invalid timestamp."
        ) from error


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
