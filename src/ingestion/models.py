"""Typed contracts for Day 2 OpenWeather ingestion."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Literal

EndpointType = Literal[
    "air_pollution",
    "current_weather",
    "air_pollution_history",
    "historical_weather",
]


class IngestionError(RuntimeError):
    """Base class for ingestion failures that are safe to report."""


class CredentialError(IngestionError):
    """Raised before HTTP activity when the provider credential is absent."""


class InvalidLocationError(IngestionError):
    """Raised for invalid latitude or longitude."""


class ProviderResponseError(IngestionError):
    """Raised when a provider response is malformed or semantically invalid."""


class ProviderRequestError(IngestionError):
    """Raised for non-retryable provider request failures."""


class RetryExhaustedError(IngestionError):
    """Raised when bounded retries for a transient provider failure are exhausted."""


class RawStorageError(IngestionError):
    """Raised when an auditable raw record cannot be persisted."""


@dataclass(frozen=True)
class RejectedObservation:
    """A provider row retained in raw storage but excluded from normalization."""

    source_timestamp_utc: datetime | None
    reason: str


@dataclass(frozen=True)
class Location:
    """Coordinate-first location input with a stable, deterministic identifier."""

    latitude: float
    longitude: float

    def __post_init__(self) -> None:
        _validate_coordinate("latitude", self.latitude, -90, 90)
        _validate_coordinate("longitude", self.longitude, -180, 180)

    @property
    def location_id(self) -> str:
        return f"lat_{self.latitude:.6f}_lon_{self.longitude:.6f}"


@dataclass(frozen=True)
class AQIObservation:
    provider: Literal["openweather"]
    endpoint_type: Literal["air_pollution", "air_pollution_history"]
    location_id: str
    latitude: float
    longitude: float
    source_timestamp_utc: datetime
    request_timestamp_utc: datetime
    aqi: int
    aqi_scale: Literal["openweather_1_5"]
    co: float
    no: float
    no2: float
    o3: float
    so2: float
    pm2_5: float
    pm10: float
    nh3: float
    pollutant_unit: Literal["ug/m3"] = "ug/m3"

    def to_dict(self) -> dict[str, object]:
        return _observation_to_dict(self)


@dataclass(frozen=True)
class WeatherObservation:
    provider: Literal["openweather"]
    endpoint_type: Literal["current_weather"]
    location_id: str
    latitude: float
    longitude: float
    source_timestamp_utc: datetime
    request_timestamp_utc: datetime
    temperature_c: float
    pressure_hpa: float
    humidity_percent: float
    provider_location_name: str | None
    country_code: str | None
    timezone_offset_seconds: int | None
    feels_like_c: float | None = None
    temp_min_c: float | None = None
    temp_max_c: float | None = None
    visibility_m: float | None = None
    wind_speed_mps: float | None = None
    wind_direction_deg: float | None = None
    cloud_percent: float | None = None
    rain_1h_mm: float | None = None

    def to_dict(self) -> dict[str, object]:
        return _observation_to_dict(self)


@dataclass(frozen=True)
class HistoricalWeatherObservation:
    """Validated Open-Meteo hourly historical-weather source record."""

    provider: Literal["open_meteo"]
    endpoint_type: Literal["historical_weather"]
    location_id: str
    latitude: float
    longitude: float
    source_timestamp_utc: datetime
    request_timestamp_utc: datetime
    temperature_2m_c: float | None
    relative_humidity_2m_percent: float | None
    surface_pressure_hpa: float | None
    cloud_cover_percent: float | None
    wind_speed_10m_mps: float | None
    wind_direction_10m_deg: float | None
    precipitation_mm: float | None
    timezone: Literal["GMT"]
    utc_offset_seconds: int
    source_dataset: str | None

    def to_dict(self) -> dict[str, object]:
        return _observation_to_dict(self)


NormalizedObservation = (
    AQIObservation | WeatherObservation | HistoricalWeatherObservation
)


def _validate_coordinate(
    name: str, value: float, minimum: float, maximum: float
) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidLocationError(f"{name} must be numeric.")
    if not minimum <= float(value) <= maximum:
        raise InvalidLocationError(f"{name} must be between {minimum} and {maximum}.")


def _observation_to_dict(observation: NormalizedObservation) -> dict[str, object]:
    record = asdict(observation)
    record["source_timestamp_utc"] = observation.source_timestamp_utc.isoformat()
    record["request_timestamp_utc"] = observation.request_timestamp_utc.isoformat()
    return record
