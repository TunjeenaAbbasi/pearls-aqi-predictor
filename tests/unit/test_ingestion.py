"""Offline tests for OpenWeather ingestion and response validation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime

import pytest
import requests

from src.ingestion.models import (
    CredentialError,
    InvalidLocationError,
    Location,
    ProviderRequestError,
    ProviderResponseError,
    RetryExhaustedError,
)
from src.ingestion.openweather import OpenWeatherClient
from src.ingestion.service import OpenWeatherIngestionService
from src.storage.raw_storage import RawStorage

REQUEST_TIME = datetime(2026, 8, 28, 12, 0, tzinfo=UTC)
LOCATION = Location(latitude=24.8607, longitude=67.0011)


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


def air_payload() -> dict[str, object]:
    return {
        "coord": [67.0011, 24.8607],
        "list": [
            {
                "dt": 1724846400,
                "main": {"aqi": 3},
                "components": {
                    "co": 201.94,
                    "no": 0.02,
                    "no2": 0.77,
                    "o3": 68.66,
                    "so2": 0.64,
                    "pm2_5": 0.5,
                    "pm10": 0.54,
                    "nh3": 0.12,
                },
            }
        ],
    }


def weather_payload() -> dict[str, object]:
    return {
        "coord": {"lon": 67.0011, "lat": 24.8607},
        "main": {
            "temp": 31.5,
            "feels_like": 36.0,
            "pressure": 1008,
            "humidity": 65,
            "temp_min": 30.0,
            "temp_max": 32.0,
        },
        "visibility": 10000,
        "wind": {"speed": 4.2, "deg": 220},
        "clouds": {"all": 40},
        "rain": {"1h": 1.25},
        "dt": 1724846400,
        "timezone": 18000,
        "sys": {"country": "PK"},
        "name": "Karachi",
    }


def client(
    outcomes: list[FakeResponse | requests.RequestException],
) -> tuple[OpenWeatherClient, SequenceGet, list[float]]:
    http_get = SequenceGet(outcomes)
    delays: list[float] = []
    return (
        OpenWeatherClient(
            "TEST_SECRET_123",
            http_get=http_get,
            clock=lambda: REQUEST_TIME,
            sleep=delays.append,
        ),
        http_get,
        delays,
    )


def test_air_pollution_response_is_normalized_without_rescaling() -> None:
    openweather, http_get, _ = client([FakeResponse(200, air_payload())])

    observation, _ = openweather.fetch_air_pollution(LOCATION)

    assert observation.aqi == 3
    assert observation.aqi_scale == "openweather_1_5"
    assert observation.pm2_5 == 0.5
    assert observation.source_timestamp_utc.tzinfo is UTC
    assert observation.latitude == LOCATION.latitude
    assert http_get.calls[0]["timeout"] == 10
    assert http_get.calls[0]["params"] == {
        "lat": LOCATION.latitude,
        "lon": LOCATION.longitude,
        "appid": "TEST_SECRET_123",
    }


def test_air_pollution_response_accepts_live_coordinate_object() -> None:
    payload = air_payload()
    payload["coord"] = {"lon": 67.0011, "lat": 24.8607}
    openweather, _, _ = client([FakeResponse(200, payload)])

    observation, _ = openweather.fetch_air_pollution(LOCATION)

    assert observation.latitude == LOCATION.latitude
    assert observation.longitude == LOCATION.longitude


def test_weather_response_preserves_metric_fields_and_optional_rain() -> None:
    openweather, _, _ = client([FakeResponse(200, weather_payload())])

    observation, _ = openweather.fetch_current_weather(LOCATION)

    assert observation.temperature_c == 31.5
    assert observation.humidity_percent == 65
    assert observation.rain_1h_mm == 1.25
    assert observation.country_code == "PK"
    assert observation.source_timestamp_utc.tzinfo is UTC


def test_combined_ingestion_fetches_both_endpoints_and_stores_records(tmp_path) -> None:
    openweather, http_get, _ = client(
        [FakeResponse(200, air_payload()), FakeResponse(200, weather_payload())]
    )
    service = OpenWeatherIngestionService(openweather, RawStorage(tmp_path))

    result = service.ingest_current(LOCATION)

    assert len(http_get.calls) == 2
    assert result.aqi_raw_record.path.exists()
    assert result.weather_raw_record.payload_hash
    assert result.weather.provider_location_name == "Karachi"


def test_missing_credential_fails_before_http() -> None:
    with pytest.raises(CredentialError):
        OpenWeatherClient(" ")


@pytest.mark.parametrize("latitude, longitude", [(91, 0), (0, 181), ("x", 0)])
def test_location_coordinates_are_validated(latitude: float, longitude: float) -> None:
    with pytest.raises(InvalidLocationError):
        Location(latitude=latitude, longitude=longitude)


def test_malformed_json_is_rejected() -> None:
    openweather, _, _ = client([FakeResponse(200, json_error=ValueError("bad json"))])

    with pytest.raises(ProviderResponseError, match="malformed JSON"):
        openweather.fetch_air_pollution(LOCATION)


@pytest.mark.parametrize(
    "payload",
    [
        {"coord": [67.0011, 24.8607]},
        {"coord": [67.0011, 24.8607], "list": [{}]},
        {"coord": [67.0011, 24.8607], "list": [{"dt": 1724846400}]},
    ],
)
def test_air_pollution_missing_required_fields_are_rejected(
    payload: dict[str, object],
) -> None:
    openweather, _, _ = client([FakeResponse(200, payload)])

    with pytest.raises(ProviderResponseError):
        openweather.fetch_air_pollution(LOCATION)


@pytest.mark.parametrize("missing_field", ["aqi", "components"])
def test_air_pollution_missing_aqi_or_components_is_rejected(
    missing_field: str,
) -> None:
    payload = air_payload()
    entry = dict(payload["list"][0])
    if missing_field == "aqi":
        entry["main"] = {}
    else:
        del entry["components"]
    payload["list"] = [entry]
    openweather, _, _ = client([FakeResponse(200, payload)])

    with pytest.raises(ProviderResponseError):
        openweather.fetch_air_pollution(LOCATION)


def test_weather_missing_main_is_rejected() -> None:
    payload = weather_payload()
    del payload["main"]
    openweather, _, _ = client([FakeResponse(200, payload)])

    with pytest.raises(ProviderResponseError, match="main"):
        openweather.fetch_current_weather(LOCATION)


def test_invalid_timestamp_and_aqi_are_rejected() -> None:
    invalid_timestamp = air_payload()
    invalid_timestamp["list"] = [{**air_payload()["list"][0], "dt": "invalid"}]
    openweather, _, _ = client([FakeResponse(200, invalid_timestamp)])
    with pytest.raises(ProviderResponseError, match="dt"):
        openweather.fetch_air_pollution(LOCATION)

    invalid_aqi = air_payload()
    invalid_aqi["list"] = [{**air_payload()["list"][0], "main": {"aqi": 6}}]
    openweather, _, _ = client([FakeResponse(200, invalid_aqi)])
    with pytest.raises(ProviderResponseError, match="AQI"):
        openweather.fetch_air_pollution(LOCATION)


def test_authentication_failure_is_not_retried_and_secret_is_not_logged(caplog) -> None:
    openweather, http_get, _ = client([FakeResponse(401)])

    with pytest.raises(ProviderRequestError, match="401"):
        openweather.fetch_air_pollution(LOCATION)

    assert len(http_get.calls) == 1
    assert "TEST_SECRET_123" not in caplog.text


def test_bad_request_is_not_retried() -> None:
    openweather, http_get, _ = client([FakeResponse(400)])

    with pytest.raises(ProviderRequestError, match="400"):
        openweather.fetch_air_pollution(LOCATION)

    assert len(http_get.calls) == 1


def test_timeout_retries_are_bounded() -> None:
    openweather, http_get, delays = client(
        [requests.Timeout(), requests.Timeout(), requests.Timeout()]
    )

    with pytest.raises(RetryExhaustedError):
        openweather.fetch_air_pollution(LOCATION)

    assert len(http_get.calls) == 3
    assert delays == [1, 2]


def test_retryable_errors_can_succeed_and_rate_limit_honors_retry_after() -> None:
    openweather, http_get, delays = client(
        [FakeResponse(503), FakeResponse(503), FakeResponse(200, air_payload())]
    )
    observation, _ = openweather.fetch_air_pollution(LOCATION)
    assert observation.aqi == 3
    assert len(http_get.calls) == 3
    assert delays == [1, 2]

    openweather, _, delays = client(
        [
            FakeResponse(429, headers={"Retry-After": "5"}),
            FakeResponse(200, air_payload()),
        ]
    )
    openweather.fetch_air_pollution(LOCATION)
    assert delays == [5]


def test_rate_limit_retry_exhaustion_is_reported() -> None:
    openweather, http_get, _ = client(
        [FakeResponse(429), FakeResponse(429), FakeResponse(429)]
    )

    with pytest.raises(RetryExhaustedError, match="429"):
        openweather.fetch_air_pollution(LOCATION)

    assert len(http_get.calls) == 3
