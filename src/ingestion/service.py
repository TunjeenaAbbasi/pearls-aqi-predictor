"""Coordinates OpenWeather observations with auditable raw storage."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from src.ingestion.models import AQIObservation, Location, WeatherObservation
from src.ingestion.openweather import OpenWeatherClient
from src.storage.raw_storage import RawStorage, StoredRawRecord

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class IngestionResult:
    aqi: AQIObservation
    weather: WeatherObservation
    aqi_raw_record: StoredRawRecord
    weather_raw_record: StoredRawRecord


class OpenWeatherIngestionService:
    """Fetch and persist the two Day 2 OpenWeather observation types."""

    def __init__(self, client: OpenWeatherClient, storage: RawStorage) -> None:
        self._client = client
        self._storage = storage

    def ingest_current(self, location: Location) -> IngestionResult:
        LOGGER.info("OpenWeather combined ingestion started: %s", location.location_id)
        aqi, aqi_payload = self._client.fetch_air_pollution(location)
        weather, weather_payload = self._client.fetch_current_weather(location)
        aqi_raw_record = self._storage.store(aqi, aqi_payload)
        weather_raw_record = self._storage.store(weather, weather_payload)
        LOGGER.info("OpenWeather raw storage completed: %s", location.location_id)
        return IngestionResult(aqi, weather, aqi_raw_record, weather_raw_record)
