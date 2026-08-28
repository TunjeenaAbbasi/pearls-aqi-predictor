"""Structural cleaning for the audited hourly historical source dataset."""

from __future__ import annotations

import pandas as pd  # type: ignore[import-untyped]

from src.ingestion.historical import MERGED_COLUMNS

POLLUTANT_COLUMNS = (
    "openweather_co_ug_m3",
    "openweather_no_ug_m3",
    "openweather_no2_ug_m3",
    "openweather_o3_ug_m3",
    "openweather_so2_ug_m3",
    "openweather_pm2_5_ug_m3",
    "openweather_pm10_ug_m3",
    "openweather_nh3_ug_m3",
)


def clean_historical_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate hourly source structure without imputing AQI or weather."""

    missing = set(MERGED_COLUMNS).difference(frame.columns)
    if missing:
        raise ValueError(f"Historical source columns missing: {sorted(missing)}")
    cleaned = frame.loc[:, MERGED_COLUMNS].copy()
    cleaned["timestamp_utc"] = pd.to_datetime(cleaned["timestamp_utc"], utc=True)
    cleaned = cleaned.sort_values("timestamp_utc", kind="stable").reset_index(drop=True)
    if cleaned["timestamp_utc"].duplicated().any():
        raise ValueError("Historical timestamps must be unique.")
    if not cleaned["timestamp_utc"].diff().iloc[1:].eq(pd.Timedelta(hours=1)).all():
        raise ValueError(
            "Historical timeline must be continuous at one-hour intervals."
        )
    aqi = cleaned["openweather_aqi"].dropna()
    if not (aqi.eq(aqi.astype(int)) & aqi.isin([1, 2, 3, 4, 5])).all():
        raise ValueError(
            "Populated OpenWeather AQI must be an integer from 1 through 5."
        )
    for column in POLLUTANT_COLUMNS:
        cleaned[column] = cleaned[column].mask(cleaned[column] < 0)
    return cleaned
