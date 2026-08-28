"""Feature schema is stable for historical and inference-compatible inputs."""

import pandas as pd

from src.features.aqi_features import MODEL_FEATURE_COLUMNS, build_features


def test_feature_schema_has_exactly_approved_non_weather_columns():
    stamps = pd.date_range("2024-01-01", periods=200, freq="h", tz="UTC")
    frame = pd.DataFrame(
        {"location_id": "x", "timestamp_utc": stamps, "openweather_aqi": 1.0}
    )
    for name in ("co", "no", "no2", "o3", "so2", "pm2_5", "pm10", "nh3"):
        frame[f"openweather_{name}_ug_m3"] = 1.0
    result = build_features(frame)
    assert tuple(result.columns[2:]) == MODEL_FEATURE_COLUMNS
    assert not any("open_meteo" in name for name in MODEL_FEATURE_COLUMNS)
