import pandas as pd

from src.features.aqi_features import MODEL_FEATURE_COLUMNS, build_features


def test_feature_schema_and_lag_are_past_looking():
    stamps = pd.date_range("2024-01-01", periods=200, freq="h", tz="UTC")
    data = {"location_id": "x", "timestamp_utc": stamps, "openweather_aqi": range(200)}
    for name in ("co", "no", "no2", "o3", "so2", "pm2_5", "pm10", "nh3"):
        data[f"openweather_{name}_ug_m3"] = range(200)
    result = build_features(pd.DataFrame(data))
    assert len(MODEL_FEATURE_COLUMNS) == 56
    assert result.loc[24, "aqi_lag_24h"] == 0
    assert result.loc[23, "aqi_roll_mean_24"] == 11.5
