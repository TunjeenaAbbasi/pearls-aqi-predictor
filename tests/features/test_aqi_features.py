import pandas as pd
from pandas.testing import assert_series_equal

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


def test_future_perturbations_do_not_change_features_at_prediction_time():
    stamps = pd.date_range("2024-01-01", periods=250, freq="h", tz="UTC")
    data = {"location_id": "x", "timestamp_utc": stamps, "openweather_aqi": range(250)}
    for name in ("co", "no", "no2", "o3", "so2", "pm2_5", "pm10", "nh3"):
        data[f"openweather_{name}_ug_m3"] = range(250)
    original = pd.DataFrame(data)
    changed = original.copy()
    source_columns = [
        "openweather_aqi",
        *(
            f"openweather_{name}_ug_m3"
            for name in ("co", "no", "no2", "o3", "so2", "pm2_5", "pm10", "nh3")
        ),
    ]
    changed.loc[201:, source_columns] = -123456

    before = build_features(original).loc[200, list(MODEL_FEATURE_COLUMNS)]
    after = build_features(changed).loc[200, list(MODEL_FEATURE_COLUMNS)]

    assert_series_equal(before, after)


def test_lags_and_rolls_use_correct_current_inclusive_past_window():
    stamps = pd.date_range("2024-01-01", periods=201, freq="h", tz="UTC")
    data = {"location_id": "x", "timestamp_utc": stamps, "openweather_aqi": range(201)}
    for name in ("co", "no", "no2", "o3", "so2", "pm2_5", "pm10", "nh3"):
        data[f"openweather_{name}_ug_m3"] = range(201)

    row = build_features(pd.DataFrame(data)).loc[200]

    assert row["aqi_lag_1h"] == 199
    assert row["aqi_lag_24h"] == 176
    assert row["pm2_5_lag_72h_ug_m3"] == 128
    assert row["aqi_roll_min_24"] == 177
    assert row["aqi_roll_max_24"] == 200
    assert row["aqi_roll_mean_24"] == sum(range(177, 201)) / 24
