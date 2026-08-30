"""Leakage-safe hourly AQI feature contract."""

from __future__ import annotations

import numpy as np
import pandas as pd  # type: ignore[import-untyped]

CURRENT = (
    "openweather_aqi",
    "openweather_co_ug_m3",
    "openweather_no_ug_m3",
    "openweather_no2_ug_m3",
    "openweather_o3_ug_m3",
    "openweather_so2_ug_m3",
    "openweather_pm2_5_ug_m3",
    "openweather_pm10_ug_m3",
    "openweather_nh3_ug_m3",
)
POLLUTANTS = ("co", "no", "no2", "o3", "so2", "pm2_5", "pm10", "nh3")
MODEL_FEATURE_COLUMNS = (
    CURRENT
    + tuple(f"aqi_lag_{lag}h" for lag in (1, 24, 48, 72, 168))
    + tuple(f"{item}_lag_{lag}h_ug_m3" for item in POLLUTANTS for lag in (24, 72))
    + tuple(
        f"aqi_roll_{stat}_{window}"
        for window in (24, 72, 168)
        for stat in ("mean", "std", "min", "max")
    )
    + tuple(
        f"{item}_roll_{stat}_{window}h_ug_m3"
        for item in ("pm2_5", "pm10")
        for window in (24, 72)
        for stat in ("mean", "std")
    )
    + ("hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos")
)
FEATURE_FRAME_COLUMNS = ("location_id", "timestamp_utc", *MODEL_FEATURE_COLUMNS)


def validate_feature_schema(
    frame: pd.DataFrame, *, trailing_columns: tuple[str, ...] = ()
) -> None:
    """Require the frozen feature order, optionally followed by known columns."""

    expected = (*FEATURE_FRAME_COLUMNS, *trailing_columns)
    missing = [column for column in expected if column not in frame.columns]
    if missing:
        raise ValueError(f"Feature frame columns missing: {missing}")
    actual = tuple(frame.columns)
    if actual != expected:
        raise ValueError(
            "Feature frame schema/order is incompatible with MODEL_FEATURE_COLUMNS."
        )


def build_features(cleaned: pd.DataFrame) -> pd.DataFrame:
    """Build exactly 56 current-or-past-looking hourly model features."""
    result = cleaned.loc[:, ["location_id", "timestamp_utc", *CURRENT]].copy()
    aqi = cleaned["openweather_aqi"]
    for lag in (1, 24, 48, 72, 168):
        result[f"aqi_lag_{lag}h"] = aqi.shift(lag)
    for item in POLLUTANTS:
        series = cleaned[f"openweather_{item}_ug_m3"]
        for lag in (24, 72):
            result[f"{item}_lag_{lag}h_ug_m3"] = series.shift(lag)
    for window in (24, 72, 168):
        roll = aqi.rolling(window, min_periods=window)
        for stat in ("mean", "std", "min", "max"):
            result[f"aqi_roll_{stat}_{window}"] = getattr(roll, stat)()
    for item in ("pm2_5", "pm10"):
        series = cleaned[f"openweather_{item}_ug_m3"]
        for window in (24, 72):
            roll = series.rolling(window, min_periods=window)
            for stat in ("mean", "std"):
                result[f"{item}_roll_{stat}_{window}h_ug_m3"] = getattr(roll, stat)()
    stamp = result["timestamp_utc"]
    result["hour_sin"] = np.sin(2 * np.pi * stamp.dt.hour / 24)
    result["hour_cos"] = np.cos(2 * np.pi * stamp.dt.hour / 24)
    result["dow_sin"] = np.sin(2 * np.pi * stamp.dt.dayofweek / 7)
    result["dow_cos"] = np.cos(2 * np.pi * stamp.dt.dayofweek / 7)
    result["doy_sin"] = np.sin(2 * np.pi * (stamp.dt.dayofyear - 1) / 365.2425)
    result["doy_cos"] = np.cos(2 * np.pi * (stamp.dt.dayofyear - 1) / 365.2425)
    result = result.loc[:, FEATURE_FRAME_COLUMNS]
    validate_feature_schema(result)
    return result
