"""Exact UTC timestamp AQI forecasting targets."""

from __future__ import annotations

import pandas as pd  # type: ignore[import-untyped]

TARGET_COLUMNS = ("target_1d", "target_2d", "target_3d")


def build_targets(cleaned: pd.DataFrame) -> pd.DataFrame:
    base = cleaned.loc[:, ["timestamp_utc"]].copy()
    lookup = cleaned.set_index("timestamp_utc")["openweather_aqi"]
    for days in (1, 2, 3):
        future = base["timestamp_utc"] + pd.Timedelta(days=days)
        base[f"target_{days}d"] = future.map(lookup)
    return base
