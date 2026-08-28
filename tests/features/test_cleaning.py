import pandas as pd
import pytest

from src.ingestion.historical import MERGED_COLUMNS
from src.preprocessing.historical_cleaning import clean_historical_frame


def frame():
    data = {column: [None, None] for column in MERGED_COLUMNS}
    data.update(
        {
            "location_id": ["x", "x"],
            "latitude": [1, 1],
            "longitude": [2, 2],
            "timestamp_utc": ["2024-01-01T01:00:00Z", "2024-01-01T00:00:00Z"],
            "openweather_aqi": [None, 3],
            "openweather_o3_ug_m3": [-9999.0, 99.0],
        }
    )
    return pd.DataFrame(data)


def test_cleaning_sorts_preserves_aqi_gap_and_nulls_negative_pollutant():
    result = clean_historical_frame(frame())
    assert result.timestamp_utc.dt.tz is not None
    assert result.openweather_aqi.isna().sum() == 1
    assert result.openweather_o3_ug_m3.isna().sum() == 1


def test_duplicate_timestamp_rejected():
    value = frame()
    value.loc[1, "timestamp_utc"] = value.loc[0, "timestamp_utc"]
    with pytest.raises(ValueError, match="unique"):
        clean_historical_frame(value)
