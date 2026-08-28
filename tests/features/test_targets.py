import pandas as pd

from src.features.targets import build_targets


def test_targets_use_exact_timestamp_not_row_position():
    stamps = pd.to_datetime(
        ["2024-01-01T00:00:00Z", "2024-01-02T00:00:00Z", "2024-01-04T00:00:00Z"],
        utc=True,
    )
    result = build_targets(
        pd.DataFrame({"timestamp_utc": stamps, "openweather_aqi": [1, 2, 4]})
    )
    assert result.target_1d.iloc[0] == 2.0
    assert result.target_1d.iloc[1:].isna().all()
