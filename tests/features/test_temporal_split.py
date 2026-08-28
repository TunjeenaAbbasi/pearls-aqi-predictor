import pandas as pd

from src.features.temporal_split import chronological_splits


def test_chronological_splits_have_purges():
    frame = pd.DataFrame(
        {
            "timestamp_utc": pd.date_range(
                "2021-01-01", "2025-12-28 23:00", freq="h", tz="UTC"
            )
        }
    )
    splits = chronological_splits(frame)
    assert (
        splits["train"].timestamp_utc.max() < splits["validation"].timestamp_utc.min()
    )
    assert splits["validation"].timestamp_utc.max() < splits["test"].timestamp_utc.min()
