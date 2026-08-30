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
    assert splits["train"].timestamp_utc.min() == pd.Timestamp("2021-01-01T00:00Z")
    assert splits["train"].timestamp_utc.max() == pd.Timestamp("2023-12-28T23:00Z")
    assert splits["validation"].timestamp_utc.min() == pd.Timestamp("2024-01-01T00:00Z")
    assert splits["validation"].timestamp_utc.max() == pd.Timestamp("2024-12-28T23:00Z")
    assert splits["test"].timestamp_utc.min() == pd.Timestamp("2025-01-01T00:00Z")
    assert splits["test"].timestamp_utc.max() == pd.Timestamp("2025-12-28T23:00Z")

    selected = pd.concat(splits.values()).timestamp_utc
    for year in (2023, 2024):
        purge = pd.date_range(f"{year}-12-29T00:00Z", f"{year}-12-31T23:00Z", freq="h")
        assert not selected.isin(purge).any()

    assert splits["validation"].timestamp_utc.min() - splits[
        "train"
    ].timestamp_utc.max() == pd.Timedelta(hours=73)
    assert splits["test"].timestamp_utc.min() - splits[
        "validation"
    ].timestamp_utc.max() == pd.Timedelta(hours=73)
    assert all(split.timestamp_utc.is_monotonic_increasing for split in splits.values())
    assert all(split.index.is_monotonic_increasing for split in splits.values())
