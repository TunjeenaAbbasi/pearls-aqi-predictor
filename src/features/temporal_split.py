"""Fixed chronological train/validation/test prediction-time splits."""

from __future__ import annotations

import pandas as pd  # type: ignore[import-untyped]

SPLIT_RANGES = {
    "train": ("2021-01-01T00:00:00Z", "2023-12-28T23:00:00Z"),
    "validation": ("2024-01-01T00:00:00Z", "2024-12-28T23:00:00Z"),
    "test": ("2025-01-01T00:00:00Z", "2025-12-28T23:00:00Z"),
}


def chronological_splits(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    stamps = pd.to_datetime(frame["timestamp_utc"], utc=True)
    result = {
        name: frame.loc[stamps.between(start, end), :].copy()
        for name, (start, end) in SPLIT_RANGES.items()
    }
    for prior, later in (("train", "validation"), ("validation", "test")):
        if (
            result[prior]["timestamp_utc"].max() + pd.Timedelta(hours=72)
            >= result[later]["timestamp_utc"].min()
        ):
            raise ValueError("Required 72-hour purge is violated.")
    return result
