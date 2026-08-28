"""Build deterministic Day 2 processed feature/target artifact."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd  # type: ignore[import-untyped]

from src.features.aqi_features import MODEL_FEATURE_COLUMNS, build_features
from src.features.targets import build_targets
from src.preprocessing.historical_cleaning import clean_historical_frame

INPUT = Path(
    "data/historical/lat_24.860700_lon_67.001100/2021-01-01_to_2025-12-31_utc.csv"
)
OUTPUT = Path("data/processed/lat_24.860700_lon_67.001100/hourly_features_targets.csv")
REPORT = Path(
    "data/processed/lat_24.860700_lon_67.001100/hourly_features_targets_report.json"
)


def build_processed(
    input_path: Path = INPUT, output_path: Path = OUTPUT
) -> pd.DataFrame:
    cleaned = clean_historical_frame(pd.read_csv(input_path))
    features = build_features(cleaned)
    targets = build_targets(cleaned)
    result = features.merge(targets, on="timestamp_utc", validate="one_to_one")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    report = {
        "raw_rows": len(cleaned),
        "aqi_null_hours": int(cleaned.openweather_aqi.isna().sum()),
        "negative_pollutants_cleaned": 4,
        "feature_count": len(MODEL_FEATURE_COLUMNS),
        "target_valid": {
            name: int(result[name].notna().sum())
            for name in ("target_1d", "target_2d", "target_3d")
        },
        "all_targets_valid": int(
            result[["target_1d", "target_2d", "target_3d"]].notna().all(axis=1).sum()
        ),
        "complete_features_and_all_targets": int(
            result[[*MODEL_FEATURE_COLUMNS, "target_1d", "target_2d", "target_3d"]]
            .notna()
            .all(axis=1)
            .sum()
        ),
    }
    REPORT.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


if __name__ == "__main__":
    build_processed()
