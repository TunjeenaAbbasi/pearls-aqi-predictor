"""Build the deterministic Day-3 processed feature/target artifact."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd  # type: ignore[import-untyped]

from src.features.aqi_features import (
    MODEL_FEATURE_COLUMNS,
    build_features,
    validate_feature_schema,
)
from src.features.targets import TARGET_COLUMNS, build_targets
from src.preprocessing.historical_cleaning import (
    POLLUTANT_COLUMNS,
    clean_historical_frame,
)

INPUT = Path(
    "data/historical/lat_24.860700_lon_67.001100/2021-01-01_to_2025-12-31_utc.csv"
)
OUTPUT = Path("data/processed/lat_24.860700_lon_67.001100/hourly_features_targets.csv")
REPORT = Path(
    "data/processed/lat_24.860700_lon_67.001100/hourly_features_targets_report.json"
)


def build_processed(
    input_path: Path = INPUT,
    output_path: Path = OUTPUT,
    report_path: Path = REPORT,
) -> pd.DataFrame:
    """Build the deterministic Day-3 historical feature/target artifact."""

    source = pd.read_csv(input_path)
    cleaned = clean_historical_frame(source)
    negative_pollutants_cleaned = int(
        source.loc[:, POLLUTANT_COLUMNS].lt(0).sum().sum()
    )
    features = build_features(cleaned)
    targets = build_targets(cleaned)
    result = features.merge(targets, on="timestamp_utc", validate="one_to_one")
    validate_feature_schema(result, trailing_columns=TARGET_COLUMNS)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    report = {
        "raw_rows": len(cleaned),
        "aqi_null_hours": int(cleaned.openweather_aqi.isna().sum()),
        "negative_pollutants_cleaned": negative_pollutants_cleaned,
        "feature_count": len(MODEL_FEATURE_COLUMNS),
        "target_valid": {
            name: int(result[name].notna().sum()) for name in TARGET_COLUMNS
        },
        "all_targets_valid": int(
            result[list(TARGET_COLUMNS)].notna().all(axis=1).sum()
        ),
        "complete_features_and_all_targets": int(
            result[[*MODEL_FEATURE_COLUMNS, *TARGET_COLUMNS]].notna().all(axis=1).sum()
        ),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


if __name__ == "__main__":
    build_processed()
