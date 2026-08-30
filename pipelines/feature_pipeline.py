"""Day-3 incremental feature-row orchestration."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd  # type: ignore[import-untyped]

from src.features.aqi_features import build_features, validate_feature_schema
from src.features.targets import TARGET_COLUMNS, build_targets
from src.preprocessing.historical_cleaning import clean_historical_frame

MAX_HISTORY_HOURS = 168


def build_incremental_feature_row(
    observations: pd.DataFrame,
    timestamp_utc: str,
    *,
    include_targets: bool = False,
) -> pd.DataFrame:
    """Build one feature row from validated history ending at ``timestamp_utc``.

    Retrospective callers may request targets when the supplied observation frame
    contains the corresponding exact future timestamps. Future observations are
    never passed to feature construction.
    """

    prediction_time = _exact_utc_hour(timestamp_utc)
    cleaned = clean_historical_frame(observations)
    locations = cleaned["location_id"].drop_duplicates()
    if len(locations) != 1:
        raise ValueError("Incremental feature context must contain one location.")

    history_start = prediction_time - pd.Timedelta(hours=MAX_HISTORY_HOURS)
    context = cleaned.loc[
        cleaned["timestamp_utc"].between(history_start, prediction_time), :
    ].copy()
    expected_rows = MAX_HISTORY_HOURS + 1
    if (
        len(context) != expected_rows
        or context["timestamp_utc"].iloc[0] != history_start
        or context["timestamp_utc"].iloc[-1] != prediction_time
    ):
        raise ValueError(
            "Incremental features require continuous validated history from "
            "T-168h through T."
        )

    feature_row = build_features(context).tail(1).reset_index(drop=True)
    if include_targets:
        targets = build_targets(cleaned)
        target_row = targets.loc[targets["timestamp_utc"].eq(prediction_time), :]
        feature_row = feature_row.merge(
            target_row, on="timestamp_utc", how="left", validate="one_to_one"
        )
        validate_feature_schema(feature_row, trailing_columns=TARGET_COLUMNS)
    else:
        validate_feature_schema(feature_row)
    return feature_row


def run_incremental_feature_pipeline(
    input_path: Path,
    output_path: Path,
    timestamp_utc: str,
    *,
    include_targets: bool = False,
) -> pd.DataFrame:
    """Read validated source-aligned observations and persist one compatible row."""

    result = build_incremental_feature_row(
        pd.read_csv(input_path), timestamp_utc, include_targets=include_targets
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return result


def _exact_utc_hour(value: str) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        raise ValueError("Incremental feature timestamp must be timezone-aware.")
    timestamp = timestamp.tz_convert("UTC")
    if timestamp != timestamp.floor("h"):
        raise ValueError("Incremental feature timestamp must be an exact UTC hour.")
    return timestamp


def main() -> None:
    """Run the local incremental transformation without contacting providers."""

    parser = argparse.ArgumentParser(description="Build one Day-3 feature row.")
    parser.add_argument("--input-path", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--timestamp-utc", required=True)
    parser.add_argument("--include-targets", action="store_true")
    arguments = parser.parse_args()
    run_incremental_feature_pipeline(
        arguments.input_path,
        arguments.output_path,
        arguments.timestamp_utc,
        include_targets=arguments.include_targets,
    )


if __name__ == "__main__":
    main()
