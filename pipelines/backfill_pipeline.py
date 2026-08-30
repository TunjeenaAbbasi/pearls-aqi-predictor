"""Day-3 historical acquisition-to-feature orchestration."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from src.ingestion.historical import HistoricalBackfillResult, HistoricalSourceBackfill
from src.ingestion.models import Location
from src.ingestion.open_meteo import OpenMeteoHistoricalClient
from src.ingestion.openweather import OpenWeatherClient
from src.preprocessing.prepare_historical import OUTPUT, REPORT, build_processed
from src.storage.raw_storage import RawStorage


@dataclass(frozen=True)
class BackfillPipelineResult:
    """Paths and counts produced by one complete Day-3 backfill run."""

    source: HistoricalBackfillResult
    processed_path: Path
    report_path: Path
    processed_rows: int


def run_backfill_pipeline(
    service: HistoricalSourceBackfill,
    location: Location,
    start_date: date,
    end_date: date,
    *,
    processed_path: Path = OUTPUT,
    report_path: Path = REPORT,
) -> BackfillPipelineResult:
    """Acquire auditable sources, then reuse the approved Day-3 transformations."""

    source = service.run(location, start_date, end_date)
    processed = build_processed(source.output_path, processed_path, report_path)
    return BackfillPipelineResult(
        source=source,
        processed_path=processed_path,
        report_path=report_path,
        processed_rows=len(processed),
    )


def main() -> None:
    """Run an explicitly requested live backfill; importing never performs I/O."""

    parser = argparse.ArgumentParser(description="Run the complete Day-3 backfill.")
    parser.add_argument("--start-date", type=date.fromisoformat, required=True)
    parser.add_argument("--end-date", type=date.fromisoformat, required=True)
    parser.add_argument("--latitude", type=float, default=24.8607)
    parser.add_argument("--longitude", type=float, default=67.0011)
    parser.add_argument("--processed-path", type=Path, default=OUTPUT)
    parser.add_argument("--report-path", type=Path, default=REPORT)
    arguments = parser.parse_args()

    location = Location(arguments.latitude, arguments.longitude)
    service = HistoricalSourceBackfill(
        OpenWeatherClient.from_environment(),
        OpenMeteoHistoricalClient(),
        RawStorage(Path("data/raw/openweather")),
        RawStorage(Path("data/raw/open_meteo")),
    )
    result = run_backfill_pipeline(
        service,
        location,
        arguments.start_date,
        arguments.end_date,
        processed_path=arguments.processed_path,
        report_path=arguments.report_path,
    )
    print(
        json.dumps(
            {
                "location_id": location.location_id,
                "source_rows": result.source.merged_row_count,
                "processed_rows": result.processed_rows,
                "processed_path": str(result.processed_path),
                "report_path": str(result.report_path),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
