"""Scaffold-level checks that require no external services."""

from pathlib import Path


def test_required_source_boundaries_exist() -> None:
    root = Path(__file__).resolve().parents[1]
    required_paths = (
        "src/ingestion",
        "src/storage",
        "src/validation",
        "src/features",
        "src/models",
        "src/registry",
        "src/api/main.py",
        "src/explainability",
        "pipelines/feature_pipeline.py",
        "pipelines/backfill_pipeline.py",
        "pipelines/training_pipeline.py",
        "dashboard/app.py",
    )

    assert all((root / path).exists() for path in required_paths)
