"""One-time Day-3 finalization of validation-locked AQI models."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from src.models.contracts import SUPPORTED_HORIZONS
from src.models.explainability import explain_locked_model, persist_shap_artifacts
from src.models.finalization import (
    DATASET_PATH,
    build_metadata,
    create_run_id,
    diagnostics_dict,
    file_sha256,
    finalize_locked_horizon,
    git_identity,
    load_processed_dataset,
    persist_horizon_artifacts,
    reserve_run_directory,
    strict_json_dump,
    validate_locked_models,
    verify_reloaded_predictions,
)


def run_finalization(
    *, dataset_path: Path = DATASET_PATH, artifact_root: Path = Path("artifacts/ml")
) -> dict[str, object]:
    """Create one coherent audited run without tuning or model reselection."""

    validate_locked_models()
    frame = load_processed_dataset(dataset_path)
    checksum = file_sha256(dataset_path)
    git = git_identity()
    generated_at = datetime.now(UTC).replace(microsecond=0)
    run_id = create_run_id(generated_at=generated_at, short_sha=git["short_sha"])
    finalized = {
        horizon: finalize_locked_horizon(frame, horizon=horizon)
        for horizon in SUPPORTED_HORIZONS
    }
    explanations = {
        horizon: explain_locked_model(result) for horizon, result in finalized.items()
    }
    run_directory = reserve_run_directory(artifact_root, run_id)
    reload_verified: dict[str, bool] = {}
    artifact_paths: dict[str, str] = {}
    for horizon, result in finalized.items():
        metadata = build_metadata(
            result,
            run_id=run_id,
            generated_at=generated_at,
            git=git,
            dataset_path=dataset_path,
            dataset_checksum=checksum,
            shap_status="genuine_completed_additivity_verified",
        )
        model_directory = persist_horizon_artifacts(
            result, run_directory=run_directory, metadata=metadata
        )
        persist_shap_artifacts(explanations[horizon], model_directory=model_directory)
        reload_verified[horizon] = verify_reloaded_predictions(
            model_directory / "model.joblib", result
        )
        if not reload_verified[horizon]:
            raise RuntimeError(f"Reloaded {horizon} predictions differ.")
        artifact_paths[horizon] = model_directory.as_posix()

    summary: dict[str, object] = {
        "run_id": run_id,
        "dataset_sha256": checksum,
        "locked_before_test": True,
        "test_used_for_model_selection": False,
        "train_validation_refit_before_test": False,
        "alternate_models_evaluated_on_test": False,
        "artifacts": artifact_paths,
        "reload_verified": reload_verified,
        "horizons": {
            horizon: {
                "family": result.spec.family,
                "configuration": result.spec.configuration,
                "test_rows": len(result.test.source),
                "train_metrics": diagnostics_dict(result.train_diagnostics),
                "validation_metrics": diagnostics_dict(result.validation_diagnostics),
                "test_metrics": diagnostics_dict(result.test_diagnostics),
                "release_status": result.release_status,
                "release_reason": result.release_reason,
                "shap_explainer": explanations[horizon].explainer_family,
                "shap_sample_size": len(explanations[horizon].sample_positions),
                "shap_top_features": explanations[horizon]
                .global_importance.head(10)
                .to_dict(orient="records"),
            }
            for horizon, result in finalized.items()
        },
    }
    strict_json_dump(run_directory / "run_summary.json", summary)
    return summary


def main() -> None:
    """Run the authorized one-time local release finalization."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--artifact-root", type=Path, default=Path("artifacts/ml"))
    arguments = parser.parse_args()
    summary = run_finalization(
        dataset_path=arguments.dataset, artifact_root=arguments.artifact_root
    )
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
