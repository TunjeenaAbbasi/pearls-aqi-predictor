# Pearls AQI Predictor — Frozen 5-Day Execution Plan

## Purpose and operating rule

This plan implements the frozen architecture in `docs/architecture.md` over
five days. Do not redesign the architecture unless a genuine technical blocker
is documented before the change. Preserve working components, never commit
secrets, and prioritize the required end-to-end path over optional work.

## Day 1 — Foundation & architecture

**Scope:** Repository foundation, contracts, configuration, documentation, and
quality tooling only. No ingestion, backfill, feature engineering, training,
registry use, real predictions, SHAP, alerts, or deployment implementation.

**Deliverables:**

- Repository package boundaries, pipeline entry points, test layout, and docs.
- `.env.example`, safe `.gitignore`, standard-library configuration loading,
  and focused configuration tests.
- Frozen architecture specification and this execution plan.
- Dependency configuration, GitHub Actions CI, and baseline quality checks.

### Day 1 exit checklist

- [x] Repository structure works.
- [x] Environment works.
- [x] Dependencies install and `pip check` passes.
- [x] Configuration loads safely from environment and optional local `.env`.
- [x] Secrets are not committed.
- [x] Basic tests pass.
- [x] `AGENTS.md` exists.
- [x] README skeleton exists.
- [x] Architecture specification is saved and frozen.

### Day 1 Git checkpoint

Before committing, run:

```bash
python -m compileall src pipelines dashboard
pytest
ruff check .
ruff format --check .
mypy src
git diff --check
git status --short --branch
```

Checkpoint contents are the Day 1 scaffold, configuration, documentation,
tests, dependency files, and CI workflows. Do not include `.env`, API keys, or
other credentials. Commit only after the exit checklist passes and the changes
are reviewed.

## Day 2 — Data ingestion & raw-data storage

**Scope:** Implement provider clients in `src/ingestion/` and auditable raw
storage in `src/storage/`.

- Read AQICN and/or OpenWeather credentials only through validated settings.
- Fetch timestamped AQI and weather observations with explicit provider,
  location, request-time, and source-time metadata.
- Persist raw provider responses and normalized raw records before downstream
  transformations.
- Add unit and integration tests using mocked provider responses; never call
  external services from unit tests.
- Document raw-data fields and operational failure behaviour in the data
  dictionary.

**Exit condition:** A repeatable, secret-safe ingestion path writes auditable
raw records and has passing tests.

## Day 3 — Cleaning, validation, backfill & leakage-safe feature engineering

**Scope:** Implement validation, historical backfill, and feature creation.

- Validate schema, timestamps, ranges, completeness, and duplicates before
  records enter the feature layer.
- Implement `backfill_pipeline.py` using the same validation contract as live
  data.
- Create timestamped features using information available at or before `T`.
- Create `target_1d = AQI(T+1)`, `target_2d = AQI(T+2)`, and
  `target_3d = AQI(T+3)` without future values entering features.
- Add leakage-focused tests and update the data dictionary with every feature
  and target definition.

**Exit condition:** Historical and incremental paths produce validated,
leakage-safe feature rows with tested horizon targets.

## Day 4 — Forecasting models, Hopsworks/feature store & model registry

**Scope:** Deliver the training path from Feature Store to Model Registry.

- Write validated features to Hopsworks Feature Store and retrieve the
  training dataset through the compatible feature definition.
- Use chronological train/validation/test splits only; never randomly shuffle
  time-series data.
- Train Persistence, Ridge, and Random Forest models for each of the 1d, 2d,
  and 3d horizons.
- Select a separate production candidate for each horizon by lowest validation
  RMSE, with MAE and R² as supporting metrics.
- Evaluate each selected model once on its untouched test split and register
  separate horizon-specific production versions with lineage and metrics.

**Exit condition:** Reproducible training registers the selected 1d, 2d, and
3d production models in Hopsworks with recorded evaluation results.

## Day 5 — API, Streamlit dashboard, CI/CD, end-to-end validation & final demo

**Scope:** Complete serving, user interface, automation, explanation, and
demonstration of the required end-to-end path.

- Implement FastAPI prediction endpoints backed by approved registry versions.
- Implement the Streamlit dashboard using the API rather than duplicating
  model-serving logic.
- Add SHAP explanations for supported selected models without using explanation
  output as a training feature.
- Enable the intended GitHub Actions automation: hourly ingestion-to-feature
  updates, daily training/evaluation/selection/registry flow, and CI on push
  and pull request.
- Run end-to-end tests covering raw data through prediction; verify secrets
  remain external and document the final demo and operations steps.

**Exit condition:** The project demonstrates an auditable, leakage-safe AQI
forecast flow from provider data through registered horizon-specific models,
API, dashboard, and CI quality gates.

## Cross-day quality requirements

Run the relevant checks after each change and before every checkpoint:

```bash
python -m compileall src pipelines dashboard
pytest
ruff check .
ruff format --check .
mypy src
git diff --check
```

Use local environment variables or an ignored `.env` file for development, and
GitHub Secrets for CI. Never place credentials in source code, documentation,
tests, or commits.
