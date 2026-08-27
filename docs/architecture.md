# Pearls AQI Predictor — Architecture Specification v1.0

## Status and governing rule

This document is the frozen source of truth for the Pearls AQI Predictor.
Implementation must follow it unless a genuine technical blocker is documented
before an architecture change is made. The project is intentionally limited to
the services and components described here; it does not introduce unnecessary
infrastructure.

## Objective

Forecast AQI one, two, and three days ahead from AQI and weather information.
The system uses persistence, Ridge, and Random Forest models, selects a
separate production version for each horizon, and makes the selected models
available through FastAPI and Streamlit.

## Fixed technology choices

- Python and scikit-learn
- AQICN and/or OpenWeather as data providers
- Hopsworks Feature Store and Model Registry
- GitHub Actions for automation and CI
- FastAPI for serving and Streamlit for the dashboard
- SHAP for model explanation
- pytest, Ruff, and mypy for quality checks
- TensorFlow/Keras only if justified and time permits; it is not part of the
  required baseline implementation

## Forecasting contract and leakage rule

For an observation timestamp `T`:

```text
features(T) = information available at or before T
target_1d(T) = AQI(T + 1 day)
target_2d(T) = AQI(T + 2 days)
target_3d(T) = AQI(T + 3 days)
```

Future observations must never appear in features. Feature creation, joins,
imputation, rolling windows, and split boundaries must preserve this rule.

## End-to-end flow

```text
AQICN / OpenWeather
  → ingestion
  → raw data storage
  → cleaning and validation
  → leakage-safe features
  → Hopsworks Feature Store
  → training and evaluation
  → Hopsworks Model Registry
  → FastAPI
  → Streamlit
```

### Data ingestion and raw storage

`src/ingestion/` obtains AQI and weather observations from configured providers.
Credentials are read only from environment configuration. `src/storage/`
persists provider responses and normalized raw observations before downstream
transformation so ingestion is auditable and historical data can be rebuilt.

### Cleaning, validation, and backfill

`src/validation/` enforces schema, timestamp, range, completeness, and duplicate
checks before data enters the feature layer. Invalid records are not silently
used for training or serving. `pipelines/backfill_pipeline.py` replays the same
validation and feature contracts over historical raw data; it does not use
future observations to populate an earlier feature row.

### Feature engineering and feature store

`src/features/` produces timestamped, leakage-safe feature rows and the three
horizon targets. The feature pipeline writes validated feature rows to the
Hopsworks Feature Store, where training and serving use compatible feature
definitions. Feature metadata must identify location, timestamp, feature
version, and target-horizon semantics.

### Training, evaluation, and model selection

`pipelines/training_pipeline.py` trains all required combinations:

```text
Persistence × 1d, 2d, 3d
Ridge       × 1d, 2d, 3d
Random Forest × 1d, 2d, 3d
```

Chronological train, validation, and untouched test splits are mandatory; random
shuffling is prohibited. For each horizon, select the model with lowest
validation RMSE, using MAE and R² as supporting metrics. Evaluate only the
selected version once on the untouched test split. Register separate production
model versions for 1d, 2d, and 3d in Hopsworks Model Registry, including model,
feature, split, metric, and lineage metadata.

### Serving, dashboard, and explanations

`src/api/` loads approved horizon-specific registry versions and exposes
prediction-oriented FastAPI endpoints. It must construct inputs using only
features available at the request timestamp. `dashboard/app.py` presents the
API-backed forecast experience. `src/explainability/` creates SHAP explanations
for supported trained models; explanation data is not a training feature.

## Automation and MLOps

```text
Hourly: data-provider API → raw data → validation → features → Feature Store
Daily: Feature Store → training → evaluation → selection → Model Registry
CI: Git push / pull request → install dependencies → tests → pass/fail
```

GitHub Actions owns the hourly, daily, and CI scheduling responsibilities. The
feature and training workflows remain inactive until their corresponding
pipelines are implemented, avoiding automation that claims to perform work it
does not yet do.

## Repository boundaries

```text
src/
  config.py          environment loading and validation
  ingestion/         provider integration
  storage/           raw persistence contract
  validation/        data quality contract
  features/          leakage-safe transformations
  models/            persistence, Ridge, and Random Forest implementations
  registry/          Hopsworks Model Registry integration
  api/               FastAPI service
  explainability/    SHAP integration
pipelines/           feature, backfill, and training orchestration entry points
dashboard/           Streamlit entry point
tests/               unit, integration, and API tests
docs/                operational and model documentation
```

## Configuration and secret handling

`.env.example` names the required configuration keys. `src/config.py` supports
a local ignored `.env` file while allowing deployed environments and GitHub
Actions to supply secrets as environment variables. Process environment values
take precedence over `.env`. Secrets, tokens, and provider credentials are
never committed; CI receives them through GitHub Secrets.

## Quality gate

Before handoff, run:

```bash
python -m compileall src pipelines dashboard
pytest
ruff check .
ruff format --check .
mypy src
git diff --check
```
