# Pearls AQI Predictor — Implementation Handoff

## 1. Purpose of this handoff

This is the permanent implementation-side continuation checkpoint for future Codex sessions and developers.

## 2. Current repository state

- Repository: `C:\Users\hp\OneDrive\Desktop\10 pearls\pearls-aqi-predictor`
- Branch/upstream: `main` tracking `origin/main`; Day-3 ML + SHAP changes are
  intentionally uncommitted for review.
- Checkpoint starting HEAD: `f8d0c39 day-3-ml: add random forest validation comparison`.
- Relevant ML history: `aa93962`, `17cdf15`, `d66d85a`, `a485681`.
- Local work used CPython 3.13.5. Metadata supports >=3.11; CI uses 3.13.

## 3. Frozen architecture constraints

`docs/architecture.md` is frozen. Preserve Python, scikit-learn, Hopsworks, GitHub Actions, FastAPI, Streamlit, and SHAP. Features at T use only data at/before T; targets are T+1d/T+2d/T+3d. Future models are Persistence, Ridge, and Random Forest per horizon, with chronological splits only.

## 4. Current pipeline state

`src/config.py` safely loads environment configuration. `src/ingestion/` provides OpenWeather current/historical AQI and Open-Meteo historical weather. `src/storage/raw_storage.py` provides append-only JSONL, canonical SHA-256, duplicate/revision and validation records. `src/ingestion/historical.py` acquires historical data, outer-merges hourly sources, and writes a quality report. `src/preprocessing/` cleans/builds processed data. `src/features/` builds features, targets, and splits. The backfill and incremental feature entry points reuse these contracts and enforce the ordered feature schema. Persistence, Ridge, Random Forest, validation comparison, locked-model finalization, local artifacts, and SHAP are implemented. Hopsworks, registry, prediction API, dashboard, and production scheduling are not implemented.

## 5. Data provider implementation

OpenWeather provides current AQI/weather and historical air pollution. AQI is `openweather_1_5`, never 0–500 or rescaled. Open-Meteo provides historical hourly GMT weather for audit only. Requests use 10-second timeout, at most two transient retries, and secret-safe logs. Historical responses are archived before parsing; rejections link to raw payload hash.

## 6. Historical data contract

Karachi location ID: `lat_24.860700_lon_67.001100`; hourly UTC range 2021-01-01 through 2025-12-31. Outer merge preserves all source timestamps and leaves unavailable values null.

## 7. Data quality rules

Timestamps are UTC-aware, sorted, unique, and hourly. Populated AQI must be integer 1–5. Invalid provider AQI remains raw and is rejected, never rounded/clamped. Provider omissions remain null. Negative pollutants become null per cell; positive extremes remain. No AQI/weather interpolation, fill, or learned imputation exists.

## 8. Exact feature contract

`MODEL_FEATURE_COLUMNS` in `src/features/aqi_features.py` is ordered with exactly 56 model features: 9 current AQI/pollutants; AQI lags 1/24/48/72/168h; 24/72h lags for eight pollutants; complete current-inclusive AQI 24/72/168h mean/std/min/max; complete PM2.5/PM10 24/72h mean/std; and hour/day-of-week/day-of-year sin/cos. Weather, hashes, scale/provider metadata, coordinates, location ID, targets, future data, and trend/index fields are excluded.

## 9. Target contract

`src/features/targets.py` uses exact UTC-key lookup rather than positional shift: 1d/2d/3d equal AQI at T+24/T+48/T+72h. Missing key or null future AQI makes target null.

## 10. Temporal split contract

`SPLIT_RANGES`: train `2021-01-01T00:00Z`–`2023-12-28T23:00Z`; validation `2024-01-01T00:00Z`–`2024-12-28T23:00Z`; test `2025-01-01T00:00Z`–`2025-12-28T23:00Z`. Dec 29–31 is the 72-hour purge before validation/test. The helper does not drop incomplete rows; future learned transforms fit train only.

## 11. Important file map

| File | Responsibility | Important notes |
| --- | --- | --- |
| `AGENTS.md` | Repository rules | Read first. |
| `docs/architecture.md` | Frozen architecture | No casual redesign. |
| `PEARLS_AQI_5_DAY_EXECUTION_PLAN.md` | Master plan | See discrepancy below. |
| `src/config.py` | Safe config | Never expose values. |
| `src/ingestion/openweather.py` | Provider HTTP/parser | Strict AQI semantics. |
| `src/ingestion/open_meteo.py` | Historical weather | GMT source. |
| `src/ingestion/historical.py` | Acquisition/merge/report | No training. |
| `src/storage/raw_storage.py` | Raw audit storage | SHA-256 lineage. |
| `src/preprocessing/*.py` | Cleaning/processed data | No imputation. |
| `src/features/*.py` | Features/targets/splits | Exact contracts above. |
| `.github/workflows/ci.yml` | CI | Python 3.13. |

## 12. Test coverage

`tests/unit/` covers configuration, mocked providers, storage, and historical
rejections. `tests/features/` and `tests/integration/` cover leakage-safe data,
targets, splits, pipelines, and training/inference schema compatibility.
`tests/models/` covers contracts, metrics, Persistence, Ridge, Random Forest,
validation-only comparison, locked finalization/artifacts, and genuine SHAP.
The complete post-checkpoint suite has 147 passing tests.

## 13. Quality gates

Run: `python -m compileall src pipelines dashboard`; `python -m pytest`; `ruff check .`; `ruff format --check .`; `mypy src`; `python -m pip check`; `git diff --check`. CI runs equivalent compile, `python -m pytest`, Ruff, format, and mypy commands on push/PR.

## 14. CI history / compatibility notes

`b849d69` sets CI Python 3.13; `3e6b18d` uses `python -m pytest`. Hopsworks is constrained to `>=5.0.6,<5.1`.

## 15. Generated / ignored data artifacts

`data/raw/`, `data/historical/`, and `data/processed/` are ignored and must not be committed. They contain OpenWeather/Open-Meteo JSONL batches/validation records, historical merged CSV/report, and processed CSV/report.

## 16. Secrets / configuration

Names only: `AQICN_API_KEY`, `OPENWEATHER_API_KEY`, `HOPSWORKS_API_KEY`, `HOPSWORKS_PROJECT`, `HOPSWORKS_HOST`, `APP_ENV`, `LOG_LEVEL`. Use ignored `.env` locally or GitHub Secrets; never print/commit values.

## 17. Things future Codex must not do

Do not redesign frozen architecture, rescale OpenWeather AQI, randomly split time data, leak future observations, silently impute, treat omissions as zero, commit generated/raw data or secrets, or overwrite raw audit history.

## 18. Deferred work

Completed: configuration, ingestion/raw storage, historical acquisition,
cleaning, features, exact targets, temporal splits, thin backfill/incremental
pipelines, Persistence/Ridge/Random Forest evaluation, validation-only model
selection, one-time locked-model TEST evaluation, local artifacts, and SHAP.
Deferred: Hopsworks Feature Store/Registry and promotion, serving, Streamlit,
production scheduling, and end-to-end serving.

## 19. Exact resume point

Do not repeat backfill, regenerate ignored data, rerun candidate tuning on TEST,
or rerun the one-time final evaluation. After the Day-3 ML + SHAP diff is
reviewed and committed, the next boundary is Day 4 Hopsworks Feature
Store/Model Registry integration and promotion. `feature_pipeline.yml` remains
manually triggered because production scheduling is intentionally deferred.

## 20. Future Codex startup checklist

Confirm repository/branch/upstream and Git status; read `AGENTS.md`, architecture, execution plan, and this handoff; inspect recent commits/drift; run quality gates; only then implement the requested milestone.

## 21. Compact resume prompt

> Read `docs/CODEX_IMPLEMENTATION_HANDOFF.md`, inspect current repository and Git state, preserve frozen architecture, do not redo completed work, verify drift using quality gates, and implement only the requested next milestone. Never expose secrets, leak future data, randomly split time series, or silently impute provider data.

## 22. Day-3 ML + SHAP release evidence

Run `20260831T103710Z_f8d0c39` locked 1d RF-C, 2d Ridge alpha 100,
and 3d RF-C before the first TEST access. Pipelines were fit on TRAIN only;
there was no TRAIN+VALIDATION refit and TEST did not alter selection. Test RMSE
was 0.766537 (1d), 0.912804 (2d), and 1.027862 (3d), with 8,446 rows per
horizon. The RF horizons retain generalization warnings, especially 3d.
Tree/Linear/Tree SHAP explanations passed additivity on deterministic 256-row
samples. Complete local artifacts are Git-ignored under
`artifacts/ml/<run_id>/<horizon>/<family>/`; `docs/model_card.md` holds complete
metrics, hashes, limitations, and release assessments. TensorFlow is deferred.
