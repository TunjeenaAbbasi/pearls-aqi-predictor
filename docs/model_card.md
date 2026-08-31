# Pearls AQI Predictor — Day-3 ML Model Card

## Purpose and status

The release models forecast provider-native OpenWeather AQI for the configured
Karachi location (`24.860700, 67.001100`) at 1-day, 2-day, and 3-day horizons.
They are Day-3 release models, not deployed or registry-promoted production
models. Day 4 owns Hopsworks registration, serving, and deployment.

Run `20260831T103710Z_f8d0c39` completed the one-time untouched-test evaluation
and genuine SHAP explanations. The locked identities were selected using
validation only and did not change after test access.

## Forecast and feature contract

For prediction timestamp `T`, features contain only information available at or
before `T`. Targets use exact UTC timestamp lookup:

- `target_1d = AQI(T + 24h)`
- `target_2d = AQI(T + 48h)`
- `target_3d = AQI(T + 72h)`

The ordered schema has exactly 56 features: current OpenWeather AQI and eight
pollutants; AQI and pollutant lags; complete-window AQI and PM rolling
statistics; and cyclical hour/day/year terms. Weather, timestamps, coordinates,
targets, split labels, and SHAP outputs are excluded from model inputs.

- Feature-schema SHA-256: `662989cb966968644845645ed55b57862081f87404a607ad817e2142e6c6e136`
- Dataset SHA-256: `e9282c3ccee4f66f6e6161369f0020776d333d56f755b669ffe96126a8a73392`
- Source: `data/processed/lat_24.860700_lon_67.001100/hourly_features_targets.csv`

## Data and temporal evaluation

The processed data covers 2021–2025 and derives AQI/pollutants from
OpenWeather. Provider omissions remain missing at the source/cleaning layer.
Open-Meteo historical weather is retained for audit where available, but
historical weather has a semantic-equivalence limitation and weather is not in
the frozen production feature schema.

| Cohort | UTC range |
| --- | --- |
| Train | 2021-01-01 00:00 through 2023-12-28 23:00 |
| Purge 1 | 2023-12-29 00:00 through 2023-12-31 23:00 |
| Validation | 2024-01-01 00:00 through 2024-12-28 23:00 |
| Purge 2 | 2024-12-29 00:00 through 2024-12-31 23:00 |
| Test | 2025-01-01 00:00 through 2025-12-28 23:00 |

Each learned-model cohort excludes only rows missing its target. Feature nulls
remain eligible and are transformed by a median imputer fitted on TRAIN only.
Targets are never imputed. No model was refit on TRAIN+VALIDATION before test.

## Baseline, candidates, and locked models

Persistence predicts current `AQI(T)` for every horizon and was evaluated on a
separately labeled common validation cohort requiring both current AQI and the
target. Learned-model selection used the full target-present validation cohort.
The reviewed candidates were Ridge and Random Forest; validation RMSE was the
primary numeric metric, with MAE, R², stability, simplicity, inference cost,
and maintainability included in senior review.

| Horizon | Day-3 release identity | Configuration |
| --- | --- | --- |
| 1d | Random Forest RF-C | 300 trees, depth 10, leaf 5, `sqrt`, seed 42, one job |
| 2d | Ridge | alpha 100, LSQR, TRAIN median imputer and standard scaler |
| 3d | Random Forest RF-C | 300 trees, depth 10, leaf 5, `sqrt`, seed 42, one job |

TensorFlow is **deferred**. Ridge and Random Forest already provide validated,
reproducible classical models. Adding a neural tuning family now would increase
governance, reproducibility, and deployment burden without evidence that it is
needed. TensorFlow may be evaluated in a future modeling iteration if evidence
warrants it; it is not permanently rejected.

## Validation and untouched-test results

Metrics are on the native OpenWeather AQI 1–5 scale; AQI is not rescaled.

| Horizon | Family | Validation rows | Validation RMSE | Validation MAE | Validation R² | Test rows | Test RMSE | Test MAE | Test R² |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1d | RF-C | 8,568 | 0.767118 | 0.570649 | 0.488143 | 8,446 | 0.766537 | 0.599179 | 0.522889 |
| 2d | Ridge α=100 | 8,568 | 0.859285 | 0.651678 | 0.357516 | 8,446 | 0.912804 | 0.722329 | 0.320534 |
| 3d | RF-C | 8,568 | 0.906937 | 0.705899 | 0.284282 | 8,446 | 1.027862 | 0.823999 | 0.134251 |

Residual convention is `actual_target - prediction`.

| Horizon | Train RMSE | Validation→test RMSE change | Relative change | Test bias | Test P95 absolute error | Test max absolute error | Release status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1d | 0.414570 | -0.000581 | -0.08% | -0.199381 | 1.541131 | 3.396207 | PASS_WITH_WARNING |
| 2d | 0.715904 | +0.053519 | +6.23% | -0.225821 | 1.772498 | 3.512928 | PASS |
| 3d | 0.446320 | +0.120925 | +13.33% | -0.195920 | 2.045908 | 3.060751 | PASS_WITH_WARNING |

The RF models retain the validation-review generalization warning because their
TRAIN-to-validation gaps are materially larger than Ridge. The 1d test RMSE is
essentially unchanged from validation. The 3d test degradation, lower R², and
September instability reinforce the known warning; they did not trigger test-
driven model switching. Monthly test RMSE ranges were 0.465–1.001 (1d),
0.614–1.183 (2d), and 0.663–1.546 (3d). Quarterly ranges were 0.624–0.855,
0.733–1.002, and 0.926–1.073 respectively.

## SHAP explanations

Genuine SHAP 0.52 explanations use the already-fitted TRAIN preprocessing:

- 1d RF-C: `TreeExplainer`; leading global features were current AQI,
  `aqi_lag_1h`, and `aqi_roll_mean_24`.
- 2d Ridge: `LinearExplainer` with deterministic TRAIN-only background; leading
  features were `aqi_roll_mean_24`, current AQI, and `aqi_roll_min_24`.
- 3d RF-C: `TreeExplainer`; leading features were `aqi_roll_mean_72`,
  `aqi_roll_mean_24`, and current AQI.

Each explainer uses 256 evenly spaced chronological TEST rows, preserves all 56
original feature names, and passes additivity against stored predictions.
First/median/last local explanations and ranked global importance are persisted.
SHAP describes model behavior, not causality, and is never a training feature.

## Reproducibility and artifacts

The seed is 42. Each horizon directory contains the complete fitted sklearn
Pipeline (`model.joblib`), strict metadata, validation/test metrics, timestamped
test predictions, selection review, and SHAP CSV/JSON outputs. Reloaded models
reproduced the original predictions exactly. Runtime artifacts are local and
Git-ignored under `artifacts/ml/<run_id>/<horizon>/<family>/`.

## Limitations

- OpenWeather AQI is provider-native 1–5, not a 0–500 AQI index; it is not
  rescaled.
- Provider omissions remain missing at the source layer; model-stage imputation
  does not rewrite cleaned data.
- Historical weather is not semantically equivalent across providers and the
  production model currently excludes weather.
- Training and evaluation cover the configured Karachi location only.
- Future distribution drift and provider behavior changes are possible.
- The forecast is not a medical or public-safety guarantee.
- SHAP values explain the fitted model, not real-world causality.
