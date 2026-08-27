# Repository guidance

## Architecture contract

The project architecture specification is the frozen source of truth. Do not
redesign it unless a genuine technical blocker is identified and documented.

- Use Python, scikit-learn, Hopsworks, GitHub Actions, FastAPI, Streamlit, and
  SHAP as specified.
- Implement persistence, Ridge, and Random Forest separately for the 1d, 2d,
  and 3d forecast horizons.
- Use chronological train/validation/test splits only; never randomly shuffle
  time-series data.
- Features for timestamp `T` must contain only information available at or
  before `T`. Targets are future AQI observations.
- Select production models by validation RMSE, with MAE and R² as supporting
  metrics, then evaluate the selected model once on untouched test data.

## Safety and scope

- Preserve existing working components and avoid unrelated rewrites.
- Never commit secrets. Use environment variables locally and GitHub Secrets in
  CI.
- Keep Day 1 limited to project structure, contracts, configuration, and
  tooling; do not add application functionality before its planned phase.

## Quality checks

Run the relevant checks before handoff:

```bash
python -m compileall src pipelines dashboard
pytest
ruff check .
ruff format --check .
mypy src
```
