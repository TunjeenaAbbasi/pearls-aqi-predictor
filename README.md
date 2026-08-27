# Pearls AQI Predictor

Forecasts air-quality index (AQI) one, two, and three days ahead using
leakage-safe, chronologically split data.

## Status

Day 1 repository scaffold. Application functionality has not yet been
implemented.

## Architecture

`AQICN / OpenWeather → ingestion → raw storage → validation → features →
Hopsworks Feature Store → training → evaluation → Hopsworks Model Registry →
FastAPI → Streamlit`

The forecasting contract is fixed: features at timestamp `T` may use only
information available at or before `T`; targets are `AQI(T+1)`, `AQI(T+2)`, and
`AQI(T+3)`.

## Local setup

1. Create and activate a Python 3.11+ virtual environment.
2. Copy `.env.example` to `.env` and provide only the credentials needed for
   the component being run.
3. Install dependencies: `pip install -r requirements.txt`
4. Run checks: `pytest`, `ruff check .`, `ruff format --check .`, and `mypy src`.

Planned entry points:

```bash
uvicorn src.api.main:app --reload
streamlit run dashboard/app.py
```

Never commit secrets or provider credentials.
