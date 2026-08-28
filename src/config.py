"""Configuration loading and validation for the Pearls AQI Predictor.

The module deliberately uses only the Python standard library. A local
``.env`` file is a development convenience; process environment variables
always take precedence and remain the production configuration mechanism.
"""

from __future__ import annotations

import os
from collections.abc import MutableMapping
from dataclasses import dataclass
from pathlib import Path

REQUIRED_ENV_VARS = (
    "AQICN_API_KEY",
    "OPENWEATHER_API_KEY",
    "HOPSWORKS_API_KEY",
    "HOPSWORKS_PROJECT",
    "HOPSWORKS_HOST",
    "APP_ENV",
    "LOG_LEVEL",
)
VALID_APP_ENVS = frozenset({"development", "test", "production"})
VALID_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})


class ConfigurationError(ValueError):
    """Raised when required application configuration is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    """Validated settings required by the approved project architecture."""

    aqicn_api_key: str
    openweather_api_key: str
    hopsworks_api_key: str
    hopsworks_project: str
    hopsworks_host: str
    app_env: str
    log_level: str


def load_dotenv(
    dotenv_path: Path = Path(".env"),
    environ: MutableMapping[str, str] | None = None,
) -> None:
    """Load simple ``KEY=VALUE`` entries without replacing existing values.

    This intentionally supports only the subset needed by this project and
    does not evaluate shell expressions or interpolate values.
    """

    if not dotenv_path.is_file():
        return

    target = os.environ if environ is None else environ
    for line_number, raw_line in enumerate(
        dotenv_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            message = f"Invalid .env entry at line {line_number}: expected KEY=VALUE."
            raise ConfigurationError(message)

        key, value = line.split("=", maxsplit=1)
        key = key.strip()
        value = _unquote(value.strip())
        if not key:
            message = f"Invalid .env entry at line {line_number}: key is empty."
            raise ConfigurationError(message)
        target.setdefault(key, value)


def load_settings(
    dotenv_path: Path = Path(".env"),
    environ: MutableMapping[str, str] | None = None,
) -> Settings:
    """Load and validate all configuration named in ``.env.example``."""

    target = os.environ if environ is None else environ
    load_dotenv(dotenv_path, target)

    values = {name: target.get(name, "").strip() for name in REQUIRED_ENV_VARS}
    missing = [name for name, value in values.items() if not value]
    if missing:
        message = f"Missing required configuration: {', '.join(missing)}."
        raise ConfigurationError(message)

    app_env = values["APP_ENV"].lower()
    if app_env not in VALID_APP_ENVS:
        message = "APP_ENV must be one of: development, test, production."
        raise ConfigurationError(message)

    log_level = values["LOG_LEVEL"].upper()
    if log_level not in VALID_LOG_LEVELS:
        message = "LOG_LEVEL must be a standard Python logging level."
        raise ConfigurationError(message)

    return Settings(
        aqicn_api_key=values["AQICN_API_KEY"],
        openweather_api_key=values["OPENWEATHER_API_KEY"],
        hopsworks_api_key=values["HOPSWORKS_API_KEY"],
        hopsworks_project=values["HOPSWORKS_PROJECT"],
        hopsworks_host=values["HOPSWORKS_HOST"],
        app_env=app_env,
        log_level=log_level,
    )


def load_openweather_api_key(
    dotenv_path: Path = Path(".env"),
    environ: MutableMapping[str, str] | None = None,
) -> str:
    """Return the credential needed for OpenWeather ingestion only.

    Day 2 ingestion must not require credentials for later-day Hopsworks work.
    """

    target = os.environ if environ is None else environ
    load_dotenv(dotenv_path, target)
    api_key = target.get("OPENWEATHER_API_KEY", "").strip()
    if not api_key:
        raise ConfigurationError("OPENWEATHER_API_KEY is required for ingestion.")
    return api_key


def _unquote(value: str) -> str:
    """Remove one matching pair of single or double quotes from a value."""

    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value
