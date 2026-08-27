"""Focused tests for configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config import ConfigurationError, load_settings


def _complete_environment() -> dict[str, str]:
    return {
        "AQICN_API_KEY": "aqicn-test-key",
        "OPENWEATHER_API_KEY": "openweather-test-key",
        "HOPSWORKS_API_KEY": "hopsworks-test-key",
        "HOPSWORKS_PROJECT": "pearls",
        "HOPSWORKS_HOST": "https://example.hopsworks.ai",
        "APP_ENV": "test",
        "LOG_LEVEL": "INFO",
    }


def test_load_settings_reads_local_dotenv(tmp_path: Path) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "\n".join(f"{key}={value}" for key, value in _complete_environment().items()),
        encoding="utf-8",
    )

    settings = load_settings(dotenv, environ={})

    assert settings.app_env == "test"
    assert settings.log_level == "INFO"
    assert settings.hopsworks_project == "pearls"


def test_process_environment_takes_precedence_over_dotenv(tmp_path: Path) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text("APP_ENV=production\n", encoding="utf-8")
    environment = _complete_environment()
    environment["APP_ENV"] = "test"

    settings = load_settings(dotenv, environ=environment)

    assert settings.app_env == "test"


def test_load_settings_rejects_missing_values(tmp_path: Path) -> None:
    environment = _complete_environment()
    del environment["HOPSWORKS_API_KEY"]

    with pytest.raises(ConfigurationError, match="HOPSWORKS_API_KEY"):
        load_settings(tmp_path / ".env", environ=environment)


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("APP_ENV", "staging", "APP_ENV"),
        ("LOG_LEVEL", "VERBOSE", "LOG_LEVEL"),
    ],
)
def test_load_settings_rejects_invalid_runtime_values(
    tmp_path: Path, key: str, value: str, message: str
) -> None:
    environment = _complete_environment()
    environment[key] = value

    with pytest.raises(ConfigurationError, match=message):
        load_settings(tmp_path / ".env", environ=environment)
