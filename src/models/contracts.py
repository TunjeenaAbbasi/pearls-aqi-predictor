"""Stable forecasting contracts shared by later model implementations."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import MappingProxyType
from typing import Final, Literal, TypeAlias

from src.features.targets import TARGET_COLUMNS
from src.features.temporal_split import SPLIT_RANGES

Horizon: TypeAlias = Literal["1d", "2d", "3d"]
SplitName: TypeAlias = Literal["train", "validation", "test"]
PurgeName: TypeAlias = Literal["purge_1", "purge_2"]

SUPPORTED_HORIZONS: Final[tuple[Horizon, ...]] = ("1d", "2d", "3d")
HORIZON_TARGETS: Final = MappingProxyType(
    dict(zip(SUPPORTED_HORIZONS, TARGET_COLUMNS, strict=True))
)
PROJECT_RANDOM_SEED: Final = 42

# The feature-layer split constant remains authoritative. This read-only view
# prevents model code from mutating the shared split definition accidentally.
TEMPORAL_SPLIT_RANGES: Final = MappingProxyType(SPLIT_RANGES)


def _shift_hour(value: str, hours: int) -> str:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    shifted = parsed.astimezone(UTC) + timedelta(hours=hours)
    return shifted.strftime("%Y-%m-%dT%H:%M:%SZ")


# Purges are derived from the gaps between the authoritative split ranges.
PURGE_RANGES: Final = MappingProxyType(
    {
        "purge_1": (
            _shift_hour(SPLIT_RANGES["train"][1], 1),
            _shift_hour(SPLIT_RANGES["validation"][0], -1),
        ),
        "purge_2": (
            _shift_hour(SPLIT_RANGES["validation"][1], 1),
            _shift_hour(SPLIT_RANGES["test"][0], -1),
        ),
    }
)
