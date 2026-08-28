"""Append-only local JSONL storage for auditable provider responses."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from src.ingestion.models import NormalizedObservation, RawStorageError

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class StoredRawRecord:
    path: Path
    payload_hash: str
    duplicate: bool


@dataclass(frozen=True)
class StoredRawBatch:
    """Result of preserving one historical provider response unchanged."""

    path: Path
    payload_hash: str
    duplicate: bool


class RawStorage:
    """Stores raw payloads without overwriting historical provider responses."""

    def __init__(self, root: Path = Path("data/raw/openweather")) -> None:
        self._root = root

    def store(
        self, observation: NormalizedObservation, raw_payload: Mapping[str, object]
    ) -> StoredRawRecord:
        payload = dict(raw_payload)
        payload_hash = _payload_hash(payload)
        identity = _observation_identity(observation)
        path = self._path_for(observation)
        record = {
            "provider": observation.provider,
            "endpoint_type": observation.endpoint_type,
            "location_id": observation.location_id,
            "request_timestamp_utc": observation.request_timestamp_utc.isoformat(),
            "source_timestamp_utc": observation.source_timestamp_utc.isoformat(),
            "latitude": observation.latitude,
            "longitude": observation.longitude,
            "observation_identity": identity,
            "normalized_record": observation.to_dict(),
            "raw_payload": payload,
            "raw_payload_sha256": payload_hash,
            "acquisition_metadata": {"archived_before_normalized_validation": True},
        }
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            if self._has_exact_duplicate(path, identity, payload_hash):
                LOGGER.debug("Exact OpenWeather duplicate ignored: %s", identity)
                return StoredRawRecord(path, payload_hash, duplicate=True)
            with path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(
                    json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
                )
        except (OSError, TypeError, ValueError) as error:
            raise RawStorageError(
                "Unable to persist OpenWeather raw record."
            ) from error
        return StoredRawRecord(path, payload_hash, duplicate=False)

    def store_historical_batch(
        self,
        *,
        provider: str,
        endpoint_type: str,
        location_id: str,
        latitude: float,
        longitude: float,
        request_timestamp_utc: datetime,
        range_start_utc: datetime,
        range_end_utc: datetime,
        raw_payload: Mapping[str, object],
    ) -> StoredRawBatch:
        """Append an unchanged historical response once, keyed by request range.

        A batch record prevents a multi-day response from being copied into every
        hourly normalized observation. Its hash is the provenance link for the
        validated observations and the merged source-alignment dataset.
        """

        payload = dict(raw_payload)
        payload_hash = _payload_hash(payload)
        identity = "|".join(
            (
                provider,
                endpoint_type,
                location_id,
                _utc_isoformat(range_start_utc),
                _utc_isoformat(range_end_utc),
            )
        )
        path = self._historical_path_for(endpoint_type, location_id, range_start_utc)
        record = {
            "provider": provider,
            "endpoint_type": endpoint_type,
            "location_id": location_id,
            "latitude": latitude,
            "longitude": longitude,
            "request_timestamp_utc": _utc_isoformat(request_timestamp_utc),
            "range_start_utc": _utc_isoformat(range_start_utc),
            "range_end_utc": _utc_isoformat(range_end_utc),
            "batch_identity": identity,
            "raw_payload": payload,
            "raw_payload_sha256": payload_hash,
        }
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            if self._has_exact_duplicate(
                path, identity, payload_hash, "batch_identity"
            ):
                LOGGER.debug("Exact historical duplicate ignored: %s", identity)
                return StoredRawBatch(path, payload_hash, duplicate=True)
            with path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(
                    json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
                )
        except (OSError, TypeError, ValueError) as error:
            raise RawStorageError("Unable to persist historical raw batch.") from error
        return StoredRawBatch(path, payload_hash, duplicate=False)

    def store_historical_validation(
        self,
        *,
        provider: str,
        endpoint_type: str,
        location_id: str,
        payload_hash: str,
        source_timestamp_utc: datetime | None,
        reason: str,
        request_timestamp_utc: datetime,
    ) -> Path:
        """Append a safe validation outcome linked to an immutable raw payload."""

        path = self._root / location_id / "historical" / "validation.jsonl"
        record = {
            "provider": provider,
            "endpoint_type": endpoint_type,
            "location_id": location_id,
            "raw_payload_sha256": payload_hash,
            "source_timestamp_utc": (
                _utc_isoformat(source_timestamp_utc)
                if source_timestamp_utc is not None
                else None
            ),
            "request_timestamp_utc": _utc_isoformat(request_timestamp_utc),
            "validation_status": "rejected",
            "reason": reason,
        }
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(
                    json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
                )
        except (OSError, TypeError, ValueError) as error:
            raise RawStorageError(
                "Unable to persist historical validation outcome."
            ) from error
        return path

    def _path_for(self, observation: NormalizedObservation) -> Path:
        date = observation.source_timestamp_utc.date()
        return (
            self._root
            / observation.location_id
            / f"{date:%Y}"
            / f"{date:%m}"
            / f"{date:%d}"
            / f"{date:%Y-%m-%d}.jsonl"
        )

    def _historical_path_for(
        self, endpoint_type: str, location_id: str, range_start_utc: datetime
    ) -> Path:
        date = range_start_utc.astimezone(UTC).date()
        return (
            self._root
            / location_id
            / "historical"
            / endpoint_type
            / f"{date:%Y}"
            / f"{date:%m}"
            / f"{date:%Y-%m}.jsonl"
        )

    @staticmethod
    def _has_exact_duplicate(
        path: Path,
        identity: str,
        payload_hash: str,
        identity_field: str = "observation_identity",
    ) -> bool:
        if not path.exists():
            return False
        try:
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    record = json.loads(line)
                    if (
                        record.get(identity_field) == identity
                        and record.get("raw_payload_sha256") == payload_hash
                    ):
                        return True
        except (OSError, json.JSONDecodeError) as error:
            raise RawStorageError(
                "Unable to inspect existing OpenWeather raw records."
            ) from error
        return False


def _payload_hash(payload: Mapping[str, object]) -> str:
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _observation_identity(observation: NormalizedObservation) -> str:
    source_timestamp = observation.source_timestamp_utc.isoformat()
    return "|".join(
        (
            observation.provider,
            observation.endpoint_type,
            observation.location_id,
            source_timestamp,
        )
    )


def _utc_isoformat(value: datetime) -> str:
    if value.tzinfo is None or value.utcoffset() is None:
        raise RawStorageError("Historical timestamps must be timezone-aware.")
    return value.astimezone(UTC).isoformat()
