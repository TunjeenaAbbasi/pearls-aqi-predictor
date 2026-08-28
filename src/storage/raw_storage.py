"""Append-only local JSONL storage for auditable provider responses."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from src.ingestion.models import NormalizedObservation, RawStorageError

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class StoredRawRecord:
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

    @staticmethod
    def _has_exact_duplicate(path: Path, identity: str, payload_hash: str) -> bool:
        if not path.exists():
            return False
        try:
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    record = json.loads(line)
                    if (
                        record.get("observation_identity") == identity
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
