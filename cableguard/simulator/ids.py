"""Deterministic event ids and fingerprints, so runs can be reproduced and compared.

Every event the simulator sends gets an id computed from (run_id, stream, sequence number) instead
of a random one. This gives three properties the project needs:
- the same (config, seed) produces the same ids, so two runs can be compared (issue #15);
- a message the AIS generator duplicates on purpose keeps the same id, so ingestion can recognise it;
- an event re-sent after a crash or retry keeps the same id.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Iterable

from cableguard.common.events import Event

# Fixed namespace for uuid5. Generated once for CableGuard; never change it, or every id changes.
_NAMESPACE = uuid.UUID("6f1c2b8e-4d0a-5e3b-9c47-2a8d1f6e0b93")


def event_id(run_id: str, stream: str, seq: int) -> uuid.UUID:
    """The id of the seq-th event of one stream in one run, e.g. event_id(run, "das", 31412).

    `stream` names the producer ("das", "ais", ...) so two streams never share an id, and `seq` is
    that producer's own counter (for DAS the dataset row, das_sample_idx).
    """
    return uuid.uuid5(_NAMESPACE, f"{run_id}/{stream}/{seq}")


def event_fingerprint(event: Event) -> str:
    """SHA-256 of an event's content, ignoring `produced_at` (the wall-clock send time, which differs
    on every run by nature)."""
    data = event.model_dump(mode="json", exclude={"produced_at"})
    data["topic"] = event.TOPIC  # two events with equal fields on different topics are different events
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def sequence_fingerprint(events: Iterable[Event]) -> str:
    """One hash for a whole event sequence, in order. Equal only if every event and the order are equal."""
    h = hashlib.sha256()
    for event in events:
        h.update(event_fingerprint(event).encode())
    return h.hexdigest()
