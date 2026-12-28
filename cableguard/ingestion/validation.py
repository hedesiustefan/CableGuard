"""Validate broker records and retain useful diagnostics for rejected input."""

import json
from datetime import UTC, datetime
from uuid import NAMESPACE_URL, UUID, uuid5

from pydantic import ValidationError

from cableguard.common.events import AisPositionEvent, DasWindowEvent, RejectedEvent, parse_event


def rejection(topic: str, partition: int, offset: int, raw: bytes, reason: str) -> RejectedEvent:
    """Use the broker location, since invalid messages may have no usable event ID."""
    rejection_id = uuid5(NAMESPACE_URL, f"cableguard/ingest.rejected/{topic}/{partition}/{offset}")
    text = raw.decode("utf-8", errors="replace")
    payload = None
    source_id = None
    try:
        value = json.loads(raw)
    except (ValueError, RecursionError):
        value = None
    if isinstance(value, dict):
        try:
            source_id = UUID(str(value["event_id"]))
        except (KeyError, ValueError):
            pass
        # PostgreSQL JSONB cannot represent non-finite numbers, NUL or lone surrogates.
        try:
            encoded = json.dumps(value, allow_nan=False, ensure_ascii=False).encode()
            if b"\\u0000" not in encoded:
                payload = value
        except (ValueError, RecursionError):
            pass
    return RejectedEvent(
        event_id=rejection_id,
        ts=datetime.now(UTC),
        topic=topic,
        reason=reason.replace("\x00", "\\0")[:256],
        source_event_id=source_id,
        payload=payload,
        raw=text if payload is None else None,
    )


def validate(topic: str, partition: int, offset: int, raw: bytes) -> DasWindowEvent | AisPositionEvent | RejectedEvent:
    try:
        event = parse_event(topic, raw)
    except ValidationError as exc:
        # Do not stringify the exception: it includes the input, possibly a whole DAS matrix.
        error = exc.errors(include_input=False, include_url=False)[0]
        field = ".".join(map(str, error["loc"])) or "message"
        return rejection(topic, partition, offset, raw, f"{field}: {error['msg']}")
    if not isinstance(event, DasWindowEvent | AisPositionEvent):
        raise ValueError(f"unexpected ingestion topic {topic}")
    if "event_id" not in event.model_fields_set:
        return rejection(topic, partition, offset, raw, "missing event_id")
    if "\x00" in event.run_id or (isinstance(event, AisPositionEvent) and "\x00" in (event.ship_type or "")):
        return rejection(topic, partition, offset, raw, "NUL in a database text field")
    if isinstance(event, DasWindowEvent) and event.das_sample_idx > 2**31 - 1:
        return rejection(topic, partition, offset, raw, "das_sample_idx exceeds the database integer range")
    return event
