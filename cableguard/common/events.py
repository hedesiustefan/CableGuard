"""Event schemas for the four broker topics: the contract between producers and consumers.

Producers (simulator, decision layer, ingestion) build an event and send `event.to_bytes()`;
consumers call `parse_event(topic, message_bytes)`, which raises `pydantic.ValidationError`
for anything invalid. Every event is JSON, so it can be read in the Redpanda Console.
Field names match the database columns (cableguard/common/db.py). Details: docs/events.md
"""

from __future__ import annotations

import base64
import binascii
import uuid
from datetime import UTC, datetime
from typing import Annotated, Any, ClassVar, Literal, Self

import numpy as np
from pydantic import AfterValidator, AwareDatetime, BaseModel, ConfigDict, Field, field_validator, model_validator

from cableguard.common.constants import (
    AIS_COG_NOT_AVAILABLE,
    AIS_HEADING_NOT_AVAILABLE,
    AIS_SOG_MAX,
    AIS_SOG_NOT_AVAILABLE,
    FEATURE_BANDS,
    FEATURE_CHANNELS,
    TOPIC_ACTIONS,
    TOPIC_AIS_POSITION,
    TOPIC_DAS_WINDOW,
    TOPIC_INGEST_REJECTED,
    ActionName,
)

# Version 2 added `emit_at` (simulated send time) to the simulator's events; version 1 is no longer accepted.
SCHEMA_VERSION = 2
FEATURE_DTYPE = np.dtype("<f4")  # float32, little-endian
_FEATURE_BYTES = FEATURE_CHANNELS * FEATURE_BANDS * FEATURE_DTYPE.itemsize

# Timestamps must carry a timezone and are stored in UTC.
UtcDatetime = Annotated[AwareDatetime, AfterValidator(lambda v: v.astimezone(UTC))]
Mmsi = Annotated[int, Field(ge=100_000_000, le=999_999_999)]  # 9 digits
RunId = Annotated[str, Field(min_length=1, max_length=64)]


def _now() -> datetime:
    return datetime.now(UTC)


class Event(BaseModel):
    """Fields every event has. Subclasses set TOPIC."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    TOPIC: ClassVar[str]

    event_id: uuid.UUID = Field(default_factory=uuid.uuid4)
    schema_version: Literal[2] = SCHEMA_VERSION
    ts: UtcDatetime  # when it happened (simulation time)
    produced_at: UtcDatetime = Field(default_factory=_now)  # when it was sent (wall clock)

    def key(self) -> bytes | None:
        """Broker message key: messages with the same key stay in order on one partition."""
        return None

    def to_bytes(self) -> bytes:
        return self.model_dump_json().encode()

    @classmethod
    def from_bytes(cls, data: bytes | str) -> Self:
        return cls.model_validate_json(data)


class SimulatedEvent(Event):
    """An event the simulator sends (DAS windows and AIS reports): it also carries `emit_at`.

    Consumers must measure lateness and close time buckets in *simulated* time, never with the wall
    clock: the simulator can replay at 1x, 10x or as fast as possible, and only simulated time means
    the same thing at every speed. `ts` alone is not enough, because a late message happened long
    before it was sent; `emit_at` tells consumers when it was sent, in the same simulated time.
    """

    emit_at: UtcDatetime  # simulated time the message was sent: equal to ts, or later for a late message

    @model_validator(mode="after")
    def _not_sent_before_it_happened(self) -> Self:
        if self.emit_at < self.ts:
            raise ValueError(
                f"emit_at ({self.emit_at}) is before ts ({self.ts}): a message cannot be sent before it happens"
            )
        return self


class DasWindowEvent(SimulatedEvent):
    """One 10 s DAS window: 247 channels x 100 bands of log-energy, as produced by the ETL."""

    TOPIC: ClassVar[str] = TOPIC_DAS_WINDOW

    run_id: RunId
    das_sample_idx: int = Field(ge=0)  # row in the source HDF5 file, for traceability
    features: str  # base64 of float32 little-endian, row-major (channel, band)

    @field_validator("features")
    @classmethod
    def _check_features(cls, value: str) -> str:
        try:
            raw = base64.b64decode(value, validate=True)
        except (binascii.Error, ValueError) as e:
            raise ValueError("features is not valid base64") from e
        if len(raw) != _FEATURE_BYTES:
            raise ValueError(
                f"features must be {FEATURE_CHANNELS}x{FEATURE_BANDS} float32 ({_FEATURE_BYTES} bytes), got {len(raw)}"
            )
        if not np.isfinite(np.frombuffer(raw, dtype=FEATURE_DTYPE)).all():
            raise ValueError("features contain NaN or infinite values")
        return value

    @classmethod
    def from_array(cls, *, ts: datetime, das_sample_idx: int, features: np.ndarray, **kwargs: Any) -> Self:
        """Build an event from a (247, 100) array."""
        array = np.asarray(features)
        if array.shape != (FEATURE_CHANNELS, FEATURE_BANDS):
            raise ValueError(f"features must have shape ({FEATURE_CHANNELS}, {FEATURE_BANDS}), got {array.shape}")
        encoded = base64.b64encode(np.ascontiguousarray(array, dtype=FEATURE_DTYPE).tobytes()).decode("ascii")
        return cls(ts=ts, das_sample_idx=das_sample_idx, features=encoded, **kwargs)

    def features_array(self) -> np.ndarray:
        """The features as a (247, 100) float32 array."""
        raw = base64.b64decode(self.features)
        return np.frombuffer(raw, dtype=FEATURE_DTYPE).reshape(FEATURE_CHANNELS, FEATURE_BANDS).copy()


class AisPositionEvent(SimulatedEvent):
    """One AIS position report. AIS "not available" values arrive as missing (None)."""

    TOPIC: ClassVar[str] = TOPIC_AIS_POSITION

    run_id: RunId
    mmsi: Mmsi
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    sog: float | None = Field(default=None, ge=0, le=AIS_SOG_MAX)  # speed over ground, knots
    cog: float | None = Field(default=None, ge=0, lt=360)  # course over ground, degrees
    heading: float | None = Field(default=None, ge=0, lt=360)  # degrees
    nav_status: int | None = Field(default=None, ge=0, le=15)  # AIS navigational status code
    ship_type: str | None = Field(default=None, max_length=50)
    length: float | None = Field(default=None, gt=0)  # metres
    beam: float | None = Field(default=None, gt=0)  # metres

    @field_validator("sog", mode="before")
    @classmethod
    def _sog_not_available(cls, value: Any) -> Any:
        return None if value == AIS_SOG_NOT_AVAILABLE else value

    @field_validator("cog", mode="before")
    @classmethod
    def _cog_not_available(cls, value: Any) -> Any:
        return None if value == AIS_COG_NOT_AVAILABLE else value

    @field_validator("heading", mode="before")
    @classmethod
    def _heading_not_available(cls, value: Any) -> Any:
        return None if value == AIS_HEADING_NOT_AVAILABLE else value

    def key(self) -> bytes:
        return str(self.mmsi).encode()  # one vessel always lands on the same partition


class ActionEvent(Event):
    """An action that passed the action guard, sent back to the simulator (feedback loop)."""

    TOPIC: ClassVar[str] = TOPIC_ACTIONS

    run_id: RunId
    decision_id: int = Field(ge=1)
    contact_id: int = Field(ge=1)
    action: ActionName
    justification: str = Field(min_length=1)
    mmsi: Mmsi | None = None  # the vessel to act on; None for a dark contact
    position_m: float | None = None  # along-cable position of the contact, so a dark vessel can be found

    def key(self) -> bytes:
        return str(self.contact_id).encode()


class RejectedEvent(Event):
    """A message that failed validation in ingestion. `ts` is when it was rejected."""

    TOPIC: ClassVar[str] = TOPIC_INGEST_REJECTED

    topic: str = Field(min_length=1)  # where the message came from
    reason: str = Field(min_length=1)
    source_event_id: uuid.UUID | None = None  # the original event_id, if it could be read
    payload: dict[str, Any] | None = None  # the original message, if it was valid JSON
    raw: str | None = None  # otherwise the original bytes as text


EVENT_TYPES: dict[str, type[Event]] = {
    cls.TOPIC: cls for cls in (DasWindowEvent, AisPositionEvent, ActionEvent, RejectedEvent)
}


def parse_event(topic: str, data: bytes | str) -> Event:
    """Validate a broker message for a topic. Raises pydantic.ValidationError if it is invalid."""
    try:
        event_type = EVENT_TYPES[topic]
    except KeyError:
        raise ValueError(f"unknown topic {topic!r}, expected one of {sorted(EVENT_TYPES)}") from None
    return event_type.from_bytes(data)
