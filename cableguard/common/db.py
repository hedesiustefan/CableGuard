"""Database models and connection helpers, shared by every CableGuard service.

The schema follows docs/architecture.md: four TimescaleDB hypertables for time series, ordinary
tables for relational data, and simulator ground truth in a separate `evaluation` schema that the
live services' database user cannot read. Migrations live in `migrations/` (Alembic).
"""

from __future__ import annotations

import os
import uuid
from datetime import datetime
from typing import Any, Literal

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    ColumnElement,
    DateTime,
    Float,
    ForeignKey,
    Identity,
    Index,
    Integer,
    MetaData,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    and_,
    create_engine,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.engine import URL, Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# Allowed values, shared with the agent's guardrails (docs/architecture.md, section 4).
ACTIONS = ("log", "monitor", "vhf_hail", "coast_guard_alert", "reroute_traffic")
ROUTES = ("rules", "llm", "fallback")
CONTACT_STATUSES = ("open", "closed")
GROUND_TRUTH_KINDS = ("dark", "anchored", "spoofing", "drag", "maintenance")

EVALUATION_SCHEMA = "evaluation"
# Hypertables and their time column (partitioned by TimescaleDB).
HYPERTABLES = {"das_windows": "ts", "ais_positions": "ts", "m1_outputs": "ts", "m2_scores": "ts"}

# Predictable constraint names, so Alembic migrations can refer to (and drop) them.
NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}

Role = Literal["owner", "app"]


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN ({', '.join(repr(v) for v in values)})"


def _prob(column: str) -> CheckConstraint:
    return CheckConstraint(f"{column} BETWEEN 0 AND 1", name=f"{column}_range")


def database_url(role: Role = "app") -> URL:
    """Connection URL built from the same variables as docker-compose (.env).

    role="owner": the database owner, used for migrations.
    role="app":   the restricted user for live services (no access to the evaluation schema).
    """
    if role == "owner":
        user = os.getenv("POSTGRES_USER", "cableguard")
        password = os.getenv("POSTGRES_PASSWORD", "cableguard")
    else:
        user = os.getenv("APP_DB_USER", "cableguard_app")
        password = os.getenv("APP_DB_PASSWORD", "cableguard_app")
    return URL.create(
        "postgresql+psycopg",
        username=user,
        password=password,
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=int(os.getenv("POSTGRES_PORT", "5433")),
        database=os.getenv("POSTGRES_DB", "cableguard"),
    )


def get_engine(role: Role = "app", **kwargs: Any) -> Engine:
    return create_engine(database_url(role), pool_pre_ping=True, **kwargs)


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)


def _ts(**kwargs: Any) -> Any:
    return mapped_column(DateTime(timezone=True), **kwargs)


def _received_at() -> Any:
    return mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())


def _run_id(**kwargs: Any) -> Any:
    return mapped_column(String(64), ForeignKey("scenario_runs.run_id"), nullable=False, **kwargs)


class ScenarioRun(Base):
    __tablename__ = "scenario_runs"

    run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    policy: Mapped[str] = mapped_column(String(50), nullable=False)
    started_at: Mapped[datetime] = _received_at()
    ended_at: Mapped[datetime | None] = _ts()
    git_sha: Mapped[str | None] = mapped_column(String(40))


class IngestedEvent(Base):
    """Global event identity and archive locator across both input hypertables."""

    __tablename__ = "ingested_events"

    event_id: Mapped[uuid.UUID] = mapped_column(UUID, primary_key=True)
    topic: Mapped[str] = mapped_column(String(64), nullable=False)
    run_id: Mapped[str] = _run_id()
    ts: Mapped[datetime] = _ts(nullable=False)
    parquet_path: Mapped[str | None] = mapped_column(Text)
    parquet_row: Mapped[int | None] = mapped_column(Integer)


# ---------------------------------------------------------------- hypertables (time series)


class DasWindow(Base):
    """One validated 10 s DAS window. The 247x100 features themselves stay in Parquet."""

    __tablename__ = "das_windows"
    __table_args__ = (UniqueConstraint("event_id", "ts"),)

    run_id: Mapped[str] = _run_id(primary_key=True)
    ts: Mapped[datetime] = _ts(primary_key=True)
    das_sample_idx: Mapped[int] = mapped_column(Integer, primary_key=True)
    event_id: Mapped[uuid.UUID] = mapped_column(UUID, nullable=False)
    # Simulated time the window was sent (events.SimulatedEvent.emit_at). `late` is decided in
    # simulated time, so a replay gives the same result at any speed.
    emit_at: Mapped[datetime] = _ts(nullable=False)
    broker_timestamp_ms: Mapped[int | None] = mapped_column(BigInteger)
    received_at: Mapped[datetime] = _received_at()
    late: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("false"))
    parquet_path: Mapped[str | None] = mapped_column(Text)
    parquet_row: Mapped[int | None] = mapped_column(Integer)


class AisPosition(Base):
    """One validated AIS position report. Primary key (ts, mmsi) also deduplicates."""

    __tablename__ = "ais_positions"
    __table_args__ = (
        UniqueConstraint("event_id", "ts"),
        CheckConstraint("lat BETWEEN -90 AND 90", name="lat_range"),
        CheckConstraint("lon BETWEEN -180 AND 180", name="lon_range"),
        CheckConstraint("sog >= 0", name="sog_positive"),
        Index("ix_ais_positions_run_id_mmsi_ts", "run_id", "mmsi", text("ts DESC")),
    )

    run_id: Mapped[str] = _run_id(primary_key=True)
    ts: Mapped[datetime] = _ts(primary_key=True)
    mmsi: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    event_id: Mapped[uuid.UUID] = mapped_column(UUID, nullable=False)
    lat: Mapped[float] = mapped_column(Float, nullable=False)
    lon: Mapped[float] = mapped_column(Float, nullable=False)
    sog: Mapped[float | None] = mapped_column(Float)  # speed over ground, knots
    cog: Mapped[float | None] = mapped_column(Float)  # course over ground, degrees
    heading: Mapped[float | None] = mapped_column(Float)
    nav_status: Mapped[int | None] = mapped_column(SmallInteger)  # AIS navigational status code 0-15
    ship_type: Mapped[str | None] = mapped_column(String(50))
    length: Mapped[float | None] = mapped_column(Float)  # metres
    beam: Mapped[float | None] = mapped_column(Float)  # metres
    emit_at: Mapped[datetime] = _ts(nullable=False)  # simulated send time; later than ts for a late report
    received_at: Mapped[datetime] = _received_at()
    late: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("false"))


class M1Output(Base):
    """M1 perception result for one DAS window."""

    __tablename__ = "m1_outputs"
    __table_args__ = (_prob("vessel_prob"),)

    run_id: Mapped[str] = _run_id(primary_key=True)
    ts: Mapped[datetime] = _ts(primary_key=True)
    das_sample_idx: Mapped[int] = mapped_column(Integer, primary_key=True)
    vessel_prob: Mapped[float] = mapped_column(Float, nullable=False)
    distance_m: Mapped[float | None] = mapped_column(Float)
    position_m: Mapped[float | None] = mapped_column(Float)  # along the cable segment
    channel_start: Mapped[int | None] = mapped_column(SmallInteger)
    channel_end: Mapped[int | None] = mapped_column(SmallInteger)
    anomaly_score: Mapped[float | None] = mapped_column(Float)
    model_id: Mapped[int] = mapped_column(ForeignKey("model_registry.model_id"), nullable=False)
    latency_ms: Mapped[float | None] = mapped_column(Float)  # broker send to stored, wall clock


class M2Score(Base):
    """M2 risk scores for one contact at the end of a fusion bucket."""

    __tablename__ = "m2_scores"
    __table_args__ = (
        _prob("dark_contact"),
        _prob("anchored_loitering"),
        _prob("spoofing"),
        _prob("bottom_contact"),
    )

    ts: Mapped[datetime] = _ts(primary_key=True)
    contact_id: Mapped[int] = mapped_column(ForeignKey("contacts.contact_id"), primary_key=True)
    dark_contact: Mapped[float] = mapped_column(Float, nullable=False)
    anchored_loitering: Mapped[float] = mapped_column(Float, nullable=False)
    spoofing: Mapped[float] = mapped_column(Float, nullable=False)
    bottom_contact: Mapped[float] = mapped_column(Float, nullable=False)
    model_id: Mapped[int | None] = mapped_column(ForeignKey("model_registry.model_id"))


# ---------------------------------------------------------------- relational tables


class Vessel(Base):
    """Static vessel information, kept up to date by ingestion."""

    __tablename__ = "vessels"

    # The MMSI is the vessel's own AIS identifier, never generated by the database.
    mmsi: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=False)
    ship_type: Mapped[str | None] = mapped_column(String(50))
    length: Mapped[float | None] = mapped_column(Float)
    beam: Mapped[float | None] = mapped_column(Float)
    first_seen: Mapped[datetime] = _ts(nullable=False)
    last_seen: Mapped[datetime] = _ts(nullable=False)


class Contact(Base):
    """A vessel near the cable, seen by DAS, AIS or both. matched_mmsi is NULL for a dark contact."""

    __tablename__ = "contacts"
    __table_args__ = (CheckConstraint(_in("status", CONTACT_STATUSES), name="status_allowed"),)

    contact_id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    run_id: Mapped[str] = _run_id()
    first_seen: Mapped[datetime] = _ts(nullable=False)
    last_seen: Mapped[datetime] = _ts(nullable=False)
    matched_mmsi: Mapped[int | None] = mapped_column(BigInteger)
    channel_start: Mapped[int | None] = mapped_column(SmallInteger)
    channel_end: Mapped[int | None] = mapped_column(SmallInteger)
    status: Mapped[str] = mapped_column(String(10), nullable=False, server_default="open")


class ModelRegistry(Base):
    """Exported model versions; inference loads the one marked active per name."""

    __tablename__ = "model_registry"
    __table_args__ = (
        UniqueConstraint("name", "version"),
        Index("uq_model_registry_one_active", "name", unique=True, postgresql_where=text("active")),
    )

    model_id: Mapped[int] = mapped_column(Integer, Identity(), primary_key=True)
    name: Mapped[str] = mapped_column(String(50), nullable=False)
    version: Mapped[str] = mapped_column(String(50), nullable=False)
    path: Mapped[str] = mapped_column(Text, nullable=False)
    data_hash: Mapped[str | None] = mapped_column(String(64))
    metrics: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = _received_at()
    active: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("false"))


class Decision(Base):
    """One routing decision for a contact, by rules, the LLM agent or the fallback."""

    __tablename__ = "decisions"
    __table_args__ = (
        CheckConstraint(_in("route", ROUTES), name="route_allowed"),
        CheckConstraint(_in("action", ACTIONS), name="action_allowed"),
        CheckConstraint(f"rejected_action IS NULL OR {_in('rejected_action', ACTIONS)}", name="rejected_allowed"),
    )

    decision_id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    contact_id: Mapped[int] = mapped_column(ForeignKey("contacts.contact_id"), nullable=False)
    ts: Mapped[datetime] = _ts(nullable=False)
    route: Mapped[str] = mapped_column(String(10), nullable=False)
    action: Mapped[str] = mapped_column(String(30), nullable=False)
    rejected_action: Mapped[str | None] = mapped_column(String(30))
    rejected_reason: Mapped[str | None] = mapped_column(Text)
    justification: Mapped[str | None] = mapped_column(Text)
    risk_score: Mapped[float | None] = mapped_column(Float)
    prompt_version: Mapped[str | None] = mapped_column(String(50))
    llm_model: Mapped[str | None] = mapped_column(String(100))
    llm_messages: Mapped[list[Any] | None] = mapped_column(JSONB)  # full prompt + response, for the audit trail
    m1_model_id: Mapped[int | None] = mapped_column(ForeignKey("model_registry.model_id"))
    m2_model_id: Mapped[int | None] = mapped_column(ForeignKey("model_registry.model_id"))
    latency_ms: Mapped[int | None] = mapped_column(Integer)


class AgentToolCall(Base):
    """One MCP tool call made by the agent while reaching a decision."""

    __tablename__ = "agent_tool_calls"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    decision_id: Mapped[int] = mapped_column(ForeignKey("decisions.decision_id"), nullable=False)
    ts: Mapped[datetime] = _ts(nullable=False)
    tool: Mapped[str] = mapped_column(String(64), nullable=False)
    args: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    result_summary: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    latency_ms: Mapped[int | None] = mapped_column(Integer)
    ok: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("true"))


class Action(Base):
    """An action that passed the guard and was published to the `actions` topic."""

    __tablename__ = "actions"
    __table_args__ = (CheckConstraint(_in("action", ACTIONS), name="action_allowed"),)

    action_id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    decision_id: Mapped[int] = mapped_column(ForeignKey("decisions.decision_id"), nullable=False, unique=True)
    event_id: Mapped[uuid.UUID] = mapped_column(UUID, nullable=False, unique=True)
    contact_id: Mapped[int] = mapped_column(ForeignKey("contacts.contact_id"), nullable=False)
    ts: Mapped[datetime] = _ts(nullable=False)
    action: Mapped[str] = mapped_column(String(30), nullable=False)
    outcome: Mapped[str | None] = mapped_column(Text)  # what the system observed afterwards


class MaintenanceSchedule(Base):
    """Vessels authorised to work near the cable, and where and when."""

    __tablename__ = "maintenance_schedule"
    __table_args__ = (CheckConstraint("authorized_to > authorized_from", name="window_order"),)

    id: Mapped[int] = mapped_column(Integer, Identity(), primary_key=True)
    run_id: Mapped[str] = _run_id()
    mmsi: Mapped[int] = mapped_column(BigInteger, nullable=False)
    vessel_name: Mapped[str | None] = mapped_column(String(100))
    authorized_from: Mapped[datetime] = _ts(nullable=False)
    authorized_to: Mapped[datetime] = _ts(nullable=False)
    x_from_m: Mapped[float | None] = mapped_column(Float)  # along-cable range of the work area
    x_to_m: Mapped[float | None] = mapped_column(Float)
    purpose: Mapped[str | None] = mapped_column(String(100))

    @classmethod
    def active_at(cls, run_id: str, ts: datetime) -> ColumnElement[bool]:
        """Match authorizations in this run at a simulated instant, excluding the end time."""
        return and_(cls.run_id == run_id, cls.authorized_from <= ts, ts < cls.authorized_to)


class IngestRejection(Base):
    """An event that failed validation in ingestion (also sent to `ingest.rejected`)."""

    __tablename__ = "ingest_rejections"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    rejection_id: Mapped[uuid.UUID | None] = mapped_column(UUID, unique=True)
    received_at: Mapped[datetime] = _received_at()
    topic: Mapped[str] = mapped_column(String(64), nullable=False)
    event_id: Mapped[uuid.UUID | None] = mapped_column(UUID)
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    payload: Mapped[dict[str, Any] | None] = mapped_column(JSONB)


# ---------------------------------------------------------------- evaluation only


class RunConfig(Base):
    __tablename__ = "run_configs"
    __table_args__ = ({"schema": EVALUATION_SCHEMA},)

    run_id: Mapped[str] = mapped_column(String(64), ForeignKey("scenario_runs.run_id"), primary_key=True)
    scenario: Mapped[str] = mapped_column(String(100), nullable=False)
    seed: Mapped[int] = mapped_column(Integer, nullable=False)
    config: Mapped[dict[str, Any] | None] = mapped_column(JSONB)


class SimGroundTruth(Base):
    """What the simulator really did. Read only by evaluation, never by live services."""

    __tablename__ = "sim_ground_truth"
    __table_args__ = (
        CheckConstraint(_in("kind", GROUND_TRUTH_KINDS), name="kind_allowed"),
        {"schema": EVALUATION_SCHEMA},
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    run_id: Mapped[str] = _run_id()
    kind: Mapped[str] = mapped_column(String(20), nullable=False)
    mmsi: Mapped[int | None] = mapped_column(BigInteger)
    ts_start: Mapped[datetime] = _ts(nullable=False)
    ts_end: Mapped[datetime | None] = _ts()
    params: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    outcome: Mapped[str | None] = mapped_column(Text)
    cost: Mapped[float | None] = mapped_column(Float)
