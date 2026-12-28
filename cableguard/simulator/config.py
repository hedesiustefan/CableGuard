"""Simulator configuration: one YAML file per scenario in config/sim/, validated before anything runs.

A run is fully described by its config plus its seed. Everything that changes *which* events are
produced must live here, so that the same (config, seed) always produces the same event sequence
(issue #10). Settings that only change *how fast* or *where* events are sent (speed, broker address)
are deliberately left out of the fingerprint.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Literal, Self

import yaml
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from cableguard.common.events import Mmsi
from cableguard.simulator.geometry import CABLE_LENGTH_M

# The decision policies compared in the end-to-end evaluation (docs/architecture.md, section 6).
Policy = Literal["llm", "rules", "ais_only", "oracle"]


class ConfigError(ValueError):
    """The config file is missing, is not valid YAML, or breaks a rule below."""


class _Strict(BaseModel):
    # Unknown keys are errors, so a typo like `sped: 10` fails loudly instead of being ignored.
    model_config = ConfigDict(extra="forbid", frozen=True)


class ClockConfig(_Strict):
    """Which stretch of simulated time to run, and how fast to play it."""

    # First simulated instant. The DAS windows carry the dataset's own timestamps (June 2023, UTC),
    # so the simulated clock runs in dataset time.
    start: AwareDatetime
    # How much simulated time to run, in seconds (3600 = one simulated hour).
    duration_s: float = Field(gt=0)
    # 1 = real time, 10 = ten times faster, "max" = never wait (tests, generating training data).
    # Speed never changes which events are produced, only when they are sent.
    speed: float | Literal["max"] = 1.0

    @field_validator("speed")
    @classmethod
    def _positive(cls, value: float | str) -> float | str:
        if value != "max" and value <= 0:
            raise ValueError("speed must be > 0, or 'max'")
        return value


class BrokerConfig(_Strict):
    """Where to send events. Defaults to the Redpanda from docker-compose."""

    # 127.0.0.1 rather than localhost: on Windows localhost resolves to IPv6 (::1) first, where Docker
    # does not publish the port, and the Kafka client hangs there instead of trying IPv4.
    bootstrap_servers: str = Field(default_factory=lambda: f"127.0.0.1:{os.getenv('REDPANDA_KAFKA_PORT', '19092')}")


class SourceSwitch(_Strict):
    """On/off switch for one event source."""

    enabled: bool = False


class AisConfig(SourceSwitch):
    """Independent probabilities per scheduled report. A dropped report has no duplicate."""

    gap_rate: float = Field(default=0, ge=0, le=1)
    duplicate_rate: float = Field(default=0, ge=0, le=1)
    late_rate: float = Field(default=0, ge=0, le=1)


class MaintenanceVessel(_Strict):
    """One authorization for a named or anonymous vessel during the simulated run."""

    mmsi: Mmsi
    duration_s: int = Field(strict=True, gt=0)
    vessel_name: str | None = Field(default=None, max_length=100)
    purpose: str | None = Field(default=None, max_length=100)
    x_from_m: float | None = Field(default=None, ge=0, le=CABLE_LENGTH_M)
    x_to_m: float | None = Field(default=None, ge=0, le=CABLE_LENGTH_M)

    @model_validator(mode="after")
    def check_work_area(self) -> Self:
        if (self.x_from_m is None) != (self.x_to_m is None):
            raise ValueError("specify both x_from_m and x_to_m or omit both")
        if self.x_from_m is not None and self.x_to_m is not None and self.x_from_m >= self.x_to_m:
            raise ValueError("x_from_m must be less than x_to_m")
        return self


class MaintenanceConfig(_Strict):
    vessels: tuple[MaintenanceVessel, ...] = ()


class SimConfig(_Strict):
    """Everything that defines one simulator run."""

    # Short name of the scenario, e.g. "dark_drag". Never sent to live services (see run_id).
    scenario: str = Field(pattern=r"^[a-z0-9_]{1,40}$")
    # Master seed: every random choice in the run is derived from it (cableguard.simulator.rng).
    seed: int = Field(ge=0, le=2**32 - 1)
    # Which decision policy this run evaluates; stored in scenario_runs.policy.
    policy: Policy
    # Optional explicit run id. Leave it out to get an opaque id derived from the config
    # (see effective_run_id). Give one to run the same config twice into the same database.
    run_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_.-]{1,64}$")
    clock: ClockConfig
    broker: BrokerConfig = Field(default_factory=BrokerConfig)
    das: SourceSwitch = Field(default_factory=SourceSwitch)
    ais: AisConfig = Field(default_factory=AisConfig)
    maintenance: MaintenanceConfig = Field(default_factory=MaintenanceConfig)

    @model_validator(mode="after")
    def check_maintenance(self) -> Self:
        seen = set()
        for vessel in self.maintenance.vessels:
            if vessel.mmsi in seen:
                raise ValueError(f"duplicate maintenance MMSI {vessel.mmsi}")
            seen.add(vessel.mmsi)
            if vessel.duration_s > self.clock.duration_s:
                raise ValueError(f"maintenance duration_s for {vessel.mmsi} exceeds clock.duration_s")
        return self

    def fingerprint(self) -> str:
        """SHA-256 of everything that determines the events and maintenance schedule.

        Two configs with the same fingerprint produce the same event sequence. Speed, broker address
        and the explicit run_id are excluded: they change when or where events go, or what the run
        is called, not which events there are.
        """
        data = self.model_dump(mode="json", exclude={"broker": True, "run_id": True, "clock": {"speed"}})
        if not self.maintenance.vessels:
            # Preserve run IDs for scenarios created before maintenance was introduced.
            del data["maintenance"]
        canonical = json.dumps(data, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()

    def effective_run_id(self) -> str:
        """The run id put on every event and in scenario_runs.

        Live services (and the LLM agent) see this id, so it must not reveal the scenario
        (docs/events.md). The default is therefore an opaque hash of the config, e.g. "run-3f9a1c0d2b7e".
        It is still deterministic, so rerunning the same config reproduces the same event ids.
        """
        if self.run_id is not None:
            return self.run_id
        return "run-" + hashlib.sha256(f"{self.fingerprint()}/{self.policy}".encode()).hexdigest()[:12]


def load_config(path: Path | str, **overrides: Any) -> SimConfig:
    """Read and validate a scenario file. `overrides` replace top-level keys (e.g. seed=7 from the CLI).

    Raises ConfigError with the file name and every problem found, so a bad config stops the run
    before any event is sent.
    """
    path = Path(path)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as e:
        raise ConfigError(f"cannot read {path}: {e}") from e
    except yaml.YAMLError as e:
        raise ConfigError(f"{path} is not valid YAML: {e}") from e
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} must contain a YAML mapping (key: value pairs), got {type(raw).__name__}")

    data = raw | {key: value for key, value in overrides.items() if value is not None}
    try:
        return SimConfig.model_validate(data)
    except ValidationError as e:
        raise ConfigError(f"{path} is not a valid simulator config:\n{e}") from e
