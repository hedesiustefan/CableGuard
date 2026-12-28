"""Generate the run's maintenance authorizations independently of AIS traffic."""

from datetime import UTC, timedelta
from typing import Any

from cableguard.simulator.config import SimConfig
from cableguard.simulator.rng import RngStreams


def generate_schedule(config: SimConfig) -> list[dict[str, Any]]:
    """Return insert values for one authorization per vessel, in simulated UTC time."""
    rng = RngStreams(config.seed)
    start = config.clock.start.astimezone(UTC)
    rows = []
    for vessel in config.maintenance.vessels:
        last_offset = int(config.clock.duration_s - vessel.duration_s)
        stream = rng.get(f"maintenance.{vessel.mmsi}")
        offset = int(stream.integers(0, last_offset + 1))
        authorized_from = start + timedelta(seconds=offset)
        rows.append(
            {
                **vessel.model_dump(exclude={"duration_s"}),
                "authorized_from": authorized_from,
                "authorized_to": authorized_from + timedelta(seconds=vessel.duration_s),
            }
        )
    return rows
