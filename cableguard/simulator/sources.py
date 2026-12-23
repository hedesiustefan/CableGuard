"""The interface every event source implements (DAS replayer #11, AIS generator #12, scenario injectors #21).

A source is a generator of events (DasWindowEvent, AisPositionEvent). Each event carries two times:
- `ts`: when it happened, in simulated time;
- `emit_at`: when it is sent, in simulated time. Usually equal to `ts`; later for a message that
  arrives late on purpose (the AIS generator injects late messages).
The engine merges all sources in `emit_at` order, waits on the clock, and sends. Sources never talk
to the broker or the clock themselves, which keeps them easy to test and the event order deterministic.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

from cableguard.common.events import ActionEvent, SimulatedEvent
from cableguard.simulator.ids import event_id
from cableguard.simulator.rng import RngStreams

if TYPE_CHECKING:
    from cableguard.simulator.config import SimConfig


@dataclass(frozen=True)
class RunContext:
    """What a source needs to know about the run it belongs to."""

    run_id: str
    config: SimConfig
    rng: RngStreams
    start: datetime  # first simulated instant of the run
    end: datetime  # end of the run (exclusive): nothing is sent at or after this instant

    @classmethod
    def from_config(cls, config: SimConfig) -> RunContext:
        start = config.clock.start
        return cls(
            run_id=config.effective_run_id(),
            config=config,
            rng=RngStreams(config.seed),
            start=start,
            end=start + timedelta(seconds=config.clock.duration_s),
        )

    def event_id(self, stream: str, seq: int):
        """Deterministic id for the seq-th event of a stream in this run (see cableguard.simulator.ids)."""
        return event_id(self.run_id, stream, seq)


class Source:
    """Base class for event sources. Subclasses set `name` and implement `events()`.

    Rules a source must follow (the engine checks them and stops the run if one is broken):
    - it yields simulator events (DasWindowEvent, AisPositionEvent), in non-decreasing `emit_at` order;
    - every `emit_at` lies in [ctx.start, ctx.end); the engine stops reading a source at ctx.end,
      so a source may be an endless generator;
    - every event carries `run_id == ctx.run_id` and an id from `ctx.event_id(...)`;
    - randomness comes only from `ctx.rng.get(self.name)` (or names starting with it), never from
      `random` / `np.random` directly, so the run stays reproducible.
    `emit_at >= ts` and timezones are already enforced by the event schema (cableguard.common.events).
    """

    name: str = "source"

    def events(self, ctx: RunContext) -> Iterator[SimulatedEvent]:
        raise NotImplementedError

    def on_action(self, action: ActionEvent, ctx: RunContext) -> None:
        """Called when the decision layer publishes an action for this run (the feedback loop).

        No-op by default. Sources that react to actions (a hailed vessel changing course, a patrol
        arriving) override it and change their state, which shows up in their next events.

        Timing: the engine reads one event ahead from every source (to know which comes first),
        so an action can only change events after the one each source has already prepared.
        For a source that sends every few seconds this delay is negligible.
        """
