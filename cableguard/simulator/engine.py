"""The simulator engine: merges all sources in time order, paces them with the clock and sends the events.

How a run works, step by step:
1. Every source is asked for its first event. These go into a priority queue ordered by
   (emit_at, source position, per-source counter). The last two only break ties, and they are
   fixed numbers, so two events sent at the same instant always come out in the same order.
2. The earliest event is taken out and checked (see `_check`).
3. The engine waits until that simulated instant is due in real time (SimClock).
4. Actions that arrived meanwhile are handed to the sources (feedback loop), so they can change
   what the sources produce next.
5. The event is sent, and the source is asked for its next event.
6. When every source is exhausted, or has reached the end of the run, all sends are flushed.

The order of events depends only on the sources (and therefore only on config + seed), never on
the speed or on how long sending takes. That is what makes runs reproducible (issue #10).
Every event also carries its simulated send time (`emit_at`), so consumers can work in simulated
time too and get the same results at any speed (see "Time for consumers" in docs/simulator.md).
"""

from __future__ import annotations

import heapq
import logging
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

from cableguard.common.events import SimulatedEvent
from cableguard.simulator.actions import ActionInbox
from cableguard.simulator.clock import SimClock
from cableguard.simulator.sinks import Sink
from cableguard.simulator.sources import RunContext, Source

log = logging.getLogger(__name__)


class SourceError(RuntimeError):
    """A source broke one of the rules in cableguard.simulator.sources.Source. This is a bug in that source."""


@dataclass
class RunStats:
    """What happened during a run; logged at the end and returned to the caller."""

    sent: Counter[str] = field(default_factory=Counter)  # events per topic
    max_lag_s: float = 0.0  # largest delay behind schedule (high load); 0 if always on time
    actions_applied: int = 0  # actions handed to the sources

    @property
    def total_sent(self) -> int:
        return sum(self.sent.values())


@dataclass(order=True)
class _Pending:
    # Field order = sort order for the priority queue. `event` is excluded from comparisons.
    emit_at: object
    source_pos: int
    counter: int
    event: SimulatedEvent = field(compare=False)


class _SourceCursor:
    """Reads one source's events and remembers what is needed to check them."""

    def __init__(self, source: Source, pos: int, ctx: RunContext) -> None:
        self.source = source
        self.pos = pos
        self._iter: Iterator[SimulatedEvent] = iter(source.events(ctx))
        self._ctx = ctx
        self._counter = 0
        self._last_emit_at = None

    def next(self) -> _Pending | None:
        """The source's next event inside the run, or None when it has no more."""
        event = next(self._iter, None)
        if event is None:
            return None
        if not isinstance(event, SimulatedEvent):
            # Checked before the priority queue compares emit_at values (other events have none).
            raise SourceError(f"source {self.source.name!r} yielded {type(event).__name__}, not a simulator event")
        if event.emit_at >= self._ctx.end:
            return None  # reached the end of the run (an endless source is simply cut off)
        if self._last_emit_at is not None and event.emit_at < self._last_emit_at:
            raise SourceError(
                f"source {self.source.name!r} went back in time: emit_at {event.emit_at} after {self._last_emit_at}"
            )
        self._last_emit_at = event.emit_at
        self._counter += 1
        return _Pending(event.emit_at, self.pos, self._counter, event)


def _check(event: SimulatedEvent, source: Source, ctx: RunContext) -> None:
    """Rules every event must satisfy before it is sent (emit_at >= ts is already checked by the schema)."""
    if event.emit_at < ctx.start:
        raise SourceError(f"source {source.name!r} sends at {event.emit_at}, before the run starts ({ctx.start})")
    if event.run_id != ctx.run_id:
        raise SourceError(f"source {source.name!r} sent an event for run {event.run_id!r}, this run is {ctx.run_id!r}")


def run_sources(
    sources: Sequence[Source],
    ctx: RunContext,
    sink: Sink,
    clock: SimClock,
    inbox: ActionInbox | None = None,
    *,
    log_every: int = 1000,
) -> RunStats:
    """Run all sources from ctx.start to ctx.end and send their events to `sink`. Returns the run's stats."""
    names = [s.name for s in sources]
    if len(set(names)) != len(names):
        # Names select random streams and event-id streams, so two sources must never share one.
        raise SourceError(f"source names must be unique, got {names}")

    stats = RunStats()
    cursors = [_SourceCursor(source, pos, ctx) for pos, source in enumerate(sources)]
    queue: list[_Pending] = []
    for cursor in cursors:
        if (first := cursor.next()) is not None:
            heapq.heappush(queue, first)

    clock.begin()
    while queue:
        pending = heapq.heappop(queue)
        cursor = cursors[pending.source_pos]
        _check(pending.event, cursor.source, ctx)

        lag = clock.wait_until(pending.emit_at)
        if lag > stats.max_lag_s:
            stats.max_lag_s = lag

        if inbox is not None:
            for action in inbox.drain():
                for source in sources:
                    source.on_action(action, ctx)
                stats.actions_applied += 1

        sink.send(pending.event)
        stats.sent[pending.event.TOPIC] += 1
        if stats.total_sent % log_every == 0:
            log.info("sent %d events (sim time %s, max lag %.1f s)", stats.total_sent, pending.emit_at, stats.max_lag_s)

        if (following := cursor.next()) is not None:
            heapq.heappush(queue, following)

    sink.flush()
    log.info("run %s finished: %s, max lag %.1f s", ctx.run_id, dict(stats.sent), stats.max_lag_s)
    return stats
