"""The simulation clock: turns simulated timestamps into wall-clock waits.

The simulator never sends events "as fast as it can" unless asked to. At speed 10, an event that
happens 60 simulated seconds after the start is sent 6 real seconds after the run began. The clock
only decides *when* to send; the order and content of events are fixed beforehand, so the speed
never changes which events a run produces.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import datetime
from typing import Literal


class SimClock:
    """Paces the run: wait_until(sim_ts) sleeps until that simulated instant is due in real time."""

    def __init__(
        self,
        start: datetime,
        speed: float | Literal["max"],
        *,
        now: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        # `now` and `sleep` can be replaced in tests, so pacing is tested without real waiting.
        # time.monotonic is used because it never jumps (unlike the wall clock when the PC syncs time).
        self.start = start
        self.speed = speed
        self._now = now
        self._sleep = sleep
        self._wall_start: float | None = None

    def begin(self) -> None:
        """Mark the real moment the run starts; simulated time `start` corresponds to this moment."""
        self._wall_start = self._now()

    def due_in(self, sim_ts: datetime) -> float:
        """Real seconds until sim_ts is due (negative if it is already late). Always 0 at speed 'max'."""
        if self.speed == "max":
            return 0.0
        if self._wall_start is None:
            raise RuntimeError("call begin() before pacing events")
        target = self._wall_start + (sim_ts - self.start).total_seconds() / self.speed
        return target - self._now()

    def wait_until(self, sim_ts: datetime) -> float:
        """Sleep until sim_ts is due. Returns how many real seconds the run is *behind* (0 if on time).

        When the run falls behind (e.g. under the 10x high-load scenario), it does not sleep and
        does not try to catch up by skipping events: it sends the next event at once and reports
        the lag, so the caller can log it.
        """
        delay = self.due_in(sim_ts)
        if delay > 0:
            self._sleep(delay)
            return 0.0
        return -delay
