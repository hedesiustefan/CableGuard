"""Fit synthetic vessel tracks to nearest-vessel distances in the DAS index."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from cableguard.simulator.engine import SourceError
from cableguard.simulator.geometry import CABLE_LENGTH_M
from cableguard.simulator.sources import RunContext

KNOT_MPS = 1852 / 3600
MAX_SPEED = 35 * KNOT_MPS
MAX_GAP_S = 60
ANCHOR_INTERVAL_S = 180


@dataclass(frozen=True)
class Track:
    mmsi: int
    seconds: np.ndarray  # offsets from scenario start
    x: np.ndarray
    y: np.ndarray
    ship_type: str | None
    length: float | None = None
    beam: float | None = None
    anchored: bool = False
    background: bool = False

    def position(self, seconds):
        return np.interp(seconds, self.seconds, self.x), np.interp(seconds, self.seconds, self.y)


def _dimension(value: float) -> float | None:
    return float(value) if pd.notna(value) and np.isfinite(value) and value > 0 else None


def _along_cable(times: np.ndarray, distances: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Reserve enough speed for the observed change in distance before moving along the cable."""
    dt = np.diff(times)
    cross_speed = np.diff(distances) / dt
    speed = rng.uniform(2, 8)
    along_speed = np.minimum(speed, np.sqrt(np.maximum(0, MAX_SPEED**2 - cross_speed**2)))
    travel = np.r_[0, np.cumsum(dt * along_speed)]
    # Reflect at the ends so the perpendicular distance remains the distance to the segment.
    phase = (rng.uniform(0, 2 * CABLE_LENGTH_M) + travel) % (2 * CABLE_LENGTH_M)
    return np.minimum(phase, 2 * CABLE_LENGTH_M - phase)


def _fitted_tracks(ctx: RunContext, windows: pd.DataFrame, times: np.ndarray) -> list[Track]:
    distances = windows.distance_m.to_numpy(dtype=float)
    dt = np.diff(times)
    if not np.isfinite(times).all() or (dt <= 0).any():
        raise SourceError("AIS requires strictly increasing recording timestamps")
    if not np.isfinite(distances).all() or (distances < 0).any():
        raise SourceError("AIS requires finite, non-negative vessel distances")

    metadata = windows[["ship_type", "ship_length_m", "ship_beam_m"]]
    previous = metadata.shift()
    same = metadata.eq(previous) | (metadata.isna() & previous.isna())
    changed = ~same.all(axis=1).to_numpy()[1:]
    split = changed | (dt > MAX_GAP_S) | (np.abs(np.diff(distances)) > MAX_SPEED * dt)
    boundaries = [0, *(np.flatnonzero(split) + 1), len(windows)]
    rng = ctx.rng.get("ais.tracks")
    tracks = []
    for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
        sample = windows.iloc[start]
        t = times[start:end]
        d = distances[start:end]
        anchored = t[-1] - t[0] >= ANCHOR_INTERVAL_S and np.ptp(d) == 0
        x = np.full(len(t), rng.uniform(0, CABLE_LENGTH_M)) if anchored else _along_cable(t, d, rng)
        side = rng.choice([-1, 1])
        # At a handoff the farther vessel can remain visible at the adjacent reading.
        # Only extend it where it cannot displace the recorded nearest vessel.
        if start and dt[start - 1] <= MAX_GAP_S and distances[start - 1] <= d[0]:
            t = np.r_[times[start - 1], t]
            x = np.r_[x[0], x]
            d = np.r_[d[0], d]
        if end < len(times) and dt[end - 1] <= MAX_GAP_S and distances[end] <= d[-1]:
            t = np.r_[t, times[end]]
            x = np.r_[x, x[-1]]
            d = np.r_[d, d[-1]]
        ship_type = str(sample.ship_type).strip() if pd.notna(sample.ship_type) else ""
        tracks.append(
            Track(
                mmsi=205_100_000 + int(sample.das_sample_idx),
                seconds=t,
                x=x,
                y=side * d,
                ship_type=ship_type[:50] or None,
                length=_dimension(sample.ship_length_m),
                beam=_dimension(sample.ship_beam_m),
                anchored=anchored,
            )
        )
    return tracks


def _background(ctx: RunContext, clearance: float) -> list[Track]:
    rng = ctx.rng.get("ais.background")
    duration = ctx.config.clock.duration_s
    tracks = []
    for index, direction in enumerate((1, -1, 0)):
        offset = clearance + rng.uniform(0, 500) + index * 500
        start = rng.uniform(0, CABLE_LENGTH_M)
        velocity = direction * rng.uniform(3, 8)
        tracks.append(
            Track(
                mmsi=205_900_000 + index,
                seconds=np.array([0, duration]),
                x=np.array([start, start + velocity * duration]),
                y=np.full(2, offset if index != 1 else -offset),
                ship_type="Cargo",
                anchored=direction == 0,
                background=True,
            )
        )
    return tracks


def fit_tracks(ctx: RunContext, windows: pd.DataFrame) -> list[Track]:
    """Use nearby observations for interpolation at the scenario boundaries."""
    times = (windows.ts - ctx.start).dt.total_seconds().to_numpy()
    duration = ctx.config.clock.duration_s
    nearby = (times >= -MAX_GAP_S) & (times < duration + MAX_GAP_S)
    selected = windows.loc[nearby]
    if selected.empty:
        raise SourceError("no DAS observations near the requested AIS scenario")
    tracks = _fitted_tracks(ctx, selected, times[nearby])
    clearance = max(3500, float(selected.distance_m.max()) + 100)
    return [*tracks, *_background(ctx, clearance)]
