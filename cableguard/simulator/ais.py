"""Generate AIS position reports from fitted tracks, including delayed delivery."""

import heapq
from collections.abc import Iterator
from datetime import timedelta
from math import atan2, degrees, hypot

import numpy as np

from cableguard.common.events import AisPositionEvent
from cableguard.etl.dataset import ProcessedDataset
from cableguard.simulator.engine import SourceError
from cableguard.simulator.geometry import BEARING, to_lat_lon
from cableguard.simulator.sources import RunContext, Source
from cableguard.simulator.tracks import ANCHOR_INTERVAL_S, KNOT_MPS, Track, fit_tracks


def _reports(ctx: RunContext, track: Track) -> Iterator[tuple[float, Track]]:
    rng = ctx.rng.get(f"ais.intervals.{track.mmsi}")
    seconds = max(0.0, track.seconds[0])
    while seconds <= track.seconds[-1] and seconds < ctx.config.clock.duration_s:
        yield seconds, track
        seconds += ANCHOR_INTERVAL_S if track.anchored else int(rng.integers(2, 11))


def _motion(track: Track, seconds: float) -> tuple[float, float | None]:
    if track.anchored or len(track.seconds) == 1:
        return 0.0, None
    index = min(np.searchsorted(track.seconds, seconds, side="right") - 1, len(track.seconds) - 2)
    elapsed = track.seconds[index + 1] - track.seconds[index]
    dx = track.x[index + 1] - track.x[index]
    dy = track.y[index + 1] - track.y[index]
    speed = hypot(dx, dy) / elapsed / KNOT_MPS
    course = degrees(BEARING + atan2(dy, dx)) % 360 if speed else None
    return speed, course


def ais_events(ctx: RunContext, tracks: list[Track]) -> Iterator[AisPositionEvent]:
    """Merge reports by observation time, then buffer only the reports still awaiting delivery."""
    config = ctx.config.ais
    gaps = ctx.rng.get("ais.gaps")
    duplicates = ctx.rng.get("ais.duplicates")
    delays = ctx.rng.get("ais.delays")
    reports = heapq.merge(*(_reports(ctx, track) for track in tracks), key=lambda report: report[0])
    pending = []
    for seq, (seconds, track) in enumerate(reports):
        ts = ctx.start + timedelta(seconds=float(seconds))
        while pending and pending[0][0] <= ts:
            yield from heapq.heappop(pending)[2]

        if gaps.random() < config.gap_rate:
            continue
        delay = int(delays.integers(1, 91)) if delays.random() < config.late_rate else 0
        emit_at = ts + timedelta(seconds=delay)
        if emit_at >= ctx.end:
            continue
        lat, lon = to_lat_lon(*track.position(seconds))
        speed, course = _motion(track, seconds)
        event = AisPositionEvent(
            run_id=ctx.run_id,
            event_id=ctx.event_id("ais", seq),
            ts=ts,
            emit_at=emit_at,
            mmsi=track.mmsi,
            lat=lat,
            lon=lon,
            sog=speed,
            cog=course,
            heading=course,
            nav_status=1 if track.anchored else 0,
            ship_type=track.ship_type,
            length=track.length,
            beam=track.beam,
        )
        batch = (event, event) if duplicates.random() < config.duplicate_rate else (event,)
        heapq.heappush(pending, (emit_at, seq, batch))
    while pending:
        yield from heapq.heappop(pending)[2]


class AisGenerator(Source):
    name = "ais"

    def events(self, ctx: RunContext) -> Iterator[AisPositionEvent]:
        try:
            tracks = fit_tracks(ctx, ProcessedDataset().windows)
            yield from ais_events(ctx, tracks)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise SourceError(f"cannot generate AIS reports: {exc}") from exc
