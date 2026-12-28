"""Evaluate AIS tracks against the full DAS index and plot a reproducible scenario."""

import argparse
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from cableguard.common.events import AisPositionEvent
from cableguard.etl.dataset import ProcessedDataset
from cableguard.simulator.ais import ais_events
from cableguard.simulator.config import SimConfig, load_config
from cableguard.simulator.geometry import CABLE_LENGTH_M, cable_distance, from_lat_lon
from cableguard.simulator.sources import RunContext
from cableguard.simulator.tracks import Track, fit_tracks


def nearest_distances(tracks: list[Track], seconds: np.ndarray) -> np.ndarray:
    """Compare every active vessel, including background traffic, at each observation."""
    nearest = np.full(len(seconds), np.inf)
    for track in tracks:
        start = seconds.searchsorted(track.seconds[0])
        end = seconds.searchsorted(track.seconds[-1], side="right")
        active = slice(start, end)
        distance = cable_distance(*track.position(seconds[active]))
        nearest[active] = np.minimum(nearest[active], distance)
    return nearest


def reported_distances(times: pd.Series, events: Iterator[AisPositionEvent]) -> np.ndarray:
    """Use only the newest report per vessel delivered by each timestamp, expiring stale reports."""
    latest = {}
    distances = np.full(len(times), np.inf)
    event = next(events, None)
    for index, timestamp in enumerate(times):
        while event is not None and event.emit_at <= timestamp:
            previous = latest.get(event.mmsi)
            if previous is None or previous.ts < event.ts:
                latest[event.mmsi] = event
            event = next(events, None)
        for mmsi, report in list(latest.items()):
            max_age = 180 if report.nav_status == 1 else 10
            if timestamp - report.ts > timedelta(seconds=max_age):
                del latest[mmsi]
                continue
            distance = cable_distance(*from_lat_lon(report.lat, report.lon))
            distances[index] = min(distances[index], distance)
    return distances


def _score(name: str, expected: np.ndarray, actual: np.ndarray) -> float:
    covered = np.isfinite(actual)
    error = np.abs(actual[covered] - expected[covered]).mean() if covered.any() else np.inf
    print(f"{name}: coverage {covered.sum()}/{len(expected)}, MAE {error:.2f} m")
    return float(error) if covered.all() else np.inf


def evaluate(config: SimConfig, windows: pd.DataFrame) -> bool:
    ctx = RunContext.from_config(config)
    tracks = fit_tracks(ctx, windows)
    seconds = (windows.ts - ctx.start).dt.total_seconds().to_numpy()
    expected = windows.distance_m.to_numpy()
    background = sum(track.background for track in tracks)
    print(f"Seed {config.seed}, {len(tracks) - background} fitted tracks, {background} background vessels")
    error = _score("Simulated positions", expected, nearest_distances(tracks, seconds))
    _score("Delivered AIS", expected, reported_distances(windows.ts, ais_events(ctx, tracks)))
    return error < 50


def plot(config: SimConfig, windows: pd.DataFrame, output: Path, *, label: str = "Marlinks-NS") -> None:
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    ctx = RunContext.from_config(config)
    tracks = fit_tracks(ctx, windows)
    figure = Figure(figsize=(10, 6), layout="constrained")
    axes = figure.subplots()
    axes.plot([0, CABLE_LENGTH_M / 1000], [0, 0], color="#112c46", linewidth=4, zorder=3)
    for track in tracks:
        if track.seconds[-1] < 0 or track.seconds[0] >= config.clock.duration_s:
            continue
        times = np.clip(track.seconds, 0, config.clock.duration_s)
        x, y = track.position(times)
        color = "#c46a15" if track.background else "#007d85"
        axes.plot(x / 1000, y / 1000, color=color, linewidth=1.6)
        axes.scatter(x[0] / 1000, y[0] / 1000, s=22, color=color)
    axes.set_aspect("equal", adjustable="datalim")
    axes.set_xlabel("Along cable (km)")
    axes.set_ylabel("Across cable (km)")
    axes.set_title(
        f"{label} · simulated vessel tracks\n"
        f"{ctx.start:%Y-%m-%d %H:%M} UTC · {config.clock.duration_s:g} s · seed {config.seed}"
    )
    axes.grid(alpha=0.25)
    axes.legend(
        handles=[
            Line2D([], [], color="#112c46", linewidth=4, label="Virtual cable"),
            Line2D([], [], color="#007d85", label="Fitted track"),
            Line2D([], [], color="#c46a15", label="Background traffic"),
            Line2D([], [], marker="o", linestyle="", color="#45566a", label="Start position"),
        ],
        loc="upper right",
    )
    figure.savefig(output, dpi=120)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", type=Path, help="scenario for seed, reporting rates and plot interval")
    parser.add_argument("--plot", type=Path, help="save a plot of the scenario interval")
    args = parser.parse_args()
    config = load_config(args.scenario)
    windows = ProcessedDataset().windows
    if len(windows) != 74_771:
        parser.error(f"expected all 74,771 Marlinks-NS windows, found {len(windows)}")
    start = windows.ts.iloc[0]
    duration = (windows.ts.iloc[-1] - start).total_seconds() + 10
    full_config = config.model_copy(
        update={"clock": config.clock.model_copy(update={"start": start, "duration_s": duration})}
    )
    passed = evaluate(full_config, windows)
    if args.plot:
        plot(config, windows, args.plot)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
