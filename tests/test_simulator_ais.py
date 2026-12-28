"""AIS geometry, track fitting and simulator delivery with local fixtures."""

import json
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from cableguard.common.events import AisPositionEvent
from cableguard.simulator import __main__ as cli
from cableguard.simulator.ais import ais_events
from cableguard.simulator.ais_check import evaluate, nearest_distances, reported_distances
from cableguard.simulator.config import AisConfig, SimConfig
from cableguard.simulator.geometry import CABLE_LENGTH_M, cable_distance, from_lat_lon, to_lat_lon
from cableguard.simulator.ids import sequence_fingerprint
from cableguard.simulator.maintenance import generate_schedule
from cableguard.simulator.sources import RunContext
from cableguard.simulator.tracks import fit_tracks

START = datetime(2023, 6, 19, 23, 59, 40, tzinfo=UTC)


def scenario(**rates):
    return SimConfig(
        scenario="ais_test",
        policy="rules",
        seed=42,
        clock={"start": START, "duration_s": 600, "speed": "max"},
        ais={"enabled": True, **rates},
    )


def recording():
    times = np.arange(0, 600, 10)
    return pd.DataFrame(
        {
            "ts": pd.to_datetime(times, unit="s", origin=START.replace(tzinfo=None), utc=True),
            "das_sample_idx": np.arange(100, 160),
            "distance_m": np.r_[np.linspace(1200, 500, 20), np.full(20, 450), np.linspace(600, 1400, 20)],
            "ship_type": ["Cargo"] * 20 + ["Tanker"] * 20 + ["Dredger"] * 20,
            "ship_length_m": 120.0,
            "ship_beam_m": 20.0,
        }
    )


def generate(**rates):
    ctx = RunContext.from_config(scenario(**rates))
    return list(ais_events(ctx, fit_tracks(ctx, recording())))


def test_maintenance_does_not_shift_ais_randomness():
    base = scenario().model_dump()
    base["run_id"] = "fixed"
    plain = RunContext.from_config(SimConfig.model_validate(base))
    base["maintenance"] = {"vessels": [{"mmsi": 205800001, "duration_s": 60}]}
    scheduled = RunContext.from_config(SimConfig.model_validate(base))
    assert generate_schedule(scheduled.config)
    windows = recording()
    assert sequence_fingerprint(ais_events(plain, fit_tracks(plain, windows))) == sequence_fingerprint(
        ais_events(scheduled, fit_tracks(scheduled, windows))
    )


@pytest.mark.parametrize("x,y", [(0, 0), (1200, -720), (CABLE_LENGTH_M, 4000), (-300, 400)])
def test_geometry(x, y):
    assert from_lat_lon(*to_lat_lon(x, y)) == pytest.approx((x, y), abs=1e-8)
    assert cable_distance(x, y) == pytest.approx(500 if x < 0 else abs(y))
    assert cable_distance(CABLE_LENGTH_M + 300, 400) == pytest.approx(500)


def test_fitted_tracks_match_all_labels_and_handle_handoffs():
    windows = recording()
    windows.loc[0, "ship_beam_m"] = np.nan
    windows.loc[0, "ship_length_m"] = 0
    windows = windows.drop(index=range(42, 49))
    ctx = RunContext.from_config(scenario())
    tracks = fit_tracks(ctx, windows)
    seconds = (windows.ts - START).dt.total_seconds().to_numpy()
    assert nearest_distances(tracks, seconds) == pytest.approx(windows.distance_m.to_numpy())
    assert tracks[0].length is None and tracks[0].beam is None
    assert tracks[1].seconds[-1] == tracks[2].seconds[0]
    assert tracks[2].anchored
    dredgers = [track for track in tracks if track.ship_type == "Dredger"]
    assert len(dredgers) == 2 and dredgers[0].seconds[-1] < dredgers[1].seconds[0]
    assert len({track.mmsi for track in tracks}) == len(tracks)
    for track in tracks:
        if track.background:
            assert np.all(cable_distance(track.x, track.y) > 3000)
    assert evaluate(scenario(), windows)


def test_reporting_intervals_and_metadata():
    events = generate()
    assert sequence_fingerprint(events) == sequence_fingerprint(generate())
    for mmsi in {event.mmsi for event in events}:
        reports = [event for event in events if event.mmsi == mmsi]
        intervals = [(b.ts - a.ts).total_seconds() for a, b in zip(reports, reports[1:], strict=False)]
        if reports[0].nav_status == 1:
            assert all(dt == 180 for dt in intervals)
            assert all(event.sog == 0 and event.cog is None for event in reports)
        else:
            assert all(2 <= dt <= 10 for dt in intervals)
            assert all(event.sog <= 35.000001 for event in reports)
    cargo = next(event for event in events if event.mmsi == 205_100_100)
    assert (cargo.ship_type, cargo.length, cargo.beam) == ("Cargo", 120, 20)
    assert cargo.key() == b"205100100"
    assert cable_distance(*from_lat_lon(cargo.lat, cargo.lon)) == pytest.approx(1200)


def test_disruptions_preserve_delivery_order_and_duplicate_identity():
    assert generate(gap_rate=1) == []
    events = generate(duplicate_rate=1, late_rate=1)
    assert events and events[::2] == events[1::2]
    assert [event.emit_at for event in events] == sorted(event.emit_at for event in events)
    assert all(1 <= (event.emit_at - event.ts).total_seconds() <= 90 for event in events)
    assert events[-1].emit_at < START + timedelta(seconds=600)
    assert len({event.event_id for event in events}) == len(events) // 2
    assert np.isinf(reported_distances(recording().ts, iter(events))[0])


@pytest.mark.parametrize("field", ["gap_rate", "duplicate_rate", "late_rate"])
def test_invalid_rates(field):
    with pytest.raises(ValidationError):
        AisConfig(**{field: 1.1})
    with pytest.raises(ValidationError):
        AisConfig(**{field: -0.1})


def test_cli_merges_sources_across_midnight(tmp_path, monkeypatch):
    monkeypatch.setenv("CABLEGUARD_DATA_DIR", str(tmp_path))
    root = tmp_path / "processed"
    windows = recording().iloc[:4].copy()
    windows["day"] = windows.ts.dt.strftime("%Y-%m-%d")
    windows["row"] = windows.groupby("day").cumcount()
    days = {}
    for day, rows in windows.groupby("day"):
        folder = root / "days" / day
        folder.mkdir(parents=True)
        days[day] = len(rows)
        np.save(folder / "X.npy", np.zeros((len(rows), 247, 100), dtype=np.float32))
    windows.to_parquet(root / "windows.parquet")
    (root / "manifest.json").write_text(json.dumps({"days": days}))
    config = tmp_path / "scenario.yaml"
    config.write_text(
        """scenario: both
seed: 42
policy: rules
clock: {start: 2023-06-19T23:59:40Z, duration_s: 40}
das: {enabled: true}
ais: {enabled: true, late_rate: 0.3}
"""
    )
    sequences = []
    for speed in ("max", "1000"):
        output = tmp_path / f"{speed}.jsonl"
        assert cli.main([str(config), "--speed", speed, "--dry-run", str(output)]) == 0
        messages = [json.loads(line) for line in output.read_text().splitlines()]
        assert sum(message["topic"] == "das.window" for message in messages) == 4
        ais = [AisPositionEvent.model_validate(m["event"]) for m in messages if m["topic"] == "ais.position"]
        assert ais
        times = [message["event"]["emit_at"] for message in messages]
        assert times == sorted(times)
        sequences.append(sequence_fingerprint(ais))
    assert sequences[0] == sequences[1]
