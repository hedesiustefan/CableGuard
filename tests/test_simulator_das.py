"""DAS replay through the simulator CLI using small, local ETL fixtures."""

import json

import numpy as np
import pandas as pd
import pytest

from cableguard.common.events import DasWindowEvent
from cableguard.simulator import __main__ as cli
from cableguard.simulator.ids import event_id


@pytest.fixture
def scenario(tmp_path, monkeypatch):
    monkeypatch.setenv("CABLEGUARD_DATA_DIR", str(tmp_path))
    config = tmp_path / "das.yaml"
    config.write_text(
        """scenario: replay
seed: 42
policy: rules
clock:
  start: 2023-06-19T23:59:40Z
  duration_s: 3600
  speed: max
das:
  enabled: true
"""
    )
    return config


def write_recording(root, timestamps, value=-12.0):
    """Include samples on both sides of the run and reset row numbers at midnight."""
    windows = pd.DataFrame({"ts": timestamps, "das_sample_idx": range(100, 100 + len(timestamps))})
    windows["day"] = windows.ts.dt.strftime("%Y-%m-%d")
    windows["row"] = windows.groupby("day").cumcount()
    days = {}
    for day, rows in windows.groupby("day"):
        folder = root / "days" / day
        folder.mkdir(parents=True)
        features = np.full((len(rows), 247, 100), value, dtype=np.float32)
        features[:, 0, 0] = rows.das_sample_idx
        np.save(folder / "X.npy", features)
        days[day] = len(rows)
    windows.to_parquet(root / "windows.parquet")
    (root / "manifest.json").write_text(json.dumps({"days": days}))


@pytest.mark.parametrize("missing", [False, True])
def test_replay_hour(scenario, tmp_path, missing):
    start = pd.Timestamp("2023-06-19T23:59:40Z")
    timestamps = pd.date_range(start - pd.Timedelta(seconds=10), periods=362, freq="10s")
    if missing:
        timestamps = timestamps.delete(3)  # 20 seconds into the run
    write_recording(tmp_path / "processed", timestamps)
    output = tmp_path / "events.jsonl"
    assert cli.main([str(scenario), "--dry-run", str(output)]) == 0
    with output.open() as stream:
        messages = [json.loads(line) for line in stream]
    assert len(messages) == (359 if missing else 360)
    assert all(message["topic"] == "das.window" for message in messages)
    events = [DasWindowEvent.model_validate(message["event"]) for message in messages]
    assert [event.ts for event in events] == list(timestamps[1:-1])
    assert [event.das_sample_idx for event in events] == list(range(101, 101 + len(events)))
    for event in events:
        assert event.emit_at == event.ts
        assert event.event_id == event_id(event.run_id, "das", event.das_sample_idx)
        assert event.features_array()[0, 0] == event.das_sample_idx


def test_missing_dataset_reports_setup_step(scenario, tmp_path, caplog):
    assert cli.main([str(scenario), "--dry-run", str(tmp_path / "events.jsonl")]) == 1
    assert "make etl" in caplog.text


def test_invalid_features_fail_validation(scenario, tmp_path, caplog):
    write_recording(tmp_path / "processed", pd.DatetimeIndex(["2023-06-19T23:59:40Z"]), value=np.nan)
    output = tmp_path / "events.jsonl"
    assert cli.main([str(scenario), "--dry-run", str(output)]) == 1
    assert "DAS sample 100" in caplog.text and "NaN" in caplog.text
    assert output.stat().st_size == 0
