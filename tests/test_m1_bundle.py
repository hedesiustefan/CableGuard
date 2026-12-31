"""Small neural networks exercise the export and live runtime without private weights."""

import json
import shutil
import uuid
from datetime import UTC, datetime, timedelta, timezone

import numpy as np
import pytest
import sqlalchemy as sa

from cableguard import registry
from cableguard.common.db import DasWindow, M1Output, ScenarioRun, get_engine
from cableguard.common.events import DasWindowEvent
from cableguard.etl.etl import make_folds
from cableguard.inference import bundle, m1
from cableguard.ingestion.storage import store_batch
from training.m1 import autoencoder, cnn, export_bundle


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    root = tmp_path_factory.mktemp("models")
    days = [f"2023-06-{i}" for i in range(16, 26)]
    detector = export_bundle.Detector(cnn.M1(), (np.full(100, -12), np.full(100, 2))).eval()
    model = autoencoder.Autoencoder(np.full(100, -11), np.ones(100))
    scorer = autoencoder.Scorer(model, np.arange(100, dtype=np.float32) / 10)
    card = {
        "folds": make_folds(days),
        "contract": bundle.CONTRACT,
        "data_hash": "ab" * 32,
        "source_md5": "ab" * 16,
        "training": {
            role: {
                "trained_at": "2023-06-30T00:00:00+00:00",
                "run": {"folds": make_folds(days), "source_md5": "ab" * 16},
                "checkpoints": dict.fromkeys(days, "ab" * 32),
            }
            for role in bundle.OUTPUTS
        },
        "metrics": {
            "cnn": dict.fromkeys(days, {"best_epoch": 1}),
            "autoencoder": {
                day: {"calibration_windows": len(scorer.reference), "cutoff": scorer.cutoff} for day in days
            },
        },
    }
    with registry.publish(bundle.NAME, "v1", card, root) as stage:
        export_bundle.export_network(detector, stage / "cnn.onnx", "cnn")
        export_bundle.export_network(export_bundle.Reconstruction(model), stage / "autoencoder.onnx", "autoencoder")
        for day in days:
            for role in bundle.OUTPUTS:
                shutil.copyfile(stage / f"{role}.onnx", stage / f"{day}-{role}.onnx")
            np.save(stage / f"{day}-reference.npy", scorer.reference)
        for role in bundle.OUTPUTS:
            (stage / f"{role}.onnx").unlink()
    return root / "m1/v1", detector, scorer


def test_runtime_and_day_selection(exported):
    path, detector, scorer = exported
    _, models = registry.load_dir(path)
    assert len(models) == 10
    ts = datetime(2023, 6, 17, 1, tzinfo=timezone(timedelta(hours=2)))
    pair = bundle.for_timestamp(models, ts)
    assert pair is models["2023-06-16"]
    with pytest.raises(ValueError, match="No held-out"):
        bundle.for_timestamp(models, datetime(2023, 6, 26, tzinfo=UTC))
    windows = np.random.default_rng(42).normal(-12, 1, (3, 247, 100)).astype(np.float32)
    export_bundle.check_parity(pair, detector, scorer, windows)
    export_bundle.check_parity(pair, detector, scorer, windows[:1])
    with pytest.raises(ValueError, match="finite"):
        pair.predict(np.full((1, 247, 100), np.nan))


def test_incomplete_or_corrupt_pair_fails_before_switch(exported, tmp_path):
    path = shutil.copytree(exported[0], tmp_path / "v1")
    card = registry.read_card(path)
    del card["artifacts"]["2023-06-16-cnn"]
    (path / registry.CARD).write_text(json.dumps(card))
    with pytest.raises(ValueError, match="Incomplete"):
        registry.load_dir(path)
    (path / registry.CARD).write_bytes((exported[0] / registry.CARD).read_bytes())
    (path / "2023-06-16-reference.npy").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="changed"):
        registry.load_dir(path)


def test_online_model_switch_and_day_boundary(exported, migrated, tmp_path, caplog):
    _, owner = migrated
    root = tmp_path / "models"
    first = shutil.copytree(exported[0], root / "m1/v1")
    second = shutil.copytree(first, root / "m1/v2")
    card = registry.read_card(second)
    card["version"] = "v2"
    (second / registry.CARD).write_text(json.dumps(card))
    ids = [registry.register(owner, path, root) for path in (first, second)]
    registry.activate(owner, "m1", "v1", root)
    run_id = uuid.uuid4().hex
    start = datetime(2023, 6, 19, 23, 59, 50, tzinfo=UTC)
    with owner.begin() as conn:
        conn.execute(sa.insert(ScenarioRun).values(run_id=run_id, policy="rules"))
        conn.execute(
            sa.insert(DasWindow).values(
                run_id=run_id,
                ts=start,
                emit_at=start,
                event_id=uuid.uuid4(),
                das_sample_idx=10,
            )
        )
    app = get_engine("app")
    active = m1.ActiveModel(app, root=root, every_s=0)
    try:
        records = []
        for i, ts in enumerate((start, start + timedelta(seconds=10), start + timedelta(days=30))):
            event = DasWindowEvent.from_array(
                run_id=run_id, ts=ts, emit_at=ts, das_sample_idx=i, features=np.full((247, 100), -12.0 + i)
            )
            records.append((i, event.to_bytes()))
        store_batch(app, tmp_path, "das.window", 0, records)
        m1.report_skipped(app, active.current)
        assert "historical windows" in caplog.text and "No held-out M1 model" in caplog.text
        assert m1.score_batch(app, active.current, tmp_path) == 2
        registry.activate(owner, "m1", "v2", root)
        assert active.get().model_id == ids[0]
        active.pending.result(timeout=30)
        assert active.get().model_id == ids[1]
        assert m1.score_batch(app, active.current, tmp_path) == 0
        next_event = DasWindowEvent.from_array(
            run_id=run_id, ts=start, emit_at=start, das_sample_idx=3, features=np.full((247, 100), -10.0)
        )
        store_batch(app, tmp_path, "das.window", 0, [(3, next_event.to_bytes())])
        assert m1.score_batch(app, active.current, tmp_path) == 1
        with app.connect() as conn:
            rows = conn.execute(
                sa.select(M1Output).where(M1Output.run_id == run_id).order_by(M1Output.das_sample_idx)
            ).all()
        assert [row.model_id for row in rows] == [ids[0], ids[0], ids[1]]
        for row in rows:
            assert 0 <= row.vessel_prob <= 1 and 0 <= row.anomaly_score <= 1
            assert 0 <= row.position_m <= 2553 and 0 <= row.channel_start <= row.channel_end < 250
    finally:
        active.close()
        app.dispose()
