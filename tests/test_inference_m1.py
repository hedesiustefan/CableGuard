import time
import uuid
from datetime import UTC, datetime, timedelta
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import sqlalchemy as sa
import xgboost as xgb

from cableguard import registry
from cableguard.common.db import M1Output, ScenarioRun, get_engine
from cableguard.common.events import DasWindowEvent
from cableguard.inference import m1
from cableguard.ingestion import archive
from cableguard.ingestion.storage import store_batch
from training.m1.features import channel_mean

TS = datetime(2023, 6, 19, 14, 0, tzinfo=UTC)
NEAR, FAR = -10.0, -14.0


def _models():
    rng = np.random.default_rng(0)
    level = np.repeat([NEAR, FAR], 50)
    x = level[:, None] + rng.normal(scale=0.1, size=(100, 100))
    far = (level == FAR).astype(int)
    classifier = xgb.XGBClassifier(n_estimators=10, max_depth=2).fit(x, far)
    regressor = xgb.XGBRegressor(n_estimators=10, max_depth=2).fit(x[:50], np.full(50, 400.0))
    return {"classifier": classifier, "regressor": regressor}


def _export(root, name, version):
    return registry.export(name, version, _models(), {"data_hash": "ab" * 32}, root)


def _das(run_id, idx, level, delay_s=0):
    return DasWindowEvent.from_array(
        run_id=run_id,
        ts=TS + timedelta(seconds=10 * idx),
        emit_at=TS + timedelta(seconds=10 * idx + delay_s),
        das_sample_idx=idx,
        features=np.full((247, 100), level),
    )


def test_features_average_the_channels():
    event = _das("r", 0, FAR)
    array = event.features_array()
    array[:, 3] = np.arange(247)
    event = DasWindowEvent.from_array(**(event.model_dump(exclude={"features"}) | {"features": array}))
    x = m1.features([event])
    assert x.shape == (1, 100)
    assert x[0, 3] == pytest.approx(123.0) and x[0, 0] == pytest.approx(FAR)


def test_online_features_match_training():
    rng = np.random.default_rng(1)
    day = rng.normal(-12, 2, size=(8, 247, 100)).astype(np.float32)
    events = [
        DasWindowEvent.from_array(**(_das("r", i, FAR).model_dump(exclude={"features"}) | {"features": day[i]}))
        for i in range(8)
    ]
    np.testing.assert_array_equal(m1.features(events), channel_mean(day))


def test_predict_uses_the_near_class_and_hides_far_distances(tmp_path):
    _, loaded = registry.load_dir(_export(tmp_path, "m1_xgb", "v1"))
    model = SimpleNamespace(models=loaded)
    prob, distance = m1.predict(model, np.vstack([np.full(100, NEAR), np.full(100, FAR)]))
    assert prob[0] > 0.5 > prob[1]
    assert distance[0] == pytest.approx(400.0, abs=50) and np.isnan(distance[1])


@pytest.fixture
def stack(migrated, tmp_path):
    _, owner = migrated
    name = f"m1_{uuid.uuid4().hex[:6]}"
    first = registry.register(owner, _export(tmp_path, name, "v1"), tmp_path)
    registry.activate(owner, name, "v1", tmp_path)
    run_id = uuid.uuid4().hex
    with owner.begin() as conn:
        conn.execute(sa.insert(ScenarioRun).values(run_id=run_id, policy="rules"))
    app = get_engine("app")
    try:
        yield SimpleNamespace(owner=owner, app=app, name=name, first=first, run_id=run_id, root=tmp_path)
    finally:
        app.dispose()


def _rows(engine, run_id):
    with engine.connect() as conn:
        return conn.execute(
            sa.select(M1Output).where(M1Output.run_id == run_id).order_by(M1Output.das_sample_idx)
        ).all()


def test_scores_valid_windows_once(stack):
    model = registry.load_active(stack.app, stack.name, stack.root)
    first = _das(stack.run_id, 0, NEAR)
    duplicate = _das(stack.run_id, 5, FAR).model_copy(update={"event_id": first.event_id})
    records = [
        (0, first.to_bytes()),
        (1, _das(stack.run_id, 1, FAR, delay_s=60).to_bytes()),
        (2, _das(stack.run_id, 2, NEAR, delay_s=61).to_bytes()),
        (3, b"not json"),
        (4, _das("unknown-run", 3, NEAR).to_bytes()),
        (5, duplicate.to_bytes()),
    ]
    assert m1.score_batch(stack.app, model, stack.root) == 0
    sent = int(time.time() * 1000) - 250
    result = store_batch(stack.app, stack.root, "das.window", 0, records, broker_timestamps={0: sent})
    assert (result.accepted, result.duplicates, result.late, len(result.rejected)) == (3, 1, 1, 2)
    assert m1.score_batch(stack.app, model, stack.root) == 2
    rows = _rows(stack.app, stack.run_id)
    assert [r.das_sample_idx for r in rows] == [0, 1]
    assert rows[0].vessel_prob > 0.5 > rows[1].vessel_prob
    assert rows[0].distance_m is not None and rows[1].distance_m is None
    assert {r.model_id for r in rows} == {stack.first}
    assert rows[0].latency_ms >= 250 and rows[1].latency_ms is None

    # A restart or broker replay must preserve the first accepted event and its model.
    store_batch(stack.app, stack.root, "das.window", 0, records[:2])
    restarted = registry.load_active(stack.app, stack.name, stack.root)
    assert m1.score_batch(stack.app, restarted, stack.root) == 0
    assert _rows(stack.app, stack.run_id) == rows


def test_hot_reload_after_activation(stack):
    now = [0.0]
    model = m1.ActiveModel(stack.app, stack.name, stack.root, every_s=5, clock=lambda: now[0])
    second = registry.register(stack.owner, _export(stack.root, stack.name, "v2"), stack.root)
    registry.activate(stack.owner, stack.name, "v2", stack.root)
    now[0] = 4.9
    assert model.get().version == "v1" and model.pending is None
    now[0] = 5.0
    assert model.get().version == "v1"
    model.pending.result(timeout=30)
    assert (model.get().version, model.get().model_id) == ("v2", second)
    model.close()


def test_failed_reload_keeps_the_current_model(stack, monkeypatch):
    now = [0.0]
    model = m1.ActiveModel(stack.app, stack.name, stack.root, every_s=1, clock=lambda: now[0])
    monkeypatch.setattr(registry, "active_id", Mock(return_value=stack.first + 999))
    monkeypatch.setattr(registry, "load_active", Mock(side_effect=ValueError("broken")))
    now[0] = 2
    model.get()
    with pytest.raises(ValueError):
        model.pending.result(timeout=30)
    assert model.get().model_id == stack.first and model.pending is None
    model.close()


def test_no_active_model_fails_at_start(migrated):
    _, owner = migrated
    with pytest.raises(LookupError):
        m1.ActiveModel(owner, "never-registered")


def test_retry_after_archive_and_database_failures(stack, monkeypatch):
    model = m1.ActiveModel(stack.app, stack.name, stack.root)
    records = [(0, _das(stack.run_id, 0, NEAR).to_bytes())]
    store_batch(stack.app, stack.root, "das.window", 0, records)
    read = archive.read_messages
    attempts = 0

    def flaky_read(*args):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OSError("temporarily unavailable")
        if attempts == 2:
            raise sa.exc.OperationalError("query", {}, Exception())
        return read(*args)

    monkeypatch.setattr(archive, "read_messages", flaky_read)
    stop = Event()
    waits = []

    def wait(seconds):
        waits.append(seconds)
        if seconds == m1.POLL_INTERVAL_S or len(waits) > 3:
            stop.set()

    monkeypatch.setattr(stop, "wait", wait)
    m1.consume(stack.app, model, stack.root, stop)
    model.close()
    assert waits == [1, 1, m1.POLL_INTERVAL_S]
    assert attempts == 3 and len(_rows(stack.app, stack.run_id)) == 1


def test_channel_span_uses_original_channel_numbers():
    weights = np.zeros(247)
    weights[[58, 59, 120, 122]] = 0.25
    assert m1.channel_span(weights) == (123, 125)
    weights[59] = 0.75
    assert m1.channel_span(weights) == (62, 62)


def test_scoring_keeps_up_with_ten_times_replay(stack):
    rng = np.random.default_rng(1)
    x = rng.normal(-12, 1, size=(400, 100))
    models = {
        "classifier": xgb.XGBClassifier(n_estimators=500, max_depth=10, n_jobs=2).fit(x, (x[:, 0] > -12).astype(int)),
        "regressor": xgb.XGBRegressor(n_estimators=500, max_depth=10, n_jobs=2).fit(x, x[:, 1] * 100),
    }
    model = SimpleNamespace(name=stack.name, version="v1", model_id=stack.first, models=models)
    records = [(i, _das(stack.run_id, 100 + i, -12.0 + i % 3).to_bytes()) for i in range(64)]
    store_batch(stack.app, stack.root, "das.window", 0, records)
    started = time.monotonic()
    assert m1.score_batch(stack.app, model, stack.root) == len(records)
    per_window_s = (time.monotonic() - started) / len(records)
    assert per_window_s < 1.0
