import json

import numpy as np
import pytest
import xgboost as xgb

from cableguard import registry


def _models():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, 100))
    classifier = xgb.XGBClassifier(n_estimators=3, max_depth=2).fit(x, (x[:, 0] > 0).astype(int))
    regressor = xgb.XGBRegressor(n_estimators=3, max_depth=2).fit(x, x[:, 1] * 100)
    return x, {"classifier": classifier, "regressor": regressor}


def _export(root, name, version):
    _, models = _models()
    return registry.export(name, version, models, {"data_hash": "ab" * 32, "metrics": {"f1_weighted": 90.0}}, root)


def test_export_round_trip(tmp_path):
    x, models = _models()
    path = registry.export("m1_xgb", "v1", models, {"data_hash": "ab" * 32}, tmp_path)
    assert path == tmp_path / "m1_xgb" / "v1"
    assert not (tmp_path / "m1_xgb" / "v1.tmp").exists()
    card, loaded = registry.load_dir(path)
    assert card["name"] == "m1_xgb" and card["version"] == "v1" and card["data_hash"] == "ab" * 32
    assert card["artifacts"]["classifier"].items() >= {"file": "classifier.json", "kind": "xgb_classifier"}.items()
    np.testing.assert_array_equal(loaded["classifier"].predict(x), models["classifier"].predict(x))
    np.testing.assert_allclose(loaded["regressor"].predict(x), models["regressor"].predict(x))


def test_export_never_overwrites(tmp_path):
    _export(tmp_path, "m1_xgb", "v1")
    before = (tmp_path / "m1_xgb" / "v1" / "card.json").read_text()
    with pytest.raises(FileExistsError):
        _export(tmp_path, "m1_xgb", "v1")
    assert (tmp_path / "m1_xgb" / "v1" / "card.json").read_text() == before


def test_export_rejects_unknown_model(tmp_path):
    with pytest.raises(TypeError):
        registry.export("m", "v1", {"model": object()}, {}, tmp_path)
    assert not (tmp_path / "m" / "v1").exists()


def test_switching_active_version(migrated, tmp_path, monkeypatch):
    _, engine = migrated
    monkeypatch.setenv("CABLEGUARD_MODELS_DIR", str(tmp_path))
    first = registry.register(engine, _export(tmp_path, "switch", "v1"))
    second = registry.register(engine, _export(tmp_path, "switch", "v2"))
    assert registry.active_id(engine, "switch") is None
    with pytest.raises(LookupError):
        registry.load_active(engine, "switch")

    assert registry.activate(engine, "switch", "v1") == first
    loaded = registry.load_active(engine, "switch")
    assert (loaded.model_id, loaded.version) == (first, "v1")
    assert set(loaded.models) == {"classifier", "regressor"}

    assert registry.main(["activate", "switch", "v2"]) == 0
    assert registry.active_id(engine, "switch") == second
    assert registry.load_active(engine, "switch").version == "v2"


def test_registered_row_matches_card(migrated, tmp_path):
    _, engine = migrated
    model_id = registry.register(engine, _export(tmp_path, "row", "v1"), tmp_path)
    with engine.connect() as conn:
        row = conn.exec_driver_sql(f"SELECT * FROM model_registry WHERE model_id = {model_id}").one()
    assert (row.name, row.version, row.path, row.active) == ("row", "v1", "row/v1", False)
    assert row.data_hash == "ab" * 32 and row.metrics == {"f1_weighted": 90.0}


def test_activate_unknown_version_keeps_current(migrated, tmp_path, monkeypatch, capsys):
    _, engine = migrated
    monkeypatch.setenv("CABLEGUARD_MODELS_DIR", str(tmp_path))
    current = registry.register(engine, _export(tmp_path, "keep", "v1"))
    registry.activate(engine, "keep", "v1")
    assert registry.main(["activate", "keep", "v9"]) == 1
    assert "not registered" in capsys.readouterr().out
    assert registry.active_id(engine, "keep") == current


def test_card_version_must_match_registry(migrated, tmp_path):
    _, engine = migrated
    path = _export(tmp_path, "tampered", "v1")
    registry.register(engine, path, tmp_path)
    registry.activate(engine, "tampered", "v1", tmp_path)
    card = json.loads((path / "card.json").read_text())
    (path / "card.json").write_text(json.dumps({**card, "version": "v2"}))
    with pytest.raises(ValueError, match="registry says v1"):
        registry.load_active(engine, "tampered", tmp_path)


def test_export_script_fits_both_models(tmp_path, monkeypatch):
    from training.m1 import export

    monkeypatch.setattr(export, "SETTINGS", {"n_estimators": 3, "max_depth": 2})
    rng = np.random.default_rng(1)
    arrays = {
        "bands": rng.normal(size=(30, 100)).astype(np.float32),
        "distance": np.tile([200.0, 800.0, 2500.0], 10),
        "days": np.array(["2023-06-16"] * 30),
    }
    models = export.fit(arrays)
    path = registry.export(export.NAME, "v1", models, {"metrics": {}}, tmp_path)
    _, loaded = registry.load_dir(path)
    assert loaded["classifier"].predict(arrays["bands"]).shape == (30,)
    assert loaded["regressor"].n_features_in_ == 100


def test_changed_model_file_is_refused(tmp_path):
    path = _export(tmp_path, "m1_xgb", "v1")
    card = json.loads((path / "card.json").read_text())
    assert len(card["artifacts"]["classifier"]["sha256"]) == 64
    assert registry.verify(path) == []
    (path / "regressor.json").write_text("{}")
    (path / "classifier.json").unlink()
    assert sorted(registry.verify(path)) == [str(path / "classifier.json"), str(path / "regressor.json")]
    with pytest.raises(ValueError, match="missing or changed"):
        registry.load_dir(path)


def test_activate_refuses_a_broken_folder(migrated, tmp_path):
    _, engine = migrated
    good = registry.register(engine, _export(tmp_path, "broken", "v1"), tmp_path)
    registry.activate(engine, "broken", "v1", tmp_path)
    bad = _export(tmp_path, "broken", "v2")
    registry.register(engine, bad, tmp_path)
    (bad / "classifier.json").write_text("{}")
    with pytest.raises(ValueError):
        registry.activate(engine, "broken", "v2", tmp_path)
    assert registry.active_id(engine, "broken") == good


def test_missing_regressor_keeps_current_version(migrated, tmp_path):
    _, engine = migrated
    name = "incomplete"
    good = registry.register(engine, _export(tmp_path, name, "v1"), tmp_path)
    registry.activate(engine, name, "v1", tmp_path)
    path = _export(tmp_path, name, "v2")
    registry.register(engine, path, tmp_path)
    card = registry.read_card(path)
    del card["artifacts"]["regressor"]
    (path / registry.CARD).write_text(json.dumps(card))
    with pytest.raises(ValueError, match="classifier and regressor"):
        registry.activate(engine, name, "v2", tmp_path)
    assert registry.active_id(engine, name) == good


def test_wrong_feature_count_cannot_be_published(tmp_path):
    _, models = _models()
    models["regressor"].fit(np.ones((8, 3)), np.arange(8))
    with pytest.raises(ValueError, match="Incompatible"):
        registry.export("m1_xgb", "v1", models, {}, tmp_path)
    assert not (tmp_path / "m1_xgb/v1").exists()


def test_app_user_reads_but_cannot_activate(migrated, tmp_path):
    from sqlalchemy.exc import DBAPIError

    from cableguard.common.db import get_engine

    _, engine = migrated
    registry.register(engine, _export(tmp_path, "readonly", "v1"), tmp_path)
    registry.register(engine, _export(tmp_path, "readonly", "v2"), tmp_path)
    registry.activate(engine, "readonly", "v1", tmp_path)
    app = get_engine("app")
    try:
        assert registry.load_active(app, "readonly", tmp_path).version == "v1"
        with pytest.raises(DBAPIError):
            registry.activate(app, "readonly", "v2", tmp_path)
    finally:
        app.dispose()
    assert registry.load_active(engine, "readonly", tmp_path).version == "v1"


def test_card_states_use_and_limitations(tmp_path):
    from types import SimpleNamespace

    from training.m1 import export

    (tmp_path / "manifest.json").write_text("{}")
    card = export.card(SimpleNamespace(root=tmp_path, days=["2023-06-16"]), {"f1_weighted": 89.4})
    assert card["intended_use"] and len(card["limitations"]) >= 3
    assert card["data_hash"] and card["metrics"] == {"f1_weighted": 89.4}
    assert "class 1 = no vessel" in card["outputs"]["classifier"]
