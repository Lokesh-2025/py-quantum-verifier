import inspect
import os

import py_quantum_verifier as pqv
from py_quantum_verifier import _env, sources
from py_quantum_verifier.sources import DEFAULT_MAX_AGE_HOURS


def test_default_max_age_is_six_hours_everywhere():
    assert DEFAULT_MAX_AGE_HOURS == 6.0
    bad = []
    for name in dir(pqv):
        fn = getattr(pqv, name)
        if callable(fn) and not isinstance(fn, type):
            try:
                p = inspect.signature(fn).parameters.get("max_age_hours")
            except (TypeError, ValueError):
                continue
            if p is not None and p.default != 6.0:
                bad.append((name, p.default))
    assert not bad


def test_two_hours_still_works(monkeypatch):
    from tests.conftest import build_fake_db
    db = build_fake_db(polled_hours_ago=3)
    from py_quantum_verifier import turso
    monkeypatch.setattr(turso, "execute", lambda sql, params=(), timeout=0: [tuple(r) for r in db.execute(sql, tuple(params)).fetchall()])
    assert pqv.resolve_device("ibm_fez").calibration.source == "snapshot"           # 3h old, default 6h
    assert pqv.resolve_device("ibm_fez", max_age_hours=2).calibration.source == "builtin"


def test_every_verdict_states_data_age(fake_db):
    v = pqv.verify_experiment(__import__("tests.test_verify", fromlist=["bell"]).bell(), "ibm_fez")
    assert v.calibration["data_age_hours"] is not None
    assert "data age" in v.provenance and "vendor-measured" in v.provenance


def test_dotenv_loaded_without_overwriting(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("IONQ_API_KEY=from_file\nIBM_INSTANCE=file_instance\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PQV_NO_DOTENV", raising=False)
    monkeypatch.delenv("IONQ_API_KEY", raising=False)
    monkeypatch.setenv("IBM_INSTANCE", "from_env")          # already set: must win
    _env._loaded_paths.clear()
    assert _env.env("IONQ_API_KEY") == "from_file"
    assert os.environ["IBM_INSTANCE"] == "from_env"
    assert sources.live_available("ionq") is None
    monkeypatch.delenv("IONQ_API_KEY")


def test_dotenv_can_be_disabled(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("IONQ_API_KEY=from_file\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PQV_NO_DOTENV", "1")
    monkeypatch.delenv("IONQ_API_KEY", raising=False)
    _env._loaded_paths.clear()
    assert _env.env("IONQ_API_KEY") is None
