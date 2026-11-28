import pytest

from py_quantum_verifier import (SourceUnavailable, get_device, resolve_device, sources, verify_experiment)
from py_quantum_verifier.calibration import Calibration
from tests.conftest import build_fake_db


def test_named_presets_are_builtin_and_offline():
    dev = resolve_device("ibm-heron")
    assert dev.calibration is None and "built-in" in dev.provenance


def test_real_name_without_internet_falls_back_and_says_why():
    dev = resolve_device("ibm_fez")  # network disabled by conftest
    assert dev.calibration.source == "builtin"
    assert "IBM_QUANTUM_TOKEN is not set" in dev.calibration.note
    assert "network disabled" in dev.calibration.note


def test_explicit_live_raises_instead_of_falling_back():
    with pytest.raises(SourceUnavailable, match="IBM_QUANTUM_TOKEN"):
        resolve_device("ibm_fez", "live")
    with pytest.raises(SourceUnavailable, match="IONQ_API_KEY"):
        resolve_device("qpu.forte-1", "live")


def test_explicit_snapshot_raises_without_internet():
    with pytest.raises(SourceUnavailable, match="network disabled"):
        resolve_device("ibm_fez", "snapshot")


def test_snapshot_used_when_fresh(fake_db):
    dev = resolve_device("ibm_fez")
    cal = dev.calibration
    assert cal.source == "snapshot" and cal.num_qubits == 7
    assert len(cal.coupling_edges) == 12 and len(cal.pair_error) == 12
    assert "snapshot ibm_fez" in cal.label() and cal.measured_at.endswith("+00:00")
    assert cal.age_hours() < 1


def test_stale_snapshot_rejected_in_auto_and_explicit(monkeypatch):
    db = build_fake_db(polled_hours_ago=8)
    from py_quantum_verifier import turso
    monkeypatch.setattr(turso, "execute", lambda sql, params=(), timeout=0: [tuple(r) for r in db.execute(sql, tuple(params)).fetchall()])
    dev = resolve_device("ibm_fez")
    assert dev.calibration.source == "builtin" and "limit 6h" in dev.calibration.note
    with pytest.raises(SourceUnavailable, match="limit 6h"):
        resolve_device("ibm_fez", "snapshot")
    assert resolve_device("ibm_fez", "snapshot", max_age_hours=24).calibration.source == "snapshot"


def test_ionq_snapshot_noise(fake_db):
    dev = resolve_device("forte-1", "snapshot")
    assert dev.calibration.provider == "ionq"
    assert dev.noise.p2 == pytest.approx(0.005) and dev.noise.p1 == pytest.approx(1e-4)


def test_unknown_name():
    with pytest.raises(ValueError):
        get_device("not_a_device")
    with pytest.raises(SourceUnavailable):
        resolve_device("mystery", "snapshot")


def test_live_path_with_mocked_service(monkeypatch):
    monkeypatch.setenv("IBM_QUANTUM_TOKEN", "x")
    monkeypatch.setattr(sources, "live_available", lambda p: None)
    live = Calibration(device="ibm_fez", provider="ibm", source="live", measured_at="2026-01-01 00:00:00+00:00",
                       num_qubits=3, coupling_edges=[(0, 1), (1, 0), (1, 2), (2, 1)],
                       pair_error={(0, 1): .01, (1, 0): .01, (1, 2): .01, (2, 1): .01})
    monkeypatch.setattr(sources, "_live_ibm", lambda name: live)
    dev = resolve_device("ibm_fez")
    assert dev.calibration.source == "live" and dev.provenance.startswith("calibration: live ibm_fez, vendor-measured 2026-01-01 00:00:00+00:00, data age")


def test_calibration_from_backend_properties_stub():
    from datetime import datetime, timezone
    from types import SimpleNamespace as NS

    class Props:
        qubits = [0, 1, 2]
        last_update_date = datetime(2026, 11, 27, 16, 27, 59, tzinfo=timezone.utc)
        gates = [NS(gate="cz", qubits=[0, 1], parameters=[NS(name="gate_error", value=0.01), NS(name="gate_length", value=6.8e-8)]),
                 NS(gate="sx", qubits=[0], parameters=[NS(name="gate_error", value=0.0003)])]

        def t1(self, q): return 1e-4

        def t2(self, q): return 8e-5

        def readout_error(self, q): return 0.02

    cal = sources.calibration_from_properties("ibm_fez", Props(), [(0, 1), (1, 0)])
    assert cal.label().startswith("calibration: live ibm_fez, vendor-measured 2026-11-27 16:27:59+00:00, data age 0.0h")
    assert cal.t1_us[0] == pytest.approx(100.0) and cal.pair_error[(0, 1)] == 0.01 and cal.gate1q_error[(0, "sx")] == 0.0003


def test_routing_visible_with_real_coupling_map(fake_db):
    """A 4-ring needs SWAPs on a line device; the abstract preset cannot see that."""
    from tests.test_verify import qaoa_ring
    v = verify_experiment(qaoa_ring(4), "ibm_fez")
    assert v.calibration["source"] == "snapshot"
    g = v.checks["gate_synthesis"]
    assert g["native_two_qubit_gates"] > g["logical_two_qubit_gates"] * 2.0
    assert v.blocked and "Gate-synthesis" in v.reason
    assert "snapshot ibm_fez" in str(v)
    preset = verify_experiment(qaoa_ring(4), "ibm-heron")
    assert preset.calibration["source"] == "builtin"


def test_verify_reports_builtin_provenance_offline():
    from tests.test_verify import bell
    v = verify_experiment(bell(), "ibm_fez")
    assert v.go and v.metrics["data_source"] == "builtin" and "built-in" in v.provenance
    with pytest.raises(SourceUnavailable):
        verify_experiment(bell(), "ibm_fez", source="snapshot")
