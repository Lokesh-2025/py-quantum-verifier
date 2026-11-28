"""IonQ real native gate set (qiskit-ionq) and cloud-simulator selection. Mocks only: nothing reaches IonQ."""
from types import SimpleNamespace as NS

import pytest

import py_quantum_verifier as pqv
from py_quantum_verifier import ionq_native, sources
from py_quantum_verifier.simulation import simulate_native
from py_quantum_verifier.native import compile_for_device
from py_quantum_verifier.sources import SourceUnavailable
from tests.test_verify import bell, rzz_circuit

needs_ionq = pytest.mark.skipif(ionq_native.version() is None, reason="qiskit-ionq not installed")


class FakeProvider:
    """Stand-in for qiskit_ionq.IonQProvider: records what was asked for; runs the circuit on ideal Aer."""
    asked: list = []

    def __init__(self, key):
        FakeProvider.key = key

    def get_backend(self, name, gateset="native"):
        FakeProvider.asked.append(name)
        assert name == "ionq_simulator", "must never target a QPU"
        return self

    def set_options(self, noise_model):
        FakeProvider.noise_model = noise_model

    def run(self, circuit, shots):
        from qiskit_aer import AerSimulator
        counts = AerSimulator().run(ionq_native.to_aer(circuit), shots=shots).result().get_counts()
        return NS(result=lambda timeout=None: NS(get_counts=lambda: counts))


class BoomProvider(FakeProvider):
    def run(self, circuit, shots):
        raise ConnectionError("no route to host")


def _ionq_snapshot_device(fake_db):
    return pqv.resolve_device("qpu.forte-1", "snapshot")


# ---------------------------------------------------------------- task 3: gate set
@needs_ionq
def test_real_native_gate_set_used_when_installed():
    v = pqv.verify_experiment(bell(), "ionq-forte-1")
    ops = v.checks["gate_synthesis"]["native_ops"] if "native_ops" in v.checks["gate_synthesis"] else None
    counts = v.checks["gate_synthesis"].get("native_gate_counts") or ops
    assert counts and {"gpi", "gpi2", "zz"} <= set(counts) and "rz" not in counts and "sx" not in counts
    assert v.metrics["gate_set"] == "qiskit-ionq native (gpi, gpi2, zz)"
    assert v.checks["gate_synthesis"]["native_two_qubit_gates"] == 1


@needs_ionq
def test_real_transpiler_reproduces_unpatched_rzz_blowup():
    dev = pqv.get_device("ionq-forte-1").with_native_equivalences(direct_rzz=False)
    v = pqv.verify_experiment(rzz_circuit(), dev)
    assert v.blocked and v.checks["gate_synthesis"]["native_two_qubit_gates"] == 2
    assert pqv.verify_experiment(rzz_circuit(), "ionq-forte-1").go


def test_falls_back_to_model_and_says_so(monkeypatch):
    monkeypatch.setenv("PQV_IONQ_NATIVE", "model")
    assert not ionq_native.available()
    v = pqv.verify_experiment(bell(), "ionq-forte-1")
    assert v.go and v.metrics["gate_set"] == "built-in model (rz, sx, x, zz)"
    note = v.checks["noisy_simulation"]["note"]
    assert "PQV_IONQ_NATIVE=model" in note
    est = pqv.estimate_ionq_gates(bell())
    assert est["vendor_native"] is False and "model" in est["note"]


def test_missing_library_gives_install_hint(monkeypatch):
    monkeypatch.setattr(ionq_native, "version", lambda: None)
    info = ionq_native.gateset_info()
    assert info["vendor_native"] is False and "py-quantum-verifier[live]" in info["note"]
    assert pqv.verify_experiment(bell(), "ionq-forte-1").go     # still works offline


@needs_ionq
def test_estimate_ionq_gates_counts_vendor_gates():
    est = pqv.estimate_ionq_gates(rzz_circuit())
    assert est["two_qubit_gates"] == 1 and est["vendor_native"] and est["one_qubit_gates"] > 0
    assert set(est["native_gate_counts"]) >= {"gpi", "gpi2", "zz"}


def test_ionq_extra_includes_qiskit_ionq():
    import tomllib
    from pathlib import Path
    meta = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())
    assert any(d.startswith("qiskit-ionq") for d in meta["project"]["optional-dependencies"]["live"])


# ---------------------------------------------------------------- task 2: simulator choice
def test_no_key_uses_local_aer_and_reports_it(fake_db):
    dev = _ionq_snapshot_device(fake_db)
    hw = pqv.verify.hardware_aware_simulation(bell(), dev, 512, 1)
    assert hw["simulator"] == "local-aer"
    assert "IONQ_API_KEY is not set" in hw["simulator_info"]["simulator_note"]


@needs_ionq
def test_cloud_simulator_used_with_key(monkeypatch, fake_db):
    import qiskit_ionq
    monkeypatch.setenv("IONQ_API_KEY", "test-key")
    monkeypatch.setattr(qiskit_ionq, "IonQProvider", FakeProvider)
    FakeProvider.asked = []
    dev = _ionq_snapshot_device(fake_db)
    hw = pqv.verify.hardware_aware_simulation(bell(), dev, 512, 1)
    assert hw["simulator"] == "ionq-cloud-simulator"
    assert hw["simulator_info"]["noise_model_used"] == "forte-1" and FakeProvider.noise_model == "forte-1"
    assert FakeProvider.asked == ["ionq_simulator"] and FakeProvider.key == "test-key"
    assert set(hw["counts"]) <= {"00", "11"}


@needs_ionq
def test_cloud_failure_falls_back_in_auto_but_raises_when_required(monkeypatch, fake_db):
    import qiskit_ionq
    monkeypatch.setenv("IONQ_API_KEY", "test-key")
    monkeypatch.setattr(qiskit_ionq, "IonQProvider", BoomProvider)
    dev = _ionq_snapshot_device(fake_db)
    hw = pqv.verify.hardware_aware_simulation(bell(), dev, 512, 1)
    assert hw["simulator"] == "local-aer" and "no route to host" in hw["simulator_info"]["simulator_note"]
    with pytest.raises(SourceUnavailable, match="cloud simulator required"):
        pqv.verify.hardware_aware_simulation(bell(), dev, 512, 1, cloud="require")


@needs_ionq
def test_explicit_live_raises_when_cloud_simulator_unavailable(monkeypatch):
    import qiskit_ionq
    cal = pqv.Calibration(device="qpu.forte-1", provider="ionq", source="live", p1=2e-4, p2=4e-3, readout=3e-3,
                          measured_at="2026-11-28 00:00:00+00:00", fetched_at=str(pqv.calibration.utcnow()))
    monkeypatch.setattr(sources, "_live_ionq", lambda name: cal)
    monkeypatch.setenv("IONQ_API_KEY", "test-key")
    monkeypatch.setattr(qiskit_ionq, "IonQProvider", BoomProvider)
    with pytest.raises(SourceUnavailable):
        pqv.verify_experiment(bell(), "qpu.forte-1", source="live")
    monkeypatch.setattr(qiskit_ionq, "IonQProvider", FakeProvider)
    v = pqv.verify_experiment(bell(), "qpu.forte-1", source="live")
    assert v.go and v.metrics["simulator"] == "ionq-cloud-simulator"
    assert "live qpu.forte-1" in v.provenance


def test_explicit_live_without_key_raises():
    with pytest.raises(SourceUnavailable):
        pqv.verify_experiment(bell(), "qpu.forte-1", source="live")


@needs_ionq
def test_presets_and_snapshot_source_never_use_cloud(monkeypatch, fake_db):
    import qiskit_ionq
    monkeypatch.setenv("IONQ_API_KEY", "test-key")
    monkeypatch.setattr(qiskit_ionq, "IonQProvider", BoomProvider)     # would fail if touched
    assert pqv.verify_experiment(bell(), "ionq-forte-1").metrics["simulator"] == "local-aer"
    assert pqv.verify_experiment(bell(), "qpu.forte-1", source="snapshot").metrics["simulator"] == "local-aer"


@needs_ionq
def test_falsify_and_robust_report_simulator(monkeypatch, fake_db):
    import qiskit_ionq
    monkeypatch.setenv("IONQ_API_KEY", "test-key")
    monkeypatch.setattr(qiskit_ionq, "IonQProvider", FakeProvider)
    rep = pqv.falsify_claim(bell(), "qpu.forte-1", ["00", "11"], source="auto", shots=256)
    assert rep.simulator in ("ionq-cloud-simulator", "local-aer")
    monkeypatch.delenv("IONQ_API_KEY")
    assert pqv.falsify_claim(bell(), "ionq-forte-1", ["00", "11"]).simulator == "local-aer"
