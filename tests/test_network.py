"""Real-network checks against the public read-only snapshot database. Skipped unless PQV_RUN_NETWORK=1."""
import os

import pytest

from py_quantum_verifier import resolve_device, turso, verify_experiment
from tests.test_verify import qaoa_ring

_REAL_EXECUTE, _REAL_COLUMNS = turso.execute, turso.columns

pytestmark = pytest.mark.skipif(not os.getenv("PQV_RUN_NETWORK"), reason="set PQV_RUN_NETWORK=1 to run")


@pytest.fixture(autouse=True)
def _real_network(monkeypatch):
    monkeypatch.setattr(turso, "execute", _REAL_EXECUTE)
    monkeypatch.setattr(turso, "columns", _REAL_COLUMNS)


def test_real_snapshot_has_real_coupling_map():
    dev = resolve_device("ibm_fez", "snapshot", max_age_hours=72)
    assert dev.calibration.num_qubits == 156 and len(dev.calibration.coupling_edges) == 352
    assert dev.provenance.startswith("calibration: snapshot ibm_fez, vendor-measured 20")


def test_qaoa_routing_is_seen_on_real_layout():
    v = verify_experiment(qaoa_ring(4), "ibm_fez", source="snapshot", max_age_hours=72)
    g = v.checks["gate_synthesis"]
    assert v.blocked and g["logical_two_qubit_gates"] == 4 and g["native_two_qubit_gates"] >= 11
