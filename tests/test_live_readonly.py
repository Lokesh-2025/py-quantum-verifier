"""Read-only checks against the REAL IonQ API. Skipped unless you opt in with your own key:

    IONQ_API_KEY=... PQV_RUN_LIVE=1 pytest -m live tests/test_live_readonly.py

Nothing here submits a job to a QPU: it reads the device list and calibration, and runs one tiny circuit on IonQ's
free cloud *simulator*. (The default test run blocks the network; this module re-enables it only when opted in.)
"""
import os

import pytest

import py_quantum_verifier as pqv
from tests.test_verify import bell

pytestmark = [pytest.mark.live,
              pytest.mark.skipif(os.environ.get("PQV_RUN_LIVE") != "1", reason="set PQV_RUN_LIVE=1 and IONQ_API_KEY to run")]


@pytest.fixture(autouse=True)
def _real_network(monkeypatch):
    # undo the default no-network guard from conftest (set up before this fixture runs)
    import requests
    from py_quantum_verifier import turso
    monkeypatch.undo()
    monkeypatch.delenv("PQV_NO_DOTENV", raising=False)
    if not os.environ.get("IONQ_API_KEY"):
        pytest.skip("IONQ_API_KEY is not set (environment or .env)")
    assert requests and turso


def _available_qpu():
    qpus = [d for d in pqv.ionq_devices(source="live")["devices"] if d["type"] == "hardware" and d["available"]]
    if not qpus:
        pytest.skip("no available IonQ QPU right now")
    return qpus[0]["name"]


def test_ionq_live_calibration_of_an_available_qpu():
    name = _available_qpu()
    dev = pqv.resolve_device(name, "live")          # raises SourceUnavailable if the characterization can't be read
    assert dev.calibration.source == "live" and 0 < dev.noise.p2 < 0.2
    assert dev.calibration.measured_at, "characterization date should be parsed"


def test_ionq_compare_devices_live():
    out = pqv.ionq_compare_devices(source="live")
    assert out["source"] == "live" and out["devices"]
    assert all("characterization_error" not in d for d in out["devices"])


def test_ionq_cloud_simulator_read_only():
    name = _available_qpu()
    v = pqv.verify_experiment(bell(), name, source="live")     # source="live" requires the cloud simulator
    assert v.metrics["simulator"] == "ionq-cloud-simulator"
    assert v.go, v
