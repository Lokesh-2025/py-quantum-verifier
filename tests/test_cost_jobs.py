"""Cost, optimal-backend and job tests. Everything is mocked: nothing here can reach real hardware."""
import math
from types import SimpleNamespace as NS

import pytest
from qiskit import QuantumCircuit
from qiskit.providers.fake_provider import GenericBackendV2

import py_quantum_verifier as pqv
from py_quantum_verifier import SourceUnavailable, memory
from tests.test_verify import bell


# ----------------------------------------------------------------- cost
def test_ionq_cost_keeps_large_angle_rzz_decomposition():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.rzz(5.0, 0, 1)            # 0.796 turns > 0.25 -> must be split into 4 native ZZ
    qc.measure([0, 1], [0, 1])
    assert pqv.estimate_ionq_gates(qc)["two_qubit_gates"] == math.ceil(5.0 / (2 * math.pi) / 0.25)
    c = pqv.estimate_ionq_cost(qc)
    assert c["likely_at_floor"] and c["estimated_total_usd_low"] == c["estimated_total_usd_high"] == 168.2


def test_ionq_cost_above_floor_is_a_range():
    qc = QuantumCircuit(2, 2)
    for _ in range(30):
        qc.rzz(0.3, 0, 1)
        qc.barrier()
    qc.measure([0, 1], [0, 1])
    c = pqv.estimate_ionq_cost([qc, qc], shots=100)
    assert not c["likely_at_floor"] and c["estimated_total_usd_low"] < c["estimated_total_usd_high"]
    assert c["num_circuits_in_batch"] == 2 and "LOW" in c["confidence"]


def test_estimate_runtime_uses_supplied_queue():
    r = pqv.estimate_runtime(bell(), "ibm-heron", shots=1000, pending_jobs=10)
    assert r["queue_wait_estimate_mins"] == 5.0 and r["pending_jobs_source"] == "caller-supplied"


def test_find_optimal_backend_side_by_side_and_partial_failure():
    r = pqv.find_optimal_backend(bell(), ibm_device="ibm-heron", ionq_device="ionq-forte-1")
    assert r["ibm"]["cost"]["unit"].startswith("QPU minutes") and r["ionq"]["cost"]["unit"] == "USD"
    assert "side by side" in r["recommendation"]
    r2 = pqv.find_optimal_backend(bell(), ibm_device="nonsense", ionq_device="ionq-forte-1")
    assert "error" in r2["ibm"] and "Only ionq" in r2["recommendation"]
    assert pqv.find_optimal_backend(bell(), ibm_device="", ionq_device="")["recommendation"].startswith("Neither")


# ----------------------------------------------------------------- mocks
class FakeSampler:
    runs = []

    def __init__(self, mode):
        self.mode = mode

    def run(self, pubs, shots):
        FakeSampler.runs.append((self.mode.name, pubs[0].num_qubits, shots))
        return NS(job_id=lambda: "ibm-job-1")


class FakeIBMService:
    def __init__(self, remaining=10_000):
        self.remaining = remaining

    def backend(self, name):
        return GenericBackendV2(num_qubits=5, seed=1)

    def usage(self):
        return {"usage_remaining_seconds": self.remaining, "usage_consumed_seconds": 1, "usage_limit_seconds": 600}

    def instances(self):
        return ["open"]


class FakeIonQBackend(GenericBackendV2):
    submitted = []

    def run(self, circuits, shots=1024, **kw):
        FakeIonQBackend.submitted.append(shots)
        return NS(job_id=lambda: "ionq-job-1", status=lambda: "DONE")


class FakeIonQProvider:
    def get_backend(self, name, gateset="native"):
        b = FakeIonQBackend(num_qubits=5, seed=2)
        b.requested = name
        return b


@pytest.fixture(autouse=True)
def _reset_mocks():
    FakeSampler.runs.clear()
    FakeIonQBackend.submitted.clear()


def resp(payload):
    return NS(raise_for_status=lambda: None, json=lambda: payload)


# ----------------------------------------------------------------- jobs
def test_submit_refused_by_verifier_gate():
    qc = QuantumCircuit(2)
    qc.h(0)  # no measurements
    r = pqv.submit_job(qc, "ibm_fez", confirm_real_hardware=True, service=FakeIBMService(), sampler_cls=FakeSampler)
    assert r["submitted"] is False and "Refused by the verifier" in r["error"] and r["verdict"].blocked
    assert FakeSampler.runs == []


def test_real_hardware_needs_explicit_confirmation():
    r = pqv.submit_job(bell(), "ibm_fez", service=FakeIBMService(), sampler_cls=FakeSampler)
    assert r["submitted"] is False and "confirm_real_hardware" in r["hint"]
    assert FakeSampler.runs == []
    r = pqv.submit_job(bell(), "qpu.forte-1", ionq_provider=FakeIonQProvider())
    assert r["submitted"] is False and FakeIonQBackend.submitted == []


def test_ibm_submit_with_confirmation_and_quota(tmp_path):
    memory.enable(tmp_path / "m.db")
    r = pqv.submit_job(bell(), "ibm_fez", shots=500, confirm_real_hardware=True, service=FakeIBMService(),
                       sampler_cls=FakeSampler, expected_marked_bitstrings=["00", "11"],
                       expected_amplification=2.0, tolerance=0.3)
    assert r["submitted"] and r["job_id"] == "ibm-job-1" and r["is_real_hardware"]
    assert FakeSampler.runs[0][2] == 500
    assert r["memory_prediction"]["recorded"]
    assert memory.find_predictions_for_job("ibm-job-1")


def test_ibm_quota_refusal():
    r = pqv.submit_job(bell(), "ibm_fez", confirm_real_hardware=True, service=FakeIBMService(remaining=0),
                       sampler_cls=FakeSampler)
    assert r["submitted"] is False and "exceeds remaining quota" in r["error"] and FakeSampler.runs == []


def test_ibm_drift_alert_refuses_unless_confirmed(fake_db):
    kw = dict(confirm_real_hardware=True, service=FakeIBMService(), sampler_cls=FakeSampler)
    r = pqv.submit_job(bell(), "ibm_fez", **kw)
    assert r["submitted"] is False and "calibration alert" in r["error"]
    ok = pqv.submit_job(bell(), "ibm_fez", confirm_despite_drift_alert=True, **kw)
    assert ok["submitted"]


def test_ionq_budget_refusal_and_success(monkeypatch):
    monkeypatch.setenv("IONQ_API_KEY", "not-a-real-key")
    poor = lambda url, headers: resp({"projects": [{"id": "p", "name": "poor", "quotaLimit": 10, "quotaUsage": 0,  # noqa: E731
                                                    "allowedTargets": ["qpu.forte-1"]}]})
    r = pqv.submit_job(bell(), "qpu.forte-1", confirm_real_hardware=True, ionq_provider=FakeIonQProvider(),
                       ionq_http_get=poor)
    assert r["submitted"] is False and "exceeds remaining budget" in r["error"] and FakeIonQBackend.submitted == []
    rich = lambda url, headers: resp({"projects": [{"id": "p", "name": "rich", "quotaLimit": 1000, "quotaUsage": 0,  # noqa: E731
                                                    "allowedTargets": ["qpu.forte-1"]}]})
    ok = pqv.submit_job(bell(), "qpu.forte-1", confirm_real_hardware=True, ionq_provider=FakeIonQProvider(),
                        ionq_http_get=rich)
    assert ok["submitted"] and ok["job_id"] == "ionq-job-1"


def test_ionq_free_simulator_needs_no_confirmation_or_budget():
    r = pqv.submit_job(bell(), "ionq_simulator", shots=64, ionq_provider=FakeIonQProvider())
    assert r["submitted"] and not r["is_real_hardware"] and FakeIonQBackend.submitted == [64]


def test_missing_credentials_raise_not_silently_skip():
    with pytest.raises(SourceUnavailable, match="IBM_QUANTUM_TOKEN"):
        pqv.submit_job(bell(), "ibm_fez", confirm_real_hardware=True)  # no mock service, no token
    with pytest.raises(SourceUnavailable, match="IONQ_API_KEY"):
        pqv.ibm_account_check() if False else pqv.ionq_account_check()


def test_account_checks_parse_responses():
    a = pqv.ibm_account_check(FakeIBMService(remaining=0))
    assert a["zero_quota_warning"] and a["usage"]["seconds_remaining"] == 0


def test_ionq_account_flags_zero_budget(monkeypatch):
    monkeypatch.setenv("IONQ_API_KEY", "k")
    get = lambda url, headers: resp({"projects": [{"id": "1", "name": "z", "quotaLimit": 0, "quotaUsage": 0}]})  # noqa: E731
    out = pqv.ionq_account_check(get)
    assert out["projects"][0]["zero_budget_warning"] and "WARNING" in out["note"]


def test_job_status_results_and_memory_sync(tmp_path):
    memory.enable(tmp_path / "m.db")
    p = memory.record_prediction("q", "ibm", "ibm_fez", 2.0, ["00", "11"])
    memory.attach_job_id(p["prediction_id"], "j9")
    bits = NS(get_counts=lambda: {"00": 480, "11": 500, "01": 20})
    job = NS(status=lambda: "DONE", backend=lambda: "ibm_fez",
             result=lambda: [NS(data=NS(meas=bits))])
    svc = NS(job=lambda jid: job)
    assert pqv.job_status("j9", "ibm", service=svc)["status"] == "DONE"
    assert pqv.job_results("j9", "ibm", service=svc)["total_shots"] == 1000
    out = pqv.sync_memory_for_job("j9", "ibm", service=svc)
    assert out["synced"] and out["recorded"][0]["real_amplification"] == pytest.approx(1.96, abs=1e-3)
    assert memory.memory_summary("ibm")["predictions_with_real_results"] == 1
    ionq = NS(get_backend=lambda n: NS(retrieve_job=lambda jid: NS(status=lambda: "COMPLETED",
                                                                     result=lambda: NS(get_counts=lambda: {"0": 5}))))
    assert pqv.job_status("x", "ionq", ionq_provider=ionq)["status"] == "COMPLETED"
    assert pqv.job_results("x", "ionq", ionq_provider=ionq)["counts"] == {"0": 5}


def test_ionq_preflight_never_submits(monkeypatch):
    monkeypatch.setenv("IONQ_API_KEY", "k")
    get = lambda url, headers: resp({"projects": [{"id": "p", "name": "poor", "quotaLimit": 5, "quotaUsage": 0,  # noqa: E731
                                                    "allowedTargets": ["qpu.forte-1"]}]})
    out = pqv.ionq_preflight(bell(), "qpu.forte-1", ionq_http_get=get)
    assert out["verdict"].go and out["would_submit"] is False and "exceeds remaining budget" in out["budget"]["error"]


def test_cancel_and_list_jobs_use_the_service_only():
    cancelled = []
    job = NS(cancel=lambda: cancelled.append(1), job_id=lambda: "j", status=lambda: "RUNNING")
    svc = NS(job=lambda jid: job, jobs=lambda limit: [job])
    assert pqv.cancel_job("j", service=svc)["cancel_requested"] and cancelled == [1]
    assert pqv.list_jobs(service=svc)["jobs"][0]["job_id"] == "j"
