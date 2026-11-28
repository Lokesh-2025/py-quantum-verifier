"""IonQ live parsing against the real response shapes (mocked: no keys, no internet) and best_connected_qubits."""
from types import SimpleNamespace as NS

import pytest
import requests

import py_quantum_verifier as pqv
from py_quantum_verifier import SourceUnavailable, history, sources
from py_quantum_verifier.sources import ionq_url

# ---- real IonQ shapes: relative characterization_url, fidelity.{1q,2q,spam}.mean, date
BACKENDS = [
    {"backend": "qpu.forte-1", "status": "available", "qubits": 36, "average_queue_time": 120000,
     "characterization_url": "/characterizations/abc-123", "has_access": True},
    {"backend": "qpu.forte-enterprise-1", "status": "available", "qubits": 36, "average_queue_time": 5,
     "characterization_url": "/characterizations/def-456"},
    {"backend": "simulator", "status": "available", "qubits": 29},
]
CHAR = {"id": "abc-123", "date": 1795000000, "backend": "qpu.forte-1", "qubits": 36, "connectivity": [[0, 1]],
        "fidelity": {"1q": {"mean": 0.9998}, "2q": {"mean": 0.9955}, "spam": {"mean": 0.9960}},
        "timing": {"t1": 100.0, "t2": 1.0, "2q": 0.0006}}
CHAR2 = {**CHAR, "id": "def-456", "date": "2026-11-27T12:00:00Z",
         "fidelity": {"1q": {"mean": 0.9999}, "2q": {"mean": 0.9980}, "spam": {"mean": 0.9970}}}


def fake_api(calls):
    """Behaves like IonQ: only addresses with the /v0.3 prefix work; anything else is 401."""
    def get(url, headers=None, timeout=None):
        calls.append(url)
        assert headers["Authorization"] == "apiKey k"
        path = url.replace("https://api.ionq.co", "")
        table = {"/v0.3/backends": BACKENDS, "/v0.3/characterizations/abc-123": CHAR,
                 "/v0.3/characterizations/def-456": CHAR2}
        if path not in table:
            return NS(status_code=401, json=lambda: {"error": "unauthorized"},
                      raise_for_status=lambda: (_ for _ in ()).throw(requests.HTTPError("401 Client Error")))
        return NS(status_code=200, json=lambda: table[path], raise_for_status=lambda: None)
    return get


def test_ionq_url_prefix_rules():
    assert ionq_url("/characterizations/x") == "https://api.ionq.co/v0.3/characterizations/x"
    assert ionq_url("characterizations/x") == "https://api.ionq.co/v0.3/characterizations/x"
    assert ionq_url("/backends") == "https://api.ionq.co/v0.3/backends"
    assert ionq_url("https://elsewhere.example/v9/c/1") == "https://elsewhere.example/v9/c/1"


def test_live_ionq_reads_real_shape_with_versioned_characterization_url(monkeypatch):
    calls = []
    monkeypatch.setenv("IONQ_API_KEY", "k")
    monkeypatch.setattr(requests, "get", fake_api(calls))
    cal = sources._live_ionq("qpu.forte-1")
    assert "https://api.ionq.co/v0.3/characterizations/abc-123" in calls     # the old URL would 401 -> raise
    assert cal.p2 == pytest.approx(0.0045) and cal.p1 == pytest.approx(0.0002) and cal.readout == pytest.approx(0.004)
    assert cal.num_qubits == 36 and cal.status == "available"
    assert cal.measured_at.startswith("2026-")                               # epoch date parsed


def test_old_unversioned_url_is_the_bug(monkeypatch):
    """Documents the failure: the pre-fix address (no /v0.3) is rejected, so it could never return data."""
    get = fake_api([])
    assert get("https://api.ionq.co/characterizations/abc-123", {"Authorization": "apiKey k"}).status_code == 401
    assert get("https://api.ionq.co/v0.3/characterizations/abc-123", {"Authorization": "apiKey k"}).status_code == 200


def test_live_ionq_401_gives_clear_error_not_no_data(monkeypatch):
    monkeypatch.setenv("IONQ_API_KEY", "k")
    broken = [{**BACKENDS[0], "characterization_url": "/nope"}]
    monkeypatch.setattr(requests, "get", lambda url, headers=None, timeout=None: fake_api([])(url, headers) if "backends" not in url
                        else NS(status_code=200, json=lambda: broken, raise_for_status=lambda: None))
    with pytest.raises(SourceUnavailable, match="characterization request failed"):
        sources._live_ionq("qpu.forte-1")


def test_iso_date_and_absolute_url(monkeypatch):
    calls = []
    monkeypatch.setenv("IONQ_API_KEY", "k")
    monkeypatch.setattr(requests, "get", fake_api(calls))
    cal = sources._live_ionq("qpu.forte-enterprise-1")
    assert cal.measured_at == "2026-11-27 12:00:00+00:00"
    assert sources._parse_ionq_date(None) is None and sources._parse_ionq_date("garbage") is None


def test_source_live_for_ionq_resolves_end_to_end(monkeypatch):
    monkeypatch.setenv("IONQ_API_KEY", "k")
    monkeypatch.setattr(requests, "get", fake_api([]))
    dev = pqv.resolve_device("qpu.forte-1", "live")
    assert dev.calibration.source == "live" and dev.noise.p2 == pytest.approx(0.0045)


def test_ionq_devices_and_compare_read_real_shape_and_every_url_is_versioned(monkeypatch):
    calls = []
    monkeypatch.setenv("IONQ_API_KEY", "k")
    get = fake_api(calls)
    http_get = lambda url, headers: get(url, headers)  # noqa: E731
    d = pqv.ionq_devices(http_get=http_get, source="live")
    assert {x["name"]: x["num_qubits"] for x in d["devices"]}["qpu.forte-1"] == 36
    c = pqv.ionq_compare_devices(http_get=http_get, source="live")
    assert [x["name"] for x in c["devices"]] == ["qpu.forte-enterprise-1", "qpu.forte-1"]
    assert c["devices"][0]["queue_time_minutes"] == 5 and not any("characterization_error" in x for x in c["devices"])
    assert calls and all(u.startswith("https://api.ionq.co/v0.3/") for u in calls)


def test_compare_reports_characterization_failures_instead_of_hiding_them(monkeypatch):
    monkeypatch.setenv("IONQ_API_KEY", "k")
    bad = [{**BACKENDS[0], "characterization_url": "/characterizations/missing"}]

    def http_get(url, headers):
        if url.endswith("/backends"):
            return NS(status_code=200, json=lambda: bad, raise_for_status=lambda: None)
        return NS(status_code=401, json=lambda: {}, raise_for_status=lambda: None)
    out = pqv.ionq_compare_devices(http_get=http_get, source="live")
    assert "HTTP 401" in out["devices"][0]["characterization_error"]


def test_account_check_uses_versioned_url(monkeypatch):
    seen = []
    monkeypatch.setenv("IONQ_API_KEY", "k")
    r = NS(raise_for_status=lambda: None, json=lambda: {"projects": [
        {"id": "p", "name": "n", "quotaLimit": 500, "quotaUsage": 20.5, "allowedTargets": ["qpu.forte-1"]}]})
    out = pqv.ionq_account_check(lambda url, headers: (seen.append(url), r)[1])
    assert seen == ["https://api.ionq.co/v0.3/projects"]
    assert out["projects"][0]["budget_remaining_usd"] == 479.5


# ---------------------------------------------------------------- best_connected_qubits
def test_best_connected_on_snapshot_line(fake_db):
    r = pqv.best_connected_qubits("ibm_fez", 3)
    assert r["qubits"] == [0, 1, 2] and r["links"] == [[0, 1], [1, 2]] and r["n"] == 3
    assert r["calibration"]["source"] == "snapshot" and r["calibration"]["data_age_hours"] is not None
    expected = sum(0.01 + 0.002 * q for q in (0, 1, 2)) + 0.004 + 0.005
    assert r["score"] == pytest.approx(expected, abs=1e-4)
    assert pqv.best_connected_qubits("ibm_fez", 1)["qubits"] == [0]
    assert pqv.best_connected_qubits("ibm_fez", 7)["qubits"] == list(range(7))
    with pytest.raises(ValueError):
        pqv.best_connected_qubits("ibm_fez", 99)


def _two_islands():
    """0-1-2 are mediocre but linked; 10 and 11 have superb readout yet are not linked to anything useful."""
    ro = {0: .02, 1: .02, 2: .02, 10: .001, 11: .001, 12: .03}
    pe = {(0, 1): .01, (1, 2): .01, (2, 12): .02, (10, 11): .001, (11, 12): .5}
    pe.update({(b, a): e for (a, b), e in list(pe.items())})
    return pqv.Calibration(device="ibm_fake", provider="ibm", source="live", num_qubits=13, readout_error=ro,
                           pair_error=pe, coupling_edges=sorted(pe), measured_at="2026-11-28 00:00:00+00:00",
                           fetched_at=str(pqv.calibration.utcnow()))


def test_best_connected_beats_best_qubits_when_top_qubits_are_scattered(monkeypatch):
    monkeypatch.setattr(history, "resolve_calibration", lambda *a, **k: _two_islands())
    plain = pqv.best_qubits("ibm_fake", 3)
    assert plain["connectivity"]["warning"] and "best_connected_qubits" in plain["connectivity"]["warning"]
    r = pqv.best_connected_qubits("ibm_fake", 3)
    assert len(r["links"]) == 2 and r["calibration"]["source"] == "live"
    grp = set(r["qubits"])
    assert grp in ({0, 1, 2}, {10, 11, 12}) and r["score"] == min(
        0.06 + 0.02, 0.001 + 0.001 + 0.03 + 0.001 + 0.5)


def test_best_connected_needs_per_qubit_data():
    with pytest.raises(SourceUnavailable):
        pqv.best_connected_qubits("ibm_fez", 3)               # no keys, no internet in tests
    with pytest.raises(SourceUnavailable):
        pqv.best_connected_qubits("qpu.forte-1", 3)           # IonQ has no per-qubit data
    with pytest.raises(SourceUnavailable):
        pqv.best_connected_qubits("ibm_fez", 3, source="live")


# ---------------------------------------------------------------- dead couplers
def _cal(ro, pe):
    pe = {**pe, **{(b, a): e for (a, b), e in pe.items()}}
    return pqv.Calibration(device="ibm_fake", provider="ibm", source="live", num_qubits=max(ro) + 1, readout_error=ro,
                           pair_error=pe, coupling_edges=sorted(pe), measured_at="2026-11-28 00:00:00+00:00",
                           fetched_at=str(pqv.calibration.utcnow()))


def test_dead_coupler_is_never_used(monkeypatch):
    ro = {q: 0.01 for q in range(4)}
    cal = _cal(ro, {(0, 1): .01, (1, 2): 1.0, (2, 3): .01, (0, 3): .2})      # 1-2 is dead; 0-3 is bad but alive
    monkeypatch.setattr(history, "resolve_calibration", lambda *a, **k: cal)
    r = pqv.best_connected_qubits("ibm_fake", 4)
    assert [1, 2] not in r["links"] and sorted(r["links"]) == [[0, 1], [0, 3], [2, 3]]
    assert r["dead_couplers_excluded"] == [[1, 2]]
    assert r["score"] == pytest.approx(0.04 + 0.01 + 0.2 + 0.01)


def test_only_link_dead_means_no_group_across_it(monkeypatch):
    cal = _cal({0: .01, 1: .01}, {(0, 1): 1.0})
    monkeypatch.setattr(history, "resolve_calibration", lambda *a, **k: cal)
    with pytest.raises(SourceUnavailable):
        pqv.best_connected_qubits("ibm_fake", 2)
    assert pqv.best_connected_qubits("ibm_fake", 1)["links"] == []


def test_error_of_exactly_half_is_dead_but_just_below_is_usable(monkeypatch):
    monkeypatch.setattr(history, "resolve_calibration", lambda *a, **k: _cal({0: .01, 1: .01}, {(0, 1): 0.5}))
    with pytest.raises(SourceUnavailable):
        pqv.best_connected_qubits("ibm_fake", 2)
    monkeypatch.setattr(history, "resolve_calibration", lambda *a, **k: _cal({0: .01, 1: .01}, {(0, 1): 0.49}))
    assert pqv.best_connected_qubits("ibm_fake", 2)["qubits"] == [0, 1]


# ---------------------------------------------------------------- mixed-calibration snapshots
def test_no_note_when_readout_and_pairs_agree(fake_db):
    for f in (lambda: pqv.best_qubits("ibm_fez", 3), lambda: pqv.best_connected_qubits("ibm_fez", 3)):
        assert f()["calibration"]["consistency_note"] is None


def test_note_when_readout_and_pairs_are_from_different_calibrations(fake_db):
    from datetime import datetime, timedelta, timezone
    before = (pqv.best_qubits("ibm_fez", 3), pqv.best_connected_qubits("ibm_fez", 3))
    old = (datetime.now(timezone.utc) - timedelta(hours=16)).isoformat()
    fake_db.execute("UPDATE pair_snapshots SET vendor_measured_at = ?", (old,))      # pairs 13 h older than readout
    sources.clear_cache()
    a, b = pqv.best_qubits("ibm_fez", 3), pqv.best_connected_qubits("ibm_fez", 3)
    c = pqv.best_qubits_for_reproducibility("ibm_fez", 3)
    for res in (a, b, c):
        note = res["calibration"]["consistency_note"]
        assert "different calibrations 13.0 hours apart" in note and "live data is more consistent" in note
    assert pqv.verify_experiment(__import__("tests.test_verify", fromlist=["bell"]).bell(), "ibm_fez").calibration["consistency_note"]
    # the numbers themselves are not changed
    assert a["best_qubits"] == before[0]["best_qubits"] and b["score"] == before[1]["score"] and b["qubits"] == before[1]["qubits"]


def test_one_hour_gap_is_not_flagged():
    cal = pqv.Calibration(device="d", provider="ibm", source="snapshot", readout_measured_at="2026-11-28 10:00:00+00:00",
                          pair_measured_at="2026-11-28 09:10:00+00:00")
    assert cal.consistency_note() is None
    cal.pair_measured_at = "2026-11-28 08:50:00+00:00"
    assert "1.2 hours apart" in cal.consistency_note()
