"""Calibration data model: what a result was simulated against, and where it came from."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def parse_utc(ts: str | None) -> datetime | None:
    """Parse the timestamp shapes found in the history DB into aware UTC datetimes."""
    if not ts:
        return None
    s = ts.strip().replace(" ", "T")
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


@dataclass
class Calibration:
    """Per-device calibration used for transpiling and noise simulation.

    ``source`` is one of ``live`` / ``snapshot`` / ``builtin`` and is carried
    into every result so a caller can always tell which numbers were used.
    """
    device: str
    provider: str                      # "ibm" | "ionq" | "builtin"
    source: str                        # "live" | "snapshot" | "builtin"
    measured_at: str | None = None     # vendor calibration timestamp, UTC ISO
    fetched_at: str | None = None      # when this snapshot was read/polled, UTC ISO
    note: str = ""
    num_qubits: int | None = None
    coupling_edges: list[tuple[int, int]] | None = None
    t1_us: dict[int, float] = field(default_factory=dict)
    t2_us: dict[int, float] = field(default_factory=dict)
    readout_error: dict[int, float] = field(default_factory=dict)
    prob_meas0_prep1: dict[int, float] = field(default_factory=dict)
    prob_meas1_prep0: dict[int, float] = field(default_factory=dict)
    gate1q_error: dict[tuple[int, str], float] = field(default_factory=dict)   # (qubit, gate)
    gate1q_length_ns: dict[tuple[int, str], float] = field(default_factory=dict)
    pair_error: dict[tuple[int, int], float] = field(default_factory=dict)     # cz error
    pair_length_ns: dict[tuple[int, int], float] = field(default_factory=dict)
    # Aggregate rates (used when per-qubit detail is unavailable, e.g. IonQ)
    p1: float | None = None
    p2: float | None = None
    readout: float | None = None
    status: str | None = None
    #: Snapshot mode stores per-qubit and per-pair rows separately; these are their own vendor calibration times.
    readout_measured_at: str | None = None
    pair_measured_at: str | None = None

    def label(self) -> str:
        """Human-readable provenance line included in every verdict."""
        if self.source == "builtin":
            return f"calibration: built-in typical numbers for {self.device} ({self.note or 'no live data'})"
        when = self.measured_at or "unknown time"
        age = self.age_hours()
        age_txt = f", data age {age:.1f}h (polled {self.fetched_at})" if age is not None else ", data age unknown"
        return f"calibration: {self.source} {self.device}, vendor-measured {when}{age_txt}"

    def consistency_note(self, threshold_hours: float = 1.0) -> str | None:
        """Set when readout and pair data come from calibrations more than ``threshold_hours`` apart."""
        a, b = parse_utc(self.readout_measured_at), parse_utc(self.pair_measured_at)
        if a is None or b is None:
            return None
        gap = abs((a - b).total_seconds()) / 3600
        if gap <= threshold_hours:
            return None
        return (f"readout and pair data come from different calibrations {gap:.1f} hours apart "
                f"(readout measured {a:%Y-%m-%d %H:%M} UTC, pairs measured {b:%Y-%m-%d %H:%M} UTC); "
                "live data is more consistent")

    def age_hours(self) -> float | None:
        dt = parse_utc(self.fetched_at)
        return (utcnow() - dt).total_seconds() / 3600 if dt else None

    def summary(self) -> dict:
        return {"device": self.device, "provider": self.provider, "source": self.source,
                "calibration_measured_at": self.measured_at, "fetched_at": self.fetched_at,
                "data_age_hours": None if self.age_hours() is None else round(self.age_hours(), 2),
                "readout_measured_at": self.readout_measured_at, "pair_measured_at": self.pair_measured_at,
                "consistency_note": self.consistency_note(),
                "label": self.label(), "note": self.note, "num_qubits": self.num_qubits,
                "has_coupling_map": bool(self.coupling_edges)}
