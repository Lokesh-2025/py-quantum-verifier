from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Verdict:
    """Structured result of :func:`verify_experiment`.

    ``status`` is ``"GO"`` or ``"BLOCK"``. ``checks`` holds each pipeline stage's raw result (in execution
    order), ``metrics`` the headline numbers, and ``calibration`` says which data source the simulation used
    (live / snapshot / built-in), for which device and calibration time. A GO means these checks passed, not
    that the circuit is correct or will run well on hardware.
    """
    status: str
    reason: str
    device: str
    checks: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    calibration: dict | None = None

    @property
    def go(self) -> bool:
        return self.status == "GO"

    @property
    def blocked(self) -> bool:
        return self.status == "BLOCK"

    @property
    def provenance(self) -> str:
        return (self.calibration or {}).get("label", "")

    def to_dict(self) -> dict:
        return asdict(self)

    def __str__(self) -> str:
        tail = f" [{self.provenance}]" if self.provenance else ""
        return f"{self.status} ({self.device}): {self.reason}{tail}"
