from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Verdict:
    """Structured result of :func:`verify_experiment`.

    ``status`` is ``"GO"`` or ``"BLOCK"``. ``checks`` holds each pipeline
    stage's raw result (in execution order); ``metrics`` the headline numbers.
    """
    status: str
    reason: str
    device: str
    checks: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)

    @property
    def go(self) -> bool:
        return self.status == "GO"

    @property
    def blocked(self) -> bool:
        return self.status == "BLOCK"

    def to_dict(self) -> dict:
        return asdict(self)

    def __str__(self) -> str:
        return f"{self.status} ({self.device}): {self.reason}"
