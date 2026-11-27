"""Optional-dependency probes. Nothing here may fail at import time."""
from __future__ import annotations

try:  # pragma: no cover - depends on environment
    import pennylane as _pennylane  # noqa: F401
    HAS_PENNYLANE = True
except ImportError:
    HAS_PENNYLANE = False

try:  # pragma: no cover
    import cudaq as _cudaq  # noqa: F401
    HAS_CUDAQ = True
except ImportError:
    HAS_CUDAQ = False

try:  # pragma: no cover
    import pytket as _pytket  # noqa: F401
    from pytket.extensions.qiskit import qiskit_to_tk as _q2t  # noqa: F401
    HAS_TKET = True
except ImportError:
    HAS_TKET = False


def optional_features() -> dict[str, bool]:
    """Which optional integrations are importable in this environment."""
    return {"pennylane": HAS_PENNYLANE, "cudaq": HAS_CUDAQ, "tket": HAS_TKET}
