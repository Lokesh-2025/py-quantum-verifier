"""Devices: native gateset, topology rules and noise.

``get_device(name)`` returns an offline preset. ``resolve_device(name, source=...)``
additionally pulls real calibration (live / snapshot) and falls back to the
presets, recording which source was used on the returned ``Device``.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from .calibration import Calibration
from .native import NativeTarget
from .sources import SourceUnavailable, classify, last_fallback_reason, resolve_calibration


@dataclass(frozen=True)
class NoiseSpec:
    p1: float = 0.0       # depolarizing error per physical 1q gate
    p2: float = 0.0       # depolarizing error per 2q gate
    readout: float = 0.0  # symmetric bit-flip readout error


@dataclass(frozen=True)
class Device:
    name: str
    target: NativeTarget
    noise: NoiseSpec
    #: None = all-to-all. Otherwise max interaction partners per qubit.
    max_degree: int | None = None
    calibration: Calibration | None = None

    @property
    def fixed_angle_two_qubit(self) -> bool:
        return self.target.fixed_angle_two_qubit

    @property
    def provenance(self) -> str:
        """One line saying which numbers this device's results are based on."""
        if self.calibration is not None:
            return self.calibration.label()
        return f"calibration: built-in typical numbers for {self.name}"

    @property
    def has_real_layout(self) -> bool:
        return bool(self.calibration and self.calibration.coupling_edges)

    def with_noise(self, **kw) -> "Device":
        return replace(self, noise=replace(self.noise, **kw))

    def with_native_equivalences(self, direct_rzz: bool) -> "Device":
        return replace(self, target=replace(self.target, direct_rzz=direct_rzz))


IONQ_FORTE_1 = Device(
    name="ionq-forte-1",
    target=NativeTarget("ionq-forte-1", ("rz", "sx", "x", "zz"), "zz", fixed_angle_two_qubit=False),
    noise=NoiseSpec(p1=2e-4, p2=4e-3, readout=3e-3),
    max_degree=None,
)

IBM_HERON = Device(
    name="ibm-heron",
    target=NativeTarget("ibm-heron", ("rz", "sx", "x", "cz"), "cz", fixed_angle_two_qubit=True),
    noise=NoiseSpec(p1=2.5e-4, p2=3e-3, readout=1.5e-2),
    max_degree=3,  # heavy-hex
)

IDEAL = Device(
    name="ideal",
    target=NativeTarget("ideal", ("rz", "sx", "x", "cz"), "cz", fixed_angle_two_qubit=True),
    noise=NoiseSpec(),
    max_degree=None,
)

_DEVICES = {d.name: d for d in (IONQ_FORTE_1, IBM_HERON, IDEAL)}
_ALIASES = {"ionq": "ionq-forte-1", "forte-1": "ionq-forte-1", "forte": "ionq-forte-1",
            "ibm": "ibm-heron", "heron": "ibm-heron"}


def get_device(device: "str | Device") -> Device:
    """Offline preset lookup (no network, ever). Real device names map to presets."""
    if isinstance(device, Device):
        return device
    key = _ALIASES.get(device.lower(), device.lower())
    if key in _DEVICES:
        return _DEVICES[key]
    provider, _ = classify(device)
    if provider == "ibm":
        return replace(IBM_HERON, name=device.lower())
    if provider == "ionq":
        return replace(IONQ_FORTE_1, name=device.lower())
    raise ValueError(f"Unknown device {device!r}; available: {sorted(_DEVICES)}, real IBM names "
                     "(e.g. 'ibm_fez'), IonQ names (e.g. 'qpu.forte-1'), or pass a Device instance.")


def _from_calibration(cal: Calibration) -> Device:
    if cal.provider == "ibm":
        errs1 = list(cal.gate1q_error.values())
        errs2 = list(cal.pair_error.values())
        ro = list(cal.readout_error.values())
        noise = NoiseSpec(p1=sum(errs1) / len(errs1) if errs1 else IBM_HERON.noise.p1,
                          p2=sum(errs2) / len(errs2) if errs2 else IBM_HERON.noise.p2,
                          readout=sum(ro) / len(ro) if ro else IBM_HERON.noise.readout)
        return replace(IBM_HERON, name=cal.device, noise=noise, calibration=cal)
    noise = NoiseSpec(p1=cal.p1 if cal.p1 is not None else IONQ_FORTE_1.noise.p1,
                      p2=cal.p2 if cal.p2 is not None else IONQ_FORTE_1.noise.p2,
                      readout=cal.readout if cal.readout is not None else IONQ_FORTE_1.noise.readout)
    return replace(IONQ_FORTE_1, name=cal.device, noise=noise, calibration=cal)


def resolve_device(device: "str | Device", source: str = "auto", *, max_age_hours: float = 2.0) -> Device:
    """Resolve a device with the best available data source, and say which one.

    source: "auto" (live > snapshot > built-in), "live", "snapshot" or "builtin".
    Named presets ("ibm-heron", "ionq-forte-1", "ideal") are always built-in in
    "auto" mode. An explicit "live"/"snapshot" raises SourceUnavailable rather
    than silently using built-in numbers.
    """
    if isinstance(device, Device):
        return device
    cal = resolve_calibration(device, source, max_age_hours=max_age_hours)
    if cal is not None:
        return _from_calibration(cal)
    dev = get_device(device)
    reason = last_fallback_reason(device) or "built-in requested"
    provider, _ = classify(device)
    builtin = Calibration(device=dev.name, provider="builtin", source="builtin", note=reason)
    return replace(dev, calibration=builtin if provider in ("ibm", "ionq") else None)


def list_devices() -> list[str]:
    return sorted(_DEVICES)
