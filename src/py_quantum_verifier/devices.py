"""Offline device presets: native gateset, topology rules and noise rates.

Everything is local — no tokens, no network. Noise rates are *representative*
published-order-of-magnitude figures, not live calibration; pass your own
``Device``/``NoiseSpec`` when you have real calibration numbers.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from .native import NativeTarget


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
    #: RZ is a free frame change (IonQ, IBM) and is not counted as a gate.
    virtual_z: bool = True

    @property
    def fixed_angle_two_qubit(self) -> bool:
        return self.target.fixed_angle_two_qubit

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
    if isinstance(device, Device):
        return device
    key = _ALIASES.get(device.lower(), device.lower())
    if key not in _DEVICES:
        raise ValueError(f"Unknown device {device!r}; available: {sorted(_DEVICES)} "
                         "(or pass a Device instance).")
    return _DEVICES[key]


def list_devices() -> list[str]:
    return sorted(_DEVICES)
