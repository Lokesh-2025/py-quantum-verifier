"""Local ideal and noisy simulation via Qiskit Aer (no network, no tokens)."""
from __future__ import annotations

from qiskit import QuantumCircuit

from .circuits import normalize_counts
from .devices import Device
from .native import to_native, to_simulable


def _aer():
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error
    return AerSimulator, NoiseModel, ReadoutError, depolarizing_error


def ideal_counts(circuit: QuantumCircuit, shots: int = 4096, seed: int | None = None) -> dict:
    AerSimulator, *_ = _aer()
    res = AerSimulator().run(circuit, shots=shots, seed_simulator=seed).result()
    return normalize_counts(res.get_counts())


def build_noise_model(device: Device):
    AerSimulator, NoiseModel, ReadoutError, depolarizing_error = _aer()
    nm = NoiseModel()
    n = device.noise
    if n.p1 > 0:
        nm.add_all_qubit_quantum_error(depolarizing_error(n.p1, 1), ["sx", "x"])
    if n.p2 > 0:
        two_q = ["rzz"] if device.target.two_qubit_native == "zz" else [device.target.two_qubit_native]
        nm.add_all_qubit_quantum_error(depolarizing_error(n.p2, 2), two_q)
    if n.readout > 0:
        r = n.readout
        nm.add_all_qubit_readout_error(ReadoutError([[1 - r, r], [r, 1 - r]]))
    return nm


def noisy_counts_native(native: QuantumCircuit, device: Device, shots: int = 4096,
                        seed: int | None = None) -> dict:
    """Run an already-native circuit under the device's noise model."""
    AerSimulator, *_ = _aer()
    sim_circuit = to_simulable(native)
    basis = sorted(set(device.target.basis_gates) - {"zz"} | ({"rzz"} if device.target.two_qubit_native == "zz" else set()))
    sim = AerSimulator(noise_model=build_noise_model(device), basis_gates=basis + ["measure", "barrier", "delay"])
    res = sim.run(sim_circuit, shots=shots, seed_simulator=seed).result()
    return normalize_counts(res.get_counts())


def noisy_counts(circuit: QuantumCircuit, device: Device, shots: int = 4096,
                 seed: int | None = None) -> dict:
    return noisy_counts_native(to_native(circuit, device.target), device, shots, seed)
