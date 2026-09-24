"""Calibrated device model as a ``cudaq.NoiseModel``.

The device is described by :class:`DeviceCalibration` -- the numbers a provider
publishes: per-gate depolarizing probabilities (with a *per-link* two-qubit
rate), gate durations, and T1/T2 per qubit.  :func:`build_noise_model` turns
that description into a CUDA-Q noise model that the ``density-matrix-cpu``
target applies gate by gate:

* after every gate, a depolarizing channel on the qubits it touches, using the
  link-specific rate for a two-qubit gate;
* after every gate, amplitude damping composed with pure dephasing on each of
  those qubits, for the duration of the gate.

The Kraus operators are written out explicitly rather than taken from the
built-in channels, so the model is exactly the one used in the earlier
reference simulation of this project and the two agree to machine precision
(Stage 0 checks this).

:func:`survival_factor` is the cheap surrogate the search uses in place of a
density-matrix simulation: the probability that no error occurs anywhere in the
circuit, which lower-bounds the fidelity of the noisy state.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .backend import cudaq
from .circuits import Circuit, Gate

_I = np.eye(2, dtype=complex)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.array([[1, 0], [0, -1]], dtype=complex)
_PAULIS = (_I, _X, _Y, _Z)

#: CUDA-Q operation names that a gate of the IR compiles to
_OP_NAME = {"rx": "rx", "ry": "ry", "rz": "rz", "rxp": "rx", "rxm": "rx",
            "h": "h", "x": "x", "cx": "x", "cz": "z"}


@dataclass
class DeviceCalibration:
    """Published calibration data for the device."""

    n_qubits: int = 4
    p1: float = 1e-3                      # single-qubit depolarizing rate
    p2: float = 1e-2                      # default two-qubit rate
    t1_gate: float = 35e-9                # single-qubit gate duration (s)
    t2_gate: float = 300e-9               # two-qubit gate duration (s)
    T1: float = 50e-6
    T2: float = 40e-6
    p2_map: dict = field(default_factory=dict)   # {(a,b): rate} per link
    coupling: tuple = ((0, 1), (1, 2), (2, 3))
    #: angle-dependent calibration error on rotations (Stage 1 uses this to
    #: show where the exact parameter-shift rule stops being exact)
    angle_dependent: bool = False

    def link_rate(self, a: int, b: int) -> float:
        return float(self.p2_map.get(tuple(sorted((a, b))), self.p2))

    def gate_error(self, g: Gate) -> float:
        if g.is_two_qubit:
            return self.link_rate(*g.qubits)
        return float(self.p1)

    def gate_time(self, g: Gate) -> float:
        return self.t2_gate if g.is_two_qubit else self.t1_gate

    def as_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "p2_map"}
        d["p2_map"] = {f"{a}-{b}": v for (a, b), v in self.p2_map.items()}
        return d


# --------------------------------------------------------------------------
# Kraus operators
# --------------------------------------------------------------------------

def depolarizing_kraus(p: float, n_acted: int) -> list:
    """Uniform Pauli twirl: ``K_0 = sqrt(1-p(d-1)/d) I``, ``K_j = sqrt(p/d) P_j``."""
    d = 4 ** n_acted
    if n_acted == 1:
        basis = list(_PAULIS)
    else:
        basis = [np.kron(a, b) for a in _PAULIS for b in _PAULIS]
    ops = [np.sqrt(max(1.0 - p * (d - 1) / d, 0.0)) * basis[0]]
    ops += [np.sqrt(p / d) * b for b in basis[1:]]
    return ops


def relaxation_kraus(t: float, T1: float, T2: float) -> list:
    """Amplitude damping for time ``t`` composed with pure dephasing."""
    ga = 1.0 - np.exp(-t / T1)
    inv_tphi = max(1.0 / T2 - 1.0 / (2.0 * T1), 0.0)
    gd = 1.0 - np.exp(-2.0 * t * inv_tphi)
    a0 = np.array([[1, 0], [0, np.sqrt(1 - ga)]], dtype=complex)
    a1 = np.array([[0, np.sqrt(ga)], [0, 0]], dtype=complex)
    d0 = np.sqrt(1 - gd / 2) * _I
    d1 = np.sqrt(gd / 2) * _Z
    return [d @ a for d in (d0, d1) for a in (a0, a1)]


def _tensor_kraus(ops: list) -> list:
    return [np.kron(a, b) for a in ops for b in ops]


def _channel(ops: list) -> "cudaq.KrausChannel":
    return cudaq.KrausChannel([cudaq.KrausOperator(np.ascontiguousarray(o))
                               for o in ops])


# --------------------------------------------------------------------------
# The CUDA-Q noise model
# --------------------------------------------------------------------------

def build_noise_model(cal: DeviceCalibration) -> "cudaq.NoiseModel":
    """Register the device channels for every qubit and every allowed link."""
    noise = cudaq.NoiseModel()
    one_q_ops = ("rx", "ry", "rz", "h", "x")
    relax1 = _channel(relaxation_kraus(cal.t1_gate, cal.T1, cal.T2))
    dep1 = _channel(depolarizing_kraus(cal.p1, 1))

    if cal.angle_dependent:
        # the callback form of add_channel applies to every qubit at once
        for op in ("rx", "ry", "rz"):
            noise.add_channel(op, _angle_dependent_callback(cal))
    for q in range(cal.n_qubits):
        for op in one_q_ops:
            if not (cal.angle_dependent and op in ("rx", "ry", "rz")):
                noise.add_channel(op, [q], dep1)
            noise.add_channel(op, [q], relax1)

    relax2 = _channel(_tensor_kraus(relaxation_kraus(cal.t2_gate, cal.T1, cal.T2)))
    for a, b in cal.coupling:
        dep2 = _channel(depolarizing_kraus(cal.link_rate(a, b), 2))
        for (c, t) in ((a, b), (b, a)):
            for op in ("x", "z"):            # cx compiles to x, cz to z
                noise.add_channel(op, [c, t], dep2)
                noise.add_channel(op, [c, t], relax2)
    return noise


def _angle_dependent_callback(cal: DeviceCalibration):
    """Depolarizing strength growing with the rotation angle.

    A rotation implemented by a pulse of angle-dependent length has an error
    rate that depends on the parameter.  Under such a channel the parameter
    shift rule is no longer exact -- the framework's own statement of the rule
    assumes a parameter-independent channel, and Stage 1 measures the bias.
    """
    def callback(qubits, params):
        theta = float(params[0]) if len(params) else 0.0
        p = cal.p1 * (1.0 + abs(np.sin(theta / 2.0)))
        return _channel(depolarizing_kraus(p, 1))
    return callback


# --------------------------------------------------------------------------
# Survival factor
# --------------------------------------------------------------------------

def survival_factor(circ: Circuit, cal: DeviceCalibration) -> float:
    """``Lambda(G) = prod_g (1 - p_g) exp(-t_g/T1 - t_g/T2)`` in ``[0, 1]``."""
    lam = 1.0
    for g in circ.gates:
        t = cal.gate_time(g)
        lam *= (1.0 - cal.gate_error(g)) * np.exp(-t / cal.T1 - t / cal.T2)
    return float(lam)


def heterogeneous_calibration(n_qubits: int = 4, bad_link=(1, 2),
                              good: float = 4e-3, bad: float = 8e-2,
                              **kwargs) -> DeviceCalibration:
    """A chip with one much worse link -- the case layout has to exploit."""
    coupling = kwargs.pop("coupling", ((0, 1), (1, 2), (2, 3)))
    p2_map = {tuple(sorted(l)): good for l in coupling}
    p2_map[tuple(sorted(bad_link))] = bad
    return DeviceCalibration(n_qubits=n_qubits, p2=good, p2_map=p2_map,
                             coupling=tuple(coupling), **kwargs)
