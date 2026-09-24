"""Core simulator for the NeuroVQE experiments.

Everything here is exact linear algebra on 2^n-dimensional states (n = 4 for
H2/STO-3G under Jordan-Wigner), so no sampling noise is introduced unless a
shot budget is explicitly requested.

Contents
--------
* Hamiltonian loading from data/h2_hamiltonians.json and dense matrix build.
* A circuit representation (list of gates) with a gate set
  {RX, RY, RZ, H, X, CNOT, CZ} and device-topology constraints.
* Noiseless statevector evaluation and noisy density-matrix evaluation
  (depolarizing + amplitude/phase damping Kraus channels).
* The device survival factor Lambda(G) of the proposal.
* Parameter-shift gradients.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
H_GATE = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
PAULI = {"I": I2, "X": X, "Y": Y, "Z": Z}

ONE_Q_PARAM = ("rx", "ry", "rz")
ONE_Q_FIXED = ("h", "x", "rxp", "rxm")
TWO_Q = ("cx", "cz")


# --------------------------------------------------------------------------
# Hamiltonians
# --------------------------------------------------------------------------

def load_h2(path: str | None = None) -> list[dict]:
    path = path or os.path.join(DATA, "h2_hamiltonians.json")
    with open(path) as f:
        return json.load(f)["geometries"]


def pauli_matrix(term: Sequence, n_qubits: int) -> np.ndarray:
    """Dense matrix of a Pauli string given as [[qubit, 'X'], ...].

    Qubit 0 is the most significant tensor factor.
    """
    ops = [I2] * n_qubits
    for q, p in term:
        ops[q] = PAULI[p]
    out = ops[0]
    for op in ops[1:]:
        out = np.kron(out, op)
    return out


def hamiltonian_matrix(geom: dict) -> np.ndarray:
    n = geom["n_qubits"]
    mat = np.zeros((2 ** n, 2 ** n), dtype=complex)
    for term, coeff in geom["terms"]:
        mat += coeff * pauli_matrix(term, n)
    return mat


def exact_ground_energy(mat: np.ndarray) -> float:
    return float(np.linalg.eigvalsh(mat)[0])


# --------------------------------------------------------------------------
# Circuits
# --------------------------------------------------------------------------

@dataclass
class Gate:
    kind: str
    qubits: tuple[int, ...]

    @property
    def is_param(self) -> bool:
        return self.kind in ONE_Q_PARAM

    @property
    def is_two_qubit(self) -> bool:
        return self.kind in TWO_Q


@dataclass
class Circuit:
    n_qubits: int
    gates: list = field(default_factory=list)

    def copy(self) -> "Circuit":
        return Circuit(self.n_qubits, [Gate(g.kind, g.qubits) for g in self.gates])

    @property
    def n_params(self) -> int:
        return sum(1 for g in self.gates if g.is_param)

    @property
    def cnot_count(self) -> int:
        return sum(1 for g in self.gates if g.is_two_qubit)

    @property
    def depth(self) -> int:
        """Standard circuit depth: greedy layering by qubit occupancy."""
        last = [0] * self.n_qubits
        for g in self.gates:
            t = max(last[q] for q in g.qubits) + 1
            for q in g.qubits:
                last[q] = t
        return max(last) if last else 0

    def to_list(self) -> list:
        return [[g.kind, list(g.qubits)] for g in self.gates]

    @staticmethod
    def from_list(n_qubits: int, data: Iterable) -> "Circuit":
        return Circuit(n_qubits, [Gate(k, tuple(q)) for k, q in data])


def rot(kind: str, theta: float) -> np.ndarray:
    p = {"rx": X, "ry": Y, "rz": Z}[kind]
    return np.cos(theta / 2) * I2 - 1j * np.sin(theta / 2) * p


def _apply_1q(state: np.ndarray, u: np.ndarray, q: int, n: int) -> np.ndarray:
    state = state.reshape([2] * n)
    state = np.moveaxis(state, q, 0).reshape(2, -1)
    state = u @ state
    return np.moveaxis(state.reshape([2] * n), 0, q).reshape(-1)


def _apply_2q(state: np.ndarray, u: np.ndarray, c: int, t: int, n: int) -> np.ndarray:
    state = state.reshape([2] * n)
    state = np.moveaxis(state, (c, t), (0, 1)).reshape(4, -1)
    state = u @ state
    state = np.moveaxis(state.reshape([2] * n), (0, 1), (c, t))
    return state.reshape(-1)


CX = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
CZ = np.diag([1, 1, 1, -1]).astype(complex)
RXP = np.cos(np.pi / 4) * I2 - 1j * np.sin(np.pi / 4) * X
RXM = np.cos(np.pi / 4) * I2 + 1j * np.sin(np.pi / 4) * X
FIXED_1Q = {"h": H_GATE, "x": X, "rxp": RXP, "rxm": RXM}


def run_statevector(circ: Circuit, params: Sequence[float],
                    init: np.ndarray | None = None) -> np.ndarray:
    n = circ.n_qubits
    if init is None:
        state = np.zeros(2 ** n, dtype=complex)
        state[0] = 1.0
    else:
        state = init.astype(complex).copy()
    k = 0
    for g in circ.gates:
        if g.is_param:
            state = _apply_1q(state, rot(g.kind, params[k]), g.qubits[0], n)
            k += 1
        elif g.kind == "h":
            state = _apply_1q(state, H_GATE, g.qubits[0], n)
        elif g.kind in ("x", "rxp", "rxm"):
            state = _apply_1q(state, FIXED_1Q[g.kind], g.qubits[0], n)
        elif g.kind == "cx":
            state = _apply_2q(state, CX, g.qubits[0], g.qubits[1], n)
        elif g.kind == "cz":
            state = _apply_2q(state, CZ, g.qubits[0], g.qubits[1], n)
        else:
            raise ValueError(g.kind)
    return state


def hf_state(n_qubits: int, n_electrons: int) -> np.ndarray:
    """Jordan-Wigner Hartree-Fock state, qubit 0 = most significant bit."""
    idx = 0
    for q in range(n_electrons):
        idx |= 1 << (n_qubits - 1 - q)
    v = np.zeros(2 ** n_qubits, dtype=complex)
    v[idx] = 1.0
    return v


def energy(circ: Circuit, params: Sequence[float], ham: np.ndarray,
           init: np.ndarray | None = None) -> float:
    psi = run_statevector(circ, params, init)
    return float(np.real(np.vdot(psi, ham @ psi)))


# --------------------------------------------------------------------------
# Noise: density-matrix simulation
# --------------------------------------------------------------------------

@dataclass
class NoiseModel:
    """Calibrated-device style noise model."""
    p1: float = 1e-3          # depolarizing probability, 1-qubit gate
    p2: float = 1e-2          # depolarizing probability, 2-qubit gate
    t1_gate: float = 35e-9    # 1-qubit gate duration (s)
    t2_gate: float = 300e-9   # 2-qubit gate duration (s)
    T1: float = 50e-6
    T2: float = 40e-6
    p2_map: dict | None = None   # per-link two-qubit error rates, keyed by sorted pair

    def gate_error(self, g: Gate) -> float:
        if not g.is_two_qubit:
            return self.p1
        if self.p2_map is not None:
            return self.p2_map.get(tuple(sorted(g.qubits)), self.p2)
        return self.p2

    def gate_time(self, g: Gate) -> float:
        return self.t2_gate if g.is_two_qubit else self.t1_gate


def survival_factor(circ: Circuit, nm: NoiseModel) -> float:
    """Lambda(G) = prod_g (1 - p_g) exp(-t_g/T1 - t_g/T2)  in [0, 1]."""
    lam = 1.0
    for g in circ.gates:
        t = nm.gate_time(g)
        lam *= (1.0 - nm.gate_error(g)) * np.exp(-t / nm.T1 - t / nm.T2)
    return float(lam)


def _embed(u: np.ndarray, qubits: tuple, n: int) -> np.ndarray:
    """Embed a k-qubit operator acting on `qubits` into the n-qubit space."""
    k = len(qubits)
    op = u.reshape([2] * (2 * k))
    rest = [q for q in range(n) if q not in qubits]
    full = np.tensordot(op, np.eye(2 ** len(rest)).reshape([2] * (2 * len(rest))),
                        axes=0) if rest else op
    # axis order: out(qubits), in(qubits), out(rest), in(rest)
    order_out = list(qubits) + rest
    perm_out = np.argsort(order_out)
    outs = list(range(k)) + list(range(2 * k, 2 * k + len(rest)))
    ins = list(range(k, 2 * k)) + list(range(2 * k + len(rest), 2 * k + 2 * len(rest)))
    axes = [outs[i] for i in perm_out] + [ins[i] for i in perm_out]
    full = np.transpose(full, axes)
    return full.reshape(2 ** n, 2 ** n)


def _dm_apply_unitary(rho: np.ndarray, u: np.ndarray, qubits: tuple, n: int) -> np.ndarray:
    full = _embed(u, qubits, n)
    return full @ rho @ full.conj().T


def _kraus_depolarizing(p: float, qubits: tuple, n: int) -> list:
    """Depolarizing channel on the given qubits (uniform Pauli twirl)."""
    k = len(qubits)
    paulis = [I2, X, Y, Z]
    d = 4 ** k
    base = paulis if k == 1 else [np.kron(a, b) for a in paulis for b in paulis]
    ops = [np.sqrt(1 - p * (d - 1) / d) * _embed(base[0], qubits, n)]
    for b in base[1:]:
        ops.append(np.sqrt(p / d) * _embed(b, qubits, n))
    return ops


def _kraus_relax(t: float, T1: float, T2: float, q: int, n: int) -> list:
    """Amplitude damping composed with pure dephasing on one qubit."""
    ga = 1 - np.exp(-t / T1)
    inv_tphi = max(1.0 / T2 - 1.0 / (2 * T1), 0.0)
    gd = 1 - np.exp(-2 * t * inv_tphi)
    a0 = np.array([[1, 0], [0, np.sqrt(1 - ga)]], dtype=complex)
    a1 = np.array([[0, np.sqrt(ga)], [0, 0]], dtype=complex)
    d0 = np.sqrt(1 - gd / 2) * I2
    d1 = np.sqrt(gd / 2) * Z
    return [_embed(d @ a, (q,), n) for d in (d0, d1) for a in (a0, a1)]


def _apply_kraus(rho: np.ndarray, ops: list) -> np.ndarray:
    out = np.zeros_like(rho)
    for k in ops:
        out += k @ rho @ k.conj().T
    return out


def run_density(circ: Circuit, params: Sequence[float], nm: NoiseModel,
                init: np.ndarray | None = None,
                param_dependent: bool = False) -> np.ndarray:
    """Noisy evolution.  If param_dependent, the depolarizing strength of a
    rotation scales with |sin(theta/2)| (a duration/angle-dependent calibration
    error) -- exactly the situation in which parameter shift becomes biased.
    """
    n = circ.n_qubits
    if init is None:
        psi = np.zeros(2 ** n, dtype=complex)
        psi[0] = 1.0
    else:
        psi = init.astype(complex)
    rho = np.outer(psi, psi.conj())
    k = 0
    for g in circ.gates:
        if g.is_param:
            th = params[k]
            k += 1
            rho = _dm_apply_unitary(rho, rot(g.kind, th), g.qubits, n)
            p = nm.p1 * (1.0 + abs(np.sin(th / 2))) if param_dependent else nm.p1
        else:
            u = CX if g.kind == "cx" else CZ if g.kind == "cz" else FIXED_1Q[g.kind]
            rho = _dm_apply_unitary(rho, u, g.qubits, n)
            p = nm.gate_error(g)
        rho = _apply_kraus(rho, _kraus_depolarizing(p, g.qubits, n))
        t = nm.gate_time(g)
        for q in g.qubits:
            rho = _apply_kraus(rho, _kraus_relax(t, nm.T1, nm.T2, q, n))
    return rho


def energy_noisy(circ: Circuit, params: Sequence[float], ham: np.ndarray,
                 nm: NoiseModel, init: np.ndarray | None = None,
                 param_dependent: bool = False) -> float:
    rho = run_density(circ, params, nm, init, param_dependent)
    return float(np.real(np.trace(rho @ ham)))


# --------------------------------------------------------------------------
# Gradients
# --------------------------------------------------------------------------

def parameter_shift_gradient(fn, params: Sequence[float]) -> np.ndarray:
    params = np.asarray(params, dtype=float)
    grad = np.zeros_like(params)
    for i in range(len(params)):
        plus = params.copy(); plus[i] += np.pi / 2
        minus = params.copy(); minus[i] -= np.pi / 2
        grad[i] = 0.5 * (fn(plus) - fn(minus))
    return grad


def finite_difference_gradient(fn, params: Sequence[float], h: float = 1e-5) -> np.ndarray:
    params = np.asarray(params, dtype=float)
    grad = np.zeros_like(params)
    for i in range(len(params)):
        plus = params.copy(); plus[i] += h
        minus = params.copy(); minus[i] -= h
        grad[i] = (fn(plus) - fn(minus)) / (2 * h)
    return grad
