"""Circuit intermediate representation and its compilation to CUDA-Q kernels.

The architecture search manipulates a light-weight IR (a list of gates) because
it has to mutate, splice and cost circuits thousands of times.  Each distinct
IR circuit is compiled *once* into a CUDA-Q kernel built with
:func:`cudaq.make_kernel`, which takes the variational angles as a runtime
``list[float]`` argument; re-evaluating the same architecture at new angles
therefore costs no recompilation.

Gate set (the device gate set of the framework)::

    rx, ry, rz    parametrised single-qubit rotations (one angle each)
    h, x          fixed single-qubit gates
    rxp, rxm      fixed RX(+pi/2), RX(-pi/2), used for Y basis changes
    cx, cz        two-qubit gates, allowed only on coupled pairs
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

from .backend import cudaq

PARAM_GATES = ("rx", "ry", "rz")
FIXED_1Q = ("h", "x", "rxp", "rxm")
TWO_Q = ("cx", "cz")

#: default 4-qubit line, both orientations usable
LINEAR_COUPLING = [(0, 1), (1, 2), (2, 3)]


@dataclass(frozen=True)
class Gate:
    kind: str
    qubits: tuple

    @property
    def is_param(self) -> bool:
        return self.kind in PARAM_GATES

    @property
    def is_two_qubit(self) -> bool:
        return self.kind in TWO_Q


@dataclass
class Circuit:
    n_qubits: int
    gates: list = field(default_factory=list)

    # -- structure ---------------------------------------------------------
    def copy(self) -> "Circuit":
        return Circuit(self.n_qubits, list(self.gates))

    @property
    def n_params(self) -> int:
        return sum(1 for g in self.gates if g.is_param)

    @property
    def cnot_count(self) -> int:
        return sum(1 for g in self.gates if g.is_two_qubit)

    @property
    def depth(self) -> int:
        last = [0] * self.n_qubits
        for g in self.gates:
            t = max(last[q] for q in g.qubits) + 1
            for q in g.qubits:
                last[q] = t
        return max(last) if last else 0

    def two_qubit_links(self) -> list:
        return [tuple(sorted(g.qubits)) for g in self.gates if g.is_two_qubit]

    def respects(self, coupling) -> bool:
        allowed = {tuple(sorted(c)) for c in coupling}
        return all(l in allowed for l in self.two_qubit_links())

    def relabel(self, perm: Sequence[int]) -> "Circuit":
        """Apply the logical-to-physical map ``perm`` to every gate.

        A relabelling is a conjugation by a permutation of the register, so the
        *ideal* expectation value is unchanged when the Hamiltonian is relabelled
        with the same permutation; only the noise seen by the circuit changes.
        """
        return Circuit(self.n_qubits,
                       [Gate(g.kind, tuple(int(perm[q]) for q in g.qubits))
                        for g in self.gates])

    def key(self) -> tuple:
        return (self.n_qubits, tuple((g.kind, g.qubits) for g in self.gates))

    def to_list(self) -> list:
        return [[g.kind, list(g.qubits)] for g in self.gates]

    @staticmethod
    def from_list(n_qubits: int, data: Iterable) -> "Circuit":
        return Circuit(n_qubits, [Gate(k, tuple(q)) for k, q in data])


# --------------------------------------------------------------------------
# Compilation to CUDA-Q
# --------------------------------------------------------------------------

_KERNEL_CACHE: dict = {}


def build_kernel(circ: Circuit, init_occupation: Sequence[int] = ()):
    """Compile the IR to a CUDA-Q kernel of signature ``(list[float]) -> None``.

    The kernel first prepares the reference (Hartree-Fock) product state, then
    applies the circuit; the k-th parametrised gate reads angle ``theta[k]``.
    """
    key = (circ.key(), tuple(init_occupation))
    cached = _KERNEL_CACHE.get(key)
    if cached is not None:
        return cached

    kernel, theta = cudaq.make_kernel(list)
    # Keep every gate the search asked for: CUDA-Q would otherwise cancel
    # redundant pairs, and a gate that is cancelled pays no noise, which would
    # make a noisy circuit look better than the device will make it.
    kernel.disable_quantum_optimization()
    q = kernel.qalloc(circ.n_qubits)
    for i in init_occupation:
        kernel.x(q[int(i)])
    k = 0
    for g in circ.gates:
        if g.kind == "rx":
            kernel.rx(theta[k], q[g.qubits[0]]); k += 1
        elif g.kind == "ry":
            kernel.ry(theta[k], q[g.qubits[0]]); k += 1
        elif g.kind == "rz":
            kernel.rz(theta[k], q[g.qubits[0]]); k += 1
        elif g.kind == "h":
            kernel.h(q[g.qubits[0]])
        elif g.kind == "x":
            kernel.x(q[g.qubits[0]])
        elif g.kind == "rxp":
            kernel.rx(np.pi / 2, q[g.qubits[0]])
        elif g.kind == "rxm":
            kernel.rx(-np.pi / 2, q[g.qubits[0]])
        elif g.kind == "cx":
            kernel.cx(q[g.qubits[0]], q[g.qubits[1]])
        elif g.kind == "cz":
            kernel.cz(q[g.qubits[0]], q[g.qubits[1]])
        else:
            raise ValueError(f"unknown gate {g.kind}")
    if k != circ.n_params:                               # pragma: no cover
        raise AssertionError("parameter count mismatch")
    _KERNEL_CACHE[key] = kernel
    return kernel


def clear_kernel_cache() -> None:
    _KERNEL_CACHE.clear()


# --------------------------------------------------------------------------
# Reference ansaetze
# --------------------------------------------------------------------------

def hardware_efficient(n_qubits: int, layers: int, coupling=None) -> Circuit:
    """RY-RZ layer plus a CNOT ladder, repeated, with a final rotation layer."""
    coupling = list(coupling or LINEAR_COUPLING)
    gates = []
    for _ in range(layers):
        for q in range(n_qubits):
            gates += [Gate("ry", (q,)), Gate("rz", (q,))]
        for a, b in coupling:
            gates.append(Gate("cx", (a, b)))
    for q in range(n_qubits):
        gates += [Gate("ry", (q,)), Gate("rz", (q,))]
    return Circuit(n_qubits, gates)


def pauli_exponential(string: dict) -> list:
    """Gates realising ``exp(-i theta/2 P)`` for the Pauli word ``string``."""
    qs = sorted(string)
    pre, post = [], []
    for q in qs:
        p = string[q]
        if p == "X":
            pre.append(Gate("h", (q,)))
            post.insert(0, Gate("h", (q,)))
        elif p == "Y":
            pre.append(Gate("rxp", (q,)))
            post.insert(0, Gate("rxm", (q,)))
    ladder = [Gate("cx", (qs[i], qs[i + 1])) for i in range(len(qs) - 1)]
    return pre + ladder + [Gate("rz", (qs[-1],))] + list(reversed(ladder)) + post


#: the eight Jordan-Wigner Pauli words of the H2 double excitation, with signs
UCCSD_H2_WORDS = [
    ({0: "X", 1: "X", 2: "X", 3: "Y"}, +1.0),
    ({0: "X", 1: "X", 2: "Y", 3: "X"}, -1.0),
    ({0: "X", 1: "Y", 2: "Y", 3: "Y"}, +1.0),
    ({0: "Y", 1: "X", 2: "Y", 3: "Y"}, +1.0),
    ({0: "X", 1: "Y", 2: "X", 3: "X"}, -1.0),
    ({0: "Y", 1: "X", 2: "X", 3: "X"}, -1.0),
    ({0: "Y", 1: "Y", 2: "X", 3: "Y"}, -1.0),
    ({0: "Y", 1: "Y", 2: "Y", 3: "X"}, +1.0),
]


def uccsd_h2(n_qubits: int = 4):
    """UCCSD for H2/STO-3G as a circuit plus the sign of each sub-rotation.

    The eight Pauli words commute, so the first-order Trotter circuit is exact;
    all eight rotations share one variational angle, scaled by the signs.
    """
    gates, signs = [], []
    for word, sign in UCCSD_H2_WORDS:
        gates += pauli_exponential(word)
        signs.append(sign)
    return Circuit(n_qubits, gates), np.array(signs, dtype=float)
