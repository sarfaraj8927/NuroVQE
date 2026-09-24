"""Reference ansaetze (baselines) and Pauli-exponential circuit compilation."""

from __future__ import annotations

import numpy as np

from .core import Circuit, Gate

# Linear device topology for 4 qubits, both directions allowed.
LINEAR_COUPLING = [(0, 1), (1, 2), (2, 3)]


def hardware_efficient(n_qubits: int, layers: int,
                       coupling=None) -> Circuit:
    """RY-RZ layer + linear CNOT entangler, repeated `layers` times."""
    coupling = coupling or LINEAR_COUPLING
    gates = []
    for _ in range(layers):
        for q in range(n_qubits):
            gates.append(Gate("ry", (q,)))
            gates.append(Gate("rz", (q,)))
        for (a, b) in coupling:
            gates.append(Gate("cx", (a, b)))
    for q in range(n_qubits):
        gates.append(Gate("ry", (q,)))
        gates.append(Gate("rz", (q,)))
    return Circuit(n_qubits, gates)


def _basis_change(pauli: str, q: int, undo: bool) -> list:
    if pauli == "X":
        return [Gate("h", (q,))]
    if pauli == "Y":
        # S^dag H  (forward)  /  H S (undo); realised with rx(+-pi/2)
        return [Gate("rx_fixed_p", (q,))] if not undo else [Gate("rx_fixed_m", (q,))]
    return []


def pauli_exponential(n_qubits: int, string: dict, sign: float) -> tuple:
    """Circuit implementing exp(-i * sign * theta/2 * P) for Pauli string P.

    `string` maps qubit -> 'X'|'Y'|'Z'.  Returns (gates, n_params=1); the angle
    enters through a single RZ, and the caller supplies sign by scaling theta.
    Y-basis changes are realised with fixed RX(+-pi/2), expanded below.
    """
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
    unladder = list(reversed(ladder))
    gates = pre + ladder + [Gate("rz", (qs[-1],))] + unladder + post
    return gates, sign


def uccsd_h2(n_qubits: int = 4) -> tuple:
    """UCCSD for H2/STO-3G: the single double excitation 0,1 -> 2,3.

    exp(theta (a2^ a3^ a0 a1 - h.c.)) maps under Jordan-Wigner to a sum of
    eight mutually commuting 4-local Pauli strings, so the first-order Trotter
    circuit is exact.  Returns (circuit, signs) where all eight sub-rotations
    share one variational angle theta scaled by signs/8.
    """
    strings = [
        ({0: "X", 1: "X", 2: "X", 3: "Y"}, +1),
        ({0: "X", 1: "X", 2: "Y", 3: "X"}, -1),
        ({0: "X", 1: "Y", 2: "Y", 3: "Y"}, +1),
        ({0: "Y", 1: "X", 2: "Y", 3: "Y"}, +1),
        ({0: "X", 1: "Y", 2: "X", 3: "X"}, -1),
        ({0: "Y", 1: "X", 2: "X", 3: "X"}, -1),
        ({0: "Y", 1: "Y", 2: "X", 3: "Y"}, -1),
        ({0: "Y", 1: "Y", 2: "Y", 3: "X"}, +1),
    ]
    gates, signs = [], []
    for s, sg in strings:
        g, sign = pauli_exponential(n_qubits, s, sg)
        gates += g
        signs.append(sign)
    return Circuit(n_qubits, gates), np.array(signs, dtype=float)
