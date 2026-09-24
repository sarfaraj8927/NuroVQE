"""Stage 4: calibration-driven layout.

A discovered architecture names *logical* qubits.  Which physical qubits they
are mapped to is free, and on a chip whose links differ in quality it is the
cheapest thing to get right: a relabelling is a permutation of the register, so
it changes no ideal expectation value and costs no extra gates, while the noisy
energy it produces can change a great deal.

:func:`best_layout` enumerates the permutations that keep every two-qubit gate
on a coupled pair and picks the one maximising the survival factor
:func:`~.noise.survival_factor` under the published calibration -- no quantum
time at all is spent on the choice.
"""

from __future__ import annotations

from itertools import permutations

from .circuits import Circuit
from .noise import DeviceCalibration, survival_factor


def valid_layouts(circ: Circuit, cal: DeviceCalibration) -> list:
    """Permutations under which every two-qubit gate lands on a coupled pair."""
    allowed = {tuple(sorted(c)) for c in cal.coupling}
    out = []
    for perm in permutations(range(circ.n_qubits)):
        mapped = circ.relabel(perm)
        if all(link in allowed for link in mapped.two_qubit_links()):
            out.append(perm)
    return out


def layout_score(circ: Circuit, perm, cal: DeviceCalibration) -> float:
    return survival_factor(circ.relabel(perm), cal)


def best_layout(circ: Circuit, cal: DeviceCalibration):
    """``(permutation, Lambda)`` maximising the survival factor."""
    candidates = valid_layouts(circ, cal)
    if not candidates:
        identity = tuple(range(circ.n_qubits))
        return identity, survival_factor(circ, cal)
    best = max(candidates, key=lambda p: layout_score(circ, p, cal))
    return best, layout_score(circ, best, cal)


def relabel_hamiltonian_terms(terms, perm) -> list:
    """Move the Hamiltonian onto the physical qubits chosen by ``perm``.

    Applying the same permutation to the state and to the observable leaves the
    ideal expectation value invariant, which is what makes layout free.
    """
    return [[[[int(perm[int(q)]), p] for q, p in factors], c]
            for factors, c in terms]


def bad_link_usage(circ: Circuit, cal: DeviceCalibration,
                   threshold: float = None) -> int:
    """Number of two-qubit gates placed on links worse than ``threshold``."""
    if threshold is None:
        rates = [cal.link_rate(*l) for l in cal.coupling]
        threshold = (min(rates) + max(rates)) / 2
    return sum(1 for link in circ.two_qubit_links()
               if cal.link_rate(*link) > threshold)
