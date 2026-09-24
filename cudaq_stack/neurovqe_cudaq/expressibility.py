"""Expressibility of a parametrised circuit, estimated on CUDA-Q.

The expressibility of an ansatz is the Kullback-Leibler divergence of the
distribution of state fidelities ``F = |<psi(a)|psi(b)>|^2`` between two
independent parameter draws from the Haar distribution of fidelities on the
same Hilbert space.  For dimension ``N`` the Haar density is

    P_Haar(F) = (N - 1) (1 - F)^(N - 2),                        0 <= F <= 1,

which integrates to 1, and the probability of a bin ``[lo, hi]`` is therefore

    (1 - lo)^(N - 1) - (1 - hi)^(N - 1).

Both facts are proved in the project's formal development.  A *small*
divergence means a circuit close to Haar-random, so an objective to be
*minimised* is the divergence itself -- not ``1 - D``.

The fidelities are obtained from CUDA-Q states: ``cudaq.get_state`` gives the
state vector on the selected simulator (cuStateVec on a GPU target) and
``state.overlap`` computes the inner product there too.
"""

from __future__ import annotations

import numpy as np

from .backend import cudaq
from .circuits import Circuit, build_kernel


def haar_bin_probability(lo: float, hi: float, dim: int) -> float:
    return (1.0 - lo) ** (dim - 1) - (1.0 - hi) ** (dim - 1)


def haar_bin_probabilities(edges, dim: int) -> np.ndarray:
    edges = np.asarray(edges, dtype=float)
    return np.array([haar_bin_probability(edges[i], edges[i + 1], dim)
                     for i in range(len(edges) - 1)])


def sample_fidelities(circ: Circuit, rng, n_pairs: int = 400,
                      occupation=()) -> np.ndarray:
    """``|<psi(a)|psi(b)>|^2`` for ``n_pairs`` independent parameter pairs."""
    kernel = build_kernel(circ, occupation)
    n = circ.n_params
    out = np.empty(n_pairs)
    for i in range(n_pairs):
        a = rng.uniform(-np.pi, np.pi, n)
        b = rng.uniform(-np.pi, np.pi, n)
        sa = cudaq.get_state(kernel, [float(x) for x in a])
        sb = cudaq.get_state(kernel, [float(x) for x in b])
        out[i] = float(abs(sa.overlap(sb)) ** 2)
    return out


def kl_divergence(fidelities, dim: int, n_bins: int = 40,
                  eps: float = 1e-12) -> float:
    """``D_KL(P_circuit || P_Haar)`` on a uniform grid of ``n_bins`` bins."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    counts, _ = np.histogram(np.clip(fidelities, 0.0, 1.0), bins=edges)
    p = counts / max(counts.sum(), 1)
    q = haar_bin_probabilities(edges, dim)
    mask = p > 0
    return float(np.sum(p[mask] * np.log((p[mask] + eps) / (q[mask] + eps))))


def expressibility(circ: Circuit, rng, dim: int = None, n_pairs: int = 400,
                   n_bins: int = 40, occupation=()) -> float:
    """Expressibility objective, to be **minimised**."""
    dim = dim or 2 ** circ.n_qubits
    fids = sample_fidelities(circ, rng, n_pairs, occupation)
    return kl_divergence(fids, dim, n_bins)
