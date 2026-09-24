"""Experiment 7 -- measurement cost and noise bias: what would this cost on a device?

For each ansatz at its optimal parameters:

S1  Per-term variances of the Jordan-Wigner Hamiltonian in the optimal state,
    and the total number of shots needed for a standard error of 1.6 mHa under
    variance-proportional shot allocation,
        N_total = (sum_i |c_i| sigma_i)^2 / eps^2,
    which is the standard estimate for ungrouped Pauli measurement.
S2  A direct check of that prediction: 300 independent simulated measurement
    rounds with that shot budget, giving the empirical standard error.
S3  The noise bias: the energy of the same circuit and parameters under the
    density-matrix noise model minus the ideal energy.  If the bias exceeds
    chemical accuracy, no shot budget fixes it -- error mitigation or a
    shallower circuit is required, which is the argument for the search.

Run:  OMP_NUM_THREADS=1 python3 experiments/exp7_shots.py
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from neurovqe.ansatz import hardware_efficient, uccsd_h2
from neurovqe.core import (NoiseModel, energy, energy_noisy, hamiltonian_matrix,
                           hf_state, load_h2, pauli_matrix, run_statevector)
from neurovqe.search import CHEM_ACC, Problem, genome_to_circuit, optimise

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
EPS = CHEM_ACC          # target standard error, 1.6 mHa
N_ROUNDS = 300


def term_statistics(geom, psi):
    """Per-Pauli-term expectation and variance in the state psi."""
    stats = []
    for term, coeff in geom["terms"]:
        if not term:                     # identity term: no variance
            stats.append((coeff, 1.0, 0.0))
            continue
        P = pauli_matrix(term, geom["n_qubits"])
        m = float(np.real(psi.conj() @ (P @ psi)))
        var = max(1.0 - m ** 2, 0.0)     # eigenvalues +-1
        stats.append((coeff, m, var))
    return stats


def shots_for_precision(stats, eps=EPS):
    s = sum(abs(c) * np.sqrt(v) for c, _, v in stats)
    return s ** 2 / eps ** 2


def sample_energy(stats, shots_alloc, rng):
    """One simulated energy estimate from the allocated shots."""
    total = 0.0
    for (c, m, v), n in zip(stats, shots_alloc):
        if v == 0.0 or n == 0:
            total += c * m
            continue
        p = (1.0 + m) / 2.0              # probability of the +1 outcome
        k = rng.binomial(int(n), min(max(p, 0.0), 1.0))
        total += c * (2.0 * k / n - 1.0)
    return total


def allocate(stats, n_total):
    w = np.array([abs(c) * np.sqrt(v) for c, _, v in stats])
    if w.sum() == 0:
        return np.zeros(len(stats), dtype=int)
    alloc = np.maximum(np.round(n_total * w / w.sum()), 1).astype(int)
    return alloc


def main():
    geom = next(g for g in load_h2() if abs(g["bond_length"] - 0.7) < 1e-9)
    H = hamiltonian_matrix(geom)
    init = hf_state(4, 2)
    nm = NoiseModel()
    rng = np.random.default_rng(5)

    # the architecture discovered in exp3 (3 CNOTs), plus the reference ansaetze
    prob = Problem(ham=H, e_ref=geom["fci_energy"], init=init)
    names = [b[0] for b in prob.pool]
    discovered = genome_to_circuit(
        [names.index(x) for x in
         ["ry-3", "rx-all", "ry-1", "cx-ladder-rev", "ry-3"]], prob.pool)

    circuits = {"discovered-3cnot": discovered,
                "hea-1": hardware_efficient(4, 1),
                "hea-3": hardware_efficient(4, 3)}

    out = {}
    for name, circ in circuits.items():
        ev = optimise(circ, H, geom["fci_energy"], init,
                      np.random.default_rng(0), restarts=50, maxiter=400)
        psi = run_statevector(circ, ev.params, init)
        stats = term_statistics(geom, psi)
        n_total = shots_for_precision(stats)
        alloc = allocate(stats, n_total)
        samples = np.array([sample_energy(stats, alloc, rng)
                            for _ in range(N_ROUNDS)])
        out[name] = {
            "ideal_error_Ha": ev.error,
            "cnots": circ.cnot_count, "depth": circ.depth,
            "n_params": circ.n_params,
            "predicted_total_shots": float(n_total),
            "shots_allocated": int(alloc.sum()),
            "empirical_standard_error_Ha": float(samples.std(ddof=1)),
            "target_standard_error_Ha": EPS,
            "noise_bias_Ha": float(
                energy_noisy(circ, ev.params, H, nm, init)
                - energy(circ, ev.params, H, init)),
        }

    circ, signs = uccsd_h2()
    grid = np.linspace(-np.pi, np.pi, 4001)
    es = [energy(circ, signs * t, H, init) for t in grid]
    theta = signs * grid[int(np.argmin(es))]
    psi = run_statevector(circ, theta, init)
    stats = term_statistics(geom, psi)
    n_total = shots_for_precision(stats)
    alloc = allocate(stats, n_total)
    samples = np.array([sample_energy(stats, alloc, rng) for _ in range(N_ROUNDS)])
    out["uccsd"] = {
        "ideal_error_Ha": float(min(es) - geom["fci_energy"]),
        "cnots": circ.cnot_count, "depth": circ.depth, "n_params": 1,
        "predicted_total_shots": float(n_total),
        "shots_allocated": int(alloc.sum()),
        "empirical_standard_error_Ha": float(samples.std(ddof=1)),
        "target_standard_error_Ha": EPS,
        "noise_bias_Ha": float(energy_noisy(circ, theta, H, nm, init)
                               - energy(circ, theta, H, init)),
    }

    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "exp7_shots.json"), "w") as fh:
        json.dump({"bond_length": geom["bond_length"], "target_eps_Ha": EPS,
                   "n_rounds": N_ROUNDS, "per_ansatz": out}, fh, indent=1)
    for k, s in out.items():
        print(f"{k:18s} CNOTs {s['cnots']:3d}  shots {s['predicted_total_shots']:10.0f}  "
              f"emp. s.e. {s['empirical_standard_error_Ha']:.2e}  "
              f"noise bias {s['noise_bias_Ha']:+.4f} Ha")


if __name__ == "__main__":
    main()
