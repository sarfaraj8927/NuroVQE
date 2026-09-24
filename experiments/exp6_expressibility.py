"""Experiment 6 -- expressibility: measuring it, and what the objective does.

Expressibility is measured in the standard way: sample pairs of parameter
vectors, form the fidelity F = |<psi(theta)|psi(theta')>|^2, bin the resulting
distribution and compute the KL divergence to the Haar fidelity density
P_Haar(F) = (N - 1)(1 - F)^(N - 2) with N = 2^n.  Small KL = close to Haar.

A1  Ranking: KL for the hardware-efficient ansatz with 1-6 layers, for a
    single rotation layer, and for a discovered 3-CNOT circuit.
A2  Estimator bias: the same circuit measured with 200 ... 50000 sample pairs.
    The binned KL estimate is biased upward at small sample counts, so an
    expressibility number reported without its sample budget is meaningless.
A3  The objective.  The draft's third Pareto objective is f3 = 1 - E_expr,
    minimised alongside energy error and circuit cost.  With E_expr = KL (the
    definition given in its own preliminaries) minimising f3 means *maximising*
    the distance from Haar, i.e. it selects the least expressive circuit in the
    pool; and f3 leaves [0,1] as soon as KL > 1.  Both are exhibited here.
A4  Haar density normalisation: numerical integral of the printed Appendix-A
    prefactor versus the correct one.

Run:  OMP_NUM_THREADS=1 python3 experiments/exp6_expressibility.py
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from neurovqe.ansatz import hardware_efficient
from neurovqe.core import Circuit, Gate, hf_state, run_statevector

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
N_DIM = 16          # 2^4
N_BINS = 75


def haar_bin_probs(n_bins=N_BINS, N=N_DIM):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # integral over [lo, hi] of (N-1)(1-F)^(N-2) is (1-lo)^(N-1) - (1-hi)^(N-1);
    # computed in this form rather than by differencing the CDF, which loses
    # all significance for bins near F = 1.
    tail = (1.0 - edges) ** (N - 1)
    return tail[:-1] - tail[1:], edges


def fidelity_samples(circ: Circuit, n_samples: int, rng, init=None):
    k = circ.n_params
    out = np.empty(n_samples)
    for i in range(n_samples):
        a = run_statevector(circ, rng.uniform(0, 2 * np.pi, k), init)
        b = run_statevector(circ, rng.uniform(0, 2 * np.pi, k), init)
        out[i] = abs(np.vdot(a, b)) ** 2
    return out


def kl_to_haar(fids, n_bins=N_BINS):
    p_haar, edges = haar_bin_probs(n_bins)
    counts, _ = np.histogram(fids, bins=edges)
    p = counts / counts.sum()
    mask = p > 0
    return float(np.sum(p[mask] * np.log(p[mask] / p_haar[mask])))


def main():
    rng = np.random.default_rng(3)
    init = hf_state(4, 2)
    out = {"n_qubits": 4, "n_bins": N_BINS, "sample_pairs": 20000}

    circuits = {"single-ry-layer": Circuit(4, [Gate("ry", (q,)) for q in range(4)])}
    for L in range(1, 7):
        circuits[f"hea-{L}"] = hardware_efficient(4, L)
    # a discovered-style 3-CNOT circuit: rotations + one forward ladder
    circuits["discovered-3cnot"] = Circuit(4, [
        Gate("ry", (q,)) for q in range(4)] + [
        Gate("cx", (0, 1)), Gate("cx", (1, 2)), Gate("cx", (2, 3))] + [
        Gate("ry", (q,)) for q in range(4)])

    a1 = {}
    for name, c in circuits.items():
        kl = kl_to_haar(fidelity_samples(c, 20000, rng, init))
        a1[name] = {"kl_to_haar": kl, "cnots": c.cnot_count,
                    "depth": c.depth, "n_params": c.n_params,
                    "objective_1_minus_expr": 1.0 - kl}
    out["A1_ranking"] = a1

    a2 = {}
    for n in (200, 1000, 5000, 20000, 50000):
        a2[str(n)] = kl_to_haar(fidelity_samples(circuits["hea-3"], n, rng, init))
    out["A2_estimator_bias_hea3"] = a2

    selected = min(a1, key=lambda k: a1[k]["objective_1_minus_expr"])
    most_expressive = min(a1, key=lambda k: a1[k]["kl_to_haar"])
    out["A3_objective"] = {
        "circuit_selected_by_minimising_1_minus_E_expr": selected,
        "circuit_closest_to_haar": most_expressive,
        "objective_selects_least_expressive": bool(selected != most_expressive),
        "objective_values_outside_unit_interval":
            {k: v["objective_1_minus_expr"] for k, v in a1.items()
             if not (0.0 <= v["objective_1_minus_expr"] <= 1.0)}}

    # A4: normalisation of the Haar fidelity density
    F = np.linspace(0, 1, 200001)
    correct = np.trapezoid((N_DIM - 1) * (1 - F) ** (N_DIM - 2), F)
    printed = np.trapezoid((N_DIM ** 2 - 1) * (1 - F) ** (N_DIM - 2), F)
    out["A4_haar_density"] = {
        "integral_of_correct_density": float(correct),
        "integral_of_printed_density": float(printed),
        "printed_over_correct": float(printed / correct),
        "N_plus_1": N_DIM + 1}

    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "exp6_expressibility.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
