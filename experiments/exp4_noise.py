"""Experiment 4 -- is the noise awareness doing anything?

Part A: the survival factor as a predictor.  For 300 random circuits from the
block pool, compare Lambda(G) (computed from gate error rates and T1/T2 only)
with the simulated fidelity F = <psi_ideal|rho_noisy|psi_ideal> of the same
circuit in the full density-matrix simulator.  Reports Pearson and Spearman
correlation and the signed gap F - Lambda: Lambda is a cheap surrogate, and
this measures how good a surrogate it is.

Part B: does optimising for it help?  Run the search with the Lambda penalty
switched off (lam_weight = 0) and on (lam_weight = 0.05) at several geometries
and seeds, then evaluate *both* discovered circuits on the noisy simulator.
The metric that matters is the noisy energy error, which neither variant sees
during the search.

Run:  OMP_NUM_THREADS=1 python3 experiments/exp4_noise.py
"""

import itertools
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from neurovqe.core import (NoiseModel, energy_noisy, hamiltonian_matrix,
                           hf_state, load_h2, run_density, run_statevector,
                           survival_factor)
from neurovqe.search import (CHEM_ACC, Problem, genome_to_circuit, neurovqe,
                             random_genome)

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
BONDS = [0.7, 1.2, 2.0, 2.5]
SEEDS = list(range(10))
LAM_WEIGHT = 0.05


def spearman(x, y):
    rx = np.argsort(np.argsort(x))
    ry = np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def part_a():
    nm = NoiseModel()
    rng = np.random.default_rng(11)
    geom = next(g for g in load_h2() if abs(g["bond_length"] - 0.7) < 1e-9)
    prob = Problem(ham=hamiltonian_matrix(geom), e_ref=geom["fci_energy"],
                   init=hf_state(4, 2), max_blocks=8)
    lam, fid, ncx = [], [], []
    for _ in range(300):
        circ = genome_to_circuit(random_genome(rng, prob), prob.pool)
        theta = rng.uniform(-np.pi, np.pi, circ.n_params)
        psi = run_statevector(circ, theta, prob.init)
        rho = run_density(circ, theta, nm, prob.init)
        lam.append(survival_factor(circ, nm))
        fid.append(float(np.real(psi.conj() @ rho @ psi)))
        ncx.append(circ.cnot_count)
    lam, fid = np.array(lam), np.array(fid)
    return {"n_circuits": len(lam),
            "pearson_lambda_fidelity": float(np.corrcoef(lam, fid)[0, 1]),
            "spearman_lambda_fidelity": spearman(lam, fid),
            "mean_fidelity_minus_lambda": float(np.mean(fid - lam)),
            "min_fidelity_minus_lambda": float(np.min(fid - lam)),
            "max_fidelity_minus_lambda": float(np.max(fid - lam)),
            "lambda_is_lower_bound_fraction": float(np.mean(fid >= lam - 1e-12)),
            "mean_cnots": float(np.mean(ncx))}


def run_b(args):
    r, seed, aware = args
    geom = next(g for g in load_h2() if abs(g["bond_length"] - r) < 1e-9)
    nm = NoiseModel()
    H = hamiltonian_matrix(geom)
    prob = Problem(ham=H, e_ref=geom["fci_energy"], init=hf_state(4, 2),
                   noise=nm if aware else None,
                   lam_weight=LAM_WEIGHT if aware else 0.0)
    ev, _, _, n = neurovqe(prob, np.random.default_rng(seed), pop_size=12,
                           generations=7, episodes=36)
    e_noisy = energy_noisy(ev.circuit, ev.params, H, nm, prob.init)
    return {"bond_length": r, "seed": seed, "noise_aware": aware,
            "ideal_error_Ha": ev.error,
            "noisy_error_Ha": float(e_noisy - geom["fci_energy"]),
            "cnots": ev.circuit.cnot_count, "depth": ev.circuit.depth,
            "lambda": survival_factor(ev.circuit, nm),
            "ideal_success": bool(ev.error <= CHEM_ACC)}


def main():
    a = part_a()
    jobs = list(itertools.product(BONDS, SEEDS, [False, True]))
    with Pool(8) as pool:
        rows = pool.map(run_b, jobs, chunksize=2)
    out = {"part_a_lambda_vs_fidelity": a,
           "part_b_runs": rows,
           "lam_weight": LAM_WEIGHT}
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "exp4_noise.json"), "w") as fh:
        json.dump(out, fh, indent=1)

    print(json.dumps(a, indent=1))
    for aware in (False, True):
        sub = [x for x in rows if x["noise_aware"] == aware]
        print(f"noise_aware={aware}: ideal success {sum(x['ideal_success'] for x in sub)}/{len(sub)}  "
              f"median CNOTs {np.median([x['cnots'] for x in sub]):.1f}  "
              f"median noisy error {np.median([x['noisy_error_Ha'] for x in sub]):.4f} Ha")


if __name__ == "__main__":
    main()
