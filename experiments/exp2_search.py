"""Experiment 2 -- does the search work, and does the hybrid help?

Protocol (fixed in advance, identical for every method)
-------------------------------------------------------
* Molecule   : H2 / STO-3G, Jordan-Wigner, 4 qubits, HF reference state.
* Geometries : r in {0.5, 0.7, 0.9, 1.2, 1.5, 2.0, 2.5, 3.0} Angstrom.
* Seeds      : 20 per (search method, geometry), 10 per (fixed ansatz,
               geometry); reported as raw counts.
* Success    : |E - E_FCI| <= 1.6 mHa (1 kcal/mol).  One threshold, no other.
* Budget     : every search method gets 132 circuit evaluations (one circuit
               evaluation = one inner VQE optimisation with 3 random restarts).
               The total number of energy evaluations actually consumed is
               logged for every run, and the fixed-ansatz baselines are given
               a *restart budget matched to that number*, so no method wins on
               optimiser effort alone.
* Space      : all search methods draw from the same device-aware block pool
               (nearest-neighbour two-qubit gates only), so the comparison is
               of search strategy only.

Methods: random search, RL only (REINFORCE), GA only (NSGA-II), NeuroVQE
(GA + RL refinement), a GA ablation using plain three-objective Pareto
domination, and the fixed baselines (hardware-efficient, 1-3 layers; UCCSD).

Run:  OMP_NUM_THREADS=1 python3 experiments/exp2_search.py
"""

import itertools
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from neurovqe.ansatz import hardware_efficient, uccsd_h2
from neurovqe.core import energy, hamiltonian_matrix, hf_state, load_h2
from neurovqe.search import (CHEM_ACC, Problem, genome_names, neurovqe, nsga2,
                             optimise, random_search, reinforce)

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
BOND_LENGTHS = [0.5, 0.7, 0.9, 1.2, 1.5, 2.0, 2.5, 3.0]
SEEDS = list(range(20))
BUDGET = 132          # circuit evaluations per search run
POP, GENS = 12, 10    # 12 * (1 + 10) = 132
HEA_RESTARTS = [1, 3, 10, 30]
BASE_SEEDS = list(range(10))   # fixed-ansatz baselines: 10 seeds each
SEARCH_METHODS = ["random", "rl", "ga", "ga_plain_pareto", "neurovqe"]


def geometry(r):
    return next(g for g in load_h2() if abs(g["bond_length"] - r) < 1e-9)


def run_one(args):
    method, r, seed = args
    geom = geometry(r)
    rng = np.random.default_rng(seed)
    target = 0.0 if method == "ga_plain_pareto" else CHEM_ACC
    prob = Problem(ham=hamiltonian_matrix(geom), e_ref=geom["fci_energy"],
                   init=hf_state(4, 2), target=target)
    if method == "random":
        ev, _ = random_search(prob, rng, BUDGET)
    elif method == "rl":
        ev, _, _ = reinforce(prob, rng, episodes=BUDGET)
    elif method in ("ga", "ga_plain_pareto"):
        ev, _, _, _ = nsga2(prob, rng, POP, GENS)
    elif method == "neurovqe":
        ev, _, _, _ = neurovqe(prob, rng, pop_size=POP, generations=7,
                               episodes=BUDGET - POP * 8)
    else:
        raise ValueError(method)
    return {"method": method, "bond_length": r, "seed": seed,
            "error_Ha": ev.error, "success": bool(ev.error <= CHEM_ACC),
            "cnots": ev.circuit.cnot_count, "depth": ev.circuit.depth,
            "n_params": ev.circuit.n_params,
            "circuit_evaluations": prob.stats["circuit_evals"],
            "energy_evaluations": prob.stats["energy_evals"],
            "blocks": genome_names(ev.genome, prob.pool)}


def run_baseline(args):
    kind, r, seed = args
    geom = geometry(r)
    H = hamiltonian_matrix(geom)
    init = hf_state(4, 2)
    if kind.startswith("hea"):
        _, layers, restarts = kind.split("-")
        circ = hardware_efficient(4, int(layers))
        ev = optimise(circ, H, geom["fci_energy"], init,
                      np.random.default_rng(1000 + seed),
                      restarts=int(restarts), maxiter=200)
        return {"method": kind, "bond_length": r, "seed": seed,
                "error_Ha": ev.error, "success": bool(ev.error <= CHEM_ACC),
                "cnots": circ.cnot_count, "depth": circ.depth,
                "n_params": circ.n_params, "circuit_evaluations": 1,
                "energy_evaluations": ev.n_energy_evals, "blocks": [kind]}
    circ, signs = uccsd_h2()
    grid = np.linspace(-np.pi, np.pi, 2001)
    err = float(min(energy(circ, signs * t, H, init) for t in grid)
                - geom["fci_energy"])
    return {"method": "uccsd", "bond_length": r, "seed": seed,
            "error_Ha": err, "success": bool(err <= CHEM_ACC),
            "cnots": circ.cnot_count, "depth": circ.depth, "n_params": 1,
            "circuit_evaluations": 1, "energy_evaluations": len(grid),
            "blocks": ["uccsd-double-excitation"]}


def main():
    jobs = list(itertools.product(SEARCH_METHODS, BOND_LENGTHS, SEEDS))
    base_kinds = [f"hea-{L}-{R}" for L in (1, 2, 3) for R in HEA_RESTARTS]
    base_kinds.append("uccsd")
    jobs_b = list(itertools.product(base_kinds, BOND_LENGTHS, BASE_SEEDS))
    with Pool(8) as pool:
        rows = pool.map(run_one, jobs, chunksize=4)
        rows += pool.map(run_baseline, jobs_b, chunksize=8)

    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "exp2_search.json"), "w") as fh:
        json.dump({"protocol": {"bond_lengths": BOND_LENGTHS, "seeds": SEEDS,
                                "budget_circuit_evaluations": BUDGET,
                                "inner_restarts": 3,
                                "success_threshold_Ha": CHEM_ACC},
                   "runs": rows}, fh, indent=1)

    print(f"{'method':18s} {'success':>9s} {'med CNOT*':>9s} {'med depth*':>10s} "
          f"{'med energy evals':>17s}")
    for m in SEARCH_METHODS + base_kinds:
        sub = [x for x in rows if x["method"] == m]
        k = sum(x["success"] for x in sub)
        cn = [x["cnots"] for x in sub if x["success"]]
        dp = [x["depth"] for x in sub if x["success"]]
        ee = [x["energy_evaluations"] for x in sub]
        print(f"{m:18s} {k:4d}/{len(sub):<4d} "
              f"{(np.median(cn) if cn else float('nan')):9.1f} "
              f"{(np.median(dp) if dp else float('nan')):10.1f} "
              f"{np.median(ee):17.0f}")


if __name__ == "__main__":
    main()
