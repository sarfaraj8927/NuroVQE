"""Experiment 9 -- one accuracy-constrained learner instead of a GA -> RL handoff.

Measured problem (exp2).  The RL-only ablation reaches chemical accuracy in
160/160 runs but returns circuits with a median of 4 CNOTs; the evolutionary
branch returns 3-CNOT circuits but only succeeds 125/160 times; the GA+RL
hybrid inherits the worse of both (129/160).  The cause is visible in the
objective: the RL reward is `error + 1e-5 * cost`, in which the cost term is
four orders of magnitude below chemical accuracy, so the agent has no reason to
drop a redundant entangler once it is accurate.

Structural change under test.  Replace the two-stage pipeline by a single agent
trained on the *accuracy-constrained* reward `constrained_fitness`:

    infeasible (error > target):  score = error
    feasible   (error <= target): score = -(B - w*cost - lam*(1-Lambda))

so that any feasible circuit outranks any infeasible one and feasible circuits
compete on hardware cost.  This is the same preference relation the search's
non-dominated sorting uses (proved a strict partial order in
RequestProject/Audit/ExperimentProtocol.lean); the three properties of the
reward itself are machine-checked in RequestProject/Audit/Redesign.lean.

Protocol.  8 geometries x 20 seeds x 2 arms, identical search space, identical
budget of 132 circuit evaluations per run, identical policy, learning rate and
entropy bonus.  The only difference between the arms is the reward.

Run:  OMP_NUM_THREADS=1 python3 experiments/exp9_cost_aware_rl.py
"""

import itertools
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from neurovqe.core import hamiltonian_matrix, hf_state, load_h2
from neurovqe.search import (CHEM_ACC, Problem, constrained_fitness, reinforce)

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
BONDS = [0.5, 0.7, 0.9, 1.2, 1.5, 2.0, 2.5, 3.0]
SEEDS = list(range(20))
BUDGET = 132


def run_one(args):
    r, seed, arm = args
    geom = next(g for g in load_h2() if abs(g["bond_length"] - r) < 1e-9)
    prob = Problem(ham=hamiltonian_matrix(geom), e_ref=geom["fci_energy"],
                   init=hf_state(4, 2))
    fitness = constrained_fitness if arm == "constrained" else None
    ev, _, used = reinforce(prob, np.random.default_rng(1000 + seed),
                            episodes=BUDGET, fitness=fitness)
    return {"bond_length": r, "seed": seed, "arm": arm,
            "error_Ha": ev.error, "success": bool(ev.error <= CHEM_ACC),
            "cnots": ev.circuit.cnot_count, "depth": ev.circuit.depth,
            "circuit_evals": used,
            "energy_evals": prob.stats["energy_evals"]}


def summarise(rows, arm):
    sub = [x for x in rows if x["arm"] == arm]
    ok = [x for x in sub if x["success"]]
    return {"arm": arm, "runs": len(sub), "successes": len(ok),
            "median_cnots_all": float(np.median([x["cnots"] for x in sub])),
            "median_cnots_successful": (float(np.median([x["cnots"] for x in ok]))
                                        if ok else None),
            "mean_cnots_successful": (float(np.mean([x["cnots"] for x in ok]))
                                      if ok else None),
            "median_depth_successful": (float(np.median([x["depth"] for x in ok]))
                                        if ok else None),
            "min_cnots_successful": (int(min(x["cnots"] for x in ok)) if ok else None),
            "median_energy_evals": float(np.median([x["energy_evals"] for x in sub]))}


def main():
    jobs = list(itertools.product(BONDS, SEEDS, ["scalar", "constrained"]))
    with Pool(8) as pool:
        rows = pool.map(run_one, jobs, chunksize=2)
    out = {"protocol": {"bonds": BONDS, "seeds": len(SEEDS), "budget": BUDGET,
                        "target_Ha": CHEM_ACC},
           "summary": [summarise(rows, a) for a in ("scalar", "constrained")],
           "runs": rows}
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "exp9_cost_aware_rl.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    for s in out["summary"]:
        print(f"{s['arm']:12s} {s['successes']}/{s['runs']} successes, "
              f"median CNOTs (successful) {s['median_cnots_successful']}, "
              f"median depth {s['median_depth_successful']}")


if __name__ == "__main__":
    main()
