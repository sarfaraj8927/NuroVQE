"""Stage 2/3 -- architecture search at a matched budget, on CUDA-Q.

Four search strategies are run on the same block pool, with the same inner
optimiser and the same number of circuit evaluations, against two hand-designed
baselines:

* ``random``    uniform sampling of genomes (the honest control);
* ``nsga2``     evolutionary multi-objective search under accuracy-constrained
                domination;
* ``rl``        REINFORCE over the block pool, from scratch;
* ``pipeline``  NSGA-II followed by REINFORCE refinement of the elites;
* ``hea``       hardware-efficient ansatz, one layer, many restarts;
* ``uccsd``     the chemistry ansatz (exact Trotter, one angle).

Reported per run: the best energy error, whether chemical accuracy was reached,
and the CNOT count and depth of the winning circuit -- the numbers that decide
whether a discovered circuit is cheaper than a designed one.

Run:  python3 cudaq_stack/stage2_search.py [--quick]
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _common import Timer, banner, save                          # noqa: E402
from neurovqe_cudaq import backend, circuits as C, noise as N     # noqa: E402
from neurovqe_cudaq import hamiltonian as Ham, search as S, vqe   # noqa: E402

BUDGET = 32                 # circuit evaluations available to every method
SEEDS = 4
GEOMETRY_INDICES = (2, 8, 16)
RESTARTS = 2
MAXITER = 100


#: fixed per-method seed offsets, so a run is reproducible
METHOD_OFFSET = {"random": 11, "nsga2": 23, "rl": 37, "pipeline": 53}


def run_methods(ham, seed, budget, restarts, maxiter):
    cal = N.DeviceCalibration()
    results = {}
    for name in ("random", "nsga2", "rl", "pipeline"):
        rng = np.random.default_rng(1000 * seed + METHOD_OFFSET[name])
        est = vqe.Estimator(ham)
        prob = S.SearchProblem(estimator=est, calibration=cal,
                               restarts=restarts, maxiter=maxiter)
        if name == "random":
            best, _, _ = S.random_search(prob, rng, budget)
        elif name == "nsga2":
            pop = 8
            best, _, _, _ = S.nsga2(prob, rng, pop_size=pop,
                                    generations=budget // pop - 1)
        elif name == "rl":
            best, _, _ = S.reinforce(prob, rng, episodes=budget)
        else:
            pop = 6
            gens = max(budget * 2 // (3 * pop) - 1, 1)
            episodes = budget - pop * (gens + 1)
            best, _, _, _ = S.neurovqe(prob, rng, pop_size=pop,
                                       generations=gens,
                                       episodes=max(episodes, 2))
        results[name] = {
            "error_Ha": best.error,
            "success": bool(best.error <= vqe.CHEM_ACC),
            "cnots": best.circuit.cnot_count,
            "depth": best.circuit.depth,
            "n_params": best.circuit.n_params,
            "blocks": S.genome_names(best.genome, prob.pool),
            "circuit_evals": prob.stats["circuit_evals"],
            "energy_evals": prob.stats["energy_evals"],
        }
    return results


def run_baselines(ham, seed, restarts_hea=5, maxiter=200):
    rng = np.random.default_rng(7000 + seed)
    est = vqe.Estimator(ham)
    hea = C.hardware_efficient(4, 1)
    r = est.minimise(hea, rng, restarts=restarts_hea, maxiter=maxiter)
    out = {"hea": {"error_Ha": r.error, "success": bool(r.error <= vqe.CHEM_ACC),
                   "cnots": hea.cnot_count, "depth": hea.depth,
                   "n_params": hea.n_params,
                   "energy_evals": r.n_energy_evals}}
    circ, signs = C.uccsd_h2()
    calls0 = est.n_calls
    grid = np.linspace(-np.pi, np.pi, 101)
    best = min((est.energy(circ, signs * t), t) for t in grid)
    # refine the single angle around the best grid point, so that the baseline
    # is limited by the ansatz and not by the resolution of the scan
    step = grid[1] - grid[0]
    fine = np.linspace(best[1] - step, best[1] + step, 41)
    best = min(best, min((est.energy(circ, signs * t), t) for t in fine))
    out["uccsd"] = {"error_Ha": best[0] - ham.fci_energy,
                    "success": bool(best[0] - ham.fci_energy <= vqe.CHEM_ACC),
                    "cnots": circ.cnot_count, "depth": circ.depth,
                    "n_params": 1,
                    "energy_evals": est.n_calls - calls0}
    return out


def main(quick: bool = False):
    banner("Stage 2 -- architecture search at a matched budget")
    backend.use_ideal()
    hams = Ham.load_qubit_hamiltonians()
    seeds = range(2 if quick else SEEDS)
    geoms = GEOMETRY_INDICES[:1] if quick else GEOMETRY_INDICES
    budget = 16 if quick else BUDGET

    runs = []
    for gi in geoms:
        ham = hams[gi]
        for seed in seeds:
            res = run_methods(ham, seed, budget, RESTARTS, MAXITER)
            res.update(run_baselines(ham, seed))
            for method, r in res.items():
                r.update({"method": method, "seed": seed,
                          "bond_length": ham.bond_length})
                runs.append(r)
            print(f"  R={ham.bond_length:.2f} seed={seed} " +
                  " ".join(f"{m}:{res[m]['error_Ha']:.2e}/{res[m]['cnots']}cx"
                           for m in res))

    summary = {}
    for method in sorted({r["method"] for r in runs}):
        sel = [r for r in runs if r["method"] == method]
        errs = np.array([r["error_Ha"] for r in sel])
        summary[method] = {
            "n_runs": len(sel),
            "successes": int(sum(r["success"] for r in sel)),
            "median_error_Ha": float(np.median(errs)),
            "median_cnots": float(np.median([r["cnots"] for r in sel])),
            "median_depth": float(np.median([r["depth"] for r in sel])),
            "median_energy_evals": float(np.median([r["energy_evals"]
                                                    for r in sel])),
        }
        print(f"{method:9s} {summary[method]}")

    save("stage2_search.json", {"protocol": {"budget_circuit_evals": budget,
                                             "seeds": len(list(seeds)),
                                             "geometry_indices": list(geoms),
                                             "restarts": RESTARTS,
                                             "maxiter": MAXITER,
                                             "target_Ha": vqe.CHEM_ACC},
                                "runs": runs, "summary": summary})


if __name__ == "__main__":
    with Timer() as t:
        main(quick="--quick" in sys.argv)
    print(f"elapsed {t.seconds:.1f}s")
