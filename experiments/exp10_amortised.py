"""Experiment 10 -- charging the search once and amortising it over the curve.

Measured problem (exp2, exp3).  On a single H2 geometry a one-layer
hardware-efficient ansatz with enough restarts matches the discovered circuits
at *fewer* energy evaluations, so "the search beats the hand-designed ansatz"
is false as a per-geometry claim.  But exp3 also showed that the architecture
discovered at one geometry reaches chemical accuracy at all 27 geometries after
re-optimising its parameters only -- and that the apparent per-geometry
failures are optimiser failures that disappear with more restarts.

Structural change under test.  Stop pricing the method per geometry and price
it per *potential-energy curve*: run the architecture search once, then walk
outwards from the reference geometry re-optimising the transferred circuit with
the previous geometry's parameters as the initial guess (continuation).  The
comparison is then a crossover: the workflow is cheaper than the baseline
exactly for more than cSearch / (cBase - cTransfer) geometries
(RequestProject/Audit/Redesign.lean, `amortised_crossover`).

Arms, all sweeping the same 27 geometries in the same order (0.70 A outwards):

  hea-cold-R    one-layer hardware-efficient ansatz, R random restarts per
                geometry, R in {1, 5, 30}
  hea-warm      the same ansatz, paid 30 restarts once at the reference
                geometry and then one optimisation per geometry warm-started
                from the previous geometry's solution
  neurovqe-cold the architecture discovered by the search at 0.70 A,
                re-optimised with 5 random restarts at every geometry
  neurovqe-warm the same architecture, 30 restarts once at the reference
                geometry and warm-started continuation afterwards
  neurovqe-warm-cheap-search
                the same, but the architecture comes from a search whose inner
                parameter optimisation uses one restart instead of three -- the
                cheapest engineering lever on the one-off search cost

Reported per arm: geometries reaching chemical accuracy, total energy
evaluations for the whole curve (the search cost is included for the neurovqe
arms), and the resulting crossover number of geometries.

Run:  OMP_NUM_THREADS=1 python3 experiments/exp10_amortised.py
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from neurovqe.ansatz import hardware_efficient
from neurovqe.core import hamiltonian_matrix, hf_state, load_h2
from neurovqe.search import (CHEM_ACC, Problem, constrained_fitness,
                             genome_names, genome_to_circuit, optimise,
                             reinforce)

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
REFERENCE_BOND = 0.70
SEARCH_SEEDS = [0, 1, 2]
SEARCH_BUDGET = 132


def walk_order(geoms):
    """Geometries ordered by distance from the reference bond length: the
    continuation walks outwards from equilibrium in both directions."""
    ref = min(geoms, key=lambda g: abs(g["bond_length"] - REFERENCE_BOND))
    up = sorted([g for g in geoms if g["bond_length"] > ref["bond_length"]],
                key=lambda g: g["bond_length"])
    down = sorted([g for g in geoms if g["bond_length"] < ref["bond_length"]],
                  key=lambda g: -g["bond_length"])
    return ref, up, down


def sweep(circ, geoms_ref, up, down, restarts, warm, seed, restarts_first=None):
    """Sweep the curve with a fixed architecture, optionally warm-started."""
    rng = np.random.default_rng(seed)
    init = hf_state(4, 2)
    rows, total = [], 0

    first = restarts if restarts_first is None else restarts_first

    def one(geom, prev, is_first=False):
        nonlocal total
        H = hamiltonian_matrix(geom)
        ev = optimise(circ, H, geom["fci_energy"], init, rng,
                      restarts=first if is_first else restarts,
                      warm_start=prev if warm else None)
        total += ev.n_energy_evals
        rows.append({"bond_length": geom["bond_length"], "error_Ha": ev.error,
                     "success": bool(ev.error <= CHEM_ACC),
                     "energy_evals": ev.n_energy_evals})
        return ev.params

    prev = one(geoms_ref, None, is_first=True)
    p = prev
    for g in up:
        p = one(g, p)
    p = prev
    for g in down:
        p = one(g, p)
    rows.sort(key=lambda x: x["bond_length"])
    return rows, total


def run_search(geom, restarts=3):
    """The architecture search at the reference geometry; returns the best
    circuit found and the energy evaluations it consumed.  `restarts` is the
    effort of the *inner* parameter optimisation during the search, which is
    where almost all of the search cost sits."""
    H = hamiltonian_matrix(geom)
    init = hf_state(4, 2)
    best, cost, best_names = None, 0, None
    for s in SEARCH_SEEDS:
        prob = Problem(ham=H, e_ref=geom["fci_energy"], init=init,
                       restarts=restarts)
        ev, _, _ = reinforce(prob, np.random.default_rng(4000 + s),
                             episodes=SEARCH_BUDGET, fitness=constrained_fitness)
        cost += prob.stats["energy_evals"]
        key = (ev.error > CHEM_ACC, ev.circuit.cnot_count, ev.error)
        if best is None or key < best[0]:
            best = (key, ev)
            best_names = genome_names(ev.genome, prob.pool)
    return best[1], cost, best_names


def main():
    geoms = load_h2()
    ref, up, down = walk_order(geoms)
    n_geoms = len(geoms)

    ev_search, search_cost, blocks = run_search(ref, restarts=3)
    discovered = ev_search.circuit
    ev_cheap, cheap_cost, cheap_blocks = run_search(ref, restarts=1)
    discovered_cheap = ev_cheap.circuit
    hea = hardware_efficient(4, 1)

    arms = {}
    for r in (1, 5, 30):
        rows, tot = sweep(hea, ref, up, down, restarts=r, warm=False, seed=10 + r)
        arms[f"hea-cold-{r}"] = {"rows": rows, "energy_evals": tot,
                                 "search_energy_evals": 0}
    rows, tot = sweep(hea, ref, up, down, restarts=1, warm=True, seed=17,
                      restarts_first=30)
    arms["hea-warm"] = {"rows": rows, "energy_evals": tot, "search_energy_evals": 0}

    rows, tot = sweep(discovered, ref, up, down, restarts=5, warm=False, seed=23)
    arms["neurovqe-cold-5"] = {"rows": rows, "energy_evals": tot,
                               "search_energy_evals": search_cost}
    rows, tot = sweep(discovered, ref, up, down, restarts=1, warm=True, seed=29,
                      restarts_first=30)
    arms["neurovqe-warm"] = {"rows": rows, "energy_evals": tot,
                             "search_energy_evals": search_cost}
    rows, tot = sweep(discovered_cheap, ref, up, down, restarts=1, warm=True,
                      seed=31, restarts_first=30)
    arms["neurovqe-warm-cheap-search"] = {"rows": rows, "energy_evals": tot,
                                          "search_energy_evals": cheap_cost}

    summary = []
    for name, a in arms.items():
        succ = sum(x["success"] for x in a["rows"])
        per_geom = a["energy_evals"] / len(a["rows"])
        summary.append({
            "arm": name,
            "successes": succ, "geometries": len(a["rows"]),
            "sweep_energy_evals": a["energy_evals"],
            "search_energy_evals": a["search_energy_evals"],
            "total_energy_evals": a["energy_evals"] + a["search_energy_evals"],
            "energy_evals_per_geometry": per_geom,
            "max_error_Ha": max(x["error_Ha"] for x in a["rows"])})

    # Crossover against every hardware-efficient baseline: how many geometries
    # a curve must contain before the one-off search cost is repaid.
    by_name = {s["arm"]: s for s in summary}
    crossovers = []
    for nv in ("neurovqe-warm", "neurovqe-warm-cheap-search"):
        t = by_name[nv]
        for base in [s for s in summary if s["arm"].startswith("hea")]:
            c_base = base["energy_evals_per_geometry"]
            c_tr = t["energy_evals_per_geometry"]
            crossovers.append({
                "workflow": nv, "baseline_arm": base["arm"],
                "baseline_successes": base["successes"],
                "workflow_successes": t["successes"],
                "geometries": base["geometries"],
                "cost_per_geometry_baseline": c_base,
                "cost_per_geometry_transfer": c_tr,
                "search_cost": t["search_energy_evals"],
                "crossover_geometries": (t["search_energy_evals"] / (c_base - c_tr)
                                         if c_tr < c_base else None)})

    out = {"protocol": {"reference_bond_A": REFERENCE_BOND,
                        "geometries": n_geoms,
                        "search_seeds": len(SEARCH_SEEDS),
                        "search_budget_circuits": SEARCH_BUDGET,
                        "target_Ha": CHEM_ACC},
           "discovered": {"blocks": blocks, "cnots": discovered.cnot_count,
                          "depth": discovered.depth,
                          "n_params": discovered.n_params,
                          "error_at_reference_Ha": ev_search.error},
           "discovered_cheap_search": {"blocks": cheap_blocks,
                                       "cnots": discovered_cheap.cnot_count,
                                       "depth": discovered_cheap.depth,
                                       "n_params": discovered_cheap.n_params,
                                       "error_at_reference_Ha": ev_cheap.error},
           "summary": summary,
           "crossovers": crossovers,
           "arms": arms}
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "exp10_amortised.json"), "w") as fh:
        json.dump(out, fh, indent=1)

    for s in summary:
        print(f"{s['arm']:16s} {s['successes']}/{s['geometries']} geometries  "
              f"sweep {s['sweep_energy_evals']:8d} + search "
              f"{s['search_energy_evals']:7d} = {s['total_energy_evals']:8d} "
              f"energy evaluations")
    print(json.dumps(crossovers, indent=1))


if __name__ == "__main__":
    main()
