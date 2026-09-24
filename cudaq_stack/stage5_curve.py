"""Stage 5 -- the cost of a whole potential-energy curve.

A search that is paid for once per molecule and reused across the curve is a
different proposition from a search repeated at every geometry.  This stage
prices the workflow the way it would actually be used:

* search once, at a single reference geometry, with the pipeline;
* carry the architecture to all 27 bond lengths, re-optimising the angles only,
  warm-started from the neighbouring geometry, with extra restarts allowed only
  where the warm start misses chemical accuracy;
* against a hand-designed baseline (one-layer hardware-efficient ansatz,
  re-optimised at every geometry with several restarts).

Everything is counted in energy evaluations -- one ``cudaq.observe`` call --
and the crossover, the number of geometries after which the one-off search cost
has been repaid, is reported.

Run:  python3 cudaq_stack/stage5_curve.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _common import Timer, banner, save                          # noqa: E402
from neurovqe_cudaq import backend, circuits as C, noise as N     # noqa: E402
from neurovqe_cudaq import hamiltonian as Ham, search as S, vqe   # noqa: E402

REFERENCE_INDEX = 3          # 0.70 A
SEARCH_EPISODES = 40         # first attempt
SEARCH_EPISODES_ESCALATED = 40   # only if the first attempt misses the target
BASELINE_RESTARTS = 3
TARGET = vqe.CHEM_ACC


def transfer(circ, hams, rng, target=TARGET):
    """Re-optimise the angles along the curve, warm-started geometry to geometry."""
    total, successes, records = 0, 0, []
    warm = None
    for ham in hams:
        est = vqe.Estimator(ham)
        res = est.minimise(circ, rng, restarts=1, maxiter=200, warm_start=warm)
        if res.error > target:                     # escalate only where needed
            res2 = est.minimise(circ, rng, restarts=4, maxiter=200)
            if res2.error < res.error:
                res = res2
        total += est.n_calls
        warm = res.params
        successes += int(res.error <= target)
        records.append({"bond_length": ham.bond_length, "error_Ha": res.error,
                        "success": bool(res.error <= target),
                        "energy_evals": est.n_calls})
    return total, successes, records


def main():
    banner("Stage 5 -- cost of a full potential-energy curve")
    backend.use_ideal()
    hams = Ham.load_qubit_hamiltonians()
    rng = np.random.default_rng(51)
    cal = N.DeviceCalibration()

    # -- search once -------------------------------------------------------
    ref = hams[REFERENCE_INDEX]
    est = vqe.Estimator(ref)
    prob = S.SearchProblem(estimator=est, calibration=cal, restarts=3,
                           maxiter=150)
    # the accuracy-constrained reward: a feasible circuit always outranks an
    # infeasible one, and feasible circuits are then ranked by hardware cost
    best, _, _ = S.reinforce(prob, rng, episodes=SEARCH_EPISODES,
                             fitness=S.constrained_fitness)
    if best.error > TARGET:      # escalate the budget rather than accept a miss
        more, _, _ = S.reinforce(prob, rng, episodes=SEARCH_EPISODES_ESCALATED,
                                 fitness=S.constrained_fitness)
        if S.constrained_fitness(more, prob) < S.constrained_fitness(best, prob):
            best = more
    search_cost = prob.stats["energy_evals"]
    found = best.circuit
    print(f"search at R={ref.bond_length:.2f}: error {best.error:.2e}, "
          f"{found.cnot_count} CNOTs, depth {found.depth}, "
          f"{search_cost} energy evaluations")

    # -- carry it along the curve -----------------------------------------
    disc_cost, disc_ok, disc_records = transfer(found, hams, rng)
    print(f"transfer: {disc_ok}/{len(hams)} geometries at chemical accuracy, "
          f"{disc_cost} energy evaluations")

    # -- hand-designed baseline -------------------------------------------
    hea = C.hardware_efficient(4, 1)
    base_cost, base_ok, base_records = 0, 0, []
    for ham in hams:
        e = vqe.Estimator(ham)
        r = e.minimise(hea, rng, restarts=BASELINE_RESTARTS, maxiter=200)
        base_cost += e.n_calls
        base_ok += int(r.error <= TARGET)
        base_records.append({"bond_length": ham.bond_length,
                             "error_Ha": r.error,
                             "success": bool(r.error <= TARGET),
                             "energy_evals": e.n_calls})
    print(f"baseline HEA: {base_ok}/{len(hams)} at chemical accuracy, "
          f"{base_cost} energy evaluations")

    per_geometry_cost = search_cost * len(hams)
    per_geom_transfer = disc_cost / len(hams)
    per_geom_base = base_cost / len(hams)
    if per_geom_base > per_geom_transfer:
        crossover = search_cost / (per_geom_base - per_geom_transfer)
    else:
        crossover = float("inf")

    summary = {
        "n_geometries": len(hams),
        "reference_bond_length": ref.bond_length,
        "search_energy_evals": search_cost,
        "discovered_cnots": found.cnot_count,
        "discovered_depth": found.depth,
        "discovered_blocks": S.genome_names(best.genome, prob.pool),
        "transfer_energy_evals": disc_cost,
        "transfer_total_with_search": disc_cost + search_cost,
        "transfer_successes": disc_ok,
        "baseline_energy_evals": base_cost,
        "baseline_successes": base_ok,
        "per_geometry_search_cost": per_geometry_cost,
        "crossover_geometries": crossover,
    }
    for k, v in summary.items():
        print(f"{k}: {v}")
    save("stage5_curve.json", {"summary": summary,
                               "transfer": disc_records,
                               "baseline": base_records,
                               "circuit": found.to_list()})


if __name__ == "__main__":
    with Timer() as t:
        main()
    print(f"elapsed {t.seconds:.1f}s")
