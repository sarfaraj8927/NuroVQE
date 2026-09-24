"""Experiment 3 -- bond-length sweep and architecture transfer.

Part A: run NeuroVQE independently at all 27 geometries (0.40-3.00 A), 5 seeds
each, and report raw success counts k/5, the error and the gate cost of the
best circuit found.  This is the geometry-dependence claim of the proposal,
measured rather than asserted.

Part B: transfer.  Take the cheapest successful architecture discovered at
r = 0.70 A, keep the *architecture* fixed, re-optimise only the parameters at
every other geometry, and report the resulting error curve.  A method that only
works because each geometry gets its own architecture is much less useful than
one whose discovered architecture transfers.  The re-optimisation is run with
5 and with 50 random restarts, which separates "the architecture cannot
represent this ground state" from "the optimiser did not find the basin".

Run:  OMP_NUM_THREADS=1 python3 experiments/exp3_sweep.py
"""

import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from neurovqe.core import hamiltonian_matrix, hf_state, load_h2
from neurovqe.search import (CHEM_ACC, Problem, genome_names, genome_to_circuit,
                             neurovqe, optimise)

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
SEEDS = list(range(5))


def run_one(args):
    r, seed = args
    geom = next(g for g in load_h2() if abs(g["bond_length"] - r) < 1e-9)
    prob = Problem(ham=hamiltonian_matrix(geom), e_ref=geom["fci_energy"],
                   init=hf_state(4, 2))
    ev, _, _, n = neurovqe(prob, np.random.default_rng(seed), pop_size=12,
                           generations=7, episodes=36)
    return {"bond_length": r, "seed": seed, "error_Ha": ev.error,
            "success": bool(ev.error <= CHEM_ACC),
            "cnots": ev.circuit.cnot_count, "depth": ev.circuit.depth,
            "genome": ev.genome, "blocks": genome_names(ev.genome, prob.pool)}


def main():
    geoms = load_h2()
    jobs = [(g["bond_length"], s) for g in geoms for s in SEEDS]
    with Pool(8) as pool:
        rows = pool.map(run_one, jobs, chunksize=2)

    # Part B: transfer of the architecture found at 0.70 A
    ref_rows = [x for x in rows if abs(x["bond_length"] - 0.70) < 1e-9
                and x["success"]]
    ref = min(ref_rows, key=lambda x: (x["cnots"], x["error_Ha"]))
    prob0 = Problem(ham=hamiltonian_matrix(geoms[0]), e_ref=0.0,
                    init=hf_state(4, 2))
    circ = genome_to_circuit(ref["genome"], prob0.pool)
    transfer = []
    for g in geoms:
        H = hamiltonian_matrix(g)
        row = {"bond_length": g["bond_length"]}
        for restarts in (5, 50):
            ev = optimise(circ, H, g["fci_energy"], hf_state(4, 2),
                          np.random.default_rng(0), restarts=restarts,
                          maxiter=400)
            row[f"error_Ha_{restarts}_restarts"] = ev.error
            row[f"success_{restarts}_restarts"] = bool(ev.error <= CHEM_ACC)
        transfer.append(row)

    out = {"per_geometry_runs": rows,
           "transfer_reference": {"bond_length": ref["bond_length"],
                                  "blocks": ref["blocks"],
                                  "cnots": ref["cnots"], "depth": ref["depth"]},
           "transfer": transfer}
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "exp3_sweep.json"), "w") as fh:
        json.dump(out, fh, indent=1)

    print("r(A)  k/5  best error (Ha)  CNOTs   transfer err (5 restarts)  "
          "transfer err (50 restarts)")
    for g in geoms:
        r = g["bond_length"]
        sub = [x for x in rows if abs(x["bond_length"] - r) < 1e-9]
        k = sum(x["success"] for x in sub)
        best = min(sub, key=lambda x: x["error_Ha"])
        t = next(x for x in transfer if abs(x["bond_length"] - r) < 1e-9)
        print(f"{r:4.2f}  {k}/5  {best['error_Ha']:.2e}  {best['cnots']:5d}"
              f"   {t['error_Ha_5_restarts']:.2e}"
              f"   {t['error_Ha_50_restarts']:.2e}")


if __name__ == "__main__":
    main()
