"""Experiment 8 -- making the noise awareness bite: a heterogeneous device.

Measured problem (exp4).  Switching the Lambda penalty on changed the median
noisy error only from 0.0425 Ha to 0.0419 Ha.  The reason is structural, not a
bug: on a 4-qubit line with one uniform two-qubit error rate every accurate
circuit already uses three CNOTs and they all have nearly the same Lambda, so
the penalty has nothing to choose between.  The most any penalty can ever buy
is |Lambda_1 - Lambda_2| * |m - E| (machine-checked in
RequestProject/Audit/Redesign.lean, `depolarizing_bias_gap`), which is tiny
when the Lambdas agree.

Structural change under test.  Two things change together.

  * The *device* is heterogeneous: a 4-qubit ring (couplings 0-1, 1-2, 2-3,
    0-3) with one bad link 1-2 (p2 = 0.10), one good link 0-3 (p2 = 0.002) and
    two ordinary links (p2 = 0.02).  This is what a calibration snapshot of a
    real chip looks like; a uniform error rate is not.
  * The pipeline gains a *layout* stage.  A discovered architecture is a
    logical object: which physical qubit plays which role is free, and on a
    heterogeneous chip that choice moves two-qubit gates between links whose
    error rates differ by a factor of 50.  Part A searches all 24 relabelings
    of the four qubits and picks the one maximising Lambda(G) from the
    calibration data.  It costs no quantum time at all -- the ideal energy is
    invariant under the relabeling, which the script asserts numerically.

Part A (the layout stage) is a paired comparison: the *same* circuit with its
default layout and with the Lambda-optimal layout, both evaluated on the full
density-matrix simulator of the true device.

Part B asks whether putting the same calibration data inside the search reward
is enough on its own.  Three arms at an identical budget of 200 circuit
evaluations: the hand-designed one-layer hardware-efficient ansatz on the line
(`hea-line`), the redesigned single learner of exp9 with a device-agnostic cost
(`agnostic`: minimise CNOTs and depth once feasible) and the same learner with
the device-calibrated cost (`aware`: minimise 1 - Lambda(G) once feasible).

Run:  OMP_NUM_THREADS=1 python3 experiments/exp8_device_aware.py
"""

import itertools
import json
import math
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from neurovqe.ansatz import LINEAR_COUPLING, hardware_efficient
from neurovqe.core import (Circuit, Gate, NoiseModel, energy, energy_noisy,
                           hamiltonian_matrix, hf_state, load_h2,
                           survival_factor)
from neurovqe.search import (CHEM_ACC, Problem, build_pool, constrained_fitness,
                             optimise, reinforce)

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
BONDS = [0.7, 1.2, 2.0, 2.5]
SEEDS = list(range(10))
BUDGET = 200              # circuit evaluations per learner run
LAM_WEIGHT = 1.0          # weight of 1 - Lambda(G) for the device-aware learner
COST_WEIGHT = 1e-2        # weight of CNOTs + 0.1*depth for the agnostic learner

RING_COUPLING = [(0, 1), (1, 2), (2, 3), (0, 3)]
BAD_LINK = (1, 2)
GOOD_LINK = (0, 3)
P2_MAP = {(0, 1): 0.02, (1, 2): 0.10, (2, 3): 0.02, (0, 3): 0.002}


def device() -> NoiseModel:
    """The true device: the usual one-qubit noise and coherence times, with
    per-link two-qubit error rates."""
    return NoiseModel(p2_map=dict(P2_MAP))


def link_counts(circ) -> dict:
    out = {}
    for g in circ.gates:
        if g.is_two_qubit:
            k = tuple(sorted(g.qubits))
            out[k] = out.get(k, 0) + 1
    return out


# --------------------------------------------------------------------------
# Layout: relabelling the physical qubits
# --------------------------------------------------------------------------

def permute_circuit(circ, perm):
    return Circuit(circ.n_qubits,
                   [Gate(g.kind, tuple(perm[q] for q in g.qubits))
                    for g in circ.gates])


def permute_hamiltonian(geom, perm):
    terms = [[[[perm[q], p] for q, p in term], c] for term, c in geom["terms"]]
    return hamiltonian_matrix({"n_qubits": geom["n_qubits"], "terms": terms})


def permute_hf(n_qubits, n_electrons, perm):
    idx = 0
    for q in range(n_electrons):
        idx |= 1 << (n_qubits - 1 - perm[q])
    v = np.zeros(2 ** n_qubits, dtype=complex)
    v[idx] = 1.0
    return v


def layout_report(circ, params, geom, nm, perm):
    """Evaluate a circuit under the qubit relabelling `perm` on the true device."""
    pc = permute_circuit(circ, perm)
    H = permute_hamiltonian(geom, perm)
    init = permute_hf(4, 2, perm)
    counts = link_counts(pc)
    e_ideal = energy(pc, params, H, init)
    e_noisy = energy_noisy(pc, params, H, nm, init)
    return {"layout": list(perm), "cnots": pc.cnot_count, "depth": pc.depth,
            "bad_link_uses": counts.get(BAD_LINK, 0),
            "good_link_uses": counts.get(GOOD_LINK, 0),
            "lambda_true": survival_factor(pc, nm),
            "ideal_error_Ha": float(e_ideal - geom["fci_energy"]),
            "noisy_error_Ha": float(e_noisy - geom["fci_energy"])}


def best_layout(circ, nm):
    """The relabelling maximising Lambda(G) from calibration data alone."""
    best, best_lam = None, -1.0
    for perm in itertools.permutations(range(4)):
        lam = survival_factor(permute_circuit(circ, perm), nm)
        if lam > best_lam:
            best, best_lam = perm, lam
    return best


def sign_test(wins: int, losses: int) -> float:
    """Two-sided sign test p-value on the non-tied pairs."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return float(min(1.0, 2 * tail))


# --------------------------------------------------------------------------
# One run: search (or fixed ansatz), then default vs Lambda-optimal layout
# --------------------------------------------------------------------------

def run_one(args):
    r, seed, arm = args
    geom = next(g for g in load_h2() if abs(g["bond_length"] - r) < 1e-9)
    H = hamiltonian_matrix(geom)
    nm = device()
    init = hf_state(4, 2)
    rng = np.random.default_rng(2000 + seed)

    if arm == "hea-line":
        circ = hardware_efficient(4, 1, LINEAR_COUPLING)
        ev = optimise(circ, H, geom["fci_energy"], init, rng, restarts=30)
        params, circ_found = ev.params, circ
    else:
        aware = (arm == "aware")
        prob = Problem(ham=H, e_ref=geom["fci_energy"], init=init,
                       pool=build_pool(4, RING_COUPLING),
                       noise=nm if aware else None,
                       lam_weight=LAM_WEIGHT if aware else 0.0,
                       feasible_cost_weight=1e-3 if aware else COST_WEIGHT)
        ev, _, _ = reinforce(prob, rng, episodes=BUDGET,
                             fitness=constrained_fitness)
        params, circ_found = ev.params, ev.circuit

    identity = layout_report(circ_found, params, geom, nm, (0, 1, 2, 3))
    perm = best_layout(circ_found, nm)
    optimal = layout_report(circ_found, params, geom, nm, perm)
    # The relabelling is exact: the ideal energy must not move.
    assert abs(identity["ideal_error_Ha"] - optimal["ideal_error_Ha"]) < 1e-9

    return {"bond_length": r, "seed": seed, "arm": arm,
            "ideal_error_Ha": ev.error,
            "ideal_success": bool(ev.error <= CHEM_ACC),
            "default_layout": identity, "optimal_layout": optimal}


def summarise(rows, arm):
    sub = [x for x in rows if x["arm"] == arm]
    d = [x["default_layout"] for x in sub]
    o = [x["optimal_layout"] for x in sub]
    wins = sum(b["noisy_error_Ha"] < a["noisy_error_Ha"] - 1e-12
               for a, b in zip(d, o))
    losses = sum(b["noisy_error_Ha"] > a["noisy_error_Ha"] + 1e-12
                 for a, b in zip(d, o))
    return {"arm": arm, "runs": len(sub),
            "ideal_successes": sum(x["ideal_success"] for x in sub),
            "median_cnots": float(np.median([x["cnots"] for x in d])),
            "default_bad_link_runs": int(sum(x["bad_link_uses"] > 0 for x in d)),
            "optimal_bad_link_runs": int(sum(x["bad_link_uses"] > 0 for x in o)),
            "median_lambda_default": float(np.median([x["lambda_true"] for x in d])),
            "median_lambda_optimal": float(np.median([x["lambda_true"] for x in o])),
            "median_noisy_error_default_Ha":
                float(np.median([x["noisy_error_Ha"] for x in d])),
            "median_noisy_error_optimal_Ha":
                float(np.median([x["noisy_error_Ha"] for x in o])),
            "mean_noisy_error_default_Ha":
                float(np.mean([x["noisy_error_Ha"] for x in d])),
            "mean_noisy_error_optimal_Ha":
                float(np.mean([x["noisy_error_Ha"] for x in o])),
            "layout_wins": wins, "layout_losses": losses,
            "layout_sign_test_p": sign_test(wins, losses)}


def main():
    arms = ["hea-line", "agnostic", "aware"]
    jobs = list(itertools.product(BONDS, SEEDS, arms))
    with Pool(8) as pool:
        rows = pool.map(run_one, jobs, chunksize=2)

    allsum = summarise(rows, "hea-line")
    every = {"arm": "all-arms-pooled", "runs": len(rows)}
    d = [x["default_layout"] for x in rows]
    o = [x["optimal_layout"] for x in rows]
    wins = sum(b["noisy_error_Ha"] < a["noisy_error_Ha"] - 1e-12
               for a, b in zip(d, o))
    losses = sum(b["noisy_error_Ha"] > a["noisy_error_Ha"] + 1e-12
                 for a, b in zip(d, o))
    every.update({
        "median_noisy_error_default_Ha":
            float(np.median([x["noisy_error_Ha"] for x in d])),
        "median_noisy_error_optimal_Ha":
            float(np.median([x["noisy_error_Ha"] for x in o])),
        "default_bad_link_runs": int(sum(x["bad_link_uses"] > 0 for x in d)),
        "optimal_bad_link_runs": int(sum(x["bad_link_uses"] > 0 for x in o)),
        "layout_wins": wins, "layout_losses": losses,
        "layout_sign_test_p": sign_test(wins, losses)})

    out = {"device": {"p2_map": {str(k): v for k, v in P2_MAP.items()},
                      "bad_link": list(BAD_LINK), "good_link": list(GOOD_LINK),
                      "coupling": [list(c) for c in RING_COUPLING],
                      "p1": NoiseModel().p1},
           "protocol": {"bonds": BONDS, "seeds": len(SEEDS), "budget": BUDGET,
                        "lam_weight": LAM_WEIGHT, "cost_weight": COST_WEIGHT,
                        "target_Ha": CHEM_ACC},
           "summary": [summarise(rows, a) for a in arms] + [every],
           "runs": rows}
    del allsum
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "exp8_device_aware.json"), "w") as fh:
        json.dump(out, fh, indent=1)

    for s in out["summary"]:
        print(f"{s['arm']:16s} default {s['median_noisy_error_default_Ha']:.4f} Ha "
              f"-> layout-optimised {s['median_noisy_error_optimal_Ha']:.4f} Ha  "
              f"(wins {s['layout_wins']}, losses {s['layout_losses']}, "
              f"p = {s['layout_sign_test_p']:.2g})")


if __name__ == "__main__":
    main()
