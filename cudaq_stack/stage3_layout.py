"""Stage 4 of the framework -- calibration-driven layout, on CUDA-Q.

A chip whose links differ in quality makes the placement of a circuit matter.
The layout stage is free: a relabelling of the register is a permutation, so the
ideal energy is unchanged and no gate is added; only which physical links carry
the two-qubit gates changes.

The comparison is paired -- the same circuit, the same angles, the same device
-- between the identity layout and the layout chosen by maximising the survival
factor under the published calibration.  Reported: the noisy energy error under
each layout, how many two-qubit gates land on the bad link, and the number of
paired wins.  The noisy energies come from the CUDA-Q ``density-matrix-cpu``
target with the calibrated noise model.

Run:  python3 cudaq_stack/stage3_layout.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _common import Timer, banner, save                          # noqa: E402
from neurovqe_cudaq import backend, circuits as C, layout as L    # noqa: E402
from neurovqe_cudaq import hamiltonian as Ham, noise as N         # noqa: E402
from neurovqe_cudaq import search as S, vqe                       # noqa: E402

N_CIRCUITS = 30
GEOMETRY_INDICES = (2, 8, 16, 22)
#: the device is a four-qubit ring; the discovered circuits use a line, so a
#: layout has a choice of which three of the four links to occupy
DEVICE_COUPLING = ((0, 1), (1, 2), (2, 3), (3, 0))
BAD_LINK = (1, 2)


def random_architecture(rng, pool, max_blocks=5):
    k = int(rng.integers(2, max_blocks + 1))
    genome = [int(rng.integers(len(pool))) for _ in range(k)]
    return genome, S.genome_to_circuit(genome, pool, 4)


def main():
    banner("Stage 3 -- calibration-driven layout on a heterogeneous chip")
    rng = np.random.default_rng(31)
    cal = N.heterogeneous_calibration(bad_link=BAD_LINK,
                                      coupling=DEVICE_COUPLING)
    noise_model = N.build_noise_model(cal)
    pool = S.build_pool(4)
    hams = Ham.load_qubit_hamiltonians()

    records = []
    for gi in GEOMETRY_INDICES:
        ham = hams[gi]
        backend.use_ideal()
        est_ideal = vqe.Estimator(ham)
        backend.use_noisy()
        est_noisy = vqe.Estimator(ham, noise_model=noise_model, method="density")

        placed = 0
        while placed < N_CIRCUITS:
            genome, circ = random_architecture(rng, pool)
            if circ.n_params == 0 or circ.cnot_count == 0:
                continue
            placed += 1
            backend.use_ideal()
            opt = est_ideal.minimise(circ, rng, restarts=2, maxiter=100)
            perm, lam_best = L.best_layout(circ, cal)
            identity = tuple(range(4))
            lam_id = N.survival_factor(circ, cal)

            backend.use_noisy()
            rec = {"bond_length": ham.bond_length, "cnots": circ.cnot_count,
                   "depth": circ.depth, "ideal_error_Ha": opt.error,
                   "permutation": list(perm),
                   "lambda_identity": lam_id, "lambda_best": lam_best}
            for tag, p in (("identity", identity), ("chosen", perm)):
                mapped = circ.relabel(p)
                terms = L.relabel_hamiltonian_terms(ham.terms, p)
                mapped_ham = Ham.QubitHamiltonian(
                    ham.bond_length, ham.n_qubits, ham.n_electrons, terms,
                    ham.hf_energy, ham.fci_energy)
                occupation = [int(p[q]) for q in est_noisy.occupation]
                est = vqe.Estimator(mapped_ham, noise_model=noise_model,
                                    method="density")
                est.occupation = occupation
                e = est.energy(mapped, opt.params)
                rec[f"{tag}_noisy_error_Ha"] = e - ham.fci_energy
                rec[f"{tag}_bad_link_gates"] = L.bad_link_usage(mapped, cal)
                # the relabelling must leave the ideal energy untouched
                backend.use_ideal()
                est_map = vqe.Estimator(mapped_ham)
                est_map.occupation = occupation
                rec[f"{tag}_ideal_shift_Ha"] = abs(
                    est_map.energy(mapped, opt.params) - opt.energy)
                backend.use_noisy()
            records.append(rec)

    id_err = np.array([abs(r["identity_noisy_error_Ha"]) for r in records])
    ch_err = np.array([abs(r["chosen_noisy_error_Ha"]) for r in records])
    wins = int(np.sum(ch_err < id_err - 1e-12))
    losses = int(np.sum(ch_err > id_err + 1e-12))
    summary = {
        "n_circuits": len(records),
        "median_identity_error_Ha": float(np.median(id_err)),
        "median_chosen_error_Ha": float(np.median(ch_err)),
        "mean_identity_error_Ha": float(np.mean(id_err)),
        "mean_chosen_error_Ha": float(np.mean(ch_err)),
        "bad_link_gates_identity": int(sum(r["identity_bad_link_gates"]
                                           for r in records)),
        "bad_link_gates_chosen": int(sum(r["chosen_bad_link_gates"]
                                         for r in records)),
        "paired_wins": wins, "paired_losses": losses,
        "ties": len(records) - wins - losses,
        "median_ideal_error_Ha": float(
            np.median([r["ideal_error_Ha"] for r in records])),
        "max_ideal_energy_shift_from_layout_Ha": float(
            max(max(r["identity_ideal_shift_Ha"], r["chosen_ideal_shift_Ha"])
                for r in records)),
    }
    for k, v in summary.items():
        print(f"{k}: {v}")
    save("stage3_layout.json", {"calibration": cal.as_dict(),
                                "bad_link": list(BAD_LINK),
                                "records": records, "summary": summary})


if __name__ == "__main__":
    with Timer() as t:
        main()
    print(f"elapsed {t.seconds:.1f}s")
