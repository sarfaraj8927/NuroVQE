"""Experiment 0 -- validation of the simulator itself.

Nothing downstream is meaningful unless the simulator is right, so this script
checks it against independent references:

V1  Jordan-Wigner Hamiltonian: <HF|H|HF> equals the PySCF RHF energy, and the
    smallest eigenvalue equals the PySCF FCI energy, at every geometry.
V2  UCCSD (single double excitation, exact Trotter) reaches FCI at every
    geometry -- i.e. the reference ansatz is correct and the H2 ground state
    lies in its reachable set.
V3  The density-matrix simulator with all error rates set to zero reproduces
    the statevector simulator exactly, and noisy evolution is trace-preserving.
V4  The survival factor Lambda(G) lies in [0,1] and decreases with circuit size
    (the formally verified bound, checked numerically).
V5  Parameter-shift gradients agree with central finite differences.

Run:  python3 experiments/exp0_validation.py
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from neurovqe.ansatz import hardware_efficient, uccsd_h2
from neurovqe.core import (Circuit, Gate, NoiseModel, energy,
                           exact_ground_energy, finite_difference_gradient,
                           hamiltonian_matrix, hf_state, load_h2,
                           parameter_shift_gradient, run_density,
                           run_statevector, survival_factor)

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def main():
    geoms = load_h2()
    out = {}

    # V1 ------------------------------------------------------------------
    hf_dev, fci_dev = [], []
    for g in geoms:
        H = hamiltonian_matrix(g)
        psi = hf_state(4, 2)
        hf_dev.append(abs(float(np.real(np.vdot(psi, H @ psi))) - g["hf_energy"]))
        fci_dev.append(abs(exact_ground_energy(H) - g["fci_energy"]))
    out["V1_max_hf_deviation_Ha"] = max(hf_dev)
    out["V1_max_fci_deviation_Ha"] = max(fci_dev)

    # V2 ------------------------------------------------------------------
    circ, signs = uccsd_h2()
    init = hf_state(4, 2)
    ucc_err = []
    grid = np.linspace(-np.pi, np.pi, 4001)
    for g in geoms:
        H = hamiltonian_matrix(g)
        es = [energy(circ, signs * t, H, init) for t in grid]
        ucc_err.append(min(es) - g["fci_energy"])
    out["V2_uccsd_max_error_Ha"] = max(ucc_err)
    out["V2_uccsd_cnots"] = circ.cnot_count
    out["V2_uccsd_depth"] = circ.depth

    # V3 ------------------------------------------------------------------
    test = Circuit(4, [Gate("ry", (0,)), Gate("cx", (0, 1)), Gate("rz", (2,)),
                       Gate("cx", (1, 2)), Gate("h", (3,)), Gate("rx", (3,)),
                       Gate("cz", (2, 3))])
    p = [0.31, -1.2, 2.4]
    psi = run_statevector(test, p)
    rho_clean = run_density(test, p, NoiseModel(p1=0, p2=0, T1=1e18, T2=1e18))
    out["V3_max_dm_vs_statevector"] = float(
        np.abs(rho_clean - np.outer(psi, psi.conj())).max())
    rho_noisy = run_density(test, p, NoiseModel())
    out["V3_noisy_trace_deviation"] = float(abs(np.trace(rho_noisy).real - 1.0))
    out["V3_noisy_min_eigenvalue"] = float(np.linalg.eigvalsh(rho_noisy)[0])

    # V4 ------------------------------------------------------------------
    nm = NoiseModel()
    lams = [survival_factor(hardware_efficient(4, L), nm) for L in range(1, 9)]
    out["V4_lambda_values"] = lams
    out["V4_in_unit_interval"] = all(0.0 <= x <= 1.0 for x in lams)
    out["V4_monotone_decreasing"] = all(lams[i] > lams[i + 1]
                                        for i in range(len(lams) - 1))

    # V5 ------------------------------------------------------------------
    H = hamiltonian_matrix(geoms[3])
    hea = hardware_efficient(4, 2)
    rng = np.random.default_rng(0)
    th = rng.uniform(-np.pi, np.pi, hea.n_params)
    f = lambda x: energy(hea, x, H, init)
    gs_ps = parameter_shift_gradient(f, th)
    gs_fd = finite_difference_gradient(f, th)
    out["V5_max_grad_difference"] = float(np.abs(gs_ps - gs_fd).max())

    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "exp0_validation.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    for k, v in out.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
