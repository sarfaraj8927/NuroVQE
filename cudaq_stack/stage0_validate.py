"""Stage 0 -- validation of the CUDA-Q implementation itself.

Nothing downstream means anything unless the backend, the Hamiltonian and the
device model are right, so this script checks each of them against an
independent reference.

V1  ``cudaq.observe`` of the Jordan-Wigner Hamiltonian on the Hartree-Fock
    product state equals the PySCF RHF energy, and exact diagonalisation of the
    same operator equals the PySCF FCI energy, at all 27 geometries.
V2  UCCSD (one double excitation, exact Trotter) reaches FCI everywhere, so the
    reference ansatz is correct and the ground state is in its reachable set.
V3  The density-matrix target with all error rates set to zero reproduces the
    state-vector target, and the noisy state stays a state (unit trace,
    positive semi-definite).
V4  The CUDA-Q noise model reproduces the project's reference device model gate
    for gate, on random circuits.
V5  The survival factor lies in [0,1] and decreases when gates are appended.
V6  Parameter-shift gradients agree with central finite differences.

Run:  python3 cudaq_stack/stage0_validate.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "experiments"))

from _common import Timer, banner, save                          # noqa: E402
from neurovqe_cudaq import backend, circuits as C, noise as N     # noqa: E402
from neurovqe_cudaq import hamiltonian as Ham, vqe                # noqa: E402
from neurovqe_cudaq.backend import cudaq                          # noqa: E402


def random_circuit(rng, n_qubits=4, n_gates=8, coupling=((0, 1), (1, 2), (2, 3))):
    kinds = ["rx", "ry", "rz", "h", "x", "cx", "cz"]
    gates = []
    for _ in range(n_gates):
        k = kinds[int(rng.integers(len(kinds)))]
        if k in ("cx", "cz"):
            a, b = coupling[int(rng.integers(len(coupling)))]
            if rng.random() < 0.5:
                a, b = b, a
            gates.append(C.Gate(k, (a, b)))
        else:
            gates.append(C.Gate(k, (int(rng.integers(n_qubits)),)))
    return C.Circuit(n_qubits, gates)


def reference_available() -> bool:
    try:
        import neurovqe.core                                     # noqa: F401
        return True
    except Exception:
        return False


def main():
    rng = np.random.default_rng(20240919)
    out = {}
    banner("Stage 0 -- validating the CUDA-Q implementation")

    hams = Ham.load_qubit_hamiltonians()

    # V1 -------------------------------------------------------------------
    backend.use_ideal()
    hf_dev, fci_dev = [], []
    empty = C.Circuit(4, [])
    for h in hams:
        est = vqe.Estimator(h)
        hf_dev.append(abs(est.energy(empty, []) - h.hf_energy))
        fci_dev.append(abs(Ham.exact_ground_energy(h.terms, h.n_qubits)
                           - h.fci_energy))
    out["V1_max_hf_deviation_Ha"] = max(hf_dev)
    out["V1_max_fci_deviation_Ha"] = max(fci_dev)
    out["V1_n_geometries"] = len(hams)
    print(f"V1 HF {max(hf_dev):.3e}  FCI {max(fci_dev):.3e}")

    # V2 -------------------------------------------------------------------
    circ, signs = C.uccsd_h2()
    grid = np.linspace(-np.pi, np.pi, 1001)
    ucc_err = []
    for h in hams:
        est = vqe.Estimator(h)
        ucc_err.append(min(est.energy(circ, signs * t) for t in grid)
                       - h.fci_energy)
    out["V2_max_uccsd_error_Ha"] = max(ucc_err)
    out["V2_uccsd_cnots"] = circ.cnot_count
    out["V2_uccsd_depth"] = circ.depth
    print(f"V2 UCCSD max error {max(ucc_err):.3e} "
          f"({circ.cnot_count} CNOTs, depth {circ.depth})")

    # V3 -------------------------------------------------------------------
    zero_cal = N.DeviceCalibration(p1=0.0, p2=0.0, T1=1e30, T2=1e30)
    h = hams[8]
    dev, traces, min_eigs = [], [], []
    real_cal = N.DeviceCalibration()
    for _ in range(20):
        c = random_circuit(rng)
        params = rng.uniform(-np.pi, np.pi, c.n_params)
        backend.use_ideal()
        e_ideal = vqe.Estimator(h, method="density").energy(c, params)
        backend.use_noisy()
        e_zero = vqe.Estimator(h, noise_model=N.build_noise_model(zero_cal),
                               method="density").energy(c, params)
        dev.append(abs(e_ideal - e_zero))
        rho = vqe.Estimator(h, noise_model=N.build_noise_model(real_cal),
                            method="density").density_matrix(c, params)
        traces.append(abs(np.trace(rho).real - 1.0))
        min_eigs.append(float(np.linalg.eigvalsh(rho)[0]))
    out["V3_max_zero_noise_deviation_Ha"] = max(dev)
    out["V3_max_trace_deviation"] = max(traces)
    out["V3_min_eigenvalue"] = min(min_eigs)
    print(f"V3 zero-noise {max(dev):.3e}  trace {max(traces):.3e}  "
          f"min eig {min(min_eigs):.3e}")

    # V4 -------------------------------------------------------------------
    if reference_available():
        from neurovqe import core as ref
        ref_nm = ref.NoiseModel()
        nm = N.build_noise_model(real_cal)
        backend.use_noisy()
        est = vqe.Estimator(h, noise_model=nm, method="density")
        perm = [int(f"{i:04b}"[::-1], 2) for i in range(16)]   # endianness
        # the reference circuit must also contain the (noisy) state preparation
        prep = [ref.Gate("x", (q,)) for q in est.occupation]
        worst = 0.0
        for _ in range(15):
            c = random_circuit(rng)
            params = rng.uniform(-np.pi, np.pi, c.n_params)
            rho_cudaq = est.density_matrix(c, params)[np.ix_(perm, perm)]
            rc = ref.Circuit(4, prep + [ref.Gate(g.kind, g.qubits)
                                        for g in c.gates])
            rho_ref = ref.run_density(rc, params, ref_nm, None)
            worst = max(worst, float(np.abs(rho_cudaq - rho_ref).max()))
        out["V4_max_density_matrix_deviation"] = worst
        print(f"V4 device model vs reference {worst:.3e}")
    else:                                                     # pragma: no cover
        out["V4_max_density_matrix_deviation"] = None
        print("V4 skipped (reference simulator not importable)")

    # V5 -------------------------------------------------------------------
    lams, monotone = [], True
    for _ in range(50):
        c = random_circuit(rng, n_gates=int(rng.integers(1, 12)))
        lam = N.survival_factor(c, real_cal)
        lams.append(lam)
        bigger = C.Circuit(4, c.gates + [C.Gate("cx", (0, 1))])
        monotone &= N.survival_factor(bigger, real_cal) <= lam + 1e-15
    out["V5_lambda_min"] = min(lams)
    out["V5_lambda_max"] = max(lams)
    out["V5_monotone_in_gate_set"] = bool(monotone)
    print(f"V5 Lambda in [{min(lams):.4f}, {max(lams):.4f}], monotone {monotone}")

    # V6 -------------------------------------------------------------------
    backend.use_ideal()
    est = vqe.Estimator(h)
    worst = 0.0
    for _ in range(10):
        c = random_circuit(rng, n_gates=10)
        if c.n_params == 0:
            continue
        params = rng.uniform(-np.pi, np.pi, c.n_params)
        g1 = est.gradient(c, params)
        g2 = est.finite_difference(c, params)
        worst = max(worst, float(np.abs(g1 - g2).max()))
    out["V6_max_gradient_deviation_Ha"] = worst
    print(f"V6 parameter shift vs finite difference {worst:.3e}")

    save("stage0_validate.json", out)


if __name__ == "__main__":
    with Timer() as t:
        main()
    print(f"elapsed {t.seconds:.1f}s")
