"""Stage 4 -- what the device costs: survival factor, bias, shots, expressibility.

N1  The survival factor Lambda(G) against the fidelity of the noisy state
    produced by the CUDA-Q density-matrix target: correlation, and how often
    Lambda is a lower bound on that fidelity (it is the surrogate the search
    uses in place of a density-matrix simulation, and it is only worth using if
    it tracks the truth and never flatters a circuit).
N2  The noise bias of a discovered 3-CNOT circuit against UCCSD on the same
    Hamiltonian, on the same device model.
N3  The measurement cost: the shots per Pauli term needed for a 1.6 mHa
    standard error, and the standard error actually observed at that budget
    through ``cudaq.observe(..., shots_count=...)``.
N4  Expressibility of three circuits of increasing depth, as the KL divergence
    from the Haar fidelity distribution; and a check that the closed form of the
    Haar bin probability matches a Monte-Carlo estimate.

Run:  python3 cudaq_stack/stage4_noise_shots.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _common import Timer, banner, save                             # noqa: E402
from neurovqe_cudaq import backend, circuits as C                    # noqa: E402
from neurovqe_cudaq import expressibility as X                       # noqa: E402
from neurovqe_cudaq import hamiltonian as Ham, noise as N            # noqa: E402
from neurovqe_cudaq import search as S, vqe                          # noqa: E402
from neurovqe_cudaq.backend import cudaq                             # noqa: E402

N_CIRCUITS = 40
EPSILON = 1.6e-3


def discovered_circuit():
    """A short, device-respecting ansatz of the kind the search returns."""
    return C.Circuit(4, [C.Gate("ry", (0,)), C.Gate("ry", (1,)),
                         C.Gate("ry", (2,)), C.Gate("ry", (3,)),
                         C.Gate("cx", (0, 1)), C.Gate("cx", (1, 2)),
                         C.Gate("cx", (2, 3)), C.Gate("ry", (3,))])


def main():
    banner("Stage 4 -- noise, measurement cost and expressibility")
    rng = np.random.default_rng(41)
    ham = Ham.load_qubit_hamiltonians()[8]
    cal = N.DeviceCalibration()
    noise_model = N.build_noise_model(cal)
    pool = S.build_pool(4)
    out = {}

    # N1 -------------------------------------------------------------------
    backend.use_ideal()
    est_ideal = vqe.Estimator(ham, method="density")
    backend.use_noisy()
    est_noisy = vqe.Estimator(ham, noise_model=noise_model, method="density")
    lams, fids = [], []
    for _ in range(N_CIRCUITS):
        k = int(rng.integers(2, 6))
        genome = [int(rng.integers(len(pool))) for _ in range(k)]
        circ = S.genome_to_circuit(genome, pool, 4)
        params = rng.uniform(-np.pi, np.pi, circ.n_params)
        backend.use_ideal()
        psi = est_ideal.density_matrix(circ, params)
        backend.use_noisy()
        fids.append(est_noisy.fidelity_with_ideal(circ, params, psi))
        lams.append(N.survival_factor(circ, cal))
    lams, fids = np.array(lams), np.array(fids)
    out["N1_pearson_lambda_fidelity"] = float(np.corrcoef(lams, fids)[0, 1])
    out["N1_lower_bound_holds"] = int(np.sum(lams <= fids + 1e-12))
    out["N1_n_circuits"] = int(len(lams))
    out["N1_mean_lambda"] = float(lams.mean())
    out["N1_mean_fidelity"] = float(fids.mean())

    # N2 -------------------------------------------------------------------
    backend.use_ideal()
    est = vqe.Estimator(ham)
    short = discovered_circuit()
    opt_short = est.minimise(short, rng, restarts=6, maxiter=200)
    ucc, signs = C.uccsd_h2()
    grid = np.linspace(-np.pi, np.pi, 401)
    t_best = min(grid, key=lambda t: est.energy(ucc, signs * t))
    backend.use_noisy()
    est_n = vqe.Estimator(ham, noise_model=noise_model, method="density")
    out["N2"] = {
        "short_cnots": short.cnot_count,
        "short_ideal_error_Ha": opt_short.error,
        "short_noisy_bias_Ha": est_n.energy(short, opt_short.params)
        - est.energy(short, opt_short.params),
        "short_lambda": N.survival_factor(short, cal),
        "uccsd_cnots": ucc.cnot_count,
        "uccsd_noisy_bias_Ha": est_n.energy(ucc, signs * t_best)
        - est.energy(ucc, signs * t_best),
        "uccsd_lambda": N.survival_factor(ucc, cal),
    }

    # N3 -------------------------------------------------------------------
    backend.use_ideal()
    shots = vqe.shots_for_precision(ham, EPSILON)
    out["N3_shots_per_term_for_1.6mHa"] = shots
    out["N3_l1_norm_Ha"] = float(sum(abs(c) for f, c in ham.terms if f))
    out["N3_n_terms"] = ham.n_terms
    exact = est.energy(short, opt_short.params)
    sampled = []
    est_shots = vqe.Estimator(ham, shots=shots)
    for _ in range(12):
        sampled.append(est_shots.energy(short, opt_short.params))
    sampled = np.array(sampled)
    out["N3_observed_std_Ha"] = float(sampled.std(ddof=1))
    out["N3_observed_bias_Ha"] = float(sampled.mean() - exact)
    out["N3_total_shots_per_energy"] = int(shots * ham.n_terms)

    # N4 -------------------------------------------------------------------
    circuits = {"1 layer HEA": C.hardware_efficient(4, 1),
                "2 layer HEA": C.hardware_efficient(4, 2),
                "3 layer HEA": C.hardware_efficient(4, 3),
                "discovered": short}
    expr = {}
    for name, circ in circuits.items():
        expr[name] = {"kl_divergence": X.expressibility(circ, rng, n_pairs=300),
                      "cnots": circ.cnot_count, "n_params": circ.n_params}
    out["N4_expressibility"] = expr
    edges = np.linspace(0.0, 1.0, 11)
    closed = X.haar_bin_probabilities(edges, 16)
    haar_samples = 1.0 - rng.random(200000) ** (1.0 / 15.0)
    mc, _ = np.histogram(haar_samples, bins=edges)
    out["N4_haar_bin_max_deviation"] = float(
        np.abs(closed - mc / mc.sum()).max())
    out["N4_haar_density_integral"] = float(closed.sum())

    for k, v in out.items():
        print(f"{k}: {v}")
    save("stage4_noise_shots.json", out)


if __name__ == "__main__":
    with Timer() as t:
        main()
    print(f"elapsed {t.seconds:.1f}s")
