"""Stage 1 -- the gradient rule and the limits of its exactness.

The framework trains its circuits with the parameter-shift rule, whose exactness
is a statement about a *parameter-independent* channel: if the noise acting
around a Pauli rotation does not itself depend on the angle, the expectation
value is a shifted sinusoid in that angle and the shifted difference is the
exact derivative.  Two things are measured here on CUDA-Q.

G1  Under the calibrated device model (a parameter-independent channel) the
    parameter-shift gradient agrees with a high-accuracy central difference,
    both noiselessly and on the ``density-matrix-cpu`` target.
G2  Under an angle-dependent calibration error -- the depolarizing strength of a
    rotation growing with |sin(theta/2)| -- the rule acquires a bias, which is
    measured.  This is the situation the theorem excludes, and the measurement
    shows the size of what is excluded.
G3  The sinusoidal form itself: the energy along a single angle is fitted by
    ``a cos(theta) + b sin(theta) + c`` and the residual reported.

Run:  python3 cudaq_stack/stage1_gradients.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _common import Timer, banner, save                          # noqa: E402
from neurovqe_cudaq import backend, circuits as C, noise as N     # noqa: E402
from neurovqe_cudaq import hamiltonian as Ham, vqe                # noqa: E402


def richardson_derivative(f, x, i, h=1e-3):
    """Central difference with one Richardson extrapolation step."""
    def shift(d):
        y = np.array(x, dtype=float)
        y[i] += d
        return f(y)
    d1 = (shift(h) - shift(-h)) / (2 * h)
    d2 = (shift(h / 2) - shift(-h / 2)) / h
    return (4 * d2 - d1) / 3


def main():
    rng = np.random.default_rng(11)
    out = {}
    banner("Stage 1 -- parameter-shift rule on CUDA-Q")

    ham = Ham.load_qubit_hamiltonians()[8]          # 1.20 A
    circ = C.hardware_efficient(4, 1)
    params = rng.uniform(-np.pi, np.pi, circ.n_params)
    cal = N.DeviceCalibration()

    # G1a -- noiseless -----------------------------------------------------
    backend.use_ideal()
    est = vqe.Estimator(ham)
    shift = est.gradient(circ, params)
    exact = np.array([richardson_derivative(lambda p: est.energy(circ, p),
                                            params, i)
                      for i in range(circ.n_params)])
    out["G1_ideal_max_deviation_Ha"] = float(np.abs(shift - exact).max())

    # G1b -- parameter-independent device noise ---------------------------
    backend.use_noisy()
    est_n = vqe.Estimator(ham, noise_model=N.build_noise_model(cal),
                          method="density")
    shift_n = est_n.gradient(circ, params)
    exact_n = np.array([richardson_derivative(lambda p: est_n.energy(circ, p),
                                              params, i)
                        for i in range(circ.n_params)])
    out["G1_noisy_max_deviation_Ha"] = float(np.abs(shift_n - exact_n).max())

    # G2 -- angle-dependent calibration error ------------------------------
    cal_dep = N.DeviceCalibration(angle_dependent=True)
    est_d = vqe.Estimator(ham, noise_model=N.build_noise_model(cal_dep),
                          method="density")
    shift_d = est_d.gradient(circ, params)
    exact_d = np.array([richardson_derivative(lambda p: est_d.energy(circ, p),
                                              params, i)
                        for i in range(circ.n_params)])
    out["G2_angle_dependent_max_bias_Ha"] = float(np.abs(shift_d - exact_d).max())
    out["G2_angle_dependent_mean_bias_Ha"] = float(np.abs(shift_d - exact_d).mean())

    # G3 -- sinusoidal form ------------------------------------------------
    backend.use_ideal()
    grid = np.linspace(-np.pi, np.pi, 121)
    residuals = []
    for i in range(min(circ.n_params, 6)):
        vals = []
        for t in grid:
            p = np.array(params, dtype=float)
            p[i] = t
            vals.append(est.energy(circ, p))
        A = np.column_stack([np.cos(grid), np.sin(grid), np.ones_like(grid)])
        coef, *_ = np.linalg.lstsq(A, np.array(vals), rcond=None)
        residuals.append(float(np.abs(A @ coef - np.array(vals)).max()))
    out["G3_max_sinusoid_residual_Ha"] = max(residuals)
    out["G3_n_angles_fitted"] = len(residuals)

    out["circuit"] = {"cnots": circ.cnot_count, "depth": circ.depth,
                      "n_params": circ.n_params}
    for k, v in out.items():
        print(f"{k}: {v}")
    save("stage1_gradients.json", out)


if __name__ == "__main__":
    with Timer() as t:
        main()
    print(f"elapsed {t.seconds:.1f}s")
