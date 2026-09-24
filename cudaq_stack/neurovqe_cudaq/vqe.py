"""Energy evaluation and the inner variational loop, on CUDA-Q.

Everything that touches a quantum backend goes through :class:`Estimator`:

* :meth:`Estimator.energy` -- one ``cudaq.observe`` call (exact expectation
  value on a state-vector target, sampled when a shot budget is given, and on
  the density-matrix target when a noise model is attached);
* :meth:`Estimator.gradient` -- the exact parameter-shift gradient, whose
  ``2p`` circuits are dispatched with ``cudaq.observe_async`` so that they run
  concurrently over the virtual QPUs of an ``nvidia-mqpu`` target;
* :meth:`Estimator.minimise` -- L-BFGS-B over the angles with that gradient,
  with restarts and optional warm start.

Every backend call is counted, so the cost of a whole search is reported in
the same unit throughout: one *energy evaluation* is one observe call.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from scipy.optimize import minimize

from .backend import cudaq, num_qpus
from .circuits import Circuit, build_kernel
from .hamiltonian import (QubitHamiltonian, dense_matrix_register_order,
                          hf_occupation)

CHEM_ACC = 1.6e-3           # Hartree


@dataclass
class VQEResult:
    circuit: Circuit
    params: np.ndarray
    energy: float
    error: float
    n_energy_evals: int
    genome: list = field(default_factory=list)


class Estimator:
    """Expectation values of one Hamiltonian, on one CUDA-Q target."""

    def __init__(self, ham: QubitHamiltonian, noise_model=None,
                 shots: int | None = None, parallel: bool | None = None,
                 method: str = "observe"):
        if method not in ("observe", "density"):
            raise ValueError(method)
        self.method = method
        self.ham = ham
        self.spin_op = ham.spin_op
        self.occupation = hf_occupation(ham.n_electrons)
        self.noise_model = noise_model
        self.shots = shots
        self.n_calls = 0
        self.n_shots_used = 0
        self._nqpu = num_qpus()
        self.parallel = self._nqpu > 1 if parallel is None else parallel

    # -- observe -----------------------------------------------------------
    def _observe_kwargs(self) -> dict:
        kw = {}
        if self.shots is not None:
            kw["shots_count"] = int(self.shots)
        if self.noise_model is not None:
            kw["noise_model"] = self.noise_model
        return kw

    def energy(self, circ: Circuit, params: Sequence[float]) -> float:
        if self.method == "density":
            return self.energy_from_density_matrix(circ, params)
        kernel = build_kernel(circ, self.occupation)
        result = cudaq.observe(kernel, self.spin_op,
                               [float(x) for x in params],
                               **self._observe_kwargs())
        self.n_calls += 1
        if self.shots is not None:
            self.n_shots_used += int(self.shots) * self.ham.n_terms
        return float(result.expectation())

    # -- density-matrix path ----------------------------------------------
    def _ham_matrix(self) -> np.ndarray:
        if getattr(self, "_hm", None) is None:
            self._hm = dense_matrix_register_order(self.ham.terms,
                                                   self.ham.n_qubits)
        return self._hm

    def density_matrix(self, circ: Circuit, params: Sequence[float]) -> np.ndarray:
        """Noisy state of the circuit, on the ``density-matrix-cpu`` target.

        ``cudaq.observe`` appends its own basis-change gates before measuring,
        and the noise model applies to those too; that is the right model of a
        real measurement, but it means an observed energy carries a measurement
        contribution on top of the circuit's own error.  Going through the state
        isolates the circuit contribution, which is what the noise study and the
        cross-check against the reference model need.
        """
        kernel = build_kernel(circ, self.occupation)
        if self.noise_model is None:
            state = cudaq.get_state(kernel, [float(x) for x in params])
        else:
            cudaq.set_noise(self.noise_model)
            try:
                state = cudaq.get_state(kernel, [float(x) for x in params])
            finally:
                cudaq.unset_noise()
        self.n_calls += 1
        return np.array(state)

    def energy_from_density_matrix(self, circ: Circuit,
                                   params: Sequence[float]) -> float:
        rho = self.density_matrix(circ, params)
        if rho.ndim == 1:                     # noiseless target: a state vector
            return float(np.real(np.vdot(rho, self._ham_matrix() @ rho)))
        return float(np.real(np.trace(rho @ self._ham_matrix())))

    def fidelity_with_ideal(self, circ: Circuit, params: Sequence[float],
                            ideal_state: np.ndarray) -> float:
        """``<psi|rho|psi>`` for the pure ideal state ``psi``."""
        rho = self.density_matrix(circ, params)
        if rho.ndim == 1:
            return float(abs(np.vdot(ideal_state, rho)) ** 2)
        return float(np.real(np.vdot(ideal_state, rho @ ideal_state)))

    def energies(self, circ: Circuit, param_sets) -> list:
        """Expectation values for several angle vectors of the same circuit.

        Dispatched asynchronously so that a multi-QPU target executes them at
        the same time; on a single QPU the calls simply queue.
        """
        if self.method == "density":
            return [self.energy_from_density_matrix(circ, p) for p in param_sets]
        kernel = build_kernel(circ, self.occupation)
        kwargs = self._observe_kwargs()
        param_sets = [[float(x) for x in p] for p in param_sets]
        self.n_calls += len(param_sets)
        if self.shots is not None:
            self.n_shots_used += int(self.shots) * self.ham.n_terms * len(param_sets)
        if not self.parallel:
            return [float(cudaq.observe(kernel, self.spin_op, p, **kwargs)
                          .expectation()) for p in param_sets]
        handles = [cudaq.observe_async(kernel, self.spin_op, p,
                                       qpu_id=i % self._nqpu, **kwargs)
                   for i, p in enumerate(param_sets)]
        return [float(h.get().expectation()) for h in handles]

    # -- gradient ----------------------------------------------------------
    def gradient(self, circ: Circuit, params: Sequence[float]) -> np.ndarray:
        """Exact parameter-shift gradient ``(E(x+pi/2 e_i) - E(x-pi/2 e_i))/2``."""
        x = np.asarray(params, dtype=float)
        if x.size == 0:
            return np.zeros(0)
        shifted = []
        for i in range(x.size):
            for s in (+np.pi / 2, -np.pi / 2):
                y = x.copy()
                y[i] += s
                shifted.append(y)
        vals = self.energies(circ, shifted)
        return np.array([0.5 * (vals[2 * i] - vals[2 * i + 1])
                         for i in range(x.size)])

    def finite_difference(self, circ: Circuit, params: Sequence[float],
                          h: float = 1e-5) -> np.ndarray:
        x = np.asarray(params, dtype=float)
        out = np.zeros_like(x)
        for i in range(x.size):
            p, m = x.copy(), x.copy()
            p[i] += h
            m[i] -= h
            out[i] = (self.energy(circ, p) - self.energy(circ, m)) / (2 * h)
        return out

    # -- inner loop --------------------------------------------------------
    def minimise(self, circ: Circuit, rng, restarts: int = 3,
                 maxiter: int = 200, warm_start=None,
                 reference: float | None = None) -> VQEResult:
        """L-BFGS-B on the angles, with exact parameter-shift gradients."""
        e_ref = self.ham.fci_energy if reference is None else reference
        n = circ.n_params
        start = self.n_calls
        if n == 0:
            e = self.energy(circ, [])
            return VQEResult(circ, np.zeros(0), e, e - e_ref,
                             self.n_calls - start)

        best = None
        for r in range(restarts):
            if r == 0 and warm_start is not None and len(warm_start) == n:
                x0 = np.asarray(warm_start, dtype=float)
            elif r == 0:
                x0 = np.zeros(n)
            else:
                x0 = rng.uniform(-np.pi, np.pi, n)
            res = minimize(lambda p: self.energy(circ, p), x0,
                           jac=lambda p: self.gradient(circ, p),
                           method="L-BFGS-B", options={"maxiter": maxiter})
            if best is None or res.fun < best.fun:
                best = res
        return VQEResult(circ, np.asarray(best.x, dtype=float), float(best.fun),
                         float(best.fun) - e_ref, self.n_calls - start)


def shots_for_precision(ham: QubitHamiltonian, epsilon: float) -> int:
    """Shots per Pauli term for a standard error ``epsilon`` on the energy.

    With uniform allocation and ``|<P_k>| <= 1`` the variance of the estimator
    is bounded by ``(sum_k |c_k|)^2 / S``, so ``S = (sum_k |c_k| / eps)^2``
    suffices; the identity term carries no variance.
    """
    l1 = sum(abs(c) for factors, c in ham.terms if factors)
    return int(np.ceil((l1 / epsilon) ** 2))
