"""A 30-line tour of the framework on CUDA-Q.

    python3 cudaq_stack/example_minimal.py

Builds the H2/STO-3G Hamiltonian as a ``cudaq.SpinOperator``, optimises a short
ansatz with exact parameter-shift gradients, prices the same circuit under the
calibrated device model, and chooses its layout from the calibration data.
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from neurovqe_cudaq import backend, circuits as C, layout as L    # noqa: E402
from neurovqe_cudaq import hamiltonian as Ham, noise as N, vqe    # noqa: E402

# 1 -- the molecule, as a CUDA-Q spin operator ------------------------------
ham = Ham.load_qubit_hamiltonians()[8]          # H2 at 1.20 A
print(f"H2 at R = {ham.bond_length:.2f} A: {ham.n_terms} Pauli terms, "
      f"FCI = {ham.fci_energy:.6f} Ha")

# 2 -- a short, device-respecting ansatz ------------------------------------
circ = C.Circuit(4, [C.Gate("ry", (0,)), C.Gate("ry", (1,)),
                     C.Gate("ry", (2,)), C.Gate("ry", (3,)),
                     C.Gate("cx", (0, 1)), C.Gate("cx", (1, 2)),
                     C.Gate("cx", (2, 3)), C.Gate("ry", (3,))])

# 3 -- VQE on the best available target -------------------------------------
print("ideal target:", backend.use_ideal())
est = vqe.Estimator(ham)
result = est.minimise(circ, np.random.default_rng(0), restarts=4)
print(f"energy {result.energy:.8f} Ha, error {result.error:.2e} Ha, "
      f"{result.n_energy_evals} observe calls, "
      f"{circ.cnot_count} CNOTs, depth {circ.depth}")

# 4 -- the same circuit on the modelled device ------------------------------
cal = N.DeviceCalibration()
print("noisy target:", backend.use_noisy())
noisy = vqe.Estimator(ham, noise_model=N.build_noise_model(cal),
                      method="density")
print(f"noisy energy {noisy.energy(circ, result.params):.6f} Ha, "
      f"survival factor {N.survival_factor(circ, cal):.4f}")

# 5 -- layout from the calibration, on a chip with one bad link -------------
ring = N.heterogeneous_calibration(bad_link=(1, 2),
                                   coupling=((0, 1), (1, 2), (2, 3), (3, 0)))
perm, lam = L.best_layout(circ, ring)
print(f"chosen layout {perm}: Lambda {N.survival_factor(circ, ring):.4f} "
      f"-> {lam:.4f}, gates on the bad link "
      f"{L.bad_link_usage(circ, ring)} -> "
      f"{L.bad_link_usage(circ.relabel(perm), ring)}")
