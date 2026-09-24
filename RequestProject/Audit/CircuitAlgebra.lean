import Mathlib

/-!
# Definition 1: the codomain of the ansatz map

Definition 1 of the paper declares a variational ansatz to be a smooth map
`U : Θ → SU(2ⁿ)`, while Definition 2 allows `CNOT`, `CZ` and `SWAP` as entangling gates.
Those gates are unitary but not *special* unitary: `CNOT` has determinant `-1`.  The correct
codomain is the unitary group `U(2ⁿ)` (or `SU(2ⁿ)` only after fixing a global phase).
-/

namespace NeuroVQE

open Matrix

/-- The two-qubit `CNOT` gate in the computational basis. -/
noncomputable def cnot : Matrix (Fin 4) (Fin 4) ℂ :=
  !![1, 0, 0, 0; 0, 1, 0, 0; 0, 0, 0, 1; 0, 0, 1, 0]

theorem cnot_mem_unitaryGroup : cnot ∈ Matrix.unitaryGroup (Fin 4) ℂ := by
  rw [Matrix.mem_unitaryGroup_iff]
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [cnot, Matrix.mul_apply, Fin.sum_univ_succ]

/-- **Error in Definition 1.**  `CNOT` has determinant `-1`, hence is unitary but not special
unitary; a circuit containing an odd number of such gates does not lie in `SU(2ⁿ)`. -/
theorem cnot_det : cnot.det = -1 := by
  simp [cnot, Matrix.det_succ_row_zero, Fin.sum_univ_succ]

theorem cnot_det_ne_one : cnot.det ≠ 1 := by
  rw [cnot_det]
  norm_num

end NeuroVQE
