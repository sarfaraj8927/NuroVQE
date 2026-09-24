import Mathlib

/-!
# The two conflicting expressibility definitions

The draft uses two different quantities under the same name `E_expr`:

* Eq. (9): a sampled quantity `1 - (mean pairwise fidelity) - F_Haar`, implicitly treated
  as a score in `[0,1]` with *larger = better*;
* Eq. (11)/(2.5): the Kullback–Leibler divergence `D_KL(P_circuit ‖ P_Haar)`, for which
  *smaller = better*.

The Pareto objective `f₃ = 1 - E_expr` is then minimised.  This file checks the two
resulting defects.
-/

namespace NeuroVQE

/-- The sampled quantity of Eq. (9). -/
noncomputable def exprSampled (meanFidelity haarFidelity : ℝ) : ℝ :=
  1 - meanFidelity - haarFidelity

/-- The published Pareto objective `f₃ = 1 - E_expr`. -/
noncomputable def exprDeficit (E : ℝ) : ℝ := 1 - E

/-- **Defect 1.**  For a circuit that prepares a single state (all sampled fidelities equal
`1`), Eq. (9) returns a *negative* value, so it is not a score in `[0,1]`, and the
associated deficit `f₃ = 1 - E_expr` exceeds `1`. -/
theorem exprSampled_neg_of_constant_circuit {haarFidelity : ℝ} (h : 0 < haarFidelity) :
    exprSampled 1 haarFidelity < 0 ∧ 1 < exprDeficit (exprSampled 1 haarFidelity) := by
  constructor
  · unfold exprSampled; linarith
  · unfold exprDeficit exprSampled; linarith

/-- **Defect 2.**  Read with the KL definition of Eq. (11), the published objective
`f₃ = 1 - E_expr` is strictly decreasing in the divergence from the Haar distribution. -/
theorem exprDeficit_strictAnti : StrictAnti exprDeficit := by
  intro a b hab
  unfold exprDeficit
  linarith

/-- Hence *minimising* the published `f₃` drives the search towards circuits whose fidelity
distribution is *further* from Haar-random, i.e. the selection pressure is inverted
relative to the stated goal. -/
theorem minimising_exprDeficit_maximises_divergence {a b : ℝ} (hab : a < b) :
    exprDeficit b < exprDeficit a :=
  exprDeficit_strictAnti hab

end NeuroVQE
