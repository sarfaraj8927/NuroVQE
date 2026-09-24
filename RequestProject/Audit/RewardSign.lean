import Mathlib

/-!
# The sign convention in the reward function

Equation (8) of the paper and Eq. (2.3) of the chapter draft write the shaping term as
`-α ΔE`, where `ΔE = E(s_{t+1}) - E(s_t)` is the *change* of the energy estimate.  With that
reading the term is positive exactly when the energy decreases, which is the intended
behaviour.

Axiom 1.3 and Lemma 1.4, however, use `ΔE(s, a) ≥ Δ_min > 0` and call `ΔE` the *energy
improvement*.  Under that second reading the very same term `-α ΔE` penalises improvement.
The two readings cannot both be right; this file records the elementary monotonicity facts
that pin the convention down.
-/

namespace NeuroVQE

/-- Shaping term as written in the draft, as a function of the quantity `Δ` plugged into it. -/
noncomputable def shapingTerm (α Δ : ℝ) : ℝ := -α * Δ

/-- **Consistent reading.**  If `Δ` is the energy *change* `E(s_{t+1}) - E(s_t)`, the shaping
term is positive exactly when the energy decreases. -/
theorem shapingTerm_pos_iff_energy_decreases {α Δ : ℝ} (hα : 0 < α) :
    0 < shapingTerm α Δ ↔ Δ < 0 := by
  unfold shapingTerm
  constructor
  · intro h; nlinarith
  · intro h; nlinarith

/-- **Inconsistent reading.**  If `Δ` is the energy *improvement* (positive when the energy
drops), as in Axiom 1.3, then the shaping term is strictly decreasing in the improvement:
the agent is rewarded for improving *less*. -/
theorem shapingTerm_strictAnti_in_improvement {α : ℝ} (hα : 0 < α) :
    StrictAnti (shapingTerm α) := by
  intro a b hab
  unfold shapingTerm
  nlinarith

/-- With the improvement convention the sign must be flipped: `+α Δ` is strictly increasing
in the improvement, which is the intended incentive. -/
theorem correctedShaping_strictMono {α : ℝ} (hα : 0 < α) :
    StrictMono (fun Δ : ℝ => α * Δ) := by
  intro a b hab
  exact mul_lt_mul_of_pos_left hab hα

/-- **Condition (1.15) under the corrected convention.**  If the improvement available at a
state is at least `Δmin` and the structural penalties are bounded by
`β·CNOTmax + γ·depthmax + λ`, then the per-step reward of the shaping branch is strictly
positive exactly under the draft's condition `α Δmin > β CNOTmax + γ depthmax + λ`. -/
theorem shaping_branch_pos
    {α Δ β cnot γ depth lam Δmin cnotMax depthMax : ℝ}
    (hα : 0 < α) (hΔ : Δmin ≤ Δ)
    (hβ : 0 ≤ β) (hγ : 0 ≤ γ)
    (hcnot : cnot ≤ cnotMax) (hdepth : depth ≤ depthMax)
    (hcond : α * Δmin > β * cnotMax + γ * depthMax + lam) :
    0 < α * Δ - (β * cnot + γ * depth + lam) := by
  have h1 : α * Δmin ≤ α * Δ := by nlinarith
  have h2 : β * cnot ≤ β * cnotMax := by nlinarith
  have h3 : γ * depth ≤ γ * depthMax := by nlinarith
  linarith

end NeuroVQE
