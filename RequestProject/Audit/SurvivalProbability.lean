import Mathlib

/-!
# The cumulative circuit survival probability (Definition 1.3)

Definition 1.3 of the chapter draft sets

  `Λ(G) = ∏_{g ∈ G} (1 - p_g) exp(-t_g / T₁ - t_g / T₂)`.

For this quantity to be usable as a probability inside the reward `-λ(1 - Λ(G))`, it must
lie in `[0, 1]`.  This holds exactly under the physical hypotheses `0 ≤ p_g ≤ 1`, `t_g ≥ 0`
and `T₁, T₂ > 0`, which the draft does not state explicitly.
-/

namespace NeuroVQE

open Finset

variable {G : Type*}

/-- The cumulative survival probability of Definition 1.3. -/
noncomputable def survival (s : Finset G) (p t : G → ℝ) (T₁ T₂ : ℝ) : ℝ :=
  ∏ g ∈ s, (1 - p g) * Real.exp (-(t g) / T₁ - (t g) / T₂)

/-- Under the (unstated) physical hypotheses, the survival probability is a genuine
probability. -/
theorem survival_mem_Icc (s : Finset G) (p t : G → ℝ) (T₁ T₂ : ℝ)
    (hp0 : ∀ g ∈ s, 0 ≤ p g) (hp1 : ∀ g ∈ s, p g ≤ 1) (ht : ∀ g ∈ s, 0 ≤ t g)
    (hT₁ : 0 < T₁) (hT₂ : 0 < T₂) :
    survival s p t T₁ T₂ ∈ Set.Icc (0 : ℝ) 1 := by
  constructor
  · refine Finset.prod_nonneg ?_
    intro g hg
    have h1 : 0 ≤ 1 - p g := by linarith [hp1 g hg]
    positivity
  · refine Finset.prod_le_one ?_ ?_
    · intro g hg
      have h1 : 0 ≤ 1 - p g := by linarith [hp1 g hg]
      positivity
    · intro g hg
      have h1 : 1 - p g ≤ 1 := by linarith [hp0 g hg]
      have h2 : Real.exp (-(t g) / T₁ - (t g) / T₂) ≤ 1 := by
        rw [Real.exp_le_one_iff]
        have hA : 0 ≤ t g / T₁ := div_nonneg (ht g hg) hT₁.le
        have hB : 0 ≤ t g / T₂ := div_nonneg (ht g hg) hT₂.le
        have : -(t g) / T₁ = -(t g / T₁) := by ring
        rw [this]
        linarith
      have h3 : 0 ≤ Real.exp (-(t g) / T₁ - (t g) / T₂) := (Real.exp_pos _).le
      have h4 : 0 ≤ 1 - p g := by linarith [hp1 g hg]
      nlinarith

/-- Without the hypothesis `p_g ≤ 1` the expression is not a probability: a mis-calibrated
error rate larger than one makes a single-gate circuit have negative "survival". -/
theorem survival_neg_of_error_rate_gt_one (g : G) (p t : G → ℝ) (T₁ T₂ : ℝ)
    (hp : 1 < p g) : survival {g} p t T₁ T₂ < 0 := by
  unfold survival
  rw [Finset.prod_singleton]
  have h1 : 1 - p g < 0 := by linarith
  have h2 : 0 < Real.exp (-(t g) / T₁ - (t g) / T₂) := Real.exp_pos _
  exact mul_neg_of_neg_of_pos h1 h2

end NeuroVQE
