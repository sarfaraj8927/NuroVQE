import RequestProject.Audit.SurvivalProbability
import RequestProject.Audit.ExperimentProtocol

/-!
# Supplementary foundations for the NeuroVQE manuscript

This module contains three elementary facts which the manuscript states as propositions and
which are not part of the other modules:

* the survival factor is antitone in the gate set, so that appending gates to a circuit can
  only lower its survival factor (`survival_antitone_subset`);
* a candidate of strictly least cost is never removed by plain Pareto domination, however
  large its energy error (`paretoDominates_false_of_lt_cost`), which is the reason the search
  uses accuracy-constrained domination instead;
* the number of episodes which makes a two-sided Hoeffding bound of range `b` tighter than a
  confidence level `δ` (`hoeffding_episodes_suffice`).
-/

namespace NeuroVQE

open Finset

/-! ## 1.  The survival factor decreases when gates are appended -/

variable {G : Type*} [DecidableEq G]

/-- Appending gates to a circuit can only decrease its survival factor: for `s ⊆ t`,
`Λ(t) ≤ Λ(s)` under the physical hypotheses on the calibration data. -/
theorem survival_antitone_subset (s t : Finset G) (hst : s ⊆ t) (p tg : G → ℝ) (T₁ T₂ : ℝ)
    (hp0 : ∀ g ∈ t, 0 ≤ p g) (hp1 : ∀ g ∈ t, p g ≤ 1) (ht : ∀ g ∈ t, 0 ≤ tg g)
    (hT₁ : 0 < T₁) (hT₂ : 0 < T₂) :
    survival t p tg T₁ T₂ ≤ survival s p tg T₁ T₂ := by
  classical
  have hfac_nonneg : ∀ g ∈ t, 0 ≤ (1 - p g) * Real.exp (-(tg g) / T₁ - (tg g) / T₂) := by
    intro g hg
    have h1 : 0 ≤ 1 - p g := by linarith [hp1 g hg]
    positivity
  have hfac_le_one : ∀ g ∈ t, (1 - p g) * Real.exp (-(tg g) / T₁ - (tg g) / T₂) ≤ 1 := by
    intro g hg
    have h1 : 1 - p g ≤ 1 := by linarith [hp0 g hg]
    have h4 : 0 ≤ 1 - p g := by linarith [hp1 g hg]
    have h2 : Real.exp (-(tg g) / T₁ - (tg g) / T₂) ≤ 1 := by
      rw [Real.exp_le_one_iff]
      have hA : 0 ≤ tg g / T₁ := div_nonneg (ht g hg) hT₁.le
      have hB : 0 ≤ tg g / T₂ := div_nonneg (ht g hg) hT₂.le
      have hrw : -(tg g) / T₁ = -(tg g / T₁) := by ring
      rw [hrw]; linarith
    have h3 : 0 ≤ Real.exp (-(tg g) / T₁ - (tg g) / T₂) := (Real.exp_pos _).le
    nlinarith
  have hsplit : survival t p tg T₁ T₂
      = (∏ g ∈ t \ s, (1 - p g) * Real.exp (-(tg g) / T₁ - (tg g) / T₂))
        * survival s p tg T₁ T₂ := by
    unfold survival
    rw [← Finset.prod_sdiff hst]
  have hs_nonneg : 0 ≤ survival s p tg T₁ T₂ := by
    refine Finset.prod_nonneg ?_
    intro g hg
    exact hfac_nonneg g (hst hg)
  have hsd_le_one : (∏ g ∈ t \ s, (1 - p g) * Real.exp (-(tg g) / T₁ - (tg g) / T₂)) ≤ 1 := by
    refine Finset.prod_le_one ?_ ?_ <;> intro g hg
    · exact hfac_nonneg g (Finset.mem_sdiff.mp hg).1
    · exact hfac_le_one g (Finset.mem_sdiff.mp hg).1
  calc survival t p tg T₁ T₂
      = (∏ g ∈ t \ s, (1 - p g) * Real.exp (-(tg g) / T₁ - (tg g) / T₂))
        * survival s p tg T₁ T₂ := hsplit
    _ ≤ 1 * survival s p tg T₁ T₂ :=
        mul_le_mul_of_nonneg_right hsd_le_one hs_nonneg
    _ = survival s p tg T₁ T₂ := one_mul _

end NeuroVQE

namespace NeuroVQE.Experiment

/-! ## 2.  Plain Pareto domination never discards the cheapest candidate -/

/-- A candidate which is strictly cheaper than another in the cost objective is never
dominated by it in the plain Pareto sense, however large its energy error.  Consequently a
population sorted by plain domination retains arbitrarily inaccurate circuits of minimal
cost, which is what accuracy-constrained domination prevents. -/
theorem paretoDominates_false_of_lt_cost {a b : Objectives} (h : a.2.1 < b.2.1) :
    ¬ paretoDominates b a := by
  rintro ⟨-, h2, -, -⟩
  exact absurd h (not_lt.mpr h2)

/-! ## 3.  Episode count for a two-sided Hoeffding bound of range `b` -/

/-- If the reward range is `b > 0` and the number of episodes satisfies
`N ≥ (b² / (2 ε²)) log(2/δ)`, then the two-sided Hoeffding bound `2 exp(−2 N ε² / b²)` is at
most `δ`. -/
theorem hoeffding_episodes_suffice {b eps delta N : ℝ} (hb : 0 < b) (heps : 0 < eps)
    (hdelta : 0 < delta) (hN : b ^ 2 / (2 * eps ^ 2) * Real.log (2 / delta) ≤ N) :
    2 * Real.exp (-2 * N * eps ^ 2 / b ^ 2) ≤ delta := by
  have hb2 : 0 < b ^ 2 := by positivity
  have heps2 : 0 < eps ^ 2 := by positivity
  have hkey : -2 * N * eps ^ 2 / b ^ 2 ≤ Real.log (delta / 2) := by
    have hmul : b ^ 2 / (2 * eps ^ 2) * Real.log (2 / delta) * (2 * eps ^ 2 / b ^ 2)
        ≤ N * (2 * eps ^ 2 / b ^ 2) := by
      apply mul_le_mul_of_nonneg_right hN
      positivity
    have hsimp : b ^ 2 / (2 * eps ^ 2) * Real.log (2 / delta) * (2 * eps ^ 2 / b ^ 2)
        = Real.log (2 / delta) := by
      field_simp
    rw [hsimp] at hmul
    have hlog : Real.log (2 / delta) = -Real.log (delta / 2) := by
      rw [← Real.log_inv]
      congr 1
      field_simp
    rw [hlog] at hmul
    have hNrw : N * (2 * eps ^ 2 / b ^ 2) = -(-2 * N * eps ^ 2 / b ^ 2) := by
      field_simp
    rw [hNrw] at hmul
    linarith
  have hexp : Real.exp (-2 * N * eps ^ 2 / b ^ 2) ≤ Real.exp (Real.log (delta / 2)) :=
    Real.exp_le_exp.mpr hkey
  rw [Real.exp_log (by positivity)] at hexp
  linarith

end NeuroVQE.Experiment
