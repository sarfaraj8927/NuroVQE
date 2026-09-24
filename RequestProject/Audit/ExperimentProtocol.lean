import Mathlib

/-!
# Two facts the experimental protocol depends on

The experiment suite in `experiments/` needed two pieces of mathematics to be right, and
both are checked here.

1. **The selection rule used by the evolutionary search.**  Plain three-objective Pareto
   domination lets the cheap-but-inaccurate corner of the front survive forever, and the
   population collapses onto it (measured: 104/160 successes instead of 125/160).  The
   experiments therefore use *accuracy-constrained* domination: a circuit that meets the
   accuracy target beats one that does not, two circuits that both miss the target are
   compared on accuracy alone, and two circuits that both meet it are compared by ordinary
   Pareto domination on all three objectives.  For non-dominated sorting to be meaningful
   this relation must be a strict partial order; that is `constrainedDominates_irrefl` and
   `constrainedDominates_trans` below.

2. **The reference distribution of the expressibility estimator.**  The estimator bins the
   fidelity axis and compares the empirical histogram with the Haar bin probabilities.
   `haar_bin_probability` gives those probabilities in closed form, and
   `haar_density_normalised` confirms that the density used integrates to one — unlike the
   prefactor printed in Appendix A of the draft, which integrates to `N + 1`
   (see `HaarFidelity.lean`).
-/

namespace NeuroVQE.Experiment

/-! ## Accuracy-constrained domination -/

/-- An objective vector: energy error, hardware cost, and `1 - Λ`. -/
abbrev Objectives := ℝ × ℝ × ℝ

/-- Ordinary (weak) Pareto domination: no objective is worse and at least one is better. -/
def paretoDominates (a b : Objectives) : Prop :=
  a.1 ≤ b.1 ∧ a.2.1 ≤ b.2.1 ∧ a.2.2 ≤ b.2.2 ∧
    (a.1 < b.1 ∨ a.2.1 < b.2.1 ∨ a.2.2 < b.2.2)

/-- Accuracy-constrained domination with accuracy target `t` (chemical accuracy in the
experiments): feasible beats infeasible, infeasible points are ranked by error alone, and
feasible points are ranked by ordinary Pareto domination. -/
def constrainedDominates (t : ℝ) (a b : Objectives) : Prop :=
  if a.1 ≤ t then (if b.1 ≤ t then paretoDominates a b else True)
  else (if b.1 ≤ t then False else a.1 < b.1)

theorem paretoDominates_irrefl (a : Objectives) : ¬ paretoDominates a a := by
  rintro ⟨-, -, -, h⟩
  rcases h with h | h | h <;> exact absurd h (lt_irrefl _)

theorem paretoDominates_trans {a b c : Objectives}
    (hab : paretoDominates a b) (hbc : paretoDominates b c) : paretoDominates a c := by
  obtain ⟨h1, h2, h3, hs⟩ := hab
  obtain ⟨g1, g2, g3, gs⟩ := hbc
  refine ⟨h1.trans g1, h2.trans g2, h3.trans g3, ?_⟩
  rcases hs with h | h | h
  · exact Or.inl (lt_of_lt_of_le h g1)
  · exact Or.inr (Or.inl (lt_of_lt_of_le h g2))
  · exact Or.inr (Or.inr (lt_of_lt_of_le h g3))

/-- A feasible circuit dominates every infeasible one. -/
theorem constrainedDominates_of_feasible {t : ℝ} {a b : Objectives}
    (ha : a.1 ≤ t) (hb : ¬ b.1 ≤ t) : constrainedDominates t a b := by
  simp [constrainedDominates, ha, hb]

/-- Among infeasible circuits the rule is exactly "smaller error wins". -/
theorem constrainedDominates_infeasible {t : ℝ} {a b : Objectives}
    (ha : ¬ a.1 ≤ t) (hb : ¬ b.1 ≤ t) :
    constrainedDominates t a b ↔ a.1 < b.1 := by
  simp [constrainedDominates, ha, hb]

/-- Among feasible circuits the rule is exactly Pareto domination. -/
theorem constrainedDominates_feasible {t : ℝ} {a b : Objectives}
    (ha : a.1 ≤ t) (hb : b.1 ≤ t) :
    constrainedDominates t a b ↔ paretoDominates a b := by
  simp [constrainedDominates, ha, hb]

theorem constrainedDominates_irrefl (t : ℝ) (a : Objectives) :
    ¬ constrainedDominates t a a := by
  by_cases ha : a.1 ≤ t
  · rw [constrainedDominates_feasible ha ha]; exact paretoDominates_irrefl a
  · rw [constrainedDominates_infeasible ha ha]; exact lt_irrefl _

theorem constrainedDominates_trans {t : ℝ} {a b c : Objectives}
    (hab : constrainedDominates t a b) (hbc : constrainedDominates t b c) :
    constrainedDominates t a c := by
  by_cases ha : a.1 ≤ t <;> by_cases hb : b.1 ≤ t <;> by_cases hc : c.1 ≤ t
  · rw [constrainedDominates_feasible ha hc]
    exact paretoDominates_trans ((constrainedDominates_feasible ha hb).1 hab)
      ((constrainedDominates_feasible hb hc).1 hbc)
  · exact constrainedDominates_of_feasible ha hc
  · exact absurd hbc (by simp [constrainedDominates, hb, hc])
  · exact constrainedDominates_of_feasible ha hc
  · exact absurd hab (by simp [constrainedDominates, ha, hb])
  · exact absurd hab (by simp [constrainedDominates, ha, hb])
  · exact absurd hbc (by simp [constrainedDominates, hb, hc])
  · rw [constrainedDominates_infeasible ha hc]
    exact lt_trans ((constrainedDominates_infeasible ha hb).1 hab)
      ((constrainedDominates_infeasible hb hc).1 hbc)

/-- Non-dominated sorting is well defined: accuracy-constrained domination is a strict
partial order. -/
instance constrainedDominates_isStrictOrder (t : ℝ) :
    IsStrictOrder Objectives (constrainedDominates t) where
  irrefl := constrainedDominates_irrefl t
  trans := fun _ _ _ => constrainedDominates_trans

/-! ## The Haar fidelity density used by the expressibility estimator -/

/-- The Haar fidelity density on `[0,1]` for an `N`-dimensional Hilbert space, written with
`m = N - 2` so that no natural-number subtraction occurs. -/
noncomputable def haarDensity (m : ℕ) (F : ℝ) : ℝ := ((m : ℝ) + 1) * (1 - F) ^ m

/-- The probability that the Haar fidelity falls in a bin `[lo, hi]`, in the closed form the
estimator uses.  Computing it this way, rather than by differencing the cumulative
distribution, is what keeps the bins near `F = 1` from losing all significance. -/
theorem haar_bin_probability (m : ℕ) (lo hi : ℝ) :
    ∫ F in lo..hi, haarDensity m F = (1 - lo) ^ (m + 1) - (1 - hi) ^ (m + 1) := by
  have hderiv : ∀ x ∈ Set.uIcc lo hi,
      HasDerivAt (fun F : ℝ => -(1 - F) ^ (m + 1)) (haarDensity m x) x := by
    intro x _
    have h1 : HasDerivAt (fun F : ℝ => 1 - F) (-1) x := by
      simpa using (hasDerivAt_const x (1 : ℝ)).sub (hasDerivAt_id x)
    have h2 : HasDerivAt (fun F : ℝ => (1 - F) ^ (m + 1))
        ((m + 1 : ℕ) * (1 - x) ^ m * (-1)) x := h1.pow (m + 1)
    have h3 := h2.neg
    convert h3 using 1
    simp [haarDensity]
  have hint : IntervalIntegrable (haarDensity m) MeasureTheory.volume lo hi := by
    apply Continuous.intervalIntegrable
    unfold haarDensity
    fun_prop
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hderiv hint]
  ring

/-- The density is normalised: the bin probabilities over `[0,1]` sum to one. -/
theorem haar_density_normalised (m : ℕ) : ∫ F in (0:ℝ)..1, haarDensity m F = 1 := by
  rw [haar_bin_probability]
  simp

end NeuroVQE.Experiment
