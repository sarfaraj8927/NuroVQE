import Mathlib

/-!
# Concentration bounds used in the convergence "proof"

The draft applies Hoeffding's inequality in the form

  `P(|R̂_N - E[R]| ≥ δ) ≤ 2 exp(-2 N δ²)`                         (Eq. (1.16), Eq. (A2))

to rewards that are only assumed to lie in `[-R_fail, R_success]`.  Hoeffding's inequality
in that form requires the observations to lie in an interval of length at most `1`; for a
range `b = R_success + R_fail` the exponent carries a factor `1 / b²`.  We exhibit an
explicit two-point reward distribution for which the bound as printed is false.

We also check the geometric sum used for the curriculum sample complexity (which *is*
correct), and record the Chebyshev inconsistency of the Table II statistics.
-/

namespace NeuroVQE

open MeasureTheory ProbabilityTheory

/-! ## A counterexample to Hoeffding without the range factor -/

/-- The mean of the symmetric two-point reward taking values `R` and `-R` with probability
`1/2` each. -/
noncomputable def twoPointMean (R : ℝ) : ℝ := (1 / 2) * R + (1 / 2) * (-R)

/-- The probability that a single draw of the symmetric two-point reward deviates from its
mean by at least `δ`. -/
noncomputable def twoPointDeviationProb (R δ : ℝ) : ℝ :=
  (if δ ≤ |R| then (1 : ℝ) / 2 else 0) + (if δ ≤ |(-R)| then (1 : ℝ) / 2 else 0)

theorem twoPointMean_eq_zero (R : ℝ) : twoPointMean R = 0 := by
  unfold twoPointMean; ring

theorem twoPointDeviationProb_eq_one {R δ : ℝ} (h : δ ≤ |R|) :
    twoPointDeviationProb R δ = 1 := by
  unfold twoPointDeviationProb
  rw [if_pos h, if_pos (by simpa using h)]
  norm_num

theorem two_exp_neg_two_lt_one : 2 * Real.exp (-2) < 1 := by
  have h : (3 : ℝ) ≤ Real.exp 2 := by
    have := Real.add_one_le_exp (2 : ℝ)
    linarith
  have hpos : (0 : ℝ) < Real.exp 2 := Real.exp_pos 2
  rw [Real.exp_neg]
  rw [show (2 : ℝ) * (Real.exp 2)⁻¹ = 2 / Real.exp 2 by ring]
  rw [div_lt_one hpos]
  linarith

/-- **Error.**  Hoeffding's inequality without the range factor is false: for rewards taking
the values `±10`, a single sample deviates from the mean by at least `δ = 1` with
probability `1`, while the bound printed in the draft evaluates to `2 e⁻² < 1`. -/
theorem hoeffding_without_range_factor_false :
    ¬ ∀ R δ : ℝ, 0 < δ → twoPointDeviationProb R δ ≤ 2 * Real.exp (-2 * 1 * δ ^ 2) := by
  intro h
  have h10 := h 10 1 (by norm_num)
  rw [twoPointDeviationProb_eq_one (by rw [abs_of_nonneg]; norm_num; norm_num)] at h10
  have : (2 : ℝ) * Real.exp (-2 * 1 * (1 : ℝ) ^ 2) = 2 * Real.exp (-2) := by norm_num
  rw [this] at h10
  linarith [two_exp_neg_two_lt_one]

/-- **Corrected bound.**  With rewards in an interval of length `b`, Hoeffding's exponent is
`-2 N δ² / b²`; for the counterexample above (`b = 20`, `N = 1`, `δ = 1`) the corrected
bound is vacuous, as it must be, since it exceeds `1`. -/
theorem corrected_hoeffding_bound_is_vacuous_here :
    (1 : ℝ) ≤ 2 * Real.exp (-2 * 1 * 1 ^ 2 / 20 ^ 2) := by
  have h1 : (0 : ℝ) < Real.exp (-2 * 1 * 1 ^ 2 / 20 ^ 2) := Real.exp_pos _
  have h2 : Real.exp (-(1 : ℝ) / 200) ≥ 1 - 1 / 200 := by
    have := Real.add_one_le_exp (-(1 : ℝ) / 200)
    linarith
  have : (-2 : ℝ) * 1 * 1 ^ 2 / 20 ^ 2 = -(1 : ℝ) / 200 := by norm_num
  rw [this]
  linarith

/-! ## The curriculum sample-complexity sum -/

/-- **Correct.**  With geometrically decaying thresholds `ε_c = η^c ε₀`, the episode counts
`2 ε_c⁻² log(2/δ)` sum to `2 ε_C⁻² (1 - η^{2C}) / (1 - η²) log(2/δ)`, as claimed in
Eq. (1.19)/(A2). -/
theorem curriculum_geometric_sum (η ε₀ : ℝ) (hη : 0 < η) (hη1 : η < 1) (hε : ε₀ ≠ 0)
    (C : ℕ) :
    (∑ c ∈ Finset.range C, 1 / (η ^ (c + 1) * ε₀) ^ 2)
      = (1 / (η ^ C * ε₀) ^ 2) * ((1 - η ^ (2 * C)) / (1 - η ^ 2)) := by
  have hηne : η ≠ 0 := ne_of_gt hη
  have h1 : (1 : ℝ) - η ^ 2 ≠ 0 := by nlinarith
  induction C with
  | zero => simp
  | succ C ih =>
      rw [Finset.sum_range_succ, ih]
      have hpow : η ^ C ≠ 0 := pow_ne_zero _ hηne
      field_simp
      ring

/-! ## Table II: reported error and success rate are inconsistent -/

/-- **Inconsistency in Table II.**  The hardware-efficient baseline is reported with error
`4.2 ± 1.5` mHa and a `65%` success rate at the `1.6` mHa threshold.  For *any* random
variable with mean `4.2` and standard deviation at most `1.5`, Chebyshev's inequality caps
the probability of an error below `1.6` at `0.34`, well under `0.65`. -/
theorem success_rate_incompatible_with_reported_spread
    {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    {X : Ω → ℝ} (hX : MemLp X 2 μ) (hmean : ∫ x, X x ∂μ = 4.2)
    (hvar : variance X μ ≤ 1.5 ^ 2) :
    μ {ω | X ω ≤ 1.6} ≤ ENNReal.ofReal 0.34 := by
  have hsub : {ω | X ω ≤ 1.6} ⊆ {ω | (2.6 : ℝ) ≤ |X ω - ∫ x, X x ∂μ|} := by
    intro ω hω
    simp only [Set.mem_setOf_eq] at hω ⊢
    rw [hmean]
    have habs : |X ω - (4.2 : ℝ)| = 4.2 - X ω := by
      rw [abs_sub_comm]
      exact abs_of_nonneg (by linarith)
    rw [habs]
    linarith
  have hcheb := meas_ge_le_variance_div_sq (μ := μ) (X := X) hX (c := 2.6) (by norm_num)
  refine le_trans (measure_mono hsub) (le_trans hcheb ?_)
  apply ENNReal.ofReal_le_ofReal
  have hdiv : variance X μ / 2.6 ^ 2 ≤ 1.5 ^ 2 / 2.6 ^ 2 := by gcongr
  nlinarith [hdiv]

end NeuroVQE
