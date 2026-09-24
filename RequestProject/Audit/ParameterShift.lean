import Mathlib

/-!
# The parameter-shift rule (Theorem 1.1 of the chapter draft)

For a gate `U(θ) = exp(-i θ P / 2)` with an involutory Pauli generator `P`, followed by a
parameter-independent CPTP channel, the expectation value of any observable is a
trigonometric polynomial of degree one in `θ`,

  `E(θ) = c + a cos θ + b sin θ`,

and for such functions the shift rule stated in the draft is exact.  We verify both facts:
the trigonometric form (for the single-qubit `Z` rotation, by direct computation) and the
shift rule itself.
-/

namespace NeuroVQE

open Real Matrix Complex

/-- Expectation value of an observable under a single Pauli-generated rotation. -/
noncomputable def expVal (c a b : ℝ) (θ : ℝ) : ℝ := c + a * Real.cos θ + b * Real.sin θ

theorem expVal_differentiable (c a b : ℝ) : Differentiable ℝ (expVal c a b) := by
  unfold expVal
  fun_prop

/-- **Correct (Theorem 1.1).**  The exact parameter-shift rule
`∂E/∂θ = ½ (E(θ + π/2) - E(θ - π/2))`. -/
theorem parameter_shift_rule (c a b θ : ℝ) :
    deriv (expVal c a b) θ = (expVal c a b (θ + π / 2) - expVal c a b (θ - π / 2)) / 2 := by
  have hd : deriv (expVal c a b) θ = -(a * Real.sin θ) + b * Real.cos θ := by
    unfold expVal
    have h : HasDerivAt (fun t : ℝ => c + a * Real.cos t + b * Real.sin t)
        (-(a * Real.sin θ) + b * Real.cos θ) θ := by
      have h1 : HasDerivAt (fun t : ℝ => a * Real.cos t) (a * -Real.sin θ) θ :=
        (Real.hasDerivAt_cos θ).const_mul a
      have h2 : HasDerivAt (fun t : ℝ => b * Real.sin t) (b * Real.cos θ) θ :=
        (Real.hasDerivAt_sin θ).const_mul b
      simpa [mul_comm, mul_neg] using ((h1.const_add c).add h2)
    exact h.deriv
  rw [hd]
  unfold expVal
  rw [Real.cos_add_pi_div_two, Real.sin_add_pi_div_two, Real.cos_sub_pi_div_two,
    Real.sin_sub_pi_div_two]
  ring

/-! ## Where the trigonometric form comes from -/

/-- A single-qubit `Z` rotation `exp(-i θ Z / 2)`. -/
noncomputable def zRot (θ : ℝ) : Matrix (Fin 2) (Fin 2) ℂ :=
  Matrix.diagonal ![Complex.exp (-(θ : ℂ) * Complex.I / 2), Complex.exp ((θ : ℂ) * Complex.I / 2)]

/-- Trace of an observable against a diagonally conjugated state. -/
theorem trace_diagonal_conjugation {n : Type*} [Fintype n] [DecidableEq n] (d : n → ℂ)
    (M ρ : Matrix n n ℂ) :
    (M * (Matrix.diagonal d * ρ * (Matrix.diagonal d)ᴴ)).trace
      = ∑ i, ∑ j, M i j * (d j * ρ j i * (starRingEnd ℂ) (d i)) := by
  simp [Matrix.trace, Matrix.mul_apply, Matrix.diag_apply, Matrix.diagonal_apply,
    Finset.sum_ite_eq, Finset.sum_ite_eq', mul_left_comm, mul_assoc]

/-- For any observable `M` and any state `ρ`, the expectation value along a `Z` rotation is a
trigonometric polynomial of degree one, which is exactly the hypothesis under which the
parameter-shift rule above applies. -/
theorem zRot_expectation_trig_form (M ρ : Matrix (Fin 2) (Fin 2) ℂ) (θ : ℝ) :
    (M * (zRot θ * ρ * (zRot θ)ᴴ)).trace
      = (M 0 0 * ρ 0 0 + M 1 1 * ρ 1 1)
        + (M 0 1 * ρ 1 0 + M 1 0 * ρ 0 1) * (Real.cos θ : ℂ)
        + (M 0 1 * ρ 1 0 - M 1 0 * ρ 0 1) * Complex.I * (Real.sin θ : ℂ) := by
  rw [zRot, trace_diagonal_conjugation]
  have hc1 : (starRingEnd ℂ) (Complex.exp (-(θ : ℂ) * Complex.I / 2))
      = Complex.exp ((θ : ℂ) * Complex.I / 2) := by
    rw [← Complex.exp_conj]; congr 1; simp [Complex.conj_I, map_ofNat]
  have hc2 : (starRingEnd ℂ) (Complex.exp ((θ : ℂ) * Complex.I / 2))
      = Complex.exp (-(θ : ℂ) * Complex.I / 2) := by
    rw [← Complex.exp_conj]; congr 1; simp [Complex.conj_I, map_ofNat]
  have e1 : Complex.exp (-(θ : ℂ) * Complex.I / 2) * Complex.exp ((θ : ℂ) * Complex.I / 2) = 1 := by
    rw [← Complex.exp_add]; ring_nf; simp
  have e2 : Complex.exp ((θ : ℂ) * Complex.I / 2) * Complex.exp ((θ : ℂ) * Complex.I / 2)
      = (Real.cos θ : ℂ) + (Real.sin θ : ℂ) * Complex.I := by
    rw [← Complex.exp_add,
      show (θ : ℂ) * Complex.I / 2 + (θ : ℂ) * Complex.I / 2 = (θ : ℂ) * Complex.I by ring,
      Complex.exp_mul_I]
    simp
  have e3 : Complex.exp (-(θ : ℂ) * Complex.I / 2) * Complex.exp (-(θ : ℂ) * Complex.I / 2)
      = (Real.cos θ : ℂ) - (Real.sin θ : ℂ) * Complex.I := by
    rw [← Complex.exp_add,
      show -(θ : ℂ) * Complex.I / 2 + -(θ : ℂ) * Complex.I / 2 = (-(θ : ℂ)) * Complex.I by ring,
      Complex.exp_mul_I]
    simp
    ring
  simp only [Fin.sum_univ_two, hc1, hc2, Matrix.cons_val_zero, Matrix.cons_val_one]
  linear_combination (M 0 0 * ρ 0 0) * e1 + (M 1 1 * ρ 1 1) * e1 + (M 0 1 * ρ 1 0) * e2 +
    (M 1 0 * ρ 0 1) * e3

end NeuroVQE
