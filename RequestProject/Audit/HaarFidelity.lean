import Mathlib

/-!
# The Haar fidelity distribution

Appendix A of the draft states the Haar-random fidelity density for `n` qubits as

  `P_Haar(F) = (2 ^ (2 n) - 1) (1 - F) ^ (2 ^ n - 2)`.

The correct density for a Hilbert space of dimension `N = 2 ^ n` is

  `P_Haar(F) = (N - 1) (1 - F) ^ (N - 2)`.

We check that the correct formula is a probability density on `[0,1]`, and that the
formula printed in the draft integrates to `N + 1`, hence is not a density at all.
-/

namespace NeuroVQE

open intervalIntegral

/-- `∫₀¹ (1 - F) ^ m dF = 1 / (m + 1)`. -/
theorem integral_one_sub_pow (m : ℕ) :
    ∫ F in (0 : ℝ)..1, (1 - F) ^ m = 1 / (m + 1) := by
  have h : ∫ F in (0 : ℝ)..1, (1 - F) ^ m = ∫ F in (0 : ℝ)..1, F ^ m := by
    simpa using (intervalIntegral.integral_comp_sub_left (a := (0 : ℝ)) (b := 1)
      (f := fun x : ℝ => x ^ m) 1)
  rw [h, integral_pow]
  simp

/-- **Correct normalisation.**  For a Hilbert space of dimension `N ≥ 2`, the density
`(N - 1)(1 - F) ^ (N - 2)` integrates to `1` over `[0, 1]`. -/
theorem haar_density_normalized (N : ℕ) (hN : 2 ≤ N) :
    ∫ F in (0 : ℝ)..1, ((N : ℝ) - 1) * (1 - F) ^ (N - 2) = 1 := by
  have hcast : ((N - 2 : ℕ) : ℝ) + 1 = (N : ℝ) - 1 := by
    have : ((N - 2 : ℕ) : ℝ) = (N : ℝ) - 2 := by
      have := Nat.cast_sub (R := ℝ) hN
      simpa using this
    rw [this]; ring
  rw [intervalIntegral.integral_const_mul, integral_one_sub_pow, hcast]
  have hne : (N : ℝ) - 1 ≠ 0 := by
    have : (2 : ℝ) ≤ (N : ℝ) := by exact_mod_cast hN
    linarith
  field_simp

/-- **Error in Appendix A.**  With the prefactor `N ^ 2 - 1` printed in the draft the
formula integrates to `N + 1`. -/
theorem draft_haar_density_integral (N : ℕ) (hN : 2 ≤ N) :
    ∫ F in (0 : ℝ)..1, ((N : ℝ) ^ 2 - 1) * (1 - F) ^ (N - 2) = (N : ℝ) + 1 := by
  have hcast : ((N - 2 : ℕ) : ℝ) + 1 = (N : ℝ) - 1 := by
    have : ((N - 2 : ℕ) : ℝ) = (N : ℝ) - 2 := by
      have := Nat.cast_sub (R := ℝ) hN
      simpa using this
    rw [this]; ring
  rw [intervalIntegral.integral_const_mul, integral_one_sub_pow, hcast]
  have hne : (N : ℝ) - 1 ≠ 0 := by
    have : (2 : ℝ) ≤ (N : ℝ) := by exact_mod_cast hN
    linarith
  field_simp
  ring

/-- Consequently the formula of Appendix A is not a probability density: its integral
`N + 1` differs from `1` for every dimension `N ≥ 2`. -/
theorem draft_haar_density_not_normalized (N : ℕ) (hN : 2 ≤ N) :
    ∫ F in (0 : ℝ)..1, ((N : ℝ) ^ 2 - 1) * (1 - F) ^ (N - 2) ≠ 1 := by
  rw [draft_haar_density_integral N hN]
  have : (2 : ℝ) ≤ (N : ℝ) := by exact_mod_cast hN
  linarith

end NeuroVQE
