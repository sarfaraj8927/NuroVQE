import Mathlib

/-!
# Audit of the reported numbers in the NeuroVQE draft

This file machine-checks the arithmetic behind the headline numbers of the draft
(Table II and the abstract), and the complexity statements of the abstract versus
Appendix B.
-/

namespace NeuroVQE

/-- **Correct.**  Going from the hardware-efficient depth `8` to the hybrid depth `5`
is a `37.5%` depth reduction, consistent with the claimed "37% reduced depth". -/
theorem depth_reduction_from_8_to_5 : ((8 : ℝ) - 5) / 8 = 375 / 1000 := by
  norm_num

/-- **Incorrect claim.**  Going from `4` CNOTs to `3` CNOTs is a `25%` reduction,
not the `42%` reduction claimed in the abstract. -/
theorem cnot_reduction_from_4_to_3 : ((4 : ℝ) - 3) / 4 = 25 / 100 := by
  norm_num

/-- The claimed "42% fewer CNOT gates" is incompatible with the CNOT counts of Table II. -/
theorem cnot_reduction_ne_42_percent : ((4 : ℝ) - 3) / 4 ≠ 42 / 100 := by
  norm_num

/-- Moreover **no** integer CNOT count can realise a 42% reduction with respect to the
baseline count `4`: the claim cannot be repaired by changing only the reported count. -/
theorem no_integer_cnot_count_gives_42_percent (c : ℕ) : ((4 : ℝ) - c) / 4 ≠ 42 / 100 := by
  intro h
  have hc : (c : ℝ) = 232 / 100 := by linarith [h]
  have h2 : (2 : ℝ) < (c : ℝ) := by rw [hc]; norm_num
  have h3 : (c : ℝ) < 3 := by rw [hc]; norm_num
  have h2' : 2 < c := by exact_mod_cast h2
  have h3' : c < 3 := by exact_mod_cast h3
  omega

/-- Exhaustive architecture search over sequences of `D` actions from an action set `A`
has exactly `|A| ^ D` candidates: the `O(|A| ^ Dmax)` baseline of the draft is correct. -/
theorem card_action_sequences (A : Type*) [Fintype A] (D : ℕ) :
    Fintype.card (Fin D → A) = Fintype.card A ^ D := by
  simp

/-- **Internal inconsistency.**  The abstract claims a hybrid cost `O(N·G + T_RL)`, while
Appendix B states the genetic phase alone costs `O(N·G·T_VQE)`.  These are not the same
order: no constant makes the product cost additive in its factors. -/
theorem product_cost_not_additive :
    ¬ ∃ C : ℝ, ∀ N G T : ℕ, (N * G * T : ℝ) ≤ C * (N * G + T) := by
  rintro ⟨C, hC⟩
  obtain ⟨n, hn⟩ := exists_nat_gt (2 * |C| + 2)
  have habs : C ≤ |C| := le_abs_self C
  have habs0 : (0 : ℝ) ≤ |C| := abs_nonneg C
  have hn1 : (1 : ℝ) ≤ (n : ℝ) := by linarith
  have h := hC n n n
  push_cast at h
  nlinarith [sq_nonneg ((n : ℝ) - 1), mul_le_mul_of_nonneg_left hn1 habs0]

end NeuroVQE
