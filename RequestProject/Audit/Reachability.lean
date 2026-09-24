import Mathlib

/-!
# The curriculum reachability gap

Lemma 1.3 of the draft argues that, because the action set contains a universal gate set,
"there exists a finite sequence of valid actions to transition from any state in `S_c` to
some state in `S_{c+1}`".  Universality is a statement about arbitrarily long circuits,
whereas the MDP has a *fixed finite horizon* `Dmax`.  Within a fixed horizon only finitely
many architectures — hence finitely many energies — are reachable, so the reachable error
has a strictly positive floor whenever the exact energy is not attained exactly.
-/

namespace NeuroVQE

open scoped Classical

/-- Within a depth budget `D` over a finite action set `A`, the set of reachable circuits is
finite. -/
theorem finite_reachable_circuits {A : Type*} [Fintype A] (D : ℕ) :
    Set.Finite (Set.univ : Set (Fin D → A)) := Set.finite_univ

/-- **Gap in Lemma 1.3.**  If no circuit reachable within the depth budget attains the exact
energy, then there is a positive accuracy floor `ε` below which the curriculum success
region is unreachable — universality of the gate set does not repair this. -/
theorem accuracy_floor_of_finite_horizon
    {A : Type*} [Fintype A] (D : ℕ) (energy : (Fin D → A) → ℝ) (Eexact : ℝ)
    (h : ∀ c : Fin D → A, energy c ≠ Eexact) :
    ∃ ε > 0, ∀ c : Fin D → A, ε ≤ |energy c - Eexact| := by
  classical
  by_cases hempty : IsEmpty (Fin D → A)
  · exact ⟨1, one_pos, fun c => (hempty.false c).elim⟩
  · rw [not_isEmpty_iff] at hempty
    have hne : (Finset.univ : Finset (Fin D → A)).Nonempty := Finset.univ_nonempty
    set S : Finset ℝ := Finset.image (fun c => |energy c - Eexact|) Finset.univ with hS
    have hSne : S.Nonempty := hne.image _
    refine ⟨S.min' hSne, ?_, ?_⟩
    · rcases Finset.mem_image.mp (S.min'_mem hSne) with ⟨c, -, hc⟩
      rw [← hc]
      have : energy c - Eexact ≠ 0 := sub_ne_zero.mpr (h c)
      exact abs_pos.mpr this
    · intro c
      exact S.min'_le _ (Finset.mem_image_of_mem _ (Finset.mem_univ c))

/-- The same statement for an arbitrary finite set of reachable energies. -/
theorem accuracy_floor_of_finite_energy_set (R : Finset ℝ) (Eexact : ℝ) (h : Eexact ∉ R) :
    ∃ ε > 0, ∀ e ∈ R, ε ≤ |e - Eexact| := by
  classical
  rcases R.eq_empty_or_nonempty with rfl | hne
  · exact ⟨1, one_pos, by simp⟩
  · set S : Finset ℝ := R.image (fun e => |e - Eexact|) with hS
    have hSne : S.Nonempty := hne.image _
    refine ⟨S.min' hSne, ?_, ?_⟩
    · rcases Finset.mem_image.mp (S.min'_mem hSne) with ⟨e, he, hval⟩
      rw [← hval]
      have : e - Eexact ≠ 0 := sub_ne_zero.mpr (by rintro rfl; exact h he)
      exact abs_pos.mpr this
    · intro e he
      exact S.min'_le _ (Finset.mem_image_of_mem _ he)

end NeuroVQE
