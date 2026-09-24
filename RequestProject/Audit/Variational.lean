import Mathlib

/-!
# The Rayleigh–Ritz variational principle (Eq. (1) and Eq. (1.1))

The starting point of both drafts is the variational bound

  `E₀ ≤ min_θ ⟨ψ(θ)| H |ψ(θ)⟩`.

We verify the underlying fact in finite dimensions: for a self-adjoint (symmetric) operator
`H` there is an eigenvalue `E₀` that lower-bounds the expectation value `⟨ψ| H |ψ⟩` on every
unit vector, so in particular it lower-bounds the VQE objective and its minimum over the
variational parameters.
-/

namespace NeuroVQE

open scoped InnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℂ E] [FiniteDimensional ℂ E]
  [Nontrivial E]

/-- **Correct.**  Rayleigh–Ritz: a symmetric operator on a nontrivial finite-dimensional
complex inner product space has an eigenvalue `E₀` bounding the expectation value of every
unit vector from below. -/
theorem variational_principle {H : E →ₗ[ℂ] E} (hH : H.IsSymmetric) :
    ∃ E₀ : ℝ, Module.End.HasEigenvalue H (E₀ : ℂ) ∧
      ∀ ψ : E, ‖ψ‖ = 1 → E₀ ≤ RCLike.re (inner ℂ (H ψ) ψ) := by
  classical
  set f : {x : E // x ≠ 0} → ℝ :=
    fun x => RCLike.re (inner ℂ (H (x : E)) (x : E)) / ‖(x : E)‖ ^ 2 with hf
  refine ⟨⨅ x, f x, hH.hasEigenvalue_iInf_of_finiteDimensional, ?_⟩
  intro ψ hψ
  have hψ0 : ψ ≠ 0 := by
    intro h; rw [h] at hψ; simp at hψ
  have hbdd : BddBelow (Set.range f) := by
    let T : E →L[ℂ] E := LinearMap.toContinuousLinearMap H
    refine ⟨-‖T‖, ?_⟩
    rintro _ ⟨x, rfl⟩
    have hx : (0 : ℝ) < ‖(x : E)‖ := norm_pos_iff.mpr x.2
    have h1 : |RCLike.re (inner ℂ (H (x : E)) (x : E))| ≤ ‖H (x : E)‖ * ‖(x : E)‖ :=
      le_trans (RCLike.abs_re_le_norm _) (norm_inner_le_norm _ _)
    have h2 : ‖H (x : E)‖ ≤ ‖T‖ * ‖(x : E)‖ := by
      simpa [T] using (LinearMap.toContinuousLinearMap H).le_opNorm (x : E)
    have h3 : -(‖T‖ * ‖(x : E)‖ ^ 2) ≤ RCLike.re (inner ℂ (H (x : E)) (x : E)) := by
      nlinarith [abs_le.mp h1, hx.le, norm_nonneg (H (x : E))]
    show -‖T‖ ≤ RCLike.re (inner ℂ (H (x : E)) (x : E)) / ‖(x : E)‖ ^ 2
    rw [le_div_iff₀ (by positivity)]
    nlinarith
  have hle := ciInf_le hbdd (⟨ψ, hψ0⟩ : {x : E // x ≠ 0})
  simpa [hf, hψ] using hle

/-- The VQE objective is bounded below by that eigenvalue, uniformly in the variational
parameters: this is the content of Eq. (1). -/
theorem vqe_objective_lower_bound {H : E →ₗ[ℂ] E} (hH : H.IsSymmetric)
    {Θ : Type*} (ψ : Θ → E) (hψ : ∀ θ, ‖ψ θ‖ = 1) :
    ∃ E₀ : ℝ, Module.End.HasEigenvalue H (E₀ : ℂ) ∧
      ∀ θ : Θ, E₀ ≤ RCLike.re (inner ℂ (H (ψ θ)) (ψ θ)) := by
  obtain ⟨E₀, hev, hbound⟩ := variational_principle hH
  exact ⟨E₀, hev, fun θ => hbound (ψ θ) (hψ θ)⟩

end NeuroVQE
