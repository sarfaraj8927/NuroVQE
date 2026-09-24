import Mathlib

/-!
# The four redesign decisions, and the facts they rest on

`REDESIGN.md` proposes changing the NeuroVQE system so that the goals of the proposal are
actually met rather than asserted.  Four of those changes make a mathematical claim, and
each is checked here.

1. **Score circuits by the noisy energy, and use `Λ(G)` as its surrogate.**  Under a global
   depolarizing channel with survival probability `Λ`, the measured energy is
   `Λ·E + (1 − Λ)·m` with `m` the maximally-mixed expectation, so the noise bias is exactly
   `(1 − Λ)·|m − E|`: it is *proportional* to `1 − Λ` and vanishes only with it
   (`depolarizing_bias`, `depolarizing_bias_antitone`).  This is why the `Λ` penalty belongs
   in the objective — and also why it changes nothing when all candidate circuits have
   nearly the same `Λ`, which is what the H₂ experiment measured.

2. **Charge the search once and amortise it over the whole potential-energy curve.**  If a
   search costs `cSearch` and each subsequent geometry costs `cTransfer` (re-optimising the
   transferred architecture, warm-started) against `cBase` for the per-geometry baseline,
   the amortised cost is lower exactly for `m > cSearch / (cBase − cTransfer)` geometries
   (`amortised_crossover`).  The benchmark must therefore report the crossover count, not a
   single-geometry comparison.

3. **Grow the budget instead of assuming reachability.**  The reachability lemma of the
   draft is false at a fixed depth budget (`Reachability.lean`).  With a nested sequence of
   search spaces the attainable error is antitone in the budget
   (`attainable_error_antitone`), so a curriculum that *escalates* the budget cannot get
   stuck at a level's accuracy floor: reachability becomes a property the schedule enforces
   rather than a hypothesis the theory assumes.

4. **Use one accuracy-constrained reward instead of an evolutionary/RL handoff.**  The
   reward `r(e,c) = B − w·c` for feasible circuits and `−e` for infeasible ones induces
   exactly the accuracy-constrained preference whose strict-partial-order property is
   checked in `ExperimentProtocol.lean`: feasible beats infeasible
   (`reward_feasible_beats_infeasible`), feasible circuits are ranked by cost
   (`reward_feasible_ranks_by_cost`), and infeasible ones by error
   (`reward_infeasible_ranks_by_error`).
-/

namespace NeuroVQE.Redesign

/-! ## 1.  Why the noise objective has to be the noisy energy -/

/-- Expectation value of an observable after a global depolarizing channel of survival
probability `lam`: the state is kept with probability `lam` and replaced by the maximally
mixed state, whose expectation is `m`. -/
def noisyEnergy (lam e m : ℝ) : ℝ := lam * e + (1 - lam) * m

/-- The noise bias is exactly `(1 − Λ)·|m − E|`. -/
theorem depolarizing_bias {lam : ℝ} (hlam : lam ≤ 1) (e m : ℝ) :
    |noisyEnergy lam e m - e| = (1 - lam) * |m - e| := by
  have h : noisyEnergy lam e m - e = (1 - lam) * (m - e) := by
    simp only [noisyEnergy]; ring
  rw [h, abs_mul, abs_of_nonneg (by linarith : (0:ℝ) ≤ 1 - lam)]

/-- Increasing the survival probability never increases the bias: minimising `1 − Λ(G)` is
minimising an upper-bound-free, exact expression for the depolarizing noise bias. -/
theorem depolarizing_bias_antitone {lam₁ lam₂ : ℝ} (h : lam₁ ≤ lam₂) (h₂ : lam₂ ≤ 1)
    (e m : ℝ) : |noisyEnergy lam₂ e m - e| ≤ |noisyEnergy lam₁ e m - e| := by
  rw [depolarizing_bias h₂, depolarizing_bias (h.trans h₂)]
  exact mul_le_mul_of_nonneg_right (by linarith) (abs_nonneg _)

/-- How much a `Λ`-penalty can possibly buy: the difference in noise bias between two
circuits is `|Λ₁ − Λ₂|·|m − E|`.  If the candidate circuits of a problem all have nearly
the same survival probability, no weighting of the penalty can improve the noisy energy by
more than that — which is exactly why the penalty measurably changed nothing on H₂, where
every accurate circuit already used three CNOTs. -/
theorem depolarizing_bias_gap {lam₁ lam₂ : ℝ} (h₁ : lam₁ ≤ 1) (h₂ : lam₂ ≤ 1) (e m : ℝ) :
    |(|noisyEnergy lam₁ e m - e| - |noisyEnergy lam₂ e m - e|)|
      = |lam₁ - lam₂| * |m - e| := by
  rw [depolarizing_bias h₁, depolarizing_bias h₂, ← sub_mul, abs_mul]
  congr 1
  · rw [show (1 - lam₁) - (1 - lam₂) = lam₂ - lam₁ by ring, abs_sub_comm]
  · exact abs_abs _

/-! ## 2.  Amortising the search over a potential-energy curve -/

/-- Total cost of the proposed workflow on `m` geometries: one search plus one warm-started
re-optimisation per geometry. -/
def amortisedCost (cSearch cTransfer m : ℝ) : ℝ := cSearch + m * cTransfer

/-- The workflow is cheaper than running the per-geometry baseline exactly when the number
of geometries exceeds `cSearch / (cBase − cTransfer)`. -/
theorem amortised_crossover {cSearch cTransfer cBase m : ℝ} (h : cTransfer < cBase) :
    amortisedCost cSearch cTransfer m < m * cBase ↔ cSearch / (cBase - cTransfer) < m := by
  have hpos : 0 < cBase - cTransfer := by linarith
  rw [div_lt_iff₀ hpos, amortisedCost]
  constructor <;> intro hh <;> nlinarith

/-! ## 3.  Budget escalation replaces the reachability hypothesis -/

/-- The best error attainable inside a finite, non-empty set of candidate circuits. -/
noncomputable def attainableError {α : Type*} (S : Finset α) (hS : S.Nonempty)
    (err : α → ℝ) : ℝ := S.inf' hS err

/-- Enlarging the search space (a longer depth budget, a bigger gate pool) can only lower
the attainable error.  A curriculum that escalates the budget therefore never has to assume
that the target is reachable at a fixed budget — the accuracy floor is monotone in the
budget, which is what the draft's reachability lemma wrongly claimed to follow from
universality. -/
theorem attainable_error_antitone {α : Type*} {S T : Finset α} (err : α → ℝ)
    (hS : S.Nonempty) (hST : S ⊆ T) :
    attainableError T (hS.mono hST) err ≤ attainableError S hS err :=
  Finset.inf'_mono err hST hS

/-- Consequently, if some level of the curriculum meets the accuracy target, every later
level does too: the schedule is monotone, so no level can lose an already-achieved target. -/
theorem target_persists {α : Type*} {S T : Finset α} (err : α → ℝ) {t : ℝ}
    (hS : S.Nonempty) (hST : S ⊆ T) (h : attainableError S hS err ≤ t) :
    attainableError T (hS.mono hST) err ≤ t :=
  (attainable_error_antitone err hS hST).trans h

/-! ## 4.  One accuracy-constrained reward instead of a two-stage handoff -/

/-- The single-learner reward: a feasible circuit (error at most the target `t`) is paid a
bonus `B` reduced by `w` per unit of hardware cost; an infeasible one is paid `−e`. -/
noncomputable def constrainedReward (t B w e c : ℝ) : ℝ :=
  if e ≤ t then B - w * c else -e

/-- Any feasible circuit whose cost bonus has not been exhausted (`w·c < B`) is preferred to
every infeasible one, for a non-negative accuracy target. -/
theorem reward_feasible_beats_infeasible {t B w e₁ c₁ e₂ c₂ : ℝ} (ht : 0 ≤ t)
    (h₁ : e₁ ≤ t) (h₂ : ¬ e₂ ≤ t) (hB : w * c₁ < B) :
    constrainedReward t B w e₂ c₂ < constrainedReward t B w e₁ c₁ := by
  simp only [constrainedReward, if_pos h₁, if_neg h₂]
  push_neg at h₂
  linarith

/-- Among feasible circuits the reward is a strictly decreasing function of hardware cost:
this is the pressure that the multi-objective stage used to supply. -/
theorem reward_feasible_ranks_by_cost {t B w e₁ c₁ e₂ c₂ : ℝ} (hw : 0 < w)
    (h₁ : e₁ ≤ t) (h₂ : e₂ ≤ t) :
    constrainedReward t B w e₁ c₁ < constrainedReward t B w e₂ c₂ ↔ c₂ < c₁ := by
  simp only [constrainedReward, if_pos h₁, if_pos h₂]
  constructor <;> intro h
  · exact lt_of_mul_lt_mul_left (by linarith) hw.le
  · have := mul_lt_mul_of_pos_left h hw
    linarith

/-- Among infeasible circuits the reward ranks by accuracy alone, so cost never buys a
worse-than-target circuit a better score. -/
theorem reward_infeasible_ranks_by_error {t B w e₁ c₁ e₂ c₂ : ℝ}
    (h₁ : ¬ e₁ ≤ t) (h₂ : ¬ e₂ ≤ t) :
    constrainedReward t B w e₁ c₁ < constrainedReward t B w e₂ c₂ ↔ e₂ < e₁ := by
  simp only [constrainedReward, if_neg h₁, if_neg h₂, neg_lt_neg_iff]

end NeuroVQE.Redesign
