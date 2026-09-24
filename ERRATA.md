# NeuroVQE drafts — audit of mathematical and reporting errors

This note lists the problems I found in the three supplied drafts

* `NuroVQE.pdf` — the PRX-style manuscript (referred to below as **M**),
* `NuroVQE_Ch_3_4.pdf` — the chapter draft "Mathematical Foundations and Hybrid
  Methodology" (**C**),
* `NuroVQE_System_Architecture.pdf` — the architecture/code document (**A**),

cross-checked against the supplied Colab notebook printout (**N**).

Every item marked **[verified]** has a machine-checked Lean proof in `RequestProject/Audit/`;
the theorem name is given.  Items marked **[editorial]** are inconsistencies or overclaims
that are not amenable to a formal check, but that a referee at the summit would raise.

---

## A. Claims that are correct (verified, keep them)

| # | Claim | Where | Lean theorem |
|---|-------|-------|--------------|
| A1 | Rayleigh–Ritz: a self-adjoint Hamiltonian has an eigenvalue `E₀` that lower-bounds `⟨ψ|H|ψ⟩` for every unit `ψ`, hence bounds the VQE objective uniformly in `θ` | M Eq. (1), C Eq. (1.1) | `NeuroVQE.variational_principle`, `NeuroVQE.vqe_objective_lower_bound` |
| A2 | Parameter-shift rule `∂E/∂θ = ½[E(θ+π/2) − E(θ−π/2)]` for a Pauli-generated rotation followed by a parameter-independent channel | C Thm. 1.1 | `NeuroVQE.parameter_shift_rule`, `NeuroVQE.zRot_expectation_trig_form` |
| A3 | "37% reduced depth" for depth 8 → 5 (exactly 37.5%) | M abstract | `NeuroVQE.depth_reduction_from_8_to_5` |
| A4 | The curriculum geometric sum `Σ_{c≤C} 2ε_c⁻² log(2/δ) = 2ε_C⁻²((1−η^{2C})/(1−η²))log(2/δ)` | M Eq. (A2), C Eq. (1.19) | `NeuroVQE.curriculum_geometric_sum` |
| A5 | `Λ(G) ∈ [0,1]` — but only under hypotheses the draft never states (`0 ≤ p_g ≤ 1`, `t_g ≥ 0`, `T₁,T₂ > 0`) | C Def. 1.3 | `NeuroVQE.survival_mem_Icc`, `NeuroVQE.survival_neg_of_error_rate_gt_one` |
| A6 | Exhaustive search over depth-`D` action sequences really does have `|A|^D` candidates | M contribution 2 | `NeuroVQE.card_action_sequences` |

---

## B. Errors that must be fixed

### B1. "42% fewer CNOT gates" is arithmetically impossible **[verified]**

Table II reports 4 CNOTs for the hardware-efficient ansatz and 3 for NeuroVQE-Hybrid.
That is a **25%** reduction, not 42%.  No integer CNOT count can give 42% relative to a
baseline of 4 (it would need 2.32 gates).

*Lean:* `cnot_reduction_from_4_to_3`, `cnot_reduction_ne_42_percent`,
`no_integer_cnot_count_gives_42_percent`.

**Fix:** state "25% fewer CNOT gates (3 vs 4)", or report the reduction against a baseline
whose CNOT count actually justifies the figure, and give both counts in the sentence.

### B2. The Haar fidelity density is mis-stated **[verified]**

Appendix A, Eq. (A4) prints `P_Haar(F) = (2^{2n} − 1)(1 − F)^{2^n − 2}`.
For a Hilbert space of dimension `N = 2^n` the correct density is

```
P_Haar(F) = (N − 1) (1 − F)^{N − 2}.
```

The correct expression integrates to 1 on `[0,1]`; the printed one integrates to `N + 1`,
so it is not a probability density, and any KL divergence computed against it is
meaningless.

*Lean:* `haar_density_normalized`, `draft_haar_density_integral`,
`draft_haar_density_not_normalized`.

### B3. Two incompatible definitions of expressibility, and an inverted objective **[verified]**

* M Eq. (9) defines `E_expr = 1 − (1/N_s²)Σ_{i,j}|⟨ψ(θ_i)|ψ(θ_j)⟩|² − F_Haar` and treats
  larger as better (Table II).
* M Eq. (11) and C Eq. (2.5) define `E_expr = D_KL(P_circuit ‖ P_Haar)`, for which
  **smaller** is better.

Both documents then minimise `f₃ = 1 − E_expr`.  Under the KL reading, `f₃` is strictly
decreasing in the divergence, so minimising `f₃` selects the circuits *furthest* from
Haar-random — the opposite of the stated goal.  Under the Eq. (9) reading the quantity is
not confined to `[0,1]`: a circuit that always prepares the same state gives
`E_expr = −F_Haar < 0` and `f₃ > 1`.

Consequently the `E_expr` column of Table II cannot be read: NeuroVQE's 0.61 versus UCCSD's
0.12 means "more expressible" under Eq. (9) and "less expressible" under Eq. (11).

*Lean:* `exprSampled_neg_of_constant_circuit`, `exprDeficit_strictAnti`,
`minimising_exprDeficit_maximises_divergence`.

**Fix:** pick one metric.  Recommended: keep the KL metric of Sim et al., set
`f₃ = D_KL(P_circuit ‖ P_Haar)` (to be minimised), state the estimator (fidelity histogram
with `N_s` samples, `i ≠ j` pairs only) and report it consistently in the table.

### B4. Hoeffding's inequality is applied without the range factor **[verified]**

M Eq. (A2) and C Eq. (1.16) use `P(|R̂_N − E[R]| ≥ δ) ≤ 2 exp(−2Nδ²)` for rewards that are
only assumed to lie in `[−R_fail, R_success]`.  That form of Hoeffding requires
observations in an interval of length ≤ 1.  With range `b = R_success + R_fail` the bound is

```
P(|R̂_N − E[R]| ≥ δ) ≤ 2 exp(−2Nδ²/b²),    hence   N_c ≥ (b²/(2δ²)) log(2/δ′),
```

so the sample complexity is `O(b²/ε_C² · log(1/δ′))`, not `O(1/ε_C²·log(1/δ′))`; the
constant matters because the reward range includes `R_success` and `R_fail`.
A single two-point reward taking values ±10 falsifies the printed inequality outright.

*Lean:* `hoeffding_without_range_factor_false`, `corrected_hoeffding_bound_is_vacuous_here`
(and `curriculum_geometric_sum` for the — correct — summation step).

### B5. "Global policy convergence" does not follow from the argument **[editorial]**

C Thm. 1.2 (and M Thm. 1) concludes that the agent "will converge to an optimal policy `π*`
that achieves chemical accuracy with probability ≥ 1 − δ".  The proof only bounds how well
an *empirical mean reward* estimates its expectation.  Concentration of an estimator says
nothing about (i) the policy reaching a global optimum, or (ii) the existence of an
architecture attaining `ε_C` within the depth budget.  Furthermore:

* Eq. (A1)/(1.14) is not the monotonic-improvement theorem.  The TRPO result bounds the
  *true return*, `η(π_new) ≥ L_{π_old}(π_new) − C·D_KL^max(π_new‖π_old)`; PPO's clipped
  surrogate is a heuristic approximation of that trust region with no monotonicity proof.
* M Thm. 1 states `O((1−γ)⁻¹ ε_C⁻² log(1/δ))` episodes, but the `1/(1−γ)` factor never
  appears in the derivation of Eq. (A2); the statement and its proof do not match.
* `γ` denotes both the discount factor (0.99) and the depth-penalty coefficient in Eq. (8).

**Fix:** downgrade to what is actually provable and state it honestly, e.g.:
"(i) under Axioms 1.1–1.3, `O(b²ε_C⁻² log(1/δ′))` episodes suffice to estimate the success
rate at every curriculum level to within `ε_c/2` with confidence `1 − δ′`; (ii) if the
success region is reachable within the depth budget, the curriculum is well defined; (iii)
PPO is used as a heuristic optimiser — no global optimality is claimed."

### B6. Curriculum reachability (C Lemma 1.3) does not follow from universality **[verified]**

Universality is a statement about circuits of unbounded depth; the MDP has a fixed horizon
`D_max`.  With a finite action set and a fixed horizon only finitely many architectures —
hence finitely many energies — are reachable, so unless some reachable circuit attains
`E_exact` exactly there is a strictly positive accuracy floor `ε`, and all curriculum
thresholds below it are unreachable.

*Lean:* `accuracy_floor_of_finite_horizon`, `accuracy_floor_of_finite_energy_set`.

**Fix:** replace Lemma 1.3 by an explicit assumption — "there exists an architecture with
`depth ≤ D_max` whose optimal energy satisfies `|E − E_exact| < ε_C`" — and note that for
UCCSD-reachable systems this can be checked a posteriori.  Alternatively let `D_max` grow
with the curriculum level.

### B7. Sign convention of the shaping reward is inconsistent **[verified]**

M Eq. (8) and C Eq. (2.3) use `−α ΔE` with `ΔE = E(s_{t+1}) − E(s_t)` (the *change*),
which rewards a decrease in energy — correct.  Axiom 1.3 and Lemma 1.4 then use
`ΔE(s,a) ≥ Δ_min > 0` and call `ΔE` the *energy improvement*.  Under that reading `−α ΔE`
penalises improvement: the term is strictly decreasing in the improvement.

*Lean:* `shapingTerm_pos_iff_energy_decreases`, `shapingTerm_strictAnti_in_improvement`,
`correctedShaping_strictMono`, `shaping_branch_pos`.

**Fix:** define once and for all `ΔE(s_t,a_t) := E(s_t) − E(s_{t+1}) ≥ 0` (improvement) and
write the shaping branch as `+α ΔE − β·CNOT(a_t) − γ_d·depth(a_t) − λ(1 − Λ)`.  Condition
(1.15) then does what it is meant to do (verified as `shaping_branch_pos`).

### B8. Complexity statements contradict each other **[verified]**

The abstract claims the hybrid search costs `O(N·G + T_RL)`, while Appendix B costs the GA
phase at `O(N·G·T_VQE)`.  A product of three quantities is not `O` of their sum: no
constant `C` satisfies `N·G·T ≤ C(N·G + T)` for all `N,G,T`.  Since every fitness
evaluation runs an inner VQE optimisation, `T_VQE` is the dominant factor and must appear
multiplicatively.

*Lean:* `product_cost_not_additive`.

**Fix:** report `O(N·G·T_VQE + N_ep·D_max·(n² + T_opt))` and drop the comparison with
`O(|A|^{D_max})`, which compares a heuristic's cost against exhaustive enumeration with an
optimality guarantee — the two are not comparable.

### B9. Table II statistics are mutually inconsistent **[verified]**

The hardware-efficient row reports error `4.2 ± 1.5` mHa together with a 65% success rate
at the 1.6 mHa threshold.  For *any* distribution with mean 4.2 and standard deviation
≤ 1.5, Chebyshev's inequality gives `P(error ≤ 1.6) ≤ 1.5²/2.6² ≈ 0.33`.  A 65% success
rate is impossible.  (The NeuroVQE-GA row, `1.5 ± 0.6` with 82%, is also difficult to
reconcile with any plausible error distribution.)

*Lean:* `success_rate_incompatible_with_reported_spread`.

**Fix:** report the median and inter-quartile range of the error distribution, plus the
raw success counts (`k / 100 runs`), instead of mean ± sd together with a success rate.

### B10. `SU(2ⁿ)` is the wrong codomain in Definition 1 **[verified]**

Definition 1 declares `U : Θ → SU(2ⁿ)`, but Definition 2's gate set contains `CNOT`, `CZ`
and `SWAP`; `CNOT` has determinant `−1`, so a circuit with an odd number of them is not in
`SU(2ⁿ)`.

*Lean:* `cnot_mem_unitaryGroup`, `cnot_det`, `cnot_det_ne_one`.

**Fix:** write `U : Θ → U(2ⁿ)` (global phase is irrelevant for expectation values).

---

## C. Reporting and reproducibility problems **[editorial]**

* **C1 — Qubit counts (M Table I).**  H₂/STO-3G is listed with 2 qubits; the Jordan–Wigner
  mapping of the 4 spin orbitals gives **4 qubits**, which is also what the supplied
  notebook prints (`n_qubits = 4`).  LiH (12 spin orbitals), BeH₂ (14) and H₂O (14) are
  listed as 4, 6 and 8 qubits; those numbers only make sense after freezing core orbitals
  and/or Z₂ tapering, which is never described.  Either state the active space and
  tapering explicitly or correct the counts.
* **C2 — Missing geometry (M Table I).**  The H₂O row has the placeholder "req" for the
  bond length, and no H–O–H angle.  The exact energies for the reduced spaces must also be
  regenerated once the active space is fixed.
* **C3 — Threshold mismatch.**  The manuscript's success criterion is 1.6 mHa; the notebook
  runs with `success_threshold = 1e-2` and `5e-3` Ha (6× to 10× looser).  All reported
  success rates must be recomputed at a single, stated threshold.
* **C4 — Unsupported success rates.**  The notebook's bond-length sweep reports failures at
  several geometries (e.g. 0.5 Å, 0.6 Å, 0.74 Å, 2.2 Å in the hybrid ablation), which is
  hard to reconcile with the 95% success rate of Table II.  Report the sweep as it is: it
  is a much more honest and more interesting result.
* **C5 — Optimizer inconsistency.**  Algorithm 1 (line 10) optimises parameters with
  COBYLA; C Remark 1.2 uses a BFGS update and calls "L-BFGS-B" a *stochastic* optimiser
  (it is a deterministic quasi-Newton method) and claims the update "guarantees convergence
  to a local minimum", which is false for noisy or shot-limited gradients.  Pick one
  optimiser per phase and describe its use of the parameter-shift gradients.
* **C6 — Algorithm 1 bug.**  Lines 13–14 read `if done then` / `end if` with an empty body,
  so the episode never terminates early, contradicting the termination rule of C §2.1.
  Insert `break`.
* **C7 — Expressibility estimator.**  Eq. (9) averages `|⟨ψ_i|ψ_j⟩|²` over all `N_s²`
  pairs, including the `N_s` diagonal pairs with fidelity 1, which biases the estimate by
  `1/N_s`.  Use the `i ≠ j` pairs (or state the correction).
* **C8 — GAT scaling claim.**  C §2.2 claims `O(|V| + |E|)` "linear" scaling versus `O(n²)`
  for a dense adjacency matrix.  For a circuit graph `|E|` counts entangling gates and can
  itself be `Θ(n²)` on an all-to-all topology; the claim holds only for sparse hardware
  topologies, which should be said.
* **C9 — Citations.**  Every citation in the manuscript renders as `[? ]`; the bibliography
  in the chapter draft is fine and should be merged in.
* **C10 — Typography.**  Eqs. (1), (4), (9), (A3) render the bra-kets duplicated
  (`⟨ψ|H|ψ|ψ|H|ψ⟩`), an artefact of the `\braket` macro; Table III shows raw `4*`/`6*`
  multirow markers.
* **C11 — Dates/attribution.**  The manuscript is dated 1 April 2026 with an anonymous
  "Quantum Machine Learning Research Group"; the chapter draft is dated 14 August 2026 and
  names the author and supervisor.  Unify before submission.

---

## D. What to do for the summit

The corrected, defensible version of the work is written up in `PROPOSAL.md`.  The short
version: the framework and the pipeline are a good idea; the theory should claim only the
concentration/estimation result and the (correct) parameter-shift and variational
statements; the experimental numbers should come from a single re-run at a single
threshold, reported as a bond-length sweep with explicit failures.

---

## E. Numerical confirmation of the audit

The audit items below have since been checked numerically as well as formally; the scripts
are in `experiments/`, the tables in `RESULTS.md`.

| Audit item | Numerical check | Outcome |
|---|---|---|
| Parameter-shift rule (correct, under a parameter-independent channel) | exact derivative vs shift rule in a Kraus-channel simulation | agrees to 2·10⁻¹² Ha; with an angle-dependent channel the bias is 9·10⁻⁵ Ha |
| Hoeffding without the range factor (false) | exact enumeration over 234 (n, ε) settings for rewards in {−1,+1} | printed bound violated in 216 settings, worst case 0.500 against a bound of 0.037; corrected bound never violated |
| Curriculum sample complexity | both formulas evaluated for a 5-level curriculum | 15,727 episodes (printed) vs 62,898 (corrected), a factor of 4 |
| Haar density of Appendix A | numerical integration of both prefactors | correct density integrates to 1.000000, printed one to 17.000 = N + 1 |
| Expressibility objective f₃ = 1 − E_expr (inverted) | KL to Haar measured for eight circuits | minimising f₃ selects a bare rotation layer, the least expressive circuit in the pool |
| Biased expressibility estimator | same circuit at 200 … 50,000 sampled pairs | KL estimate falls from 0.056 to 0.00043, a factor of 128 |
| "42% fewer CNOTs" (impossible) | measured gate counts at equal accuracy | discovered circuits use 3 CNOTs, UCCSD 48 — a factor of 16 |
| Survival factor Λ(G) ∈ [0,1] | computed for 1–8 layers, and compared with simulated fidelity on 300 circuits | in [0,1] and monotone; correlates with fidelity at Pearson 0.95 and was a lower bound in 300/300 cases |
| Per-geometry failures in the notebook | transfer of one architecture across the sweep at 5 and 50 optimiser restarts | failures at 5 restarts (7/27) disappear at 50 (27/27): they are optimiser failures, not expressivity failures |
