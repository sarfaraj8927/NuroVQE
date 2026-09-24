# What we can actually measure — and what it showed

This answers the question "what experimental things can we do here, and can we show the
method works?".  Section A is the menu of experiments that are possible with classical
compute only.  Section B is what was run for this repository, with the headline numbers.
Section C is what genuinely needs resources we do not have here.  Section D says, bluntly,
which claims the measurements support and which they do not.

All the code is in `experiments/`, all the raw output in `experiments/results/*.json`, and
the full tables in [`RESULTS.md`](RESULTS.md), which is generated from the JSON by
`experiments/make_report.py` — no number in the report is typed by hand.

```
python3 experiments/gen_hamiltonians.py     # PySCF + OpenFermion -> data/h2_hamiltonians.json
OMP_NUM_THREADS=1 python3 experiments/exp0_validation.py
OMP_NUM_THREADS=1 python3 experiments/exp1_parameter_shift.py
OMP_NUM_THREADS=1 python3 experiments/exp2_search.py        # ~40 min on 8 cores
OMP_NUM_THREADS=1 python3 experiments/exp3_sweep.py
OMP_NUM_THREADS=1 python3 experiments/exp4_noise.py
python3 experiments/exp5_statistics.py
OMP_NUM_THREADS=1 python3 experiments/exp6_expressibility.py
OMP_NUM_THREADS=1 python3 experiments/exp7_shots.py
OMP_NUM_THREADS=1 python3 experiments/exp8_device_aware.py
OMP_NUM_THREADS=1 python3 experiments/exp9_cost_aware_rl.py
OMP_NUM_THREADS=1 python3 experiments/exp10_amortised.py
python3 experiments/make_report.py          # regenerates RESULTS.md
```

---

## A. The menu

| # | Question | How it is answered | Cost |
|---|---|---|---|
| 0 | Is the simulator itself right? | Compare against PySCF RHF/FCI and against a second, independent simulation path (density matrix vs statevector) | seconds |
| 1 | Is the parameter-shift rule exact under noise? | Analytic derivative vs shift rule in a full Kraus-channel simulation, with and without angle-dependent noise | seconds |
| 2 | Does the search beat the alternatives *at equal budget*? | Random / RL / GA / hybrid, identical search space and evaluation budget, against hardware-efficient and UCCSD baselines at matched optimiser effort | ~40 min on 8 cores |
| 3 | Does it work across the whole potential-energy curve, and does one discovered circuit transfer? | 27 geometries × 5 seeds; then freeze the best architecture and re-optimise only its parameters everywhere else | ~15 min |
| 4 | Is the noise model doing anything? | Λ(G) against simulated fidelity on 300 circuits; search with and without the Λ penalty, scored on noisy energy | ~20 min |
| 5 | Are the statistics reported correctly? | Exact binomial intervals, Fisher tests, bootstrap; exact enumeration of the Hoeffding tail | seconds |
| 6 | Is expressibility measured correctly, and is the objective pointing the right way? | KL to the Haar fidelity density; estimator bias vs sample budget; which circuit the objective actually selects | ~3 min |
| 7 | What would a device run cost? | Shot budget for 1.6 mHa standard error, verified by simulated measurement; bias induced by the device noise model | ~2 min |
| 8 | Does device awareness pay on a *heterogeneous* chip? | Per-link error rates, then a layout stage that picks the qubit relabelling maximising Λ(G); paired against the default layout on the noisy simulator | ~35 min on 8 cores |
| 9 | Can one learner replace the GA → RL handoff? | Same policy, space and budget, two rewards: `error + 1e-5·cost` against the accuracy-constrained reward | ~10 min on 8 cores |
| 10 | What does a whole potential-energy curve cost? | Warm-started continuation and architecture transfer over 27 geometries, everything charged in energy evaluations, crossover computed | ~25 min |

Everything in that table is *classical*: 4 qubits, dense 16×16 linear algebra, exact.
No hardware, no cloud credits, no approximation.

---

## B. What was run, and what it showed

**0. The simulator is trustworthy.**  ⟨HF|H|HF⟩ matches the PySCF RHF energy to 9·10⁻¹⁶ Ha
and the lowest eigenvalue of the qubit Hamiltonian matches PySCF FCI to 2·10⁻¹⁵ Ha at all
27 geometries.  The noiseless density-matrix path reproduces the statevector path to 10⁻¹⁷.
Parameter-shift and finite-difference gradients agree to 8·10⁻¹² Ha.

**1. The parameter-shift theorem holds, and its stated limitation is real.**  Under a
parameter-independent channel the shift rule is exact to 2·10⁻¹² Ha and the energy is a
perfect sinusoid in each angle (fit residual 5·10⁻¹⁶ Ha).  Make the depolarizing strength
angle-dependent and the same estimator is biased by 9·10⁻⁵ Ha, about 6% of chemical
accuracy.  This is the first claim of the theory section, confirmed numerically as well as
formally.

**2. The search works; the honest comparison is more interesting than "we win".**
At 132 circuit evaluations per run, 8 geometries × 20 seeds:

* RL-only 160/160 successes, GA-only 125/160, GA+RL 129/160, random search 149/160.
* The GA branch finds *cheaper* circuits when it succeeds (median 3 CNOTs, depth 5) than
  the RL branch (4 CNOTs, depth 6) — the multi-objective pressure buys circuit cost, not
  success rate.
* The hybrid is **not** better than RL alone here (p = 2·10⁻¹⁰ against it), and not
  distinguishable from GA alone (p = 0.68).  On a 4-qubit problem there is very little for
  a local refinement stage to do.
* A one-layer hardware-efficient ansatz with 30 restarts also reaches 80/80 with 3 CNOTs,
  at *fewer* energy evaluations than the search.  On H₂ the search does not beat a good
  hand-designed ansatz; what it does is find an equally cheap circuit without being told
  the layer count.
* UCCSD reaches chemical accuracy everywhere but needs 48 CNOTs and depth 72 — 16× the
  two-qubit count of the discovered circuits.  This is the correct, measured version of the
  draft's "42% fewer CNOT gates" claim, which was arithmetically impossible.
* **The experiments changed the method.**  Plain three-objective Pareto domination lets the
  cheap-but-inaccurate corner of the front survive, and the population collapses onto it:
  104/160 instead of 125/160 (Fisher p = 0.013).  The search now uses accuracy-constrained
  domination, and that relation is proved to be a strict partial order in
  `RequestProject/Audit/ExperimentProtocol.lean`, so non-dominated sorting stays well
  defined.

**3. It works across the whole curve, and the architecture transfers.**  122/135 runs reach
chemical accuracy over 27 geometries from 0.40 Å to 3.00 Å, best-in-5 error ≤ 2·10⁻¹¹ Ha
everywhere, typically with 3 CNOTs.  Freezing the 3-CNOT architecture found at 0.70 Å and
re-optimising only its parameters reaches chemical accuracy at **27/27** geometries with 50
restarts — but only 7/27 with 5 restarts.  The failure at 5 restarts is an optimiser
failure, not an expressivity failure: the same architecture, better initialised, is exact
everywhere.  Any claim of the form "this ansatz does not work at bond length *r*" has to
control for restarts, and the draft's per-geometry failures are exactly of this kind.

**4. The noise surrogate is good; optimising against it changes little here.**  Over 300
random circuits Λ(G) tracks the simulated fidelity with Pearson 0.95 / Spearman 0.97 and was
a *lower* bound in 300/300 cases (mean gap 0.038, worst 0.134).  So Λ is a sound, cheap,
conservative proxy.  Switching the Λ penalty on changes the median noisy-energy error from
0.0425 Ha to 0.0419 Ha and does not change the median CNOT count: on a problem whose
solutions already use 3 CNOTs there is nothing left to save.  Noise awareness has to be
demonstrated on a problem where the accuracy-optimal circuit is *not* already the cheapest.

**5. The statistics.**  Every success count is reported as k/n with an exact
Clopper–Pearson interval and head-to-head Fisher tests (full table in `RESULTS.md`).  For
the concentration bound: enumerating the exact distribution of the empirical mean of n
rewards in {−1,+1} over 234 (n, ε) settings, the bound as printed in the draft
(2exp(−2nε²)) is violated in 216 of them — worst case, a true probability of 0.5 against a
bound of 0.037 — while the corrected bound 2exp(−2nε²/b²) with b = 2 is never violated.
For a 5-level curriculum the correction multiplies the required episode count by 4
(15,727 → 62,898).  This is the numerical counterpart of the Lean counterexample in
`RequestProject/Audit/Concentration.lean`.

**6. Expressibility.**  KL to the Haar fidelity density ranks the ansätze sensibly
(`hea-3` 8·10⁻⁴, `hea-1` 1.6·10⁻², a bare rotation layer 0.68).  The estimator is strongly
biased at small sample budgets: 0.056 at 200 sampled pairs against 0.00043 at 50,000 — a
factor of 128, so any reported expressibility number is meaningless without its sample
count.  And the draft's third objective, f₃ = 1 − E_expr minimised alongside error and
cost, selects the bare rotation layer — the *least* expressive circuit in the pool.  The
sign is wrong, exactly as the audit said.  The Appendix-A Haar density integrates to 17 =
N + 1 rather than 1, also confirmed numerically.

**7. What a device run would cost.**  With variance-proportional shot allocation, a
standard error of 1.6 mHa on H₂/STO-3G costs ≈ 4.8·10⁴ shots, and the simulated measurement
rounds reproduce that standard error (1.5–1.8 mHa measured).  The shot cost is nearly
identical for all four ansätze because it depends on the Hamiltonian and the optimal state,
not on the circuit.  The *noise bias* is what separates them: +0.043 Ha for a 3-CNOT
circuit, +0.179 Ha for 9 CNOTs, +0.728 Ha for UCCSD's 48 CNOTs.  All exceed chemical
accuracy on this noise model, so unmitigated VQE on H₂ misses the target at any shot
budget — but the shallow circuit misses by 17× less.  That is the quantitative case for
searching for shallow circuits, and it also means the honest way to present hardware
results is with error mitigation stated and measured.

---

## C. What cannot be done here

* **Real hardware.**  No backend access: all noise is a model (depolarizing + amplitude and
  phase damping with stated rates), not a calibration snapshot of a device.
* **Larger molecules.**  LiH (12 spin orbitals) and BeH₂ (14) need sparse or tensor-network
  simulation and a stated active space/tapering scheme; the dense 2ⁿ×2ⁿ code here is written
  for 4–10 qubits.  Scaling is the natural next milestone, and the claim "the method scales"
  is not tested by anything in this repository.
* **A full PPO + graph-attention agent.**  The RL used here is an autoregressive softmax
  policy over the block pool trained with REINFORCE and a moving-average baseline.  It is a
  genuine learned policy, but it is not the architecture the proposal describes, and no
  claim about graph attention is supported by these runs.
* **Barren-plateau scaling.**  Gradient-variance-versus-qubit-count curves need 10–20 qubit
  simulations to say anything.

## D. What the evidence supports

Supported, with numbers:

1. The simulator, the Hamiltonians and the gradient machinery are correct (§1, §2 of `RESULTS.md`).
2. Automated search finds 3-CNOT, depth-5 circuits that reach chemical accuracy on H₂ at
   every geometry in 0.40–3.00 Å, with 16× fewer two-qubit gates than UCCSD (§3, §4).
3. One discovered architecture covers the entire curve under parameter re-optimisation (§4).
4. Λ(G) is a conservative, well-correlated proxy for circuit fidelity (§5).
5. Shallow circuits are dramatically less biased under a realistic noise model (§8).
6. The audit's corrections are not pedantry: the Hoeffding bound as printed is violated in
   216 enumerated cases, the expressibility objective selects the least expressive circuit,
   and the Haar density is off by a factor of N + 1 (§6, §7).

Not supported by these experiments, and therefore not claimed:

1. That the GA+RL hybrid beats its own components — at this scale it does not.  (Superseded
   by experiment 9: the hybrid has been replaced by one accuracy-constrained learner, which
   does beat the reward it replaces; see §E.)
2. That the search beats a well-tuned hardware-efficient ansatz on H₂ — at matched optimiser
   budget it does not; it matches it without being told the architecture.  (Superseded by
   experiment 10 at the level of a whole curve; per geometry the statement still stands.)
3. That the Λ penalty improves the discovered circuits — on H₂ the effect is within noise.
   (Still true as stated.  Experiment 8 shows where device knowledge does pay: a layout
   stage on a chip with heterogeneous link errors, not a penalty inside the reward.)
4. Anything about molecules larger than H₂, about real hardware, or about the specific
   PPO/GAT architecture.

The right way to present this at the summit is (2), (3) and (5) as the positive result, (7)
as the motivation, and the three negatives above stated openly as the reason the next phase
is LiH/BeH₂ with device-calibrated noise — where the trade-offs the method is designed for
actually bite.

---

## E. The redesign experiments (8–10)

Sections A–D answered "does the method work as described?".  These three answer the next
question: *what do we change so that it does what the proposal wants?*  The changes
themselves, and the reasoning behind them, are in [`REDESIGN.md`](REDESIGN.md); the
measurements are §9–§11 of [`RESULTS.md`](RESULTS.md).

**8. Device-aware layout on a heterogeneous chip** (`exp8_device_aware.py`).  A 4-qubit ring
with per-link two-qubit error rates (bad link `p₂ = 0.10`, good link `p₂ = 0.002`), which is
what a calibration snapshot looks like.  A discovered architecture is a logical object, so
the pipeline chooses the logical-to-physical qubit assignment that maximises `Λ(G)`; the
relabelling leaves the ideal energy invariant, which the script asserts numerically, so it
costs no quantum time.  Over 120 runs the median noisy energy error falls from 0.1002 Ha to
0.0508 Ha, the number of runs placing a gate on the bad link falls from 110 to 0, and the
paired comparison is 120 wins to 0 (sign test p = 1.5·10⁻³⁶).  Putting the same calibration
data inside the search *reward* instead does not survive the run-to-run spread.

**9. One accuracy-constrained learner** (`exp9_cost_aware_rl.py`).  8 geometries × 20 seeds,
same policy, same space, 132 circuit evaluations per run; the only difference between the
arms is the reward.  Both reach 160/160 successes, but the accuracy-constrained reward
returns a median of 3 CNOTs and depth 6 against 4 and 7, and wins the paired comparison 63
to 34 (p = 0.0042).  One learner now matches the success rate of the RL ablation and the
circuit cost of the evolutionary one, so the two-stage hybrid is no longer needed.

**10. The cost of a whole curve** (`exp10_amortised.py`).  27 geometries, every arm charged
in energy evaluations including restarts and the architecture search.  Warm-started
continuation takes the hand-designed ansatz from 26/27 at 605,253 evaluations to 27/27 at
32,472; the transferred architecture with a cheap search inner loop reaches 27/27 at 13,053
including its own search, and repays that search after 6.3 geometries.  Two honest caveats:
the continuation, not the search, is the biggest single win, and with the expensive inner
loop (three restarts per candidate) the search would not repay itself within this curve.

**What these three do not show.**  Nothing about molecules larger than H₂, nothing about a
real device (the calibration numbers are invented, only their *structure* is realistic),
and nothing about routing: the layout stage relabels qubits, it does not insert SWAPs.
