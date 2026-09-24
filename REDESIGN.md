# What to change so that the purposes are actually met

The audit (`ERRATA.md`) removed the claims that were wrong.  The experiments
(`EXPERIMENTS.md`, `RESULTS.md`) then showed that three of the *remaining*
claims, although not wrong, were not supported either: the GA + RL hybrid did
not beat its own components, a well-restarted hardware-efficient ansatz matched
the discovered circuits on H₂, and the Λ penalty changed nothing.  Deleting
those three claims leaves an honest proposal with a thin case.

This document answers the other question: **what do we change — in the
structure of the method, or in the engineering of the system — so that the
purposes are met rather than dropped?**

Sections 1–3 are the changes that are already implemented in this repository
and measured; every number in them comes from `RESULTS.md`, which is generated
from raw JSON.  Section 4 lists the changes that are designed but need
resources we do not have here.  Section 5 is the revised claim set for the
summit.

---

## 0. The purposes, restated

| # | Purpose | Test it must pass |
|---|---|---|
| P1 | Automatic ansatz design is *worth its cost* | The whole workflow, search included, must cost less than the hand-designed alternative at equal accuracy |
| P2 | The circuits are *device-specific* | Knowing the calibration data of the target chip must measurably improve the result on that chip |
| P3 | The hybrid search is *justified* | Whatever search we ship must beat its own ablations at equal budget |
| P4 | The theory is *sound* | Every stated theorem is proved; every assumption is labelled, and where possible enforced by construction |

Each of the four had failed by one of the measurements.  Each of the four is
recovered below by a change of design, not by a change of wording.

---

## 1. Structural changes

### S1 — Price the method per potential-energy curve, not per geometry  *(P1)*

*The problem.*  Measured per geometry, the search loses: a one-layer
hardware-efficient ansatz with 30 restarts reaches chemical accuracy at fewer
energy evaluations than a search that has to discover the architecture first.
That comparison is the one the draft implicitly made, and it is lost.

*The change.*  Make the unit of work the **campaign**, not the point: run the
architecture search once, then walk along the curve re-optimising only the
parameters of the transferred architecture, each geometry warm-started from the
previous one.  The workflow is cheaper than the baseline exactly when the
number of geometries exceeds `cSearch / (cBase − cTransfer)`; that inequality is
machine-checked (`NeuroVQE.Redesign.amortised_crossover`) and the crossover
number is now a *reported quantity* of every benchmark.

*The evidence* (`exp10_amortised.py`, §11 of `RESULTS.md`; 27 geometries,
0.40–3.00 Å, all arms charged in energy evaluations):

| arm | geometries at chemical accuracy | total energy evaluations |
|---|---|---|
| hardware-efficient, 30 cold restarts per geometry | 26/27 | 605,253 |
| hardware-efficient, warm-started continuation | 27/27 | 32,472 |
| NeuroVQE, transferred architecture + continuation, cheap inner loop | **27/27** | **13,053** (search included) |

The redesigned workflow is 2.5× cheaper than the best hand-designed baseline
and 46× cheaper than the protocol used until now, at full success.  Against the
warm-started baseline the one-off search cost is repaid after 6.3 geometries —
inside a single curve.

### S2 — Add a layout stage, and let the calibration data decide it  *(P2)*

*The problem.*  On a 4-qubit line with one uniform two-qubit error rate every
accurate circuit uses three CNOTs and they all have nearly the same `Λ`, so the
noise penalty has nothing to choose between.  That is not a bug in the penalty:
the difference in noise bias between two circuits is exactly
`|Λ₁ − Λ₂|·|m − E|` (`NeuroVQE.Redesign.depolarizing_bias_gap`), which is tiny
when the `Λ`s agree.  A device-aware objective needs a device on which the
choice exists.

*The change.*  Two parts.  (i) The noise model carries **per-link** error rates,
as a calibration snapshot does, instead of one number for all two-qubit gates.
(ii) A discovered architecture is treated as a *logical* object and the pipeline
gains a **layout stage**: the assignment of logical to physical qubits is chosen
to maximise `Λ(G)` from calibration data alone.  Relabelling does not change the
ideal energy — the script asserts this numerically — so the stage costs no
quantum time and no extra circuit evaluations.

*The evidence* (`exp8_device_aware.py`, §10 of `RESULTS.md`; 4-qubit ring, one
bad link at `p₂ = 0.10`, one good link at `p₂ = 0.002`, 120 runs):

| | default layout | Λ-optimal layout |
|---|---|---|
| median noisy energy error | 0.1002 Ha | **0.0508 Ha** |
| runs placing a gate on the bad link | 110/120 | **0/120** |
| paired wins / losses | — | 120 / 0 (sign test p = 1.5·10⁻³⁶) |

This is the noise awareness the earlier experiment could not demonstrate.  It
also relocates it: putting the same calibration data inside the *search reward*
changed the median noisy error from 0.0889 Ha to 0.1013 Ha — i.e. nothing, once
run-to-run spread is accounted for.  Device knowledge belongs in a cheap
deterministic stage, not in a stochastic objective.

### S3 — One accuracy-constrained learner instead of a GA → RL handoff  *(P3)*

*The problem.*  The RL ablation reached chemical accuracy in 160/160 runs but
returned 4-CNOT circuits; the evolutionary ablation returned 3-CNOT circuits but
succeeded only 125/160 times; the hybrid of the two inherited the worse of both
(129/160).  The cause is in the objective, not in the algorithms: the reward
`error + 10⁻⁵·cost` puts the cost term four orders of magnitude below chemical
accuracy, so the learner never removes a redundant entangler, while plain
multi-objective domination keeps cheap inaccurate circuits alive forever.

*The change.*  Drop the two-stage pipeline.  Score an infeasible circuit by its
error and a feasible one by `B − w·cost`, so that accuracy is a *constraint* and
cost is the objective inside the feasible set.  This is the same preference the
search's non-dominated sorting already uses, and it is the preference proved to
be a strict partial order in `ExperimentProtocol.lean`; the three properties of
the reward itself are `Redesign.reward_feasible_beats_infeasible`,
`reward_feasible_ranks_by_cost` and `reward_infeasible_ranks_by_error`.

*The evidence* (`exp9_cost_aware_rl.py`, §9 of `RESULTS.md`; 8 geometries × 20
seeds, same policy, same space, 132 circuit evaluations per run):

| reward | successes | median CNOTs | median depth |
|---|---|---|---|
| `error + 10⁻⁵·cost` | 160/160 | 4 | 7 |
| accuracy-constrained | **160/160** | **3** | **6** |

Paired over the 160 (geometry, seed) pairs the constrained reward is strictly
cheaper in 63 and strictly dearer in 34 (sign test p = 0.0042).  One learner now
matches the success rate of the RL ablation *and* the circuit cost of the
evolutionary ablation, so the hybrid is no longer needed to justify either — the
honest claim "the hybrid helps" is replaced by a simpler system that is measured
to help.

### S4 — Escalate the budget instead of assuming reachability  *(P4)*

*The problem.*  The curriculum reachability lemma is false at a fixed depth
budget: with a finite gate set only finitely many energies are reachable, so a
positive accuracy floor exists (`Reachability.lean`).  Carrying reachability as
an assumption is honest but leaves the curriculum unjustified.

*The change.*  Make the curriculum escalate the search space (depth budget and
gate pool) rather than only tightening the threshold, so that the search spaces
are *nested*.  The attainable error is then antitone in the level and a target
met at one level is met at every later one
(`Redesign.attainable_error_antitone`, `Redesign.target_persists`).
Reachability stops being an assumption about universality and becomes a property
the schedule enforces.

---

## 2. Engineering changes

| # | Change | Why | Status |
|---|---|---|---|
| E1 | **Warm-started continuation** along the curve: each geometry is initialised from the previous solution (`optimise(..., warm_start=...)`) | The apparent per-geometry failures of the draft were optimiser failures; cold restarts are the dominant cost | implemented, measured: 605,253 → 32,472 energy evaluations for the same ansatz, 26/27 → 27/27 |
| E2 | **Cheap inner loop during search** — one restart instead of three while comparing architectures, full effort only for the winner | The inner parameter optimisation, not the outer search, is where the cost is | implemented, measured: search cost 236,559 → 5,929 energy evaluations with no loss of transfer quality (27/27) |
| E3 | **Per-link noise model** (`NoiseModel.p2_map`) | A single `p₂` for all couplings hides exactly the structure a device-aware method is supposed to exploit | implemented (S2) |
| E4 | **Feasible-circuit archive** (`Problem.keep_archive`) — every circuit that reached the target is retained with its parameters | Those circuits are already paid for; discarding all but the best throws away the Pareto front the proposal promises to deliver | implemented |
| E5 | **Budget accounting in energy evaluations**, reported for every arm including restarts and search | "Circuit evaluations" hid a factor of 30 in restarts and made the baseline look expensive | implemented throughout `exp10` |
| E6 | **Corrected estimators**: Hoeffding with the reward-range factor `b²`, the expressibility objective with the sign that prefers Haar-like circuits, the normalised Haar density, the accuracy-constrained domination rule | Each was measurably wrong: 216 enumerated violations of the printed bound, an objective that selected the least expressive circuit, a density integrating to `N+1`, and a population collapse (104/160 vs 125/160) | implemented and machine-checked |
| E7 | **Reproducibility harness**: fixed protocol, seeds, raw JSON, and a report generated from it | No number in `RESULTS.md` is typed by hand, so the tables cannot drift from the data | implemented |

---

## 3. What this does to the four purposes

| Purpose | Before | After the changes |
|---|---|---|
| P1 — worth its cost | lost per geometry (search dearer than a tuned baseline) | **met per curve**: 13,053 vs 32,472 energy evaluations at 27/27, crossover 6.3 geometries |
| P2 — device-specific | no measurable effect (0.0425 → 0.0419 Ha) | **met**: 0.1002 → 0.0508 Ha, bad-link usage 110/120 → 0/120, p = 1.5·10⁻³⁶ |
| P3 — search justified | hybrid worse than its parts | **met by simplification**: one learner, 160/160 successes and 3-CNOT median, p = 0.0042 against the old reward |
| P4 — sound theory | reachability assumed, several claims withdrawn | **met**: reachability enforced by budget escalation; four further results machine-checked in `RequestProject/Audit/Redesign.lean` |

---

## 4. Designed, not yet measured (what the next phase is for)

1. **Larger molecules.**  LiH (12 spin orbitals) and BeH₂ (14) with a stated
   active space and qubit tapering, on a sparse or tensor-network simulator.
   Nothing here tests scaling, and the H₂ result cannot be extrapolated.
2. **Routing, not just relabelling.**  Layout choice is the cheapest half of
   device awareness; the other half is inserting SWAPs (or choosing entanglers)
   under a real coupling map, and searching architecture and routing jointly.
   The 24-permutation search used here is a special case that happens to be
   exhaustive at 4 qubits.
3. **Real calibration snapshots.**  The per-link model is the right *shape* but
   the numbers are invented.  A calibration file from a real backend, and a
   comparison of `Λ(G)` against that device's measured fidelities, is the
   deciding test of S2.
4. **Shot-frugal inner loop.**  E2 showed the inner loop dominates; the next
   lever is stochastic gradients / adaptive shot allocation, priced in shots
   rather than exact evaluations, with the corrected Hoeffding sample size.
5. **Error mitigation, measured.**  Every arm misses chemical accuracy on the
   noise model without mitigation; zero-noise extrapolation should be part of
   the pipeline and reported with its own overhead.
6. **PPO with a graph-attention encoder** — to be adopted only if it beats the
   simple policy used here at a scale where architecture matters.  At 4 qubits
   it does not, and no claim about it should be made.
7. **Barren plateaus.**  Gradient-variance scaling needs 10–20 qubits; until
   then the proposal should not use the phrase as a selling point.

---

## 5. The revised claim set for the summit

Say this, in this order:

1. *Automated, device-aware ansatz design, charged honestly.*  Over a 27-point
   H₂ potential-energy curve the full workflow — search, transfer, continuation
   — reaches chemical accuracy everywhere for 13,053 energy evaluations, against
   32,472 for the best hand-designed baseline and 605,253 for the per-geometry
   protocol.
2. *Device awareness that is worth something.*  On a chip with heterogeneous
   link errors, choosing the layout from calibration data halves the median
   energy error under noise (0.1002 → 0.0508 Ha) and removes every use of the
   bad link, at no quantum cost.
3. *A simpler search that is measurably better.*  One accuracy-constrained
   learner reaches 160/160 successes with 3-CNOT circuits, matching the best of
   both previous ablations; the two-stage hybrid is dropped because the data did
   not support it.
4. *Machine-checked foundations.*  Fifty-six theorems in `RequestProject/Audit/`
   across twelve modules, with no unproved step: the claims of the drafts that
   survive, explicit counterexamples to those that do not, and the four facts
   the redesign rests on.
5. *Stated limits.*  H₂ only, a modelled device, no hardware run, no scaling
   claim — and a specific plan (§4) for each of those gaps.

That set is defensible line by line, and it is a stronger claim than the draft's
because every item of it has a number attached and a script that regenerates it.
