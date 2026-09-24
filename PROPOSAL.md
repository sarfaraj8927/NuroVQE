# NeuroVQE — Automated, noise-aware design of quantum circuits for molecular simulation

**Innovation proposal for InnoQuest / ANVESHAN 2026**
Suggested track: *Inter-disciplinary Research* (alternatively *Engineering & Technology*)

Author: Sarfaraj · Supervisor: Dr. Soamdeep Singha · Vidyasagar University

---

## 1. The problem

The Variational Quantum Eigensolver (VQE) is today's leading way of estimating molecular
ground-state energies on noisy quantum hardware.  Its accuracy is decided almost entirely
by one human choice: the **ansatz**, i.e. the arrangement of gates in the parameterised
circuit.

* Chemistry-derived ansätze (UCCSD) are accurate but far too deep for present devices.
* Hardware-efficient ansätze are shallow but inaccurate and prone to barren plateaus.
* Adaptive methods (ADAPT-VQE) need problem-specific operator pools and heavy classical
  optimisation.

Ansatz design is therefore a bottleneck: it is done by hand, per molecule, per device.

## 2. The proposed innovation

**NeuroVQE** automates ansatz design as a search problem, and does it in a way that is
aware of the *actual* noise and connectivity of the target device:

1. **Circuit construction as a finite-horizon decision process.**  A circuit is built gate
   by gate; the state is the circuit graph plus the current energy estimate, depth and
   remaining depth budget; the action is "add gate `g` on qubit(s) `q`".
2. **Global exploration with NSGA-II.**  A population of architectures is evolved against
   three objectives — energy error, circuit cost (depth and two-qubit gate count) and
   distance from Haar-random behaviour — producing a Pareto front of trade-offs rather
   than a single design.
3. **A single accuracy-constrained learner.**  Rather than handing elite architectures
   from an evolutionary stage to a separate refinement agent, one agent is trained on a
   reward in which accuracy is a *constraint* and hardware cost is the objective inside
   the feasible set.  Measured against the two-stage arrangement this is both simpler and
   better (§4); the earlier hybrid is dropped because the data did not support it.
4. **Noise awareness where it pays.**  States are density matrices evolved through CPTP
   channels with **per-link** error rates, as a calibration snapshot provides.  A discovered
   architecture is a *logical* object, so the pipeline ends with a **layout stage** that
   assigns logical to physical qubits so as to maximise the survival factor `Λ(G)`.  The
   assignment does not change the ideal energy, so it costs no quantum time.
5. **Campaign-level operation.**  The unit of work is a potential-energy curve, not a single
   geometry: the architecture is searched once and then transferred along the curve with
   warm-started parameter re-optimisation, and the benchmark reports the number of
   geometries after which the one-off search cost is repaid.

The output is not one circuit but a *device-specific* set of shallow circuits with measured
accuracy/cost trade-offs, already mapped onto the target chip.

## 3. Theoretical foundation — what is proved, and how

A distinguishing feature of this proposal is that its mathematical claims have been
**machine-checked in the Lean 4 proof assistant** (sources in `RequestProject/Audit/`,
all proofs complete, no gaps).  This is unusual for a quantum-machine-learning project and
is itself part of the contribution: every statement below is either formally verified, or
explicitly labelled as an assumption or a heuristic.

| Statement | Status |
|---|---|
| **Variational bound.**  A self-adjoint Hamiltonian has an eigenvalue `E₀` with `E₀ ≤ ⟨ψ\|H\|ψ⟩` for every unit state; hence `E₀` lower-bounds the VQE objective for all parameters `θ`. | formally verified |
| **Exact gradients under noise.**  For a gate `exp(−iθP/2)` with `P² = I`, followed by a *parameter-independent* CPTP channel, the expectation value is `c + a cos θ + b sin θ`, and therefore `∂E/∂θ = ½[E(θ+π/2) − E(θ−π/2)]` exactly — no finite-difference bias. | formally verified |
| **Scope limit of the above.**  If the noise channel depends on `θ` (angle-dependent calibration error, duration-dependent decoherence), the rule acquires a bias. | stated as a limitation |
| **Survival factor is a probability.**  `Λ(G) = Π_g (1 − p_g)·exp(−t_g/T₁ − t_g/T₂) ∈ [0,1]` exactly when `0 ≤ p_g ≤ 1`, `t_g ≥ 0`, `T₁,T₂ > 0`. | formally verified |
| **Curriculum sample complexity.**  With reward range `b = R_success + R_fail` and thresholds `ε_c = η^c ε₀`, estimating the success rate to `±ε_c/2` with confidence `1 − δ` at every level costs `O(b²·ε_C⁻²·log(1/δ))` episodes in total. | formally verified (the geometric sum; the range factor `b²` is required — the version without it is provably false) |
| **Incentive alignment.**  With the shaping term written `+α·ΔE − β·CNOT − γ_d·depth − λ(1 − Λ)` where `ΔE = E(s_t) − E(s_{t+1}) ≥ 0` is the *improvement*, the per-step reward is positive whenever `α·Δ_min > β·CNOT_max + γ_d·depth_max + λ`. | formally verified |
| **Reachability is an assumption, not a theorem.**  With a finite gate set and a fixed depth budget only finitely many energies are reachable, so a positive accuracy floor exists unless some circuit within the budget attains the target; universality of the gate set does not remove this. | formally verified (the obstruction), so reachability is carried as an explicit hypothesis |
| **PPO optimality.**  No global convergence guarantee is claimed: PPO's clipped surrogate is used as a heuristic optimiser. | explicitly not claimed |
| **Selection rule.**  The accuracy-constrained domination used by the search (feasible beats infeasible; infeasible compared on error; feasible compared by Pareto domination) is a strict partial order, so non-dominated sorting is well defined. | formally verified |
| **The learner's reward implements that rule.**  Paying a feasible circuit `B − w·cost` and an infeasible one `−error` makes every feasible circuit outrank every infeasible one, ranks feasible circuits strictly by cost and infeasible ones strictly by error. | formally verified |
| **Why the noise objective is `1 − Λ`.**  Under a global depolarizing channel of survival probability `Λ`, the measured energy is `Λ·E + (1−Λ)·m`, so the bias is exactly `(1−Λ)·|m−E|`, antitone in `Λ`; and two circuits can differ in bias by at most `|Λ₁−Λ₂|·|m−E|` — which is why the penalty is worthless on a device whose circuits all have the same `Λ`, and valuable on a calibrated heterogeneous one. | formally verified |
| **Amortisation.**  With a one-off search cost `cSearch`, a per-geometry transfer cost `cTransfer` and a baseline `cBase`, the workflow is cheaper exactly for more than `cSearch/(cBase − cTransfer)` geometries. | formally verified |
| **Budget escalation replaces the reachability assumption.**  Over a nested sequence of search spaces the attainable error is antitone, so an accuracy target met at one curriculum level is met at every later one. | formally verified |
| **Expressibility reference distribution.**  The Haar bin probability on `[lo,hi]` equals `(1−lo)^(N−1) − (1−hi)^(N−1)`, and the density integrates to 1. | formally verified |

This is a deliberately smaller set of theorems than a first reading of the literature might
suggest — and it is the set that survives scrutiny.

## 4. Evidence: what has been measured

A self-contained experimental suite (`experiments/`, exact 4-qubit simulation; PySCF and
OpenFermion for the electronic structure) implements the pipeline in reduced form and runs
it under a single stated protocol: H₂/STO-3G, Jordan–Wigner, **4 qubits**; success = error
≤ 1.6 mHa against FCI; raw counts `k / n`; every search method given the same budget of
132 circuit evaluations in the same search space; fixed ansätze given matched optimiser
effort.  All numbers below are reproducible from the scripts, and the full tables are in
[`RESULTS.md`](RESULTS.md) (generated from the raw JSON, not typed by hand).

| Result | Measurement |
|---|---|
| The simulator is correct | HF and FCI energies reproduce PySCF to 10⁻¹⁵ Ha at all 27 geometries |
| Shallow circuits are found automatically | 3 CNOTs, depth 5, error ≤ 2·10⁻¹¹ Ha; 122/135 runs reach chemical accuracy over 0.40–3.00 Å |
| Two-qubit-gate saving against UCCSD | 3 CNOTs versus 48 — a factor of 16, measured, at equal accuracy |
| One architecture covers the whole curve | the circuit found at 0.70 Å reaches chemical accuracy at 27/27 geometries after parameter re-optimisation |
| Λ(G) is a sound noise proxy | Pearson 0.95 / Spearman 0.97 against simulated fidelity, and a lower bound in 300/300 circuits |
| Shallow pays off under noise | noise bias +0.043 Ha (3 CNOTs) versus +0.728 Ha (UCCSD, 48 CNOTs) |
| Device cost of one run | ≈ 4.8·10⁴ shots for a 1.6 mHa standard error, confirmed by simulated measurement |

Three of those measurements were negative, and each of them changed the design rather than
the wording; `REDESIGN.md` documents the changes and `RESULTS.md` §9–§11 the effect.

| Negative result | Change made | Measured effect |
|---|---|---|
| The GA+RL hybrid does not beat its components (129/160 against 160/160 for RL alone, 125/160 for GA alone) | replace the two-stage handoff by one learner whose reward makes accuracy a constraint and cost the objective | 160/160 successes **and** a 3-CNOT median — the success rate of one ablation with the circuit cost of the other (paired sign test p = 0.0042) |
| A well-restarted hardware-efficient ansatz matches the search on a single H₂ geometry | price the workflow per potential-energy curve: search once, transfer, warm-started continuation, cheap inner loop during the search | 27/27 geometries for 13,053 energy evaluations, against 32,472 for the warm-started hand-designed baseline and 605,253 for the per-geometry protocol; the search cost is repaid after 6.3 geometries |
| The Λ penalty changes the noisy error only from 0.0425 Ha to 0.0419 Ha | give the method a device on which the choice exists (per-link error rates) and a layout stage that uses the calibration data | median noisy error 0.1002 → 0.0508 Ha, uses of the bad link 110/120 → 0/120, 120 paired wins and no losses (p = 1.5·10⁻³⁶) |

The experiments also corrected the method itself: plain three-objective domination collapses
the population onto cheap inaccurate circuits (104/160 versus 125/160, Fisher p = 0.013), so
the search uses accuracy-constrained domination, whose well-definedness is machine-checked.

The earlier draft's "42% fewer CNOTs" figure was inconsistent with its own gate counts and
has been replaced by the measured factor above; see `ERRATA.md` for the full audit and
`EXPERIMENTS.md` for what the measurements do and do not support.

## 5. Why it is innovative

* **Device-specific, not device-agnostic.**  The search objective contains the calibrated
  error rates and coherence times of the target backend, so the discovered circuits are
  tailored to the machine that will run them.
* **Accuracy as a constraint, cost as the objective.**  The user fixes the accuracy target;
  the search then buys the cheapest circuit that meets it, which is what an experimentalist
  with a fixed error budget actually needs — and what the measurements show a weighted sum
  of the two does not deliver.
* **Architecture and layout co-designed.**  The pipeline does not stop at a circuit: it maps
  it onto the chip using calibration data, which on a heterogeneous device is worth more
  than anything the search objective can do.
* **Priced per campaign.**  The benchmark reports the cost of a whole potential-energy curve
  and the crossover point at which the search repays itself, rather than a single-geometry
  comparison that hides the restart budget.
* **Formally audited theory.**  The mathematical backbone is checked by a proof assistant,
  and the claims that cannot be proved are labelled as assumptions.  This makes the work
  reproducible and honest in a field where convergence guarantees are frequently overstated.

## 6. Work plan (next 6 months)

| Phase | Work | Output |
|---|---|---|
| 1 (weeks 1–4) | *Done in this repository*: H₂ benchmark under the unified protocol, raw logs published | `RESULTS.md`, `experiments/results/*.json` |
| 2 (weeks 5–10) | Scale to LiH and BeH₂ with a stated active space and tapering; report qubit counts honestly | scalability data |
| 3 (weeks 11–16) | `Λ(G)` already validated against simulated fidelity (Pearson 0.95); remaining work is a *calibrated device* noise model rather than a generic one | noise-awareness validation on real calibration data |
| 4 (weeks 17–22) | *Partly done*: the hybrid was measured not to help and has been replaced by one accuracy-constrained learner; extend the layout stage to full routing (SWAP insertion) under a real coupling map, and repeat at LiH/BeH₂ scale | routing-aware search, scale evidence |
| 5 (weeks 23–26) | Write-up, open-source release, extend the Lean audit to any new theory | manuscript + public repository |

## 7. Expected impact

* Shallower, device-matched circuits push useful VQE experiments closer to today's
  hardware limits.
* The methodology transfers directly to other variational algorithms (QAOA, variational
  dynamics) and to circuit compilation.
* The verified-theory workflow is reusable: a small Lean library that checks the standard
  variational, gradient and concentration arguments used across the VQE literature.

## 8. Resources needed

Classical compute only (CPU/GPU for simulation and training); optional cloud access to a
real backend for the noise-model validation in Phase 3.  All software used is open source.

## 9. Deliverables in this repository

* `PROPOSAL.md` — this proposal.
* `ERRATA.md` — the full audit of the earlier drafts, with corrections.
* `REDESIGN.md` — the structural and engineering changes made in response to the negative
  measurements, each with the number that decides it.
* `RequestProject/Audit/` — the Lean 4 formalisation: verified statements and explicit
  counterexamples to the incorrect ones.
* `EXPERIMENTS.md` — the experimental programme: what can be measured classically, what was
  measured, and which claims the measurements support.
* `RESULTS.md` — the measured results, generated from the raw output.
* `experiments/` — the code: exact simulator, search methods, baselines and the eight
  experiment scripts.
