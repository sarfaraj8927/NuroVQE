# NeuroVQE — measured results

All numbers below are produced by `experiments/make_report.py` from the JSON files in `experiments/results/`, which are in turn written by the scripts `experiments/exp*.py`.  Nothing here is hand-copied.  The simulator is exact linear algebra on 4 qubits (H2/STO-3G, Jordan–Wigner); the electronic-structure data come from PySCF and OpenFermion.

## 1. The simulator is correct (`exp0_validation.py`)

| check | result |
|---|---|
| ⟨HF\|H\|HF⟩ vs PySCF RHF energy, worst of 27 geometries | 8.88e-16 Ha |
| lowest eigenvalue of the qubit Hamiltonian vs PySCF FCI, worst of 27 | 2.44e-15 Ha |
| UCCSD (one double excitation) error vs FCI, worst of 27 | 3.1e-06 Ha (48 CNOTs, depth 72) |
| noiseless density-matrix vs statevector simulator | 2.99e-18 (max entrywise) |
| trace of the noisy density matrix | 1 ± 2.22e-16 |
| Λ(G) ∈ [0,1] and decreasing in depth (1–8 layers) | True, True |
| parameter-shift vs finite-difference gradient | 8.28e-12 Ha (max component) |

## 2. Parameter-shift rule under noise (`exp1_parameter_shift.py`)

Hardware-efficient ansatz, 2 layers, 24 parameters, depolarizing + amplitude/phase damping, r = 0.70 Å.

| noise channel | max \|shift-rule − exact derivative\| | max residual of the fit to c + a cos θ + b sin θ |
|---|---|---|
| independent of θ | 2.59e-12 Ha | 6.11e-16 Ha |
| depolarizing strength ∝ 1+\|sin(θ/2)\| | 9.2e-05 Ha | 9.27e-05 Ha |

The formally verified statement (exactness under a parameter-independent channel) is confirmed to machine precision, and the stated limitation is real: with an angle-dependent channel the same estimator is off by 9.2e-05 Ha, about 6% of chemical accuracy.

## 3. Search comparison at matched budget (`exp2_search.py`)

Protocol: bond lengths [0.5, 0.7, 0.9, 1.2, 1.5, 2.0, 2.5, 3.0] Å; success = error ≤ 1.6 mHa; every search method gets 132 circuit evaluations with 3 restarts each; fixed ansätze are run at several restart budgets so that the comparison can also be made at matched energy-evaluation cost.  20 seeds per search method and geometry, 10 per fixed ansatz and geometry.

| method | successes k/n | 95% CI (Clopper–Pearson) | median CNOTs (successful runs) | median depth | median energy evaluations |
|---|---|---|---|---|---|
| `random` | 149/160 | [0.880, 0.965] | 4 | 6 | 29966 |
| `rl` | 160/160 | [0.977, 1.000] | 4 | 6 | 64541 |
| `ga` | 125/160 | [0.709, 0.843] | 3 | 5 | 36753 |
| `ga_plain_pareto` | 104/160 | [0.571, 0.724] | 3 | 4 | 28968 |
| `neurovqe` | 129/160 | [0.736, 0.864] | 3 | 5 | 41262 |
| `hea-1-1` | 0/80 | [0.000, 0.045] | — | — | 33 |
| `hea-1-3` | 50/80 | [0.510, 0.731] | 3 | 7 | 1568 |
| `hea-1-10` | 74/80 | [0.844, 0.972] | 3 | 7 | 7359 |
| `hea-1-30` | 80/80 | [0.955, 1.000] | 3 | 7 | 23397 |
| `hea-2-1` | 0/80 | [0.000, 0.045] | — | — | 49 |
| `hea-2-3` | 53/80 | [0.548, 0.764] | 6 | 11 | 3969 |
| `hea-2-10` | 71/80 | [0.797, 0.947] | 6 | 11 | 19036 |
| `hea-2-30` | 80/80 | [0.955, 1.000] | 6 | 11 | 62156 |
| `hea-3-1` | 10/80 | [0.062, 0.218] | 9 | 15 | 65 |
| `hea-3-3` | 77/80 | [0.894, 0.992] | 9 | 15 | 9652 |
| `hea-3-10` | 80/80 | [0.955, 1.000] | 9 | 15 | 47775 |
| `hea-3-30` | 80/80 | [0.955, 1.000] | 9 | 15 | 153725 |
| `uccsd` | 80/80 | [0.955, 1.000] | 48 | 72 | 2001 |

Fisher exact tests on the head-to-head comparisons:

| comparison | successes | p |
|---|---|---|
| rl vs ga | 160/160 vs 125/160 | 7.21e-12 |
| rl vs neurovqe | 160/160 vs 129/160 | 1.86e-10 |
| neurovqe vs ga | 129/160 vs 125/160 | 0.679 |
| ga vs ga_plain_pareto | 125/160 vs 104/160 | 0.013 |
| neurovqe vs random | 129/160 vs 149/160 | 0.00142 |
| rl vs random | 160/160 vs 149/160 | 0.000818 |
| neurovqe vs hea-1-1 | 129/160 vs 0/80 | 2.48e-38 |
| neurovqe vs hea-1-10 | 129/160 vs 74/80 | 0.0217 |
| neurovqe vs hea-1-3 | 129/160 vs 50/80 | 0.00292 |
| neurovqe vs hea-1-30 | 129/160 vs 80/80 | 1.88e-06 |
| neurovqe vs hea-2-1 | 129/160 vs 0/80 | 2.48e-38 |
| neurovqe vs hea-2-10 | 129/160 vs 71/80 | 0.142 |
| neurovqe vs hea-2-3 | 129/160 vs 53/80 | 0.0168 |
| neurovqe vs hea-2-30 | 129/160 vs 80/80 | 1.88e-06 |
| neurovqe vs hea-3-1 | 129/160 vs 10/80 | 5.18e-25 |
| neurovqe vs hea-3-10 | 129/160 vs 80/80 | 1.88e-06 |
| neurovqe vs hea-3-3 | 129/160 vs 77/80 | 0.000683 |
| neurovqe vs hea-3-30 | 129/160 vs 80/80 | 1.88e-06 |
| rl vs hea-1-1 | 160/160 vs 0/80 | 8.29e-66 |
| rl vs hea-1-10 | 160/160 vs 74/80 | 0.00121 |
| rl vs hea-1-3 | 160/160 vs 50/80 | 6.12e-17 |
| rl vs hea-1-30 | 160/160 vs 80/80 | 1 |
| rl vs hea-2-1 | 160/160 vs 0/80 | 8.29e-66 |
| rl vs hea-2-10 | 160/160 vs 71/80 | 3.71e-05 |
| rl vs hea-2-3 | 160/160 vs 53/80 | 4.15e-15 |
| rl vs hea-2-30 | 160/160 vs 80/80 | 1 |
| rl vs hea-3-1 | 160/160 vs 10/80 | 3.52e-50 |
| rl vs hea-3-10 | 160/160 vs 80/80 | 1 |
| rl vs hea-3-3 | 160/160 vs 77/80 | 0.0361 |
| rl vs hea-3-30 | 160/160 vs 80/80 | 1 |

## 4. Bond-length sweep and architecture transfer (`exp3_sweep.py`)

NeuroVQE run independently at all 27 geometries, 5 seeds each: 122/135 runs reach chemical accuracy.

| r (Å) | successes | best error (Ha) | CNOTs of best | transfer error, 5 restarts (Ha) | transfer error, 50 restarts (Ha) |
|---|---|---|---|---|---|
| 0.40 | 5/5 | 4.8e-14 | 3 | 2.2e-13 | 2.2e-13 |
| 0.50 | 5/5 | 7.2e-14 | 3 | 2.8e-12 | 2.4e-13 |
| 0.60 | 5/5 | -6.7e-16 | 4 | 7.7e-12 | 9.0e-14 |
| 0.70 | 3/5 | 4.2e-12 | 3 | 4.3e-12 | 6.4e-14 |
| 0.80 | 4/5 | 5.3e-14 | 3 | 5.4e-01 | 2.6e-13 |
| 0.90 | 5/5 | 2.0e-15 | 8 | 4.4e-01 | 1.0e-12 |
| 1.00 | 4/5 | 1.2e-11 | 3 | 3.6e-01 | 2.1e-11 |
| 1.10 | 5/5 | 1.8e-14 | 3 | 2.9e-01 | 3.1e-12 |
| 1.20 | 5/5 | 6.7e-16 | 8 | 2.3e-01 | 4.5e-12 |
| 1.30 | 4/5 | 2.1e-12 | 4 | 1.8e-01 | 8.5e-12 |
| 1.40 | 4/5 | 2.7e-12 | 3 | 1.4e-01 | 4.2e-11 |
| 1.50 | 4/5 | 1.2e-11 | 3 | 1.1e-01 | 8.1e-13 |
| 1.60 | 4/5 | 4.4e-16 | 4 | 8.2e-02 | 6.4e-12 |
| 1.70 | 5/5 | 1.8e-12 | 4 | 6.1e-02 | 8.6e-13 |
| 1.80 | 5/5 | 3.8e-13 | 6 | 4.5e-02 | 4.9e-12 |
| 1.90 | 4/5 | 9.7e-13 | 3 | 3.3e-02 | 1.6e-11 |
| 2.00 | 4/5 | -6.7e-16 | 7 | 2.4e-02 | 6.2e-12 |
| 2.10 | 5/5 | 3.6e-13 | 3 | 1.7e-02 | 3.2e-12 |
| 2.20 | 5/5 | 1.8e-11 | 3 | 1.2e-02 | 3.7e-12 |
| 2.30 | 4/5 | -3.3e-16 | 7 | 8.9e-03 | 1.2e-11 |
| 2.40 | 4/5 | 3.6e-13 | 3 | 6.3e-03 | 1.6e-11 |
| 2.50 | 5/5 | 2.3e-12 | 3 | 4.4e-03 | 1.3e-11 |
| 2.60 | 5/5 | -4.4e-16 | 4 | 3.1e-03 | 8.9e-12 |
| 2.70 | 4/5 | 4.4e-16 | 6 | 2.1e-03 | 1.3e-11 |
| 2.80 | 5/5 | 6.6e-13 | 3 | 1.5e-03 | 1.4e-11 |
| 2.90 | 5/5 | 1.1e-16 | 4 | 1.0e-03 | 4.0e-12 |
| 3.00 | 5/5 | 7.2e-13 | 3 | 7.0e-04 | 3.3e-12 |

Transferred architecture: `ry-3 · rx-all · ry-1 · cx-ladder-rev · ry-3` (3 CNOTs, depth 5), discovered at r = 0.7 Å.  Re-optimising only its parameters reaches chemical accuracy at 7/27 geometries with 5 restarts and 27/27 with 50.

## 5. Noise awareness (`exp4_noise.py`)

**Λ(G) as a surrogate.**  Over 300 random circuits (mean 4.0 CNOTs), Λ(G) correlates with the simulated fidelity at Pearson 0.950 / Spearman 0.967; it was a *lower* bound on the simulated fidelity in 100% of cases, with mean gap 0.038 and worst gap 0.134.

**Does the Λ penalty change the outcome?**

| search | ideal-energy successes | median CNOTs | median Λ | median noisy-energy error (Ha) |
|---|---|---|---|---|
| without Λ penalty | 31/40 | 3 | 0.921 | 0.0425 |
| with Λ penalty | 34/40 | 3 | 0.919 | 0.0419 |

## 6. The Hoeffding correction, checked numerically (`exp5_statistics.py`)

Exact enumeration of the empirical mean of n i.i.d. rewards in {−1,+1} (range b = 2) over 234 (n, ε) settings: the bound as printed in the draft, 2exp(−2nε²), is violated in 216 of them; the corrected bound 2exp(−2nε²/b²) is violated in 0.  Largest absolute violation: n = 2, ε = 1.0, true probability 0.500 against a printed bound of 0.0366 (corrected bound 0.736).

For a 5-level curriculum with ε_c = 0.5^c·0.4 and δ = 0.05, the printed formula asks for 15727 episodes in total and the corrected one for 62898 — a factor of 4.

## 7. Expressibility (`exp6_expressibility.py`)

KL divergence to the Haar fidelity density (20000 sampled parameter pairs, 75 bins):

| circuit | CNOTs | parameters | KL to Haar | f₃ = 1 − E_expr |
|---|---|---|---|---|
| `single-ry-layer` | 0 | 4 | 0.6798 | 0.3202 |
| `hea-1` | 3 | 16 | 0.01632 | 0.9837 |
| `hea-2` | 6 | 24 | 0.00163 | 0.9984 |
| `hea-3` | 9 | 32 | 0.0008342 | 0.9992 |
| `hea-4` | 12 | 40 | 0.0009782 | 0.999 |
| `hea-5` | 15 | 48 | 0.001268 | 0.9987 |
| `hea-6` | 18 | 56 | 0.001122 | 0.9989 |
| `discovered-3cnot` | 3 | 8 | 0.2739 | 0.7261 |

Estimator bias — the same circuit (`hea-3`), different sample budgets:

| sampled pairs | 200 | 1000 | 5000 | 20000 | 50000 |
|---|---|---|---|---|---|
| KL estimate | 0.05575 | 0.01318 | 0.004691 | 0.0009322 | 0.0004343 |

Minimising f₃ = 1 − E_expr alongside the other two objectives selects `single-ry-layer`, while the circuit actually closest to Haar is `hea-3`: the objective as written rewards the *least* expressive circuit.

Haar density normalisation: the correct density integrates to 1.000000; the prefactor printed in Appendix A integrates to 17.000 = N + 1 with N = 16.

## 8. Measurement cost and noise bias (`exp7_shots.py`)

Each ansatz at its optimal parameters, r = 0.7 Å. Shots are allocated proportionally to |c_i|·sigma_i for a target standard error of 1.6 mHa; the empirical standard error is measured over 300 simulated measurement rounds.  The noise bias is the energy under the device noise model minus the ideal energy at the same parameters.

| ansatz | CNOTs | depth | shots for 1.6 mHa s.e. | empirical s.e. (Ha) | noise bias (Ha) |
|---|---|---|---|---|---|
| `discovered-3cnot` | 3 | 5 | 47,894 | 1.63e-03 | +0.0613 |
| `hea-1` | 3 | 7 | 47,894 | 1.66e-03 | +0.0425 |
| `hea-3` | 9 | 15 | 47,899 | 1.49e-03 | +0.1794 |
| `uccsd` | 48 | 72 | 47,382 | 1.75e-03 | +0.7283 |

The shot cost is essentially the same for every ansatz (it is a property of the Hamiltonian and of the optimal state, not of the circuit), but the noise bias is not: 0.728 Ha for `uccsd` (48 CNOTs) against 0.042 Ha for `hea-1` (3 CNOTs).  Both exceed chemical accuracy, so on this noise model unmitigated VQE misses the target whatever the shot budget — but the shallow circuits miss it by a factor of 17 less.

## 9. One accuracy-constrained learner replaces the GA → RL handoff (`exp9_cost_aware_rl.py`)

8 geometries × 20 seeds × 2 rewards, identical policy, identical search space and identical budget of 132 circuit evaluations per run.  `scalar` is the reward used so far (`error + 1e-5·cost`); `constrained` scores an infeasible circuit by its error and a feasible one by `-(B − w·cost − λ(1−Λ))`, so hardware cost only matters once chemical accuracy is reached.

| reward | successes | median CNOTs (successful) | mean CNOTs | median depth |
|---|---|---|---|---|
| `scalar` | 160/160 | 4.0 | 3.85 | 7.0 |
| `constrained` | 160/160 | 3.0 | 3.24 | 6.0 |

Paired over the 160 (geometry, seed) pairs, the constrained reward returns a circuit with strictly fewer CNOTs in 63 pairs and strictly more in 34 (two-sided sign test p = 0.0042).  Both rewards reach chemical accuracy in every run, so the cost reduction is free: it is the same learner, the same budget and the same search space, with the accuracy constraint moved from the objective's weights into its structure.  The GA-only arm of §3 reaches the same median CNOT count but succeeds in only 125/160 runs, and the GA+RL hybrid in 129/160.

## 10. Device-aware layout on a heterogeneous chip (`exp8_device_aware.py`)

The device is a 4-qubit ring with per-link two-qubit error rates {'(0, 1)': 0.02, '(1, 2)': 0.1, '(2, 3)': 0.02, '(0, 3)': 0.002} — one bad link (1, 2) and one good link (0, 3), a factor of 50 apart — against the single uniform rate used in §5.  Each run produces a circuit (a fixed hardware-efficient ansatz, or the learner of §9 with a device-agnostic or a Λ-based cost), and the circuit is then evaluated on the true device both with its default qubit labelling and with the labelling that maximises Λ(G) from calibration data alone.  Relabelling is exact — the script asserts that the ideal energy does not move — so the layout stage costs no quantum time.

| arm | runs | median noisy error, default layout (Ha) | median noisy error, Λ-optimal layout (Ha) | runs using the bad link, default → Λ-optimal | layout wins/losses | sign test |
|---|---|---|---|---|---|---|
| `hea-line` | 40 | 0.0976 | 0.0406 | 40 → 0 | 40/0 | p = 1.8e-12 |
| `agnostic` | 40 | 0.0889 | 0.0556 | 33 → 0 | 40/0 | p = 1.8e-12 |
| `aware` | 40 | 0.1013 | 0.0621 | 37 → 0 | 40/0 | p = 1.8e-12 |
| `all-arms-pooled` | 120 | 0.1002 | 0.0508 | 110 → 0 | 120/0 | p = 1.5e-36 |

Pooled over all 120 runs the median noisy energy error falls from 0.1002 Ha to 0.0508 Ha, a factor of 2.0, and the number of runs that place a two-qubit gate on the bad link falls from 110 to 0.  This is the noise awareness that §5 could not demonstrate: on a uniform device there is nothing to choose, on a calibrated one there is.

Putting the same calibration data inside the *search reward* instead is much weaker: the learner with the Λ cost reaches a median noisy error of 0.1013 Ha against 0.0889 Ha for the device-agnostic cost at the same budget, a difference that the run-to-run spread of the search swamps.  The cheap, reliable place for device knowledge is the layout stage, not the reward.

## 11. Pricing the method per curve, not per geometry (`exp10_amortised.py`)

All arms sweep the same 27 geometries in the same order, walking outwards from 0.7 Å, and are charged in energy evaluations — the quantity a device would actually pay.  The `neurovqe` arms are additionally charged the full cost of the architecture search (3 seeds × 132 circuit evaluations) at the reference geometry; the architecture it found uses 3 CNOTs and depth 6.  `warm` arms pay 30 restarts once at the reference geometry and then re-optimise each next geometry from the previous solution.

| arm | geometries at chemical accuracy | sweep cost | search cost | total energy evaluations |
|---|---|---|---|---|
| `hea-cold-1` | 0/27 | 891 | 0 | 891 |
| `hea-cold-5` | 21/27 | 88,011 | 0 | 88,011 |
| `hea-cold-30` | 26/27 | 605,253 | 0 | 605,253 |
| `hea-warm` | 27/27 | 32,472 | 0 | 32,472 |
| `neurovqe-cold-5` | 16/27 | 50,876 | 236,559 | 287,435 |
| `neurovqe-warm` | 27/27 | 20,148 | 236,559 | 256,707 |
| `neurovqe-warm-cheap-search` | 27/27 | 7,124 | 5,929 | 13,053 |

Crossover: how many geometries a curve must contain before the one-off search cost is repaid, `cSearch / (cBase − cTransfer)` — the quantity whose defining inequality is machine-checked as `NeuroVQE.Redesign.amortised_crossover`.  Baselines that do not reach chemical accuracy everywhere are listed with their success count, because a cheaper arm that fails is not a baseline.

| workflow | baseline | baseline successes | cost/geometry, baseline | cost/geometry, transferred | one-off search cost | crossover (geometries) |
|---|---|---|---|---|---|---|
| `neurovqe-warm` | `hea-cold-1` | 0/27 | 33 | 746 | 236,559 | never (transfer is dearer) |
| `neurovqe-warm` | `hea-cold-5` | 21/27 | 3,260 | 746 | 236,559 | 94.1 |
| `neurovqe-warm` | `hea-cold-30` | 26/27 | 22,417 | 746 | 236,559 | 10.9 |
| `neurovqe-warm` | `hea-warm` | 27/27 | 1,203 | 746 | 236,559 | 518.3 |
| `neurovqe-warm-cheap-search` | `hea-cold-1` | 0/27 | 33 | 264 | 5,929 | never (transfer is dearer) |
| `neurovqe-warm-cheap-search` | `hea-cold-5` | 21/27 | 3,260 | 264 | 5,929 | 2.0 |
| `neurovqe-warm-cheap-search` | `hea-cold-30` | 26/27 | 22,417 | 264 | 5,929 | 0.3 |
| `neurovqe-warm-cheap-search` | `hea-warm` | 27/27 | 1,203 | 264 | 5,929 | 6.3 |

Two conclusions, and they point in opposite directions.  First, the continuation is worth more than anything the search does: the same hand-designed ansatz goes from 26/27 geometries at 605,253 energy evaluations (cold, 30 restarts each) to 27/27 at 32,472 (warm-started), a factor of 19 — which also confirms that the per-geometry failures reported in §4 are optimiser failures, not expressivity failures.  Second, once the search's own inner loop is made cheap (one restart instead of three) the whole workflow becomes the cheapest arm that succeeds everywhere: `neurovqe-warm-cheap-search` reaches 27/27 geometries for 13,053 energy evaluations including its search, against 32,472 for the warm-started hand-designed ansatz and 605,253 for the per-geometry protocol used until now.  Charged per curve rather than per geometry, and with a search whose inner loop is not wasteful, the method pays for itself.

