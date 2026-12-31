# NeuroVQE 2.0 — corrected research protocol

## 1. Working title

**Leakage-controlled, cost-aware neural proposal of VQE architectures: a held-out H₂/STO-3G benchmark.**

This is deliberately narrower than the original “NeuroVQE solves molecular simulation with a GNN/PPO hybrid” claim.  The first goal is to establish a benchmark in which a learned architecture proposer can fail, succeed, or be compared fairly.

---

## 2. The research question

The original repository showed that:

- the original PPO/GNN agent remained at Hartree–Fock energy in the main Colab run;
- GA and the hybrid produced the same final circuit;
- the hybrid received more GA rounds than GA-only;
- H₂ is solved by a three-CNOT ladder plus local rotations;
- optimizer restarts and warm starts explained many apparent architecture failures;
- the cleaned “RL” implementation was a position-wise table of logits, not a neural or graph policy.

The corrected question is therefore:

> **When FCI labels are hidden from the policy, geometries are held out, and all optimisation/refinement costs are charged, does a state-conditioned learned proposal distribution find more accurate or cheaper H₂ circuits than uniform random proposal and a well-restarted hardware-efficient ansatz?**

The null hypothesis is that it does not: on four-qubit H₂, architecture choice may be too easy for learning to add value.

---

## 3. Hypotheses

### Primary hypothesis

At equal candidate count, equal final-refinement budget, and paired random seeds, the learned policy has a higher held-out chemical-accuracy success rate than uniform random block proposal.

### Secondary hypotheses

1. Successful learned circuits use fewer CNOT gates or less depth than successful HEA circuits at comparable total energy-evaluation cost.
2. The policy generalises across bond lengths rather than memorising one geometry.
3. A top-`k` refinement stage reduces the false ranking caused by cheap, poorly optimised candidate evaluations.
4. Any apparent architecture advantage shrinks when HEA receives matched restarts and warm starts.

### Explicit null result

If the learned policy does not beat random proposal after adequate refinement, the correct conclusion is:

> H₂/STO-3G is not a benchmark on which neural architecture search demonstrates added value.

The response should then be to move to LiH/BeH₂ or change the contribution to cost-aware continuation/compilation, not to enlarge the neural claims.

---

## 4. Data split and leakage control

The 27 H₂ geometries are divided before training:

- **Training:** 0.5, 0.9, 1.3, 1.7, 2.1, 2.5, 2.9 Å;
- **Validation reserved:** 0.7, 1.5, 2.3, 2.7 Å;
- **Test:** 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.8, 2.0, 2.2, 2.6, 2.8, 3.0 Å.

The split is fixed in `neurovqe2/experiment.py`.

### Allowed policy inputs

- bond length and deterministic functions of it;
- Hartree–Fock energy and nuclear repulsion;
- Hamiltonian coefficient statistics;
- Pauli-term counts and weights;
- the partial circuit: block counts, gate counts, qubit involvement, depth, parameter count and previous action;
- the fixed Hartree–Fock reference occupation.

### Forbidden policy inputs

- FCI energy;
- FCI error;
- chemical-accuracy success label;
- the final optimised energy of the current candidate before the architecture is chosen;
- test-geometry training updates.

FCI is used only after optimisation to compute `error_Ha` and `success` for reporting.

The training reward uses the classically available Hartree–Fock energy:

```text
reward = E_HF - E_candidate - λ_cost × (CNOT + 0.1 × depth)
```

This is still a simulation reward because `E_candidate` is an exact statevector expectation, but it does not reveal the exact answer.

---

## 5. Search space and policy

The block pool is the validated 16-block pool from `experiments/neurovqe/search.py`:

- `rx-all`, `ry-all`, `rz-all`;
- forward/reverse CNOT ladders and a CZ ladder;
- single-qubit `ry-q` blocks;
- individual directed CNOT blocks.

An explicit `STOP` action allows variable-length circuits up to six blocks.

The current learned model is a small NumPy two-layer MLP that scores each action from concatenated state and action features.  It is trained with REINFORCE, batch-wise advantage standardisation, gradient clipping and Adam.

This is a **state-conditioned neural policy**, but not yet a full graph neural network or PPO agent.  A GNN/PPO implementation is justified only if the simpler policy first shows a reproducible signal.

---

## 6. Two-stage optimisation protocol

Cheap candidate ranking and final architecture validation must be separated.

### Stage A — architecture proposal and cheap ranking

For each proposed genome:

- convert blocks to gates;
- run the same L-BFGS/parameter-shift optimiser;
- use one to three restarts and a limited iteration budget;
- record all energy evaluations;
- rank candidates by optimised energy, with hardware cost as a tie-breaker.

### Stage B — top-`k` refinement

A single cheap winner is unreliable because a poorly optimised expressive circuit can rank below a simple product state.  Therefore:

1. sort all candidates by cheap energy;
2. retain the top `k = 3` distinct candidates;
3. refine each with 20–30 restarts and 300–400 iterations;
4. choose the final architecture by refined energy/cost;
5. add every refinement evaluation to the workflow cost.

The raw JSON records:

- `selection_energy_evals`;
- `final_refine_energy_evals`;
- `total_search_energy_evals`;
- the selected genome;
- all candidate results.

This does not remove architecture-selection bias, but it makes the optimisation budget explicit and prevents a one-restart ranking from being mistaken for an expressivity result.

---

## 7. Baselines

### Implemented in the first NeuroVQE 2.0 package

1. **`neurovqe2`** — learned policy proposals;
2. **`random`** — uniform random block sequences with the same candidate count;
3. **`hea-full`** — one-layer hardware-efficient ansatz with the same final restart budget;
4. **`hea-budget-matched`** — HEA restarts continued until cumulative energy evaluations reach the learned workflow cost.

### Required before a paper claim

5. **GA/NSGA-II** under the same candidate and refinement budget;
6. **compact UCCSD** or an excitation-based UCCSD implementation, not only the naive 48-CNOT Pauli decomposition;
7. **ADAPT-VQE** or a clearly described adaptive operator-pool baseline;
8. **warm-started curve transfer**, because the existing repository showed continuation was the largest single performance improvement.

---

## 8. Cost accounting

The primary computational unit in the exact simulator is an energy/gradient evaluation.  The code counts every objective call, including parameter-shift calls through the existing optimiser.

Each search run reports:

- cheap candidate-selection evaluations;
- final-refinement evaluations;
- total exact energy evaluations;
- CNOT count, depth and parameter count;
- wall time.

These are **not hardware shot counts**.  A hardware-facing extension must additionally report:

- shots per Pauli group;
- number of Pauli groups;
- parameter-shift circuits;
- measurement variance;
- noise bias;
- mitigation overhead.

The old `13,053 energy evaluations` headline should not be described as a device cost.

---

## 9. Metrics and statistics

### Primary metric

Chemical-accuracy success after final refinement:

```text
|E_final - E_FCI| ≤ 1.6 mHa
```

### Secondary metrics

- absolute energy error;
- median and IQR of error;
- CNOT count, depth and parameter count;
- total energy evaluations;
- paired energy wins;
- success-only wins/losses;
- cost-matched HEA comparison.

### Statistical reporting

- raw `k/n` counts;
- Wilson 95% confidence intervals;
- paired seeds for learned/random/HEA comparisons;
- sign or McNemar tests for paired success;
- median differences and bootstrap intervals where useful;
- no inference from the one-seed smoke or development runs.

---

## 10. Reproduction commands

```bash
# Pipeline check only.
python3 -m neurovqe2.experiment --quick

# Small development run.
python3 -m neurovqe2.experiment \
  --tag dev2 \
  --train-bonds 0.9,1.5 \
  --test-bonds 0.7,2.0 \
  --train-epochs 2 \
  --train-episodes 2 \
  --search-candidates 8 \
  --top-k 3 \
  --final-restarts 10 \
  --final-maxiter 250

# First fuller reference run.
python3 -m neurovqe2.experiment \
  --tag h2_v1 \
  --train-epochs 8 \
  --train-episodes 2 \
  --search-candidates 24 \
  --top-k 3 \
  --test-seeds 5 \
  --final-restarts 30 \
  --final-maxiter 400
```

The full run is sequential and may take several hours on a phone-class CPU.  It should be run on a workstation or with multiprocessing added after the protocol is accepted.

---

## 11. Interpretation rules

| Observed result | Defensible conclusion |
|---|---|
| Learned policy beats random on held-out geometries after matched refinement | Learned proposal adds candidate efficiency on H₂ |
| Learned and random both find `RY-all + CNOT-ladder` | The method automates template selection, not novel ansatz discovery |
| HEA matches or beats search after matched restarts/warm starts | Optimisation/continuation, not architecture search, is the main contribution |
| Top-`k` refinement changes the winner | Cheap architecture ranking is unreliable; report sensitivity to `k` |
| Noisy error remains above 1.6 mHa | Noise mitigation is required; shallow CNOT count alone is insufficient |
| No learned advantage on H₂ | Move to LiH/BeH₂ or change the claim to cost-aware compilation |

---

## 12. Current implementation status

The package currently contains:

- leakage-controlled features;
- a NumPy neural block policy;
- REINFORCE training;
- held-out geometry split;
- random and learned search;
- top-`k` final refinement;
- full-restart and budget-matched HEA baselines;
- JSON and Markdown reporting.

The `smoke` and `dev` outputs are engineering checks, not scientific evidence.  The first development run also showed why top-`k` refinement is necessary: a one-restart cheap score selected a near-product circuit with error around `1.88e-2 Ha`, while the adequately restarted HEA reached chemical accuracy at the equilibrium geometry.

The next scientific milestone is a multi-seed run with the corrected top-`k` protocol, followed by a fair GA/NSGA-II baseline and a compact UCCSD/ADAPT comparison.
