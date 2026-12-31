# NeuroVQE 2.0 — leakage-controlled H₂ reference implementation

NeuroVQE 2.0 is the corrected first implementation of the research programme
described in `NEUROVQE2_RESEARCH_PROTOCOL.md`.

It does **not** yet claim a GNN/PPO breakthrough.  It implements a runnable,
auditable **state-conditioned neural block policy** with REINFORCE, and it
fixes the main validity problems in the original Colab study:

1. the exact FCI energy is **not** an input to the policy;
2. the training reward does **not** use the FCI error;
3. geometries are split into training and held-out test sets;
4. the policy is trained once across training geometries rather than being
   reinitialised independently for every reported point;
5. all candidate and final-refinement energy evaluations are counted;
6. architecture selection and parameter optimisation are separated:
   cheap optimisation is used while searching, and the selected architecture
   receives a documented final refinement;
7. learned search, random search and HEA baselines use the same Hamiltonian,
   block pool, simulator and inner optimiser.

The simulator and block pool reuse the validated exact 4-qubit H₂ code in
`experiments/neurovqe/`.  FCI values from the generated Hamiltonian file are
used only for final scoring.

## Current model

The policy scores every action in a fixed block pool plus an explicit `STOP`
action.  Its input contains:

- bond length and simple geometry features;
- Hartree–Fock energy and nuclear repulsion;
- Hamiltonian coefficient and Pauli-weight statistics;
- the blocks already chosen;
- per-qubit rotation/entangler counts;
- CNOT count, depth, parameter count and gate counts;
- the previous action.

A small two-layer tanh MLP maps `[state, action features]` to a scalar score.
Actions are sampled from a softmax over scores.  Training uses REINFORCE with
batch-wise advantage standardisation and Adam.

The training reward is

```text
R = E_HF - E_candidate - cost_weight * (CNOT + 0.1 * depth)
```

where `E_HF` is the classically computed Hartree–Fock energy.  The FCI energy
is never passed to the policy or used in the reward.

## Run

From the repository root:

```bash
# Fast pipeline check only; not a scientific result.
python3 -m neurovqe2.experiment --quick

# Small development run.
python3 -m neurovqe2.experiment \
  --tag dev \
  --train-bonds 0.9,1.5 \
  --test-bonds 0.7,2.0 \
  --train-epochs 1 --train-episodes 2 \
  --search-candidates 6 \
  --final-restarts 5 --final-maxiter 200

# First fuller reference run (still exact simulation; may take hours).
python3 -m neurovqe2.experiment \
  --tag h2_v1 \
  --train-epochs 8 \
  --train-episodes 2 \
  --search-candidates 24 \
  --test-seeds 5 \
  --final-restarts 30 \
  --final-maxiter 400
```

Outputs are written to:

- `neurovqe2/results/<tag>.json` — raw runs, config, training history and summaries;
- `neurovqe2/results/<tag>_report.md` — generated tables and paired comparisons.

## Arms

- `neurovqe2`: sampled proposals from the trained neural policy;
- `random`: uniform block sequences with the same candidate budget;
- `hea-full`: one-layer hardware-efficient ansatz with the same final restart budget;
- `hea-budget-matched`: HEA restarts continued until its cumulative energy-evaluation cost reaches the learned-search workflow cost.

The current version does not yet include NSGA-II, compact UCCSD, ADAPT-VQE,
shot-based optimisation, noise or error mitigation.  Those are the next
stages in the protocol.

## What a valid result would look like

The neural policy supports the NeuroVQE hypothesis only if, on held-out
geometries and paired seeds, it:

1. reaches chemical accuracy more often than random proposal at the same
   candidate and final-refinement budget;
2. returns cheaper circuits than HEA at comparable total energy-evaluation cost;
3. retains the advantage after warm starts and restart budgets are matched;
4. does not merely rediscover the obvious `RY-all + CNOT-ladder` template.

If those conditions fail, the correct conclusion is that H₂/STO-3G is too easy
for learned architecture search, not that the theory or branding should be
expanded.
