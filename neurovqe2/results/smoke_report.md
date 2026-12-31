# NeuroVQE 2.0 — leakage-controlled H2 reference run

## Protocol

- Tag: `smoke`
- Training bonds: [0.9, 1.5]
- Reserved validation bonds: [0.7, 1.5, 2.3, 2.7]
- Test bonds: [0.7, 2.0]
- Search candidates per geometry/seed: 3
- Candidates fully refined after cheap ranking: top 1
- Test seeds: 1
- Inner restarts during candidate search: 1; candidate max iterations: 20
- Selected architectures are finally refined with 1 restarts and 20 max iterations; this refinement is included in total cost.
- FCI energy is used only for final success/error reporting; it is not an input to the policy or training reward.
- Training reward uses the classically available Hartree-Fock energy and a structural hardware-cost term.

## Training history

| epoch | episodes | mean reward | mean gain (Ha) | mean error (Ha) | successes | mean CNOT | energy evals |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2 | -0.43852 | -0.43657 | 4.95e-01 | 0/2 | 1.50 | 50 |

## Test summary

| method | runs | success | 95% CI | median error (Ha) | median CNOT | median depth | median params | median total energy evals |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `hea-budget-matched` | 2 | 0/2 (0.0%) | [0.0%, 65.8%] | 2.15e-02 | 3.0 | 7.0 | 16.0 | 808 |
| `hea-full` | 2 | 0/2 (0.0%) | [0.0%, 65.8%] | 5.24e-01 | 3.0 | 7.0 | 16.0 | 33 |
| `neurovqe2` | 2 | 0/2 (0.0%) | [0.0%, 65.8%] | 1.46e-01 | 4.0 | 4.0 | 1.0 | 42 |
| `random` | 2 | 1/2 (50.0%) | [9.5%, 90.5%] | 3.07e-01 | 4.0 | 5.5 | 5.5 | 101 |

## Paired comparisons

### neurovqe2 vs random

- Paired runs: 2
- Lower energy in A: 1/2
- Success only in A: 0; success only in B: 1
- Cheaper in total energy evaluations: 1/2
- Median cost A/B: 42 / 101

### neurovqe2 vs hea-budget-matched

- Paired runs: 2
- Lower energy in A: 1/2
- Success only in A: 0; success only in B: 0
- Cheaper in total energy evaluations: 2/2
- Median cost A/B: 42 / 808

## Interpretation guardrails

This is still a 4-qubit H2/STO-3G study.  It can validate the protocol and implementation, but it cannot establish scaling, barren-plateau behaviour, real-device performance, or superiority over compact UCCSD/ADAPT-VQE.  Those require the LiH/BeH2 and shot/noise/mitigation stages.
