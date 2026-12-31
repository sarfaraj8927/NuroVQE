# NeuroVQE 2.0 — leakage-controlled H2 reference run

## Protocol

- Tag: `topk_check`
- Training bonds: [0.9]
- Reserved validation bonds: [0.7, 1.5, 2.3, 2.7]
- Test bonds: [0.7]
- Search candidates per geometry/seed: 3
- Candidates fully refined after cheap ranking: top 2
- Test seeds: 1
- Inner restarts during candidate search: 1; candidate max iterations: 20
- Selected architectures are finally refined with 1 restarts and 20 max iterations; this refinement is included in total cost.
- FCI energy is used only for final success/error reporting; it is not an input to the policy or training reward.
- Training reward uses the classically available Hartree-Fock energy and a structural hardware-cost term.

## Training history

| epoch | episodes | mean reward | mean gain (Ha) | mean error (Ha) | successes | mean CNOT | energy evals |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1 | -0.51907 | -0.51767 | 5.46e-01 | 0/1 | 1.00 | 23 |

## Test summary

| method | runs | success | 95% CI | median error (Ha) | median CNOT | median depth | median params | median total energy evals |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `hea-full` | 1 | 0/1 (0.0%) | [0.0%, 79.3%] | 6.14e-01 | 3.0 | 7.0 | 16.0 | 33 |
| `neurovqe2` | 1 | 0/1 (0.0%) | [0.0%, 79.3%] | 1.88e-02 | 1.0 | 1.0 | 1.0 | 51 |
| `random` | 1 | 0/1 (0.0%) | [0.0%, 79.3%] | 6.14e-01 | 4.0 | 5.0 | 4.0 | 31 |

## Paired comparisons

### neurovqe2 vs random

- Paired runs: 1
- Lower energy in A: 1/1
- Success only in A: 0; success only in B: 0
- Cheaper in total energy evaluations: 0/1
- Median cost A/B: 51 / 31

### neurovqe2 vs hea-budget-matched

- Paired runs: 0
- Lower energy in A: 0/0
- Success only in A: 0; success only in B: 0
- Cheaper in total energy evaluations: 0/0
- Median cost A/B: n/a / n/a

## Interpretation guardrails

This is still a 4-qubit H2/STO-3G study.  It can validate the protocol and implementation, but it cannot establish scaling, barren-plateau behaviour, real-device performance, or superiority over compact UCCSD/ADAPT-VQE.  Those require the LiH/BeH2 and shot/noise/mitigation stages.
