# NeuroVQE 2.0 — Q1 Journal Publication Plan

**Target venues:** PRX Quantum, npj Quantum Information, Quantum Science & Technology, PRL  
**Timeline:** 12 weeks from plan approval to submission  
**Core claim:** *A leakage-controlled, hardware-cost-aware neural architecture search that generalizes across molecular geometries and beats all classical baselines on 8-qubit LiH with error mitigation.*

---

## 1. Paper Structure (Target: 8-10 pages main + SI)

| Section | Pages | Key Content |
|---|---|---|
| Abstract | 0.5 | One-paragraph claim with numbers |
| Introduction | 1.5 | VQE bottleneck, why prior neural searches fail (leakage, single-geometry, no cost accounting) |
| Methods | 2.5 | Protocol, GNN policy, top-k refinement, cost model, baselines, noise/mitigation |
| Results | 2.5 | Held-out geometry generalization, cost-matched comparison, ablation, scaling |
| Discussion | 1 | Limitations, path to larger molecules, hardware deployment |
| SI | 6-8 | Protocol details, hyperparameters, full tables, noise model, compute budget |

---

## 2. Experimental Requirements (Non-Negotiable)

### 2.1 Primary Experiment: LiH (8 qubits after Z2 tapering)
| Parameter | Value | Justification |
|---|---|---|
| Geometries | 11 (1.0–3.5 Å) | Covers equilibrium → dissociation |
| Train/Val/Test split | 6 / 2 / 3 | Fixed before training; test bonds: 1.4, 2.2, 3.0 Å |
| Seeds per test geometry | 10 | Statistical power for Wilson CI |
| Candidate architectures per search | 48 | Budget-matched to baselines |
| Top-k refinement | k=4 | Prevents cheap-ranking failures |
| Final restarts | 30 | Converged L-BFGS |
| Final maxiter | 400 | Converged optimization |
| Train epochs | 20 | Sufficient for policy convergence |
| Train episodes/geometry | 8 | 192 episodes/epoch |

### 2.2 Baselines (All Budget-Matched)
| Baseline | Implementation | Cost Matching |
|---|---|---|
| **Random search** | Uniform block sampling | Same candidates, same refinement |
| **HEA** | 2-layer hardware-efficient | Same final restarts/iters |
| **NSGA-II** | Multi-objective (error, CNOT, depth) | Same candidates, same refinement |
| **ADAPT-VQE** | Gradient-based operator pool | Same gradient eval budget |
| **Compact UCCSD** | OpenFermion UCCSD + tapering | Exact reference |

### 2.3 Noise & Error Mitigation (Required for "Hardware-Aware" Claim)
| Component | Implementation |
|---|---|
| **Calibrated noise model** | Load real IBM backend calibration (T1, T2, readout, CX error per link) |
| **ZNE** | 5 noise factors (1×, 1.5×, 2×, 3×, 4×) with Richardson extrapolation |
| **Readout mitigation** | Calibration matrix from 2^n circuits (n≤8) |
| **Measurement grouping** | Greedy commuting Pauli groups + variance-proportional shots |
| **Shot budget** | 10^5 – 10^6 total shots per energy evaluation |

### 2.4 Scaling Evidence (Secondary)
| Molecule | Active Space | Qubits | Status |
|---|---|---|---|
| BeH2 | 6e, 10 so | 8 | Ready (Hamiltonian generated) |
| H2O | 10e, 12 so | 10-12 | Need Hamiltonian generation |
| *Optional* | | | Submit with LiH only if time-constrained |

---

## 3. Statistical Rigor Checklist

- [ ] **Wilson 95% CI** for all success rates (k/n format)
- [ ] **Paired bootstrap** (10k resamples) for energy/CNOT differences
- [ ] **McNemar's test** for paired success/failure comparisons
- [ ] **Effect sizes** with confidence intervals (Cliff's delta for non-parametric)
- [ ] **Multiple comparison correction** (Benjamini-Hochberg FDR)
- [ ] **Raw data** in supplementary JSON (every run: geometry, seed, method, energy, error, CNOT, depth, params, evals, wall_time, success)

---

## 4. Ablation Studies (Required for Q1)

| Ablation | Expected Insight |
|---|---|
| **No GNN (MLP on concatenated features)** | Graph structure necessity |
| **No Hamiltonian features (geometry only)** | Molecular conditioning value |
| **No top-k (single winner)** | Refinement selection importance |
| **No Hamiltonian encoder (shared embedding only)** | Cross-molecule generalization |
| **Fixed policy (no learning)** | Whether learning helps |
| **Shallow GNN (1 layer)** | Message-passing depth sensitivity |
| **Cost weight λ sweep** | Trade-off curve |

---

## 5. Compute Budget

| Stage | Estimated Time (8-core CPU) | Parallelization |
|---|---|---|
| LiH Hamiltonian generation | 30 min | Single |
| Policy training (20 epochs) | 4-6 hours | 8 geometries × 8 episodes = 64 parallel |
| Test evaluation (3 test × 10 seeds × 4 methods) | 6-8 hours | 120 parallel runs |
| ADAPT-VQE baseline | 3-4 hours | Per geometry |
| ZNE evaluation (5 factors) | 4-5 hours | Parallel noise factors |
| **Total** | **~24 hours wall time** | **Full utilization** |

---

## 6. Key Figures & Tables

### Main Text
1. **Figure 1:** Protocol schematic (train/val/test split, top-k refinement, cost accounting)
2. **Figure 2:** Held-out geometry generalization — error vs bond length for all methods
3. **Figure 3:** Cost-accuracy trade-off — Pareto frontiers (exact + ZNE)
4. **Figure 4:** Ablation study — radar plot or grouped bars
5. **Table 1:** Primary results — success rate, median error, CNOT, total cost (95% CI)

### Supplementary
- Full per-geometry per-seed tables
- Hyperparameter sensitivity heatmaps
- Noise model calibration data
- ZNE extrapolation plots
- Compute breakdown (energy evals, parameter-shift circuits, shots)

---

## 7. Writing Timeline (12 Weeks)

| Week | Milestone | Deliverable |
|---|---|---|
| 1 | **Full LiH experiment** | Raw JSON + summary tables |
| 2 | **Baselines complete** | ADAPT, NSGA-II, compact UCCSD |
| 3 | **Noise/ZNE integration** | Mitigated results table |
| 4 | **Ablations complete** | Ablation figures |
| 5 | **BeH2 scaling run** | Secondary scaling data |
| 6 | **Statistical analysis** | Bootstrap/CI, all tests |
| 7 | **Figures finalized** | Publication-ready PDFs |
| 8 | **Draft manuscript** | Complete draft for co-authors |
| 9 | **Internal review** | Address co-author comments |
| 10 | **SI preparation** | All supplementary material |
| 11 | **Final polish** | Submission-ready PDF |
| 12 | **Submit** | arXiv + journal |

---

## 8. Risk Mitigation

| Risk | Probability | Mitigation |
|---|---|---|
| ADAPT-VQE implementation bugs | High | Start Week 1; use OpenFermion reference |
| ZNE extrapolation instability | Medium | Use 5 factors + linear/Richardson comparison |
| Insufficient compute for 10 seeds | Low | Reduce to 5 seeds + more geometries if needed |
| Policy doesn't beat random | Medium | Pre-train on train geometries; tune cost weight |
| NSGA-II too slow | Low | Reduce population/generations; parallelize |
| Reviewer demands larger molecule | Medium | Have BeH2 ready; H2O pipeline coded |

---

## 9. Repository State for Submission

### Must be clean and reproducible:
```
NuroVQE/
├── neurovqe2/                    # Core package
│   ├── Q1_PLAN.md                # This plan
│   ├── RESEARCH_PROTOCOL.md      # Frozen protocol
│   ├── scaled_runner.py          # Single entry point
│   ├── gnn_policy.py
│   ├── circuit_graph.py
│   ├── gnn.py
│   ├── features.py
│   ├── molecules.py
│   ├── data/
│   │   ├── lih_hamiltonians.json
│   │   └── beh2_hamiltonians.json
│   └── results/                  # All JSON + .md reports
├── experiments/                  # Original (unchanged)
├── Q1_PLAN.md                    # Copy at root
└── README.md                     # Updated with Q1 results
```

### Commit message for Q1-ready tag:
```
git tag -a q1-ready -m "Q1 submission ready: LiH 8-qubit results with ZNE, all baselines, ablations"
git push origin q1-ready
```

---

## 10. Authorship & Contributions

| Role | Contribution |
|---|---|
| **Sarfaraj** | Concept, GNN implementation, protocol design, all experiments, manuscript |
| **Dr. Soamdeep Singha** | Supervision, theoretical guidance, manuscript editing |
| **Optional collaborator** | ADAPT-VQE implementation / noise model validation |

---

## 11. Go/No-Go Criteria (End of Week 3)

| Metric | Go Threshold |
|---|---|
| LiH held-out success rate (neurovqe2) | > 50% |
| Beats random + HEA on held-out (paired p < 0.05) | Yes |
| ZNE reduces median error by > 30% | Yes |
| All baselines run without errors | Yes |
| Total compute < 48 hours wall time | Yes |

**If any criterion fails → reassess scope, potentially target npj QI with LiH-only result.**

---

## 12. Immediate Next Steps (This Week)

1. [ ] **Launch full LiH experiment** with Q1 budgets (20 epochs, 30 restarts, 10 seeds)
2. [ ] **Implement ADAPT-VQE baseline** using OpenFermion's `uccsd_singlet_generator` + commutator gradients
3. [ ] **Load real IBM calibration** (ibmq_manila or similar) for noise model
4. [ ] **Implement measurement grouping** (greedy commuting Pauli groups)
5. [ ] **Copy this plan to repo root** and commit

---

**Plan approved by:** _________________ **Date:** _________________  
**Next review:** End of Week 3 (Go/No-Go)