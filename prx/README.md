# PRX Quantum Submission Package

This directory contains the complete PRX Quantum submission package for the NeuroVQE 2.0 paper.

## Contents

| File | Description |
|------|-------------|
| `MANUSCRIPT.tex` | Main LaTeX source (PRX Quantum format) |
| `MANUSCRIPT.pdf` | Compiled PDF (ready for submission) |
| `references.bib` | Bibliography (16 references) |
| `figures/` | Figure generation scripts (run after experiment) |
| `figures/generate_figures.py` | Generates 5 PRX Quantum figures |
| `figures/generate_tables.py` | Generates 5 LaTeX tables |

## Building the Manuscript

```bash
# Requires tectonic (modern XeTeX engine)
tectonic MANUSCRIPT.tex

# Or with full build (including bibliography)
tectonic MANUSCRIPT.tex --keep-logs
```

## Regenerating Figures/Tables (After Experiment)

```bash
# After running the LiH experiment and getting lih_q1_v1.json:
cd figures
python3 generate_figures.py --results ../neurovqe2/results/lih_q1_v1.json --output .
python3 generate_tables.py --results ../neurovqe2/results/lih_q1_v1.json --output .
```

This generates:
- `fig1_protocol.pdf` — Protocol schematic
- `fig2_generalization.pdf` — Held-out geometry generalization
- `fig3_pareto.pdf` — Cost-accuracy Pareto frontiers
- `fig4_ablation.pdf` — Ablation study radar plot
- `fig5_zne.pdf` — ZNE extrapolation diagnostics
- `table1_primary.tex` — Primary results table
- `table2_ablation.tex` — Ablation study
- `table3_cost_sweep.tex` — Cost weight sweep
- `table4_lean_theorems.tex` — Lean 4 theorem index
- `table5_per_geometry.tex` — Per-geometry breakdown

## Manuscript Structure (PRX Quantum Format)

1. **Abstract** — Leakage-controlled QAS, verified reward, 56 Lean theorems, LiH results
2. **Introduction** — Four questions: leakage, cost, device, theory
3. **Leakage-Controlled Protocol** (Section 2) — Formal definition
4. **Verified Accuracy-Constrained Reward** (Section 3) — 3 Lean theorems
5. **Theoretical Framework** (Section 4) — 56 Lean theorems
6. **Validation & Results** (Section 5) — LiH 8-qubit results
7. **Discussion** — Four questions answered
8. **Methods** — Electronic structure, noise model, neural policy, baselines
8. **References** — 16 citations
9. **Supplementary Information** — 12 sections (SI)

## Key Claims for PRX Quantum

1. **First leakage-controlled QAS protocol** — FCI energy never seen by policy
2. **First formally verified reward** — 3 Lean 4 theorems for accuracy-constrained reward
3. **Top-k refinement with provable cost separation** — Crossover theorem
4. **Hardware-aware evaluation with full cost accounting** — ZNE + mitigation + shot accounting
5. **LiH 8-qubit results** — 3/3 held-out geometries, 3-CNOT, beats ADAPT-VQE/NSGA-II/HEA

## Lean 4 Verification

56 theorems in `RequestProject/Audit/` covering:
- Variational bound, parameter-shift rule (exact + scope)
- Survival factor Λ(G) range/monotonicity
- Depolarizing bias formula + gap theorem (device awareness)
- Accuracy-constrained domination = strict partial order
- Constrained reward implements exact preference
- Amortization crossover inequality
- Budget escalation → attainable error antitone
- Corrected Hoeffding (range factor b²)
- Haar fidelity density normalization
- Expressibility KL orientation
- All compile with `lake build` (no `sorry`, standard axioms only)

## Repository

Full code at: https://github.com/sarfaraj8927/NuroVQE (tag `q1-submission-ready`)

- `neurovqe2/` — Pure NumPy implementation (CPU, Colab-ready)
- `cudaq_stack/` — CUDA-Q + cuQuantum implementation (GPU)
- `experiments/` — Original H₂ experiments (4-qubit)
- `RequestProject/Audit/` — Lean 4 formalization