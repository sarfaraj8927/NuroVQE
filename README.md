This project was edited by [Aristotle](https://aristotle.harmonic.fun).

To cite Aristotle:
- Tag @Aristotle-Harmonic on GitHub PRs/issues
- Add as co-author to commits:
```
Co-authored-by: Aristotle (Harmonic) <aristotle-harmonic@harmonic.fun>
```

# NeuroVQE — corrected summit proposal and machine-checked audit

This repository contains the original NeuroVQE material (the two manuscript drafts, the
architecture document and the Colab notebook printout) together with the new deliverables:

| File | Contents |
|---|---|
| `MANUSCRIPT.tex`, `MANUSCRIPT.pdf` | The self-contained research paper in npj journal format: abstract, introduction, results (framework, the full theory as numbered definitions, lemmas, theorems and proofs, and all eleven measured experiments), discussion, methods, data and code availability, references and a supplementary table mapping every numbered result to its machine-checked counterpart. Compile with `tectonic MANUSCRIPT.tex` (or any LaTeX engine). |
| `THESIS.md` | The thesis-style write-up of the whole project: front matter, eight chapters (introduction, literature, audit, methodology, machine-checked foundations, implementation, results, conclusions), references and four appendices. |
| `THESIS.tex`, `THESIS.pdf` | The same thesis typeset for submission: a LaTeX source (title page, numbered chapters and sections, automatic table of contents, booktabs tables) and the compiled 67-page PDF. Both are generated from `THESIS.md` by `python3 tools/build_thesis_pdf.py`, so the Markdown remains the single source. |
| `PROPOSAL.md` | The innovation-summit proposal, rewritten so that every claim it makes is one that survives checking. |
| `READING_LIST.md` | A 100-paper reading programme covering the whole domain — VQE, ansatz design, architecture search, noise characterisation, error mitigation, error-correcting codes, decoders, error correction on real hardware and fault-tolerant chemistry — with a six-week reading order and a design brief (§13) for the hardware-error-correction elements to be added to the framework. |
| `ERRATA.md` | The full audit: what is wrong in the drafts, why, and how to fix each item. |
| `REDESIGN.md` | What to change — structurally and in the engineering — so that the purposes of the proposal are met rather than dropped, with the measured effect of each change that has already been made. |
| `EXPERIMENTS.md` | The experimental programme: what can be measured with classical compute, what was measured here, and which claims the measurements support — including the ones they do not. |
| `RESULTS.md` | The measured results, generated from the raw output by `experiments/make_report.py`. |
| `experiments/` | The code: an exact 4-qubit simulator, the search methods and baselines, and eight experiment scripts with their raw JSON output. |
| `cudaq_stack/` | The whole framework implemented on the NVIDIA quantum stack (CUDA-Q with cuQuantum): the package `neurovqe_cudaq/`, six stage scripts with their raw JSON output, and `RESULTS_CUDAQ.md`. See `CUDAQ_STACK.md` for what maps onto which CUDA-Q component. |
| `RequestProject/Theory.lean` | Index of the machine-checked results quoted in `MANUSCRIPT.tex`, together with the supplementary foundations proved in `RequestProject/Theory/Foundations.lean`. |
| `RequestProject/Audit/` | A Lean 4 formalisation of the mathematical claims — the correct ones are proved, the incorrect ones are refuted by explicit counterexamples. The build is complete and contains no unproved steps. |

## Running the experiments

```
pip install numpy scipy pyscf openfermion
python3 experiments/gen_hamiltonians.py          # H2/STO-3G Hamiltonians, 0.40-3.00 A
OMP_NUM_THREADS=1 python3 experiments/exp0_validation.py   # ... exp1 ... exp7
python3 experiments/make_report.py               # regenerates RESULTS.md
# the redesign experiments:
OMP_NUM_THREADS=1 python3 experiments/exp8_device_aware.py     # layout from calibration data
OMP_NUM_THREADS=1 python3 experiments/exp9_cost_aware_rl.py    # accuracy-constrained learner
OMP_NUM_THREADS=1 python3 experiments/exp10_amortised.py       # cost per curve
```

Headline measurements: automatically discovered 3-CNOT, depth-5 circuits reach chemical
accuracy at all 27 geometries (122/135 runs), against 48 CNOTs for UCCSD; one discovered
architecture covers the whole curve after parameter re-optimisation (27/27); the noise bias
is +0.043 Ha for 3 CNOTs against +0.728 Ha for UCCSD.  Three negative results are reported
too — see `EXPERIMENTS.md` §D — and `REDESIGN.md` says what was changed in response:
pricing the workflow per potential-energy curve (27/27 geometries for 13,053 energy
evaluations against 32,472 for the best hand-designed baseline), a calibration-driven
layout stage (median noisy error 0.1002 → 0.0508 Ha, bad-link usage 110/120 → 0/120), and
a single accuracy-constrained learner that replaces the GA → RL handoff (160/160 successes
at a 3-CNOT median).

## Summary of the audit

Confirmed correct: the variational bound, the parameter-shift rule under a
parameter-independent noise channel, the "37% depth reduction" arithmetic, the curriculum
geometric sum, and the survival-probability bound (under hypotheses that must be stated).

Must be corrected: the "42% fewer CNOTs" figure (it is 25%), the Haar fidelity density in
Appendix A, the two conflicting definitions of expressibility and the resulting inverted
Pareto objective, the missing range factor in the Hoeffding bound, the over-stated global
convergence theorem, the curriculum reachability lemma at fixed depth budget, the sign
convention of the shaping reward, the contradictory complexity statements, the Table II
statistics, the `SU(2ⁿ)` codomain in Definition 1, and a number of reporting issues
(qubit counts, thresholds, optimiser, an empty branch in Algorithm 1).

See `ERRATA.md` for details and `RequestProject/Audit/` for the proofs.

## Building the Lean audit

```
lake build
```
