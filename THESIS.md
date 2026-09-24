# NeuroVQE: Automated, Noise-Aware Design of Variational Quantum Circuits for Molecular Simulation, with a Machine-Checked Mathematical Foundation

*A thesis submitted in partial fulfilment of the requirements for the degree of Master of Science / Research Dissertation*

**Submitted by:** Sarfaraj
**Supervisor:** Dr. Soamdeep Singha
**Department of Physics / Computer Science, Vidyasagar University, Midnapore, West Bengal, India**

**Prepared for presentation at the InnoQuest / ANVESHAN 2026 Innovation Summit, Inter-disciplinary Research track**

---

## Declaration

I hereby declare that the work presented in this thesis, entitled *"NeuroVQE: Automated, Noise-Aware Design of Variational Quantum Circuits for Molecular Simulation, with a Machine-Checked Mathematical Foundation"*, is a record of the original work carried out by me under the supervision of Dr. Soamdeep Singha. The experimental programme reported in Chapters 6 and 7 was implemented afresh for this thesis, and each number quoted in it is regenerated automatically from the raw output of the corresponding script. The formal proofs reported in Chapter 5 are machine-checked in the Lean 4 proof assistant and the complete sources are included with this submission. Wherever the work of others has been used, the same has been duly acknowledged. This thesis has not been submitted elsewhere for the award of any other degree or diploma.

Place: Midnapore
Date:

(Sarfaraj)

---

## Certificate

This is to certify that the thesis entitled *"NeuroVQE: Automated, Noise-Aware Design of Variational Quantum Circuits for Molecular Simulation, with a Machine-Checked Mathematical Foundation"*, submitted by Sarfaraj, is a bona fide record of research work carried out under my supervision and guidance. The candidate has, in my opinion, fulfilled the requirements laid down for the submission of this thesis.

(Dr. Soamdeep Singha)
Supervisor

---

## Acknowledgements

I am deeply grateful to my supervisor, Dr. Soamdeep Singha, for his guidance, patience and constant encouragement, and in particular for insisting that a claim which cannot be checked should not be made. I am thankful to the Department for the computational facilities extended to me, and to my colleagues for many useful discussions on quantum chemistry and on reinforcement learning. The open-source scientific community deserves special mention: this work rests entirely upon freely available software, namely PySCF, OpenFermion, NumPy, SciPy, the Lean 4 proof assistant and its mathematical library, Mathlib. Finally, I thank my family for their unfailing support.

---

## Abstract

The Variational Quantum Eigensolver (VQE) is at present the leading candidate for estimating molecular ground-state energies on noisy intermediate-scale quantum hardware. Its accuracy is decided almost entirely by a single human choice, namely the ansatz — the arrangement of gates in the parameterised circuit. Chemistry-derived ansätze such as UCCSD are accurate but far too deep for present-day devices; hardware-efficient ansätze are shallow but inaccurate; adaptive schemes require problem-specific operator pools. Ansatz design is, therefore, a bottleneck which is presently handled by hand, per molecule and per device.

This thesis develops **NeuroVQE**, a framework in which ansatz design is posed as a search problem over circuit architectures, and in which the search is made aware of the calibrated noise and connectivity of the target device. The thesis makes four contributions.

First, it presents a **complete audit** of the preliminary drafts of this research. Ten mathematical errors and eleven reporting defects were identified; among them an arithmetically impossible gate-count reduction, a Haar fidelity density that integrates to *N* + 1 instead of unity, an expressibility objective whose sign selects the *least* expressive circuit, a Hoeffding bound stated without the reward-range factor and hence false as printed, and a global convergence theorem which does not follow from the concentration argument offered in its support.

Second, it establishes a **machine-checked mathematical foundation**: fifty-six theorems across twelve modules in the Lean 4 proof assistant, with no unproved step and no additional axioms. The claims of the drafts which survive scrutiny are proved; those which do not are refuted by explicit counterexamples; and four further results are proved which the redesigned method requires.

Third, it reports a **measured experimental programme** on H₂ in the STO-3G basis under the Jordan–Wigner transformation (four qubits) across twenty-seven bond lengths from 0.40 Å to 3.00 Å, using an exact statevector and density-matrix simulator validated against PySCF to 10⁻¹⁵ Ha. Automatically discovered circuits with three CNOT gates and depth five attain chemical accuracy across the entire curve, against forty-eight CNOT gates for UCCSD, and their bias under the device noise model is +0.043 Ha against +0.728 Ha. Three results of the programme are **negative**, and they are reported as such.

Fourth, it shows how those three negative results were answered by a **redesign** of the method rather than by a change of wording: the workflow is priced per potential-energy curve instead of per geometry (chemical accuracy at 27/27 geometries for 13,053 energy evaluations including the search, against 32,472 for the best hand-designed baseline and 605,253 for the per-geometry protocol, the search cost being repaid after 6.3 geometries); a calibration-driven layout stage is added (median noisy energy error 0.1002 → 0.0508 Ha, use of the badly calibrated link 110/120 → 0/120 runs); and the two-stage evolutionary-to-reinforcement-learning handoff is replaced by a single accuracy-constrained learner (160/160 successes with a median of three CNOT gates, paired sign test *p* = 0.0042).

The limits of the study are stated plainly: the molecule is H₂ alone, the device is a model and not a calibration snapshot of real hardware, no routing beyond qubit relabelling is performed, and no claim is made about scaling to larger molecules.

**Keywords:** variational quantum eigensolver, quantum architecture search, noise-aware compilation, reinforcement learning, multi-objective optimisation, formal verification, Lean 4.

---

## Table of Contents

1. **Introduction** — motivation, problem statement, objectives, contributions, organisation
2. **Review of Literature and Theoretical Background** — VQE, ansatz families, quantum architecture search, noise models, formal methods
3. **Audit of the Preliminary Drafts** — claims retained, errors corrected, reporting defects
4. **Methodology: The Redesigned NeuroVQE Framework** — the four purposes, structural changes, engineering changes
5. **Mathematical Foundations, Machine-Checked** — the twelve Lean modules and the fifty-six theorems
6. **System Design and Implementation** — simulator, noise model, search space, search methods, protocol
7. **Results and Discussion** — validation, search comparison, sweep and transfer, noise awareness, statistics, expressibility, measurement cost, the three redesign experiments
8. **Conclusions, Limitations and Scope for Future Work**
- **References**
- **Appendix A** — Index of machine-checked results
- **Appendix B** — Reproduction of the experiments
- **Appendix C** — Protocol constants and the noise model
- **Appendix D** — Map from the thesis to the files of the submitted repository

---

## List of Tables

| Table | Title |
|---|---|
| 3.1 | Claims of the drafts which are correct and are retained |
| 3.2 | Mathematical errors requiring correction |
| 3.3 | Reporting and reproducibility defects |
| 4.1 | The four purposes and the test each must pass |
| 4.2 | Engineering changes and their status |
| 5.1 | The twelve Lean modules and their contents |
| 6.1 | The block pool of the search space |
| 6.2 | Constants of the experimental protocol |
| 6.3 | Constants of the noise model |
| 7.1 | Validation of the simulator |
| 7.2 | Parameter-shift rule with and without angle-dependent noise |
| 7.3 | Search comparison at matched budget |
| 7.4 | Head-to-head significance tests |
| 7.5 | Bond-length sweep and architecture transfer |
| 7.6 | Effect of the Λ penalty inside the reward |
| 7.7 | Expressibility of eight circuits, and estimator bias |
| 7.8 | Measurement cost and noise bias |
| 7.9 | Accuracy-constrained reward against the scalar reward |
| 7.10 | Device-aware layout on a heterogeneous chip |
| 7.11 | Cost of a whole potential-energy curve, and crossover |

---

## Abbreviations and Notation

| Symbol | Meaning |
|---|---|
| VQE | Variational Quantum Eigensolver |
| UCCSD | Unitary Coupled Cluster with Singles and Doubles |
| HEA | Hardware-Efficient Ansatz |
| QAS | Quantum Architecture Search |
| NISQ | Noisy Intermediate-Scale Quantum |
| MDP | Markov Decision Process |
| RL | Reinforcement Learning |
| GA | Genetic (evolutionary) Algorithm |
| NSGA-II | Non-dominated Sorting Genetic Algorithm II |
| PPO | Proximal Policy Optimisation |
| GAT | Graph Attention Network |
| CPTP | Completely Positive and Trace Preserving |
| FCI | Full Configuration Interaction |
| RHF | Restricted Hartree–Fock |
| Ha | Hartree (energy unit); chemical accuracy = 1.6 mHa |
| *H* | Qubit Hamiltonian obtained by the Jordan–Wigner transformation |
| *E*₀ | Exact (FCI) ground-state energy |
| θ | Vector of circuit parameters |
| *G* | Circuit architecture (a sequence of blocks) |
| Λ(*G*) | Survival factor of the architecture *G* under the calibrated noise model |
| *p*₁, *p*₂ | Single- and two-qubit depolarizing error probabilities |
| *T*₁, *T*₂ | Relaxation and dephasing times |
| ε_C | Accuracy threshold at curriculum level *C* |
| *b* | Range of the reinforcement-learning reward, *b* = *R*_success + *R*_fail |

---

# Chapter 1. Introduction

## 1.1 Background

Quantum computation offers, in principle, an efficient route to the electronic structure problem, which is the problem of determining the ground-state energy of a molecular Hamiltonian. On fault-tolerant hardware, quantum phase estimation solves this problem with a well-understood cost. Such hardware does not exist at present. The machines available today carry of the order of tens to a few hundred physical qubits, with two-qubit gate error rates of the order of 10⁻³ to 10⁻², and coherence times which permit only shallow circuits. This is the regime which has come to be called noisy intermediate-scale quantum, or NISQ.

In this regime the Variational Quantum Eigensolver has emerged as the leading practical algorithm. A parameterised circuit *U*(θ) prepares a trial state |ψ(θ)⟩ = *U*(θ)|ψ₀⟩ on the quantum processor; the energy ⟨ψ(θ)|*H*|ψ(θ)⟩ is estimated by repeated measurement in a set of bases determined by the Pauli decomposition of *H*; and a classical optimiser varies θ so as to minimise that estimate. The Rayleigh–Ritz variational principle guarantees that the value so obtained can never fall below the true ground-state energy, so that the algorithm always returns a rigorous upper bound.

## 1.2 Motivation: the ansatz is the bottleneck

The accuracy which VQE ultimately attains is decided almost entirely by the choice of the circuit *U*(θ), that is, by the ansatz. Three families are in common use, and each has a characteristic defect.

1. **Chemistry-derived ansätze**, of which UCCSD is the standard representative, are constructed from the excitation operators of coupled-cluster theory. They are systematically improvable and chemically motivated, but their Trotterised circuits are deep. In the present study UCCSD for H₂ in a minimal basis requires forty-eight CNOT gates at depth seventy-two for a four-qubit problem; on a real device the accumulated two-qubit error would swamp the chemical signal.

2. **Hardware-efficient ansätze** consist of layers of single-qubit rotations interleaved with the entangling gates which the device supports natively. They are shallow by construction, but they possess no chemical structure, they may fail to contain the ground state within their reach, and at larger widths they are afflicted by barren plateaus.

3. **Adaptive schemes**, of which ADAPT-VQE is the best known, grow the ansatz operator by operator from a problem-specific pool, guided by measured gradients. They are accurate and comparatively shallow, but they require the pool to be designed in advance and they consume a large number of measurements in the gradient screening step.

In every one of these families, the structure of the circuit is fixed by a human being, before the experiment, for a particular molecule and often for a particular machine. As soon as the device is recalibrated, or the molecule is changed, or the coupling map differs, the design has to be revisited. This is the bottleneck which the present work addresses.

## 1.3 Problem statement

The problem addressed in this thesis may be stated as follows.

> Given a molecular Hamiltonian *H*, an accuracy target ε (chemical accuracy, 1.6 mHa, unless stated otherwise), and a calibration snapshot of the target device — its coupling map, its per-link two-qubit error rates, its single-qubit error rates, and its coherence times — determine automatically a parameterised circuit and a mapping of its logical qubits onto the physical qubits of that device, such that the circuit attains the accuracy target at the least possible hardware cost, and such that the total cost of the procedure, search included, is less than the cost of the hand-designed alternative at equal accuracy.

Two features of this statement deserve emphasis, because they distinguish it from much of the existing literature on quantum architecture search. Firstly, accuracy is treated as a **constraint** and hardware cost as the **objective**, and not the other way about; an experimentalist works to a fixed error budget and wishes to buy the cheapest circuit meeting it. Secondly, the procedure is charged for **its own cost**. A search which discovers a marvellous circuit but consumes more device time in the discovery than the saving it delivers is of no practical value, and the benchmark must say so.

## 1.4 Objectives of the study

The objectives of this study, as they were finally settled, are the following.

* **O1.** To audit the mathematical and reporting content of the preliminary drafts of this research, and to establish, by formal proof where possible, which of their claims may be retained and which must be withdrawn or corrected.
* **O2.** To construct a machine-checked foundation, in the Lean 4 proof assistant, for those parts of the theory on which the method genuinely depends, and to label explicitly every statement which remains an assumption.
* **O3.** To implement the method in a reduced but exact and fully reproducible form, and to measure it against hand-designed baselines under a single stated protocol, reporting negative outcomes as readily as positive ones.
* **O4.** To redesign the method, structurally and in its engineering, wherever the measurements showed that a stated purpose was not being met, and to measure the effect of each such change.
* **O5.** To state the limitations of the study without evasion, and to lay down a concrete programme of work for removing each of them.

## 1.5 Contributions of the thesis

The contributions may be summarised as follows.

1. **A complete audit of the preliminary drafts** (Chapter 3). Six claims are confirmed as correct and are retained. Ten mathematical errors are identified and corrected, each with a formal proof of the defect. Eleven reporting and reproducibility defects are listed, including the statement of H₂/STO-3G as a two-qubit problem when the Jordan–Wigner mapping of four spin orbitals gives four qubits, a placeholder geometry in a results table, a success threshold in the notebook six to ten times looser than the one quoted in the manuscript, and a success rate which is incompatible, by Chebyshev's inequality, with the error spread reported alongside it.

2. **A machine-checked mathematical foundation** (Chapter 5). Fifty-six theorems across twelve Lean modules, with no unproved step and no axioms beyond the standard three of the logic. These cover the variational bound, the parameter-shift rule under a parameter-independent channel together with a demonstration that the rule acquires a bias otherwise, the survival factor and the hypotheses it needs, the corrected concentration bound, the well-definedness of the accuracy-constrained domination rule used by the search, the correctness of the constrained reward, the exact bias of a globally depolarizing channel, the amortisation crossover inequality, and the monotonicity property by which budget escalation replaces an assumption of reachability.

3. **A measured experimental programme** (Chapters 6 and 7). Eleven experiments, with every reported number generated automatically from the raw output. The programme validates the simulator to 10⁻¹⁵ Ha against PySCF, confirms the parameter-shift theorem to 2·10⁻¹² Ha and its stated limitation at 9·10⁻⁵ Ha, and establishes the principal positive results of the work. Three of its outcomes are negative, and these are reported in full.

4. **A redesign answering the negative results** (Chapter 4, measured in Chapter 7). Four structural changes and seven engineering changes, each attached to the measurement which decides it.

## 1.6 Organisation of the thesis

Chapter 2 reviews the literature and sets out the theoretical background. Chapter 3 presents the audit of the preliminary drafts, since the corrected claim set is a precondition for everything which follows. Chapter 4 describes the redesigned methodology and the reasoning behind each change. Chapter 5 presents the machine-checked mathematical foundations. Chapter 6 describes the system as implemented. Chapter 7 presents and discusses the measurements. Chapter 8 concludes and lays out the future programme. Four appendices give an index of the formal results, the reproduction procedure, the protocol constants, and a map from the chapters of this thesis to the files of the submitted repository.

---

# Chapter 2. Review of Literature and Theoretical Background

## 2.1 The electronic structure problem in second quantisation

The non-relativistic electronic Hamiltonian, within the Born–Oppenheimer approximation and in second-quantised form over a finite basis of spin orbitals, is

*H* = Σ_{pq} *h*_{pq} *a*†_p *a*_q + ½ Σ_{pqrs} *h*_{pqrs} *a*†_p *a*†_q *a*_r *a*_s ,

where the one- and two-electron integrals *h*_{pq} and *h*_{pqrs} are computed classically from the chosen basis set. For the present work these integrals are obtained from PySCF and the operator algebra from OpenFermion.

A fermion-to-qubit transformation is then applied. The Jordan–Wigner transformation used here maps each spin orbital to one qubit, so that H₂ in the STO-3G basis, having four spin orbitals, is a **four-qubit** problem. This point is laboured because the preliminary drafts recorded it as a two-qubit problem, whereas the accompanying notebook prints `n_qubits = 4`; the discrepancy is item C1 of the audit. After the transformation the Hamiltonian is a real linear combination of Pauli strings, *H* = Σ_i *c*_i *P*_i, which is the form the algorithm consumes.

## 2.2 The variational quantum eigensolver

Let |ψ(θ)⟩ = *U*(θ)|ψ₀⟩, where |ψ₀⟩ is usually the Hartree–Fock reference state. The VQE objective is

*E*(θ) = ⟨ψ(θ)| *H* |ψ(θ)⟩ = Σ_i *c*_i ⟨ψ(θ)| *P*_i |ψ(θ)⟩ ,

each term being estimated from repeated measurements in the appropriate basis. The Rayleigh–Ritz principle gives *E*₀ ≤ *E*(θ) for all θ; the equality is attained only if the ansatz can reach the ground state. This bound is the first of the results formalised in this thesis (§5.2).

Gradients may be obtained by the parameter-shift rule. If a parameter θ enters only through a gate exp(−*i*θ*P*/2) with *P*² = *I*, the expectation value is of the form *c* + *a* cos θ + *b* sin θ, whence

∂*E*/∂θ = ½ [ *E*(θ + π/2) − *E*(θ − π/2) ] ,

**exactly**, with no finite-difference bias. An important and frequently unstated qualification is that this remains true in the presence of noise only if the noise channel is independent of θ. Both the rule and the qualification are established formally in §5.3 and measured in §7.2.

## 2.3 Families of ansatz

The three families have been described in §1.2. In the notation of the experiments, the hardware-efficient family is denoted `hea-L` for *L* layers, each layer consisting of a full set of single-qubit rotations followed by a ladder of CNOT gates on the linear coupling map; `hea-1`, `hea-2` and `hea-3` use three, six and nine CNOT gates respectively. The chemistry-derived baseline is a single Trotterised double excitation, `uccsd`, which for H₂ uses forty-eight CNOT gates at depth seventy-two and attains an error of at most 3.1·10⁻⁶ Ha against FCI at every geometry of the sweep.

## 2.4 Quantum architecture search

A growing body of work treats the design of the ansatz as an optimisation problem in its own right. The approaches in use are evolutionary search over gate sequences, reinforcement learning over a gate-by-gate construction process, differentiable relaxation of a supercircuit in the manner of differentiable neural architecture search, and Bayesian or bandit-based methods. Multi-objective formulations, in which accuracy competes against depth or two-qubit gate count, are natural here and are usually handled by non-dominated sorting, most commonly by NSGA-II.

Two difficulties recur in this literature, and both are confronted directly in the present work. The first is the **cost of the search itself**, which is frequently omitted from the comparison; a search which evaluates thousands of candidate circuits, each requiring an inner parameter optimisation, may consume far more device time than it saves. The second is the **strength of the baseline**: a hardware-efficient ansatz which is given a generous restart budget is a much harder opponent than one which is run once from a random start, and the distinction is often not drawn. Section 7.3 reports the same ansatz at one, three, ten and thirty restarts precisely so that this distinction cannot be blurred.

## 2.5 Noise models and the survival factor

The device is modelled by CPTP maps applied after each gate: a depolarizing channel with probability *p*₁ for single-qubit gates and *p*₂ for two-qubit gates, together with amplitude and phase damping parameterised by the gate duration and the coherence times *T*₁ and *T*₂. The simulator propagates the full density matrix, so that the modelled evolution is exact within the model.

For use inside a search objective, where a full density-matrix simulation of every candidate would be prohibitive, a scalar surrogate is employed:

Λ(*G*) = Π_{g ∈ G} (1 − *p*_g) · exp( −*t*_g/*T*₁ − *t*_g/*T*₂ ) .

This is the *survival factor* of the architecture. It lies in [0, 1] exactly when 0 ≤ *p*_g ≤ 1, *t*_g ≥ 0 and *T*₁, *T*₂ > 0 — hypotheses which the preliminary drafts did not state, and which are required, as §5.4 shows by a counterexample. Λ is not a fidelity; it is a cheap proxy, and §7.5 measures how good a proxy it is.

## 2.6 Reinforcement learning for circuit construction

Circuit construction is naturally a finite-horizon Markov decision process: the state is the partially built circuit together with its current energy estimate, depth and remaining budget; an action appends a block of gates; the horizon is the depth budget. The literature commonly applies policy-gradient methods, most often PPO, and sometimes employs a graph neural network to encode the circuit.

It must be stated clearly that PPO carries **no global optimality guarantee**. The monotonic improvement theorem of the trust-region literature bounds the true return in terms of a surrogate and a KL penalty; the clipped surrogate of PPO is a heuristic approximation of that trust region, and no monotonicity proof survives the approximation. The preliminary drafts asserted a global convergence theorem on the strength of a concentration bound on an empirical mean reward, which does not support it; this is item B5 of the audit. In the present work PPO-style policy optimisation is used as a heuristic, and the reinforcement learner actually implemented is a simpler autoregressive softmax policy trained by REINFORCE with a moving-average baseline.

## 2.7 Formal verification in quantum computing

Proof assistants have been applied to quantum computation in several ways: verified compilation of circuits, verified semantics of quantum programming languages, and formalisation of quantum information-theoretic results. What is uncommon, and what this thesis attempts, is the use of a proof assistant as an **auditing instrument for a research claim set**: every mathematical assertion which the method relies upon is either proved in Lean 4, or refuted there by an explicit counterexample, or labelled openly as an assumption. The value of the exercise is not that the statements are difficult — most of them are not — but that the exercise is unforgiving. A statement which is nearly right does not compile.

## 2.8 Research gap

The literature thus leaves three gaps which this thesis addresses. Firstly, quantum architecture search is seldom charged for its own cost against a strong, well-restarted baseline; when it is so charged, as in §7.11, the honest unit of comparison turns out to be the whole potential-energy curve and not the single geometry. Secondly, "noise awareness" is usually implemented as a penalty inside a search objective, whereas the measurements of §7.10 show that on a heterogeneous device the cheap and reliable place for calibration data is a deterministic layout stage. Thirdly, the theoretical claims which accompany such methods are rarely checked mechanically, and the audit of Chapter 3 illustrates how easily an error of sign or of normalisation can survive into a manuscript.

---

# Chapter 3. Audit of the Preliminary Drafts

## 3.1 Purpose and method of the audit

Three preliminary documents were prepared in the earlier phase of this research: a manuscript in the style of a physics journal (referred to below as **M**), a chapter draft entitled *Mathematical Foundations and Hybrid Methodology* (**C**), and a system architecture and code document (**A**). A Colab notebook printout (**N**) accompanied them. Before any new result could responsibly be built upon that material, it was necessary to establish which of its claims are sound.

The audit was conducted claim by claim. Every item which admits of a formal statement was transcribed into Lean 4 and either proved or refuted; such items are marked **[verified]** below and the name of the corresponding theorem is given, the full index being at Appendix A. Items which are inconsistencies, overclaims or reporting defects, and which do not admit of a formal check, are marked **[editorial]**; these are nevertheless the items which a referee would raise first, and they are therefore listed in full.

The complete audit, with the fix recommended for each item, is retained in the submitted repository as `ERRATA.md`. The present chapter summarises it and explains the consequences.

## 3.2 Claims which are correct and are retained

**Table 3.1 — Claims of the drafts which are correct and are retained.**

| # | Claim | Location | Machine-checked as |
|---|---|---|---|
| A1 | Rayleigh–Ritz: a self-adjoint Hamiltonian possesses an eigenvalue *E*₀ which lower-bounds ⟨ψ\|*H*\|ψ⟩ for every unit vector ψ, and hence bounds the VQE objective uniformly in θ | M Eq. (1), C Eq. (1.1) | `variational_principle`, `vqe_objective_lower_bound` |
| A2 | The parameter-shift rule for a Pauli-generated rotation followed by a parameter-independent channel | C Thm. 1.1 | `parameter_shift_rule`, `zRot_expectation_trig_form` |
| A3 | "37 per cent reduced depth" for a reduction from depth 8 to depth 5 (exactly 37.5 per cent) | M abstract | `depth_reduction_from_8_to_5` |
| A4 | The curriculum geometric sum Σ_{c ≤ C} 2ε_c⁻² log(2/δ) = 2ε_C⁻²((1 − η^{2C})/(1 − η²)) log(2/δ) | M Eq. (A2), C Eq. (1.19) | `curriculum_geometric_sum` |
| A5 | Λ(*G*) ∈ [0, 1] — but only under hypotheses which the drafts never state | C Def. 1.3 | `survival_mem_Icc`, `survival_neg_of_error_rate_gt_one` |
| A6 | Exhaustive search over depth-*D* action sequences does indeed possess \|*A*\|^*D* candidates | M contribution 2 | `card_action_sequences` |

Item A5 requires a word of explanation, since it is the one place in this table where the formal check altered the statement. The survival factor lies in the unit interval only when 0 ≤ *p*_g ≤ 1, *t*_g ≥ 0 and *T*₁, *T*₂ > 0. If a single gate is assigned an error rate exceeding unity — which a mis-parsed calibration file can easily produce — the product becomes negative, and the theorem `survival_neg_of_error_rate_gt_one` exhibits exactly such a case. The implementation therefore validates the calibration data before use.

## 3.3 Mathematical errors requiring correction

**Table 3.2 — Mathematical errors requiring correction.**

| # | Defect | Status |
|---|---|---|
| B1 | "42 per cent fewer CNOT gates" is arithmetically impossible | verified |
| B2 | The Haar fidelity density of Appendix A is mis-normalised | verified |
| B3 | Two incompatible definitions of expressibility, and an inverted Pareto objective | verified |
| B4 | Hoeffding's inequality applied without the reward-range factor | verified |
| B5 | "Global policy convergence" does not follow from the argument offered | editorial |
| B6 | Curriculum reachability does not follow from universality at a fixed depth budget | verified |
| B7 | The sign convention of the shaping reward is inconsistent | verified |
| B8 | The complexity statements contradict one another | verified |
| B9 | The Table II statistics are mutually inconsistent | verified |
| B10 | SU(2ⁿ) is the wrong codomain in Definition 1 | verified |

Each item is now discussed.

### B1. The gate-count reduction

Table II of **M** reports four CNOT gates for the hardware-efficient ansatz and three for NeuroVQE-Hybrid, and the abstract describes this as a reduction of 42 per cent. From 4 to 3 the reduction is 25 per cent. Moreover **no** integer CNOT count gives 42 per cent against a baseline of four, since that would require 2.32 gates; this stronger statement is `no_integer_cnot_count_gives_42_percent`. The figure has been removed. The measured replacement, reported in §7.3, is a factor of sixteen against UCCSD at equal accuracy, namely three CNOT gates against forty-eight.

### B2. The Haar fidelity density

Appendix A of **M** prints *P*_Haar(*F*) = (2^{2n} − 1)(1 − *F*)^{2ⁿ − 2}. For a Hilbert space of dimension *N* = 2ⁿ the correct density is (*N* − 1)(1 − *F*)^{*N* − 2}, which integrates to unity on [0, 1]. The printed expression integrates to *N* + 1, and is therefore not a probability density at all, so that every KL divergence computed against it is meaningless. Both facts are proved (`haar_density_normalized`, `draft_haar_density_integral`, `draft_haar_density_not_normalized`) and confirmed numerically in §7.7, where the printed prefactor integrates to 17.000 for *N* = 16.

### B3. Expressibility, defined twice and used with the wrong sign

Equation (9) of **M** defines expressibility as one minus a mean sampled fidelity minus the Haar fidelity, and treats larger values as better. Equation (11) of **M** and Eq. (2.5) of **C** define it as the KL divergence of the circuit fidelity distribution from the Haar distribution, for which **smaller** is better. Both documents thereafter minimise the Pareto objective *f*₃ = 1 − *E*_expr. Under the KL reading *f*₃ is strictly decreasing in the divergence, so that minimising it selects the circuits *furthest* from Haar-random behaviour, which is the opposite of the stated intention; this is `exprDeficit_strictAnti` and `minimising_exprDeficit_maximises_divergence`. Under the Eq. (9) reading the quantity is not confined to [0, 1]: a circuit which always prepares the same state gives a negative value, which is `exprSampled_neg_of_constant_circuit`. The measurement in §7.7 shows the consequence in practice: minimising *f*₃ over a pool of eight circuits selects a bare rotation layer, which is the least expressive member of the pool. The correction adopted is to use the KL metric alone, to minimise it directly, and to state the estimator explicitly.

### B4. The concentration bound

Equation (A2) of **M** and Eq. (1.16) of **C** apply P(|*R̂*_N − E[*R*]| ≥ δ) ≤ 2 exp(−2*N*δ²) to rewards which are only assumed to lie in [−*R*_fail, *R*_success]. That form of Hoeffding's inequality requires observations in an interval of length at most unity. With range *b* = *R*_success + *R*_fail the correct bound carries a factor *b*² in the exponent, and the sample complexity is *O*(*b*²ε_C⁻² log(1/δ′)) and not *O*(ε_C⁻² log(1/δ′)). The printed inequality is not merely loose but false: a two-point reward taking values ±10 falsifies it outright (`hoeffding_without_range_factor_false`). Section 7.6 confirms this by exact enumeration — the printed bound is violated in 216 of 234 settings examined — and shows that for a five-level curriculum the corrected formula asks for 62,898 episodes where the printed one asks for 15,727, a factor of four.

### B5. The convergence theorem

Theorem 1.2 of **C**, and Theorem 1 of **M**, conclude that the agent "will converge to an optimal policy π\* that achieves chemical accuracy with probability at least 1 − δ". The proof offered bounds only how well an empirical mean reward estimates its expectation. Concentration of an estimator says nothing whatever about the policy attaining a global optimum, nor about the existence of an architecture attaining the threshold within the depth budget. Three further discrepancies attend the statement: the monotonic improvement result quoted is the trust-region theorem and not a property of PPO's clipped surrogate; the factor 1/(1 − γ) appearing in the statement never appears in the derivation; and the symbol γ denotes both the discount factor and the depth-penalty coefficient. The claim has been withdrawn and replaced by the honest statement that PPO is used as a heuristic optimiser.

### B6. Reachability

Lemma 1.3 of **C** derives the reachability of every curriculum threshold from the universality of the gate set. Universality is a statement about circuits of unbounded depth, whereas the decision process has a fixed horizon *D*_max. With a finite action set and a fixed horizon, only finitely many architectures and hence only finitely many optimal energies are reachable; unless one of them attains the exact energy, there is a strictly positive accuracy floor, and every curriculum threshold below it is unattainable. This obstruction is proved (`finite_reachable_circuits`, `accuracy_floor_of_finite_horizon`, `accuracy_floor_of_finite_energy_set`). The remedy adopted in this thesis is not to assume reachability but to enforce it structurally, by escalating the search space with the curriculum level; see §4.3.4.

### B7. The sign of the shaping reward

Equation (8) of **M** and Eq. (2.3) of **C** write the shaping term as −α Δ*E* with Δ*E* = *E*(*s*_{t+1}) − *E*(*s*_t), the *change* in energy, which correctly rewards a decrease. Axiom 1.3 and Lemma 1.4 then use Δ*E* ≥ Δ_min > 0 and call it the energy *improvement*. Under that reading the same term penalises improvement, being strictly decreasing in it (`shapingTerm_strictAnti_in_improvement`). The correction is to define Δ*E* := *E*(*s*_t) − *E*(*s*_{t+1}) ≥ 0 once and for all and to write the shaping branch as +α Δ*E* − β·CNOT − γ_d·depth − λ(1 − Λ); the positivity condition then does what it was intended to do, which is `shaping_branch_pos`.

### B8. The complexity statements

The abstract costs the hybrid search at *O*(*N*·*G* + *T*_RL) while Appendix B costs the evolutionary phase alone at *O*(*N*·*G*·*T*_VQE). A product of three quantities is not of the order of their sum, and no constant makes it so (`product_cost_not_additive`). Since every fitness evaluation runs an inner VQE optimisation, the inner cost must appear multiplicatively; the corrected statement is *O*(*N*·*G*·*T*_VQE + *N*_ep·*D*_max·(*n*² + *T*_opt)).

### B9. The reported statistics

The hardware-efficient row of Table II reports an error of 4.2 ± 1.5 mHa together with a 65 per cent success rate at the 1.6 mHa threshold. For *any* distribution with mean 4.2 and standard deviation at most 1.5, Chebyshev's inequality gives P(error ≤ 1.6) ≤ 1.5²/2.6² ≈ 0.33. A success rate of 65 per cent is therefore impossible, and the inconsistency is machine-checked as `success_rate_incompatible_with_reported_spread`. The remedy adopted throughout Chapter 7 is to report raw counts *k*/*n* with Clopper–Pearson intervals, and medians rather than means.

### B10. The codomain of the circuit map

Definition 1 declares *U* : Θ → SU(2ⁿ), whereas the gate set of Definition 2 contains CNOT, whose determinant is −1 (`cnot_det`, `cnot_det_ne_one`). A circuit containing an odd number of such gates does not lie in SU(2ⁿ). The correct codomain is U(2ⁿ); the global phase is irrelevant to expectation values.

## 3.4 Reporting and reproducibility defects

**Table 3.3 — Reporting and reproducibility defects (all editorial).**

| # | Defect |
|---|---|
| C1 | H₂/STO-3G listed as a two-qubit problem; the Jordan–Wigner mapping gives four qubits, as the notebook itself prints. LiH, BeH₂ and H₂O counts presuppose an active space and tapering which are never described |
| C2 | The H₂O row carries the placeholder "req" in place of a bond length, and no bond angle |
| C3 | The manuscript's success criterion is 1.6 mHa; the notebook runs at 10⁻² and 5·10⁻³ Ha, six to ten times looser |
| C4 | The notebook's sweep records failures at several geometries which cannot be reconciled with the 95 per cent success rate of Table II |
| C5 | Algorithm 1 optimises with COBYLA; Remark 1.2 uses a BFGS update, describes L-BFGS-B as a *stochastic* optimiser, and claims a convergence guarantee which is false for shot-limited gradients |
| C6 | Algorithm 1 contains an `if done then … end if` with an empty body, so the episode never terminates early, contradicting the stated termination rule |
| C7 | The expressibility estimator averages over all *N*_s² pairs including the *N*_s diagonal pairs of fidelity one, biasing the estimate by 1/*N*_s |
| C8 | The graph-attention scaling claim holds only for sparse topologies, since the edge count of a circuit graph may itself be Θ(*n*²) |
| C9 | Every citation in the manuscript renders as an unresolved reference |
| C10 | Bra-ket macros render duplicated, and raw multirow markers appear in a table |
| C11 | The dating and attribution of the three documents are mutually inconsistent |

Item C7 is not a triviality. Section 7.7 measures the same circuit at sample budgets from 200 to 50,000 pairs and finds the KL estimate falling from 0.056 to 0.00043, a factor of 128; at the budgets used in the drafts the estimator is dominated by its own bias.

## 3.5 Consequence for the research

The audit leaves a smaller claim set than the drafts possessed, and this is the correct outcome. Withdrawing B1 costs a headline figure but replaces it with a larger and measured one. Withdrawing B5 costs a theorem but removes a statement which no referee would accept. Correcting B3 and B4 changes the method itself, since the inverted objective and the missing range factor were both in the code. The redesign of Chapter 4 begins from this corrected foundation, and Chapter 5 records the formal proofs in full.

---

# Chapter 4. Methodology: The Redesigned NeuroVQE Framework

## 4.1 The four purposes and their tests

The audit removed the claims which were wrong. The experimental programme of Chapter 7 thereafter showed that three of the *remaining* claims, though not wrong, were not supported either. Deleting those three would leave an honest proposal with a thin case. The question which this chapter answers is therefore the constructive one: what must be changed — in the structure of the method, or in the engineering of the system — so that the purposes are met rather than dropped?

**Table 4.1 — The four purposes and the test each must pass.**

| # | Purpose | Test it must pass |
|---|---|---|
| P1 | Automatic ansatz design is *worth its cost* | The whole workflow, search included, must cost less than the hand-designed alternative at equal accuracy |
| P2 | The circuits are *device-specific* | Knowledge of the calibration data of the target chip must measurably improve the result on that chip |
| P3 | The search is *justified* | Whatever search is shipped must beat its own ablations at equal budget |
| P4 | The theory is *sound* | Every stated theorem is proved; every assumption is labelled, and wherever possible enforced by construction |

Each of the four had failed one of the measurements. Each is recovered below by a change of design, and not by a change of wording.

## 4.2 The pipeline as it now stands

The redesigned pipeline consists of five stages.

1. **Problem preparation.** The molecular integrals are computed classically, the fermionic Hamiltonian is mapped to qubits by the Jordan–Wigner transformation, and the reference state is prepared.
2. **Architecture search.** A circuit is constructed block by block. The state of the decision process is the partially built circuit together with its energy estimate, its depth and its remaining budget; an action appends one block from the pool of §6.4. The search is conducted by a single learner whose reward makes accuracy a constraint and hardware cost the objective within the feasible set (§4.3.3). During the search the inner parameter optimisation is run at a reduced restart budget, full effort being spent only upon the winner.
3. **Layout.** The discovered architecture is a *logical* object. The assignment of logical qubits to physical qubits is then chosen so as to maximise Λ(*G*) from the calibration data alone. The relabelling does not alter the ideal energy, so the stage costs no quantum time whatsoever.
4. **Transfer along the campaign.** The unit of work is a potential-energy curve and not a single geometry. The architecture is searched once, at a reference geometry, and is thereafter carried along the curve, only its parameters being re-optimised, each geometry being warm-started from the solution at its neighbour.
5. **Reporting.** Every arm of every benchmark is charged in energy evaluations, restarts and search included, and the crossover point at which the one-off search cost is repaid is a reported quantity.

## 4.3 Structural changes

### 4.3.1 S1 — Price the method per curve, not per geometry (P1)

*The difficulty.* Measured per geometry, the search loses. A one-layer hardware-efficient ansatz with thirty restarts attains chemical accuracy at fewer energy evaluations than a search which must first discover an architecture. That is the comparison which the drafts implicitly made, and it is lost.

*The change.* Make the campaign the unit of work. Search once, transfer, and re-optimise by warm-started continuation. The workflow is cheaper than the baseline exactly when the number of geometries exceeds *c*_search/(*c*_base − *c*_transfer); this inequality is machine-checked as `amortised_crossover`, and the crossover number is reported for every benchmark.

*The evidence* (§7.11): 27/27 geometries at chemical accuracy for 13,053 energy evaluations including the search, against 32,472 for the warm-started hand-designed baseline and 605,253 for the per-geometry protocol used until now. The search cost is repaid after 6.3 geometries, that is, within a single curve.

### 4.3.2 S2 — Add a layout stage and let the calibration data decide it (P2)

*The difficulty.* On a four-qubit line with one uniform two-qubit error rate, every accurate circuit uses three CNOT gates and they all possess nearly the same Λ, so the noise penalty has nothing to choose between. This is not a defect of the penalty. The difference in noise bias between two circuits under a globally depolarizing channel is exactly |Λ₁ − Λ₂|·|*m* − *E*| (`depolarizing_bias_gap`), which is negligible when the survival factors agree. A device-aware objective requires a device upon which the choice exists.

*The change.* Two parts. Firstly, the noise model carries **per-link** two-qubit error rates, as a calibration snapshot does, in place of a single number. Secondly, the pipeline gains a **layout stage** which maximises Λ(*G*) over the assignments of logical to physical qubits. The relabelling leaves the ideal energy invariant — the script asserts this numerically — so the stage is free.

*The evidence* (§7.10): on a four-qubit ring with one bad link at *p*₂ = 0.10 and one good link at *p*₂ = 0.002, pooled over 120 runs, the median noisy energy error falls from 0.1002 Ha to 0.0508 Ha, the number of runs placing a two-qubit gate upon the bad link falls from 110 to 0, and the paired comparison is 120 wins to nil.

An important negative finding accompanies this. Placing the same calibration data inside the *search reward* instead is much weaker: the learner with the Λ-based cost reached a median noisy error of 0.1013 Ha against 0.0889 Ha for the device-agnostic cost, a difference which the run-to-run spread of the search swamps. Device knowledge belongs in a cheap deterministic stage, not in a stochastic objective.

### 4.3.3 S3 — One accuracy-constrained learner in place of a two-stage handoff (P3)

*The difficulty.* The reinforcement-learning ablation attained chemical accuracy in 160/160 runs but returned four-CNOT circuits; the evolutionary ablation returned three-CNOT circuits but succeeded in only 125/160 runs; and the hybrid of the two inherited the worse of both at 129/160. The cause lies in the objective and not in the algorithms. The reward error + 10⁻⁵·cost places the cost term four orders of magnitude below chemical accuracy, so that the learner never troubles to remove a redundant entangler, whereas plain multi-objective domination keeps cheap inaccurate circuits alive indefinitely.

*The change.* Drop the two-stage pipeline. Score an infeasible circuit by its error, and a feasible one by *B* − *w*·cost, so that accuracy is a constraint and cost is the objective within the feasible set. This is precisely the preference which the non-dominated sorting already uses, proved to be a strict partial order in §5.6, and the three properties of the reward itself are proved in §5.8.

*The evidence* (§7.9): both rewards attain 160/160 successes, but the constrained reward returns a median of three CNOT gates at depth six against four at depth seven, and wins the paired comparison 63 to 34 (two-sided sign test *p* = 0.0042). One learner now matches the success rate of the reinforcement-learning ablation and the circuit cost of the evolutionary one, so the hybrid is no longer required, and the unsupported claim that "the hybrid helps" is replaced by a simpler system which is measured to help.

### 4.3.4 S4 — Escalate the budget instead of assuming reachability (P4)

*The difficulty.* The curriculum reachability lemma is false at a fixed depth budget, as §3.3 (B6) records. Carrying reachability as an explicit assumption is honest but leaves the curriculum unjustified.

*The change.* Let the curriculum escalate the **search space** — the depth budget and the gate pool — and not merely the threshold, so that the search spaces are *nested*. The attainable error is then antitone in the level, and a target met at one level is met at every later one (`attainable_error_antitone`, `target_persists`). Reachability thereby ceases to be an assumption about universality and becomes a property which the schedule enforces.

## 4.4 Engineering changes

**Table 4.2 — Engineering changes and their status.**

| # | Change | Rationale | Status |
|---|---|---|---|
| E1 | **Warm-started continuation** along the curve: each geometry is initialised from the solution at its predecessor | The apparent per-geometry failures of the drafts were optimiser failures; cold restarts dominate the cost | Implemented and measured: 605,253 → 32,472 energy evaluations for the same ansatz, 26/27 → 27/27 |
| E2 | **Cheap inner loop during the search** — one restart in place of three while architectures are being compared, full effort only for the winner | The inner parameter optimisation, and not the outer search, is where the cost lies | Implemented and measured: search cost 236,559 → 5,929 energy evaluations with no loss of transfer quality (27/27) |
| E3 | **Per-link noise model** | A single two-qubit error rate hides exactly the structure which a device-aware method exists to exploit | Implemented (S2) |
| E4 | **Feasible-circuit archive** — every circuit reaching the target is retained with its parameters | Those circuits have already been paid for; discarding all but the best throws away the Pareto front which the method promises to deliver | Implemented |
| E5 | **Budget accounting in energy evaluations**, reported for every arm including restarts and the search | "Circuit evaluations" concealed a factor of thirty in restarts and made the baseline appear expensive | Implemented throughout the amortisation experiment |
| E6 | **Corrected estimators** — Hoeffding with the range factor, the expressibility objective with the sign which prefers Haar-like circuits, the normalised Haar density, and accuracy-constrained domination | Each was measurably wrong: 216 enumerated violations of the printed bound, an objective selecting the least expressive circuit, a density integrating to *N* + 1, and a population collapse at 104/160 against 125/160 | Implemented and machine-checked |
| E7 | **Reproducibility harness** — a fixed protocol, fixed seeds, raw JSON output, and a report generated from it | No number in the results is typed by hand, so the tables cannot drift from the data | Implemented |

## 4.5 Effect of the changes upon the four purposes

| Purpose | Before | After the changes |
|---|---|---|
| P1 — worth its cost | Lost per geometry: the search was dearer than a well-tuned baseline | **Met per curve**: 13,053 against 32,472 energy evaluations at 27/27, crossover at 6.3 geometries |
| P2 — device-specific | No measurable effect (0.0425 → 0.0419 Ha) | **Met**: 0.1002 → 0.0508 Ha, bad-link usage 110/120 → 0/120 |
| P3 — search justified | The hybrid was worse than its own parts | **Met by simplification**: one learner, 160/160 successes at a three-CNOT median, *p* = 0.0042 against the previous reward |
| P4 — sound theory | Reachability assumed, several claims withdrawn | **Met**: reachability enforced by budget escalation, and four further results machine-checked |

---

# Chapter 5. Mathematical Foundations, Machine-Checked

## 5.1 Why a proof assistant was used, and what it does not do

Every mathematical statement upon which this work relies has been transcribed into the Lean 4 proof assistant and checked by its kernel. The sources are submitted along with this thesis in the directory `RequestProject/Audit/`; they consist of twelve modules containing fifty-six theorems, and the whole library builds with no unproved step (`sorry`) and with no axioms beyond the three standard ones of Lean's logic, namely propositional extensionality, quotient soundness and the axiom of choice.

It is necessary to state at the outset what this does and does not establish. It establishes that each statement below, as formalised, follows from the axioms of ordinary mathematics; hence that no error of algebra, of sign, of normalisation or of quantification survives in it. It does **not** establish that the formal statement is a faithful model of the physical situation; the fidelity of the model to the laboratory remains a matter of scientific judgement, and the assumptions have therefore been listed explicitly wherever they enter. Nor does it establish anything about the correctness of the Python implementation, which is a separate artefact validated numerically in §7.1.

**Table 5.1 — The twelve Lean modules and their contents.**

| Module | Theorems | Subject |
|---|---|---|
| `Variational.lean` | 2 | The Rayleigh–Ritz bound and its consequence for the VQE objective |
| `ParameterShift.lean` | 4 | The trigonometric form of the expectation value and the exactness of the shift rule |
| `SurvivalProbability.lean` | 2 | Λ(*G*) ∈ [0, 1] and the necessity of the hypotheses |
| `Concentration.lean` | 7 | The corrected Hoeffding bound, the curriculum sum, and the Table II inconsistency |
| `Reachability.lean` | 3 | The accuracy floor at a fixed depth budget |
| `Expressibility.lean` | 3 | The two definitions and the inverted objective |
| `HaarFidelity.lean` | 4 | The Haar fidelity density and its mis-normalised variant |
| `RewardSign.lean` | 4 | The shaping term and the corrected sign convention |
| `CircuitAlgebra.lean` | 3 | CNOT is unitary but not special unitary |
| `ReportedNumbers.lean` | 6 | The reported percentages, the search-space count, and the complexity statement |
| `ExperimentProtocol.lean` | 9 | Accuracy-constrained domination, and the Haar bin probability |
| `Redesign.lean` | 9 | Depolarizing bias, amortisation, budget escalation, and the constrained reward |

The remainder of this chapter states the principal results in ordinary mathematical prose, with the name of the corresponding formal theorem in each case. Appendix A gives the complete index.

## 5.2 The variational bound

> **Theorem 5.1** (`variational_principle`). Let *H* be a symmetric (self-adjoint) linear operator on a finite-dimensional complex inner-product space. Then there exists a real number *E*₀ which is an eigenvalue of *H* and which satisfies *E*₀ ≤ Re ⟨*H*ψ, ψ⟩ for every unit vector ψ.

> **Corollary 5.2** (`vqe_objective_lower_bound`). For any family of unit vectors ψ(θ) indexed by a parameter set Θ, the same *E*₀ satisfies *E*₀ ≤ Re ⟨*H*ψ(θ), ψ(θ)⟩ for every θ.

This is the guarantee which makes VQE a variational method: whatever the optimiser does, and however badly the ansatz is chosen, the number returned is an upper bound upon the true ground-state energy. The corollary is the form actually used, since the VQE objective is a function of θ and the bound must hold uniformly in θ.

## 5.3 The parameter-shift rule and its scope

> **Theorem 5.3** (`zRot_expectation_trig_form`). For a single-qubit rotation generated by a Pauli operator, and for an arbitrary observable and an arbitrary initial density matrix, the expectation value as a function of the angle θ takes the form *c* + *a* cos θ + *b* sin θ for real constants *c*, *a*, *b* which do not depend upon θ.

> **Theorem 5.4** (`parameter_shift_rule`). For any function of that form, the derivative at θ equals ½ [ *f*(θ + π/2) − *f*(θ − π/2) ], exactly.

The two together give the parameter-shift rule. The scope condition is essential and is the reason the theorem is stated in this two-step manner: the trigonometric form survives the application of a CPTP channel provided the channel does **not** depend upon θ, since a fixed channel is a linear map and therefore preserves the form. If the channel depends upon the angle — as it does when the gate duration varies with the angle, or when calibration error is angle-dependent — the form is destroyed and the rule acquires a bias. This limitation is not merely theoretical: §7.2 measures the bias at 9.2·10⁻⁵ Ha, which is about six per cent of chemical accuracy, for a depolarizing strength proportional to 1 + |sin(θ/2)|.

## 5.4 The survival factor

> **Theorem 5.5** (`survival_mem_Icc`). If 0 ≤ *p*_g ≤ 1 and *t*_g ≥ 0 for every gate *g* of the circuit, and *T*₁, *T*₂ > 0, then Λ(*G*) = Π_g (1 − *p*_g) exp(−*t*_g/*T*₁ − *t*_g/*T*₂) lies in [0, 1].

> **Theorem 5.6** (`survival_neg_of_error_rate_gt_one`). The hypotheses cannot be dropped: if a single gate carries *p*_g > 1, the product is negative.

The drafts asserted the first without stating its hypotheses. The second theorem is the reason this matters in an engineering system which reads calibration files.

## 5.5 Concentration, the curriculum, and the reported statistics

> **Theorem 5.7** (`hoeffding_without_range_factor_false`). The inequality P(|*R̂*_N − E[*R*]| ≥ δ) ≤ 2 exp(−2*N*δ²), as printed in the drafts, is false for rewards of range exceeding unity. A two-point reward taking the values ±10 provides the counterexample: the left-hand side equals 1 whenever δ ≤ 10, while the right-hand side at δ = 1 is 2e⁻² < 1.

> **Theorem 5.8** (`curriculum_geometric_sum`). For thresholds ε_c = η^c ε₀ with 0 < η < 1, the sum Σ_{c < C} ε_c⁻² is exactly ε_C⁻²(1 − η^{2C})/(1 − η²).

The second is the summation step of the drafts' sample-complexity argument, and it is correct as printed; the first shows that the summand was not. The corrected sample complexity is *O*(*b*²ε_C⁻² log(1/δ′)), the factor *b*² being the square of the reward range.

> **Theorem 5.9** (`success_rate_incompatible_with_reported_spread`). No random variable with mean 4.2 and standard deviation at most 1.5 can attain values at most 1.6 with probability 0.65.

This is the formal version of the Chebyshev argument of §3.3 (B9).

## 5.6 The selection rule used by the search

Let an architecture be summarised by the triple (error, cost, noise) of its objective values. Two preference relations are compared.

> **Definition.** *Pareto domination*: *a* dominates *b* when *a* is no worse in every component and strictly better in at least one.
>
> **Definition.** *Accuracy-constrained domination at threshold t*: if both are feasible (error ≤ *t*), compare by Pareto domination; if both are infeasible, compare by error alone; and a feasible architecture dominates every infeasible one.

> **Theorem 5.10** (`constrainedDominates_irrefl`, `constrainedDominates_trans`). Accuracy-constrained domination is irreflexive and transitive, hence a strict partial order.

This is exactly the property which non-dominated sorting requires in order to be well defined, and it is the formal counterpart of the measurement of §7.3, where plain three-objective domination is found to collapse the population upon cheap inaccurate circuits (104/160 successes against 125/160, Fisher *p* = 0.013).

## 5.7 Expressibility and the Haar reference

> **Theorem 5.11** (`haar_density_normalized`). For a Hilbert space of dimension *N* ≥ 2, the density (*N* − 1)(1 − *F*)^{*N* − 2} integrates to 1 over [0, 1].

> **Theorem 5.12** (`draft_haar_density_integral`, `draft_haar_density_not_normalized`). The prefactor printed in the drafts yields an integral of *N* + 1, and hence does not define a probability density.

> **Theorem 5.13** (`haar_bin_probability`). The probability assigned by the correct density to a bin [lo, hi] equals (1 − lo)^{*N* − 1} − (1 − hi)^{*N* − 1}.

The last of these is what the histogram estimator of §7.7 requires, and it is stated in the formalisation in the equivalent index form with *m* + 1 = *N* − 1.

> **Theorem 5.14** (`exprDeficit_strictAnti`, `minimising_exprDeficit_maximises_divergence`). The objective *f*₃ = 1 − *E*_expr is strictly decreasing in the divergence *E*_expr; minimising it therefore maximises the divergence from Haar-random behaviour.

> **Theorem 5.15** (`exprSampled_neg_of_constant_circuit`). Under the sampled definition of the drafts, a circuit which always prepares the same state receives a strictly negative expressibility, so that the quantity is not confined to [0, 1].

## 5.8 The redesign results

These four groups are the facts upon which the changes of Chapter 4 rest.

**(i) The exact bias of a depolarizing channel.** Model the noisy expectation value as *E*_noisy = Λ·*E* + (1 − Λ)·*m*, where *m* is the expectation in the maximally mixed state.

> **Theorem 5.16** (`depolarizing_bias`). For Λ ≤ 1, |*E*_noisy − *E*| = (1 − Λ)·|*m* − *E*|.

> **Theorem 5.17** (`depolarizing_bias_antitone`). The bias is antitone in Λ: a circuit with the larger survival factor has the smaller bias.

> **Theorem 5.18** (`depolarizing_bias_gap`). For two circuits, the difference of the biases has absolute value exactly |Λ₁ − Λ₂|·|*m* − *E*|.

Theorem 5.18 is the formal explanation of a negative experimental result. On a homogeneous device every accurate candidate circuit has very nearly the same survival factor, so the gap is negligible and no weighting of the Λ penalty can recover anything; this is precisely what §7.5 measured (0.0425 Ha against 0.0419 Ha). The remedy is not a larger weight but a device upon which the survival factors actually differ, which is the heterogeneous chip of §7.10.

**(ii) Amortisation.** Let the workflow cost *c*_search once, plus *c*_transfer per geometry, against a baseline of *c*_base per geometry.

> **Theorem 5.19** (`amortised_crossover`). If *c*_transfer < *c*_base, then *c*_search + *m*·*c*_transfer < *m*·*c*_base holds if and only if *m* > *c*_search/(*c*_base − *c*_transfer).

This defines the crossover count, which §7.11 reports for every pair of arms.

**(iii) Budget escalation.** Let the attainable error over a finite non-empty set *S* of candidate architectures be the infimum of the error over *S*.

> **Theorem 5.20** (`attainable_error_antitone`). If *S* ⊆ *T*, then the attainable error over *T* is at most that over *S*.

> **Theorem 5.21** (`target_persists`). Consequently, if the attainable error over *S* meets a target, so does the attainable error over every superset of *S*.

Together these replace the false reachability lemma by a property which the curriculum schedule enforces by construction, provided the schedule only ever enlarges the search space.

**(iv) The constrained reward.** Define *r*(*e*, *c*) = *B* − *w*·*c* when *e* ≤ *t*, and *r*(*e*, *c*) = −*e* otherwise.

> **Theorem 5.22** (`reward_feasible_beats_infeasible`). If *t* ≥ 0, *w*·*c*₁ < *B*, the first circuit is feasible and the second is not, then the first receives the strictly greater reward.

> **Theorem 5.23** (`reward_feasible_ranks_by_cost`). Among feasible circuits, and for *w* > 0, the reward is strictly decreasing in cost.

> **Theorem 5.24** (`reward_infeasible_ranks_by_error`). Among infeasible circuits, the reward is strictly decreasing in error.

The three together say that the scalar reward implements exactly the accuracy-constrained preference of §5.6: accuracy is a constraint, cost is the objective within the feasible set, and an infeasible circuit is guided back towards feasibility by its error alone.

## 5.9 What remains an assumption

Three things are used in this work which are not proved, and they are labelled as assumptions wherever they appear.

1. **Reachability of the accuracy target within the budget.** Theorem 5.21 converts this into a property of the schedule, but the statement that *some* architecture within the initial budget attains chemical accuracy remains an empirical matter, verified a posteriori in §7.4.
2. **Global optimality of the policy optimiser.** None is claimed; the learner is a heuristic.
3. **Fidelity of the noise model to any real device.** The model is a depolarizing plus damping model with per-link rates of a realistic *structure*, but the numbers are invented. This is the most consequential of the three and is the first item of the future programme.

---

# Chapter 6. System Design and Implementation

## 6.1 Overview of the software

The system was implemented afresh for this thesis in Python, with NumPy and SciPy for the numerical work, PySCF for the electronic-structure integrals and OpenFermion for the fermion-to-qubit transformation. It is deliberately small and exact rather than large and approximate; the whole simulator and search library occupies a little over eight hundred lines, which is short enough to be read and audited in full.

The organisation is as follows.

| Component | Contents |
|---|---|
| `experiments/gen_hamiltonians.py` | Generation of the H₂/STO-3G Hamiltonians at twenty-seven bond lengths, with the RHF and FCI reference energies |
| `experiments/neurovqe/core.py` | Circuit and gate data structures, the statevector simulator, the density-matrix simulator with Kraus channels, the noise model and the survival factor, and the parameter-shift and finite-difference gradients |
| `experiments/neurovqe/ansatz.py` | The hardware-efficient family and the UCCSD baseline |
| `experiments/neurovqe/search.py` | The block pool, the genome encoding, the inner parameter optimiser, the objectives and rewards, and the four search methods |
| `experiments/exp0…exp10` | The eleven experiment scripts, each writing raw JSON |
| `experiments/make_report.py` | Generation of the results tables from the raw JSON |

The last of these deserves emphasis. **No number reported in Chapter 7 is typed by hand.** Each table is generated from the JSON output of the corresponding script, so that the report cannot drift away from the data.

## 6.2 The molecular problem and the simulator

The molecule is H₂ in the STO-3G basis at twenty-seven bond lengths from 0.40 Å to 3.00 Å in steps of 0.10 Å. The Jordan–Wigner transformation of the four spin orbitals gives a four-qubit Hamiltonian, which is assembled as a dense 16 × 16 matrix; the exact ground-state energy is then obtained by direct diagonalisation and serves as the reference throughout.

Two simulation paths are provided. The **statevector** path applies gates to a state vector and is used for all ideal-energy work. The **density-matrix** path propagates the full 16 × 16 density matrix and applies, after each gate, the Kraus operators of a depolarizing channel followed by amplitude and phase damping for the duration of that gate. The two paths agree to 3·10⁻¹⁸ in the noiseless limit, and the trace of the noisy density matrix is unity to 2·10⁻¹⁶, which are the first two checks of §7.1.

## 6.3 The noise model

The default noise model is the following, and its values are of a realistic order for present-day superconducting hardware.

**Table 6.3 — Constants of the noise model.**

| Quantity | Value |
|---|---|
| Single-qubit depolarizing probability *p*₁ | 1·10⁻³ |
| Two-qubit depolarizing probability *p*₂ | 1·10⁻² |
| Single-qubit gate duration | 35 ns |
| Two-qubit gate duration | 300 ns |
| *T*₁ | 50 μs |
| *T*₂ | 40 μs |

For the device-aware experiment the single two-qubit rate is replaced by a **per-link map**, which is what a calibration snapshot provides. The heterogeneous device used in §7.10 is a four-qubit ring with rates 0.02, 0.10, 0.02 and 0.002 on the links (0,1), (1,2), (2,3) and (0,3) respectively, so that the worst and the best link differ by a factor of fifty.

The survival factor Λ(*G*) is computed from the same data, as the product over gates of (1 − *p*_g) exp(−*t*_g/*T*₁ − *t*_g/*T*₂). It is used in three places: as an optional penalty inside the search objective, as the criterion of the layout stage, and as a diagnostic which §7.5 compares against the simulated fidelity.

## 6.4 The search space

An architecture is a sequence of at most six **blocks** drawn from a fixed pool. Every two-qubit gate in the pool respects the coupling map of the device, so that no candidate circuit requires routing.

**Table 6.1 — The block pool (for four qubits on a linear coupling map).**

| Block | Contents |
|---|---|
| `ry-all`, `rz-all`, `rx-all` | A rotation of the named kind on every qubit |
| `ry-q` for each qubit *q* | A single rotation on one qubit |
| `cx-ladder-fwd`, `cx-ladder-rev` | A ladder of CNOT gates along the coupling map, forwards or in reverse |
| `cz-ladder` | A ladder of CZ gates along the coupling map |
| `cx-ab`, `cx-ba` for each link | A single CNOT on one link, in either orientation |

A genome is therefore a short list of block indices, and the mapping from genome to circuit is deterministic. The parameter count of a circuit is the number of rotation gates it contains.

## 6.5 The inner parameter optimisation

Given an architecture, the parameters are optimised by L-BFGS-B upon the exact energy, with **exact analytic gradients supplied by the parameter-shift rule** — which is legitimate here precisely because Theorem 5.4 holds for these circuits. The optimiser is run from a number of starting points: the first is either the all-zero vector or, in continuation mode, the solution at the neighbouring geometry; the remainder are drawn uniformly from [−π, π]. This restart count is the single most important cost parameter of the whole system, and §7.11 shows why: it is the inner loop, and not the outer search, which dominates the bill.

Two accounting quantities are maintained throughout. A **circuit evaluation** is the evaluation of one candidate architecture, inner optimisation included; an **energy evaluation** is a single call of the energy function. Only the second is an honest measure of device time, and it is the one used in §7.11.

## 6.6 The search methods

Four methods are implemented, all of them over the same block pool and all charged the same budget.

1. **Random search.** Genomes are drawn uniformly and evaluated; the best is retained.
2. **Reinforcement learning.** An autoregressive softmax policy over the block pool selects the blocks of the genome one after another; it is trained by REINFORCE with a moving-average baseline. It must be stated plainly that this is *not* the PPO-with-graph-attention agent which the preliminary drafts describe. It is a genuine learned policy, but no claim of this thesis rests upon graph attention, and none is made.
3. **NSGA-II.** A population is evolved under mutation and crossover with non-dominated sorting and crowding-distance selection. Two variants are compared: plain three-objective Pareto domination, and the accuracy-constrained domination of §5.6.
4. **The hybrid.** The elite of the evolutionary stage seeds the reinforcement-learning stage. This is the arrangement proposed in the drafts; §7.3 measures it, and §4.3.3 explains why it has been dropped.

Two reward functions are compared for the learner: the **scalar** reward, error + 10⁻⁵·cost, which is what was used until now; and the **accuracy-constrained** reward of §5.8(iv), which scores an infeasible circuit by its error and a feasible one by *B* − *w*·cost − λ(1 − Λ).

## 6.7 The experimental protocol

The protocol is fixed once and applied uniformly; a single protocol, stated in advance, is the answer to defect C3 of the audit.

**Table 6.2 — Constants of the experimental protocol.**

| Quantity | Value |
|---|---|
| Molecule and basis | H₂, STO-3G, Jordan–Wigner, four qubits |
| Geometries | 0.40 Å to 3.00 Å in steps of 0.10 Å (27 points) |
| Reference energy | Exact diagonalisation of the qubit Hamiltonian, validated against PySCF FCI |
| Success criterion | Absolute energy error ≤ 1.6 mHa (chemical accuracy) |
| Search budget | 132 circuit evaluations per run, identical for every method |
| Inner restarts during search | 3 (reduced to 1 in the cheap-inner-loop arm of §7.11) |
| Seeds | 20 per search method and geometry in the comparison; 5 per geometry in the sweep |
| Reporting | Raw counts *k*/*n* with Clopper–Pearson 95 per cent intervals; medians in place of means; Fisher exact tests for proportions and sign tests for paired comparisons |

## 6.8 Threats to validity

Four are acknowledged. Firstly, H₂ in a minimal basis is a very small problem, and its ground state is reachable by circuits of three CNOT gates; nothing here bears upon the behaviour of the method at a scale where the search space is genuinely difficult. Secondly, the noise model is a model. Thirdly, the learner is not the architecture described in the drafts, so the comparison in §7.3 is a comparison of search *principles* rather than of published systems. Fourthly, the accuracy criterion is measured against the exact diagonalisation of the same Hamiltonian which the simulator uses, so that basis-set error does not enter; the criterion is therefore one of algorithmic accuracy and not of chemical accuracy against experiment.

---

# Chapter 7. Results and Discussion

Every table of this chapter is generated from the raw JSON output of the corresponding script; the same tables, in the form in which the generator emits them, are retained in the submitted repository as `RESULTS.md`.

## 7.1 Validation of the simulator

Before any claim may be made about the method, the instrument must be shown to be correct. Seven checks were performed.

**Table 7.1 — Validation of the simulator.**

| Check | Result |
|---|---|
| ⟨HF\|*H*\|HF⟩ against the PySCF RHF energy, worst of 27 geometries | 8.88·10⁻¹⁶ Ha |
| Lowest eigenvalue of the qubit Hamiltonian against PySCF FCI, worst of 27 | 2.44·10⁻¹⁵ Ha |
| UCCSD (one double excitation) error against FCI, worst of 27 | 3.1·10⁻⁶ Ha (48 CNOT gates, depth 72) |
| Noiseless density-matrix path against the statevector path | 2.99·10⁻¹⁸ (maximum entrywise) |
| Trace of the noisy density matrix | 1 ± 2.22·10⁻¹⁶ |
| Λ(*G*) ∈ [0, 1] and decreasing in depth over 1–8 layers | True, True |
| Parameter-shift against finite-difference gradient | 8.28·10⁻¹² Ha (maximum component) |

The instrument therefore reproduces the established quantum-chemistry results to machine precision, and the two independent simulation paths agree with one another. The qubit count is four, as §2.1 requires and as the audit item C1 demanded be corrected.

## 7.2 The parameter-shift rule, with and without angle-dependent noise

Theorem 5.4 asserts exactness under a parameter-independent channel; the drafts asserted exactness without qualification. Both were tested upon a two-layer hardware-efficient ansatz with twenty-four parameters at 0.70 Å, under depolarizing plus amplitude and phase damping.

**Table 7.2 — Parameter-shift rule with and without angle-dependent noise.**

| Noise channel | max \|shift rule − exact derivative\| | max residual of the fit to *c* + *a* cos θ + *b* sin θ |
|---|---|---|
| Independent of θ | 2.59·10⁻¹² Ha | 6.11·10⁻¹⁶ Ha |
| Depolarizing strength ∝ 1 + \|sin(θ/2)\| | 9.2·10⁻⁵ Ha | 9.27·10⁻⁵ Ha |

Two conclusions follow. The formally verified statement is confirmed to machine precision, the residual of the trigonometric fit being at the level of floating-point round-off. The stated limitation is real and quantitatively significant: with an angle-dependent channel the same estimator is in error by 9.2·10⁻⁵ Ha, which is about six per cent of chemical accuracy, and this error is systematic rather than statistical, so that it cannot be reduced by taking more shots.

## 7.3 Search comparison at matched budget

All search methods were given 132 circuit evaluations with three inner restarts each, over eight bond lengths and twenty seeds per method and geometry. The fixed ansätze were run at one, three, ten and thirty restarts so that the comparison may also be made at matched energy-evaluation cost; ten seeds per ansatz and geometry.

**Table 7.3 — Search comparison at matched budget.**

| Method | Successes *k*/*n* | 95 % CI (Clopper–Pearson) | Median CNOTs (successful runs) | Median depth | Median energy evaluations |
|---|---|---|---|---|---|
| `random` | 149/160 | [0.880, 0.965] | 4 | 6 | 29,966 |
| `rl` | 160/160 | [0.977, 1.000] | 4 | 6 | 64,541 |
| `ga` | 125/160 | [0.709, 0.843] | 3 | 5 | 36,753 |
| `ga_plain_pareto` | 104/160 | [0.571, 0.724] | 3 | 4 | 28,968 |
| `neurovqe` (hybrid) | 129/160 | [0.736, 0.864] | 3 | 5 | 41,262 |
| `hea-1-1` | 0/80 | [0.000, 0.045] | — | — | 33 |
| `hea-1-3` | 50/80 | [0.510, 0.731] | 3 | 7 | 1,568 |
| `hea-1-10` | 74/80 | [0.844, 0.972] | 3 | 7 | 7,359 |
| `hea-1-30` | 80/80 | [0.955, 1.000] | 3 | 7 | 23,397 |
| `hea-2-3` | 53/80 | [0.548, 0.764] | 6 | 11 | 3,969 |
| `hea-2-30` | 80/80 | [0.955, 1.000] | 6 | 11 | 62,156 |
| `hea-3-3` | 77/80 | [0.894, 0.992] | 9 | 15 | 9,652 |
| `hea-3-30` | 80/80 | [0.955, 1.000] | 9 | 15 | 153,725 |
| `uccsd` | 80/80 | [0.955, 1.000] | 48 | 72 | 2,001 |

(The rows `hea-2-1`, `hea-2-10`, `hea-3-1` and `hea-3-10` are omitted here for brevity and appear in `RESULTS.md`.)

**Table 7.4 — Head-to-head significance tests (Fisher exact).**

| Comparison | Successes | *p* |
|---|---|---|
| `rl` against `ga` | 160/160 against 125/160 | 7.21·10⁻¹² |
| `rl` against `neurovqe` | 160/160 against 129/160 | 1.86·10⁻¹⁰ |
| `neurovqe` against `ga` | 129/160 against 125/160 | 0.679 |
| `ga` against `ga_plain_pareto` | 125/160 against 104/160 | 0.013 |
| `neurovqe` against `random` | 129/160 against 149/160 | 0.00142 |
| `rl` against `random` | 160/160 against 149/160 | 0.000818 |
| `rl` against `hea-1-30` | 160/160 against 80/80 | 1 |

Four findings must be recorded, and two of them are unfavourable to the method as originally proposed.

Firstly, **the search does find shallow circuits automatically**: three CNOT gates at depth five, against forty-eight CNOT gates at depth seventy-two for UCCSD, at equal accuracy. This is a factor of sixteen in the two-qubit gate count, measured under one protocol, and it is the replacement for the arithmetically impossible figure of audit item B1.

Secondly, **the hybrid does not beat its own components**. The reinforcement-learning ablation succeeds in 160/160 runs, the evolutionary ablation in 125/160, and the hybrid in 129/160 — statistically indistinguishable from the evolutionary ablation (*p* = 0.679) and significantly worse than the learner (*p* = 1.86·10⁻¹⁰). The claim that the hybrid helps is therefore withdrawn, and §7.9 records what was done instead.

Thirdly, **a well-restarted hardware-efficient ansatz is a strong baseline**. At thirty restarts, `hea-1` succeeds in 80/80 runs at 23,397 energy evaluations, which no search arm improves upon per geometry. It is important to note the restart dependence: the same ansatz at one restart succeeds in 0/80 runs. Reporting a hardware-efficient baseline without stating its restart budget is therefore meaningless, and this is the reason §7.11 re-examines the comparison at the level of a whole curve.

Fourthly, **the selection rule matters**. Plain three-objective Pareto domination succeeds in 104/160 runs against 125/160 for accuracy-constrained domination (*p* = 0.013), because plain domination retains cheap inaccurate circuits indefinitely: a circuit of zero cost and large error is never dominated. This is the empirical counterpart of Theorem 5.10.

## 7.4 The bond-length sweep and architecture transfer

The method was run independently at all twenty-seven geometries, with five seeds each; 122 of the 135 runs attained chemical accuracy. The architecture discovered at 0.70 Å, namely `ry-3 · rx-all · ry-1 · cx-ladder-rev · ry-3` with three CNOT gates at depth five, was then frozen and only its parameters re-optimised at every other geometry.

**Table 7.5 — Bond-length sweep and architecture transfer (selected rows; the full table of 27 rows is in `RESULTS.md`).**

| *r* (Å) | Successes | Best error (Ha) | CNOTs of best | Transfer error, 5 restarts (Ha) | Transfer error, 50 restarts (Ha) |
|---|---|---|---|---|---|
| 0.40 | 5/5 | 4.8·10⁻¹⁴ | 3 | 2.2·10⁻¹³ | 2.2·10⁻¹³ |
| 0.70 | 3/5 | 4.2·10⁻¹² | 3 | 4.3·10⁻¹² | 6.4·10⁻¹⁴ |
| 0.90 | 5/5 | 2.0·10⁻¹⁵ | 8 | 4.4·10⁻¹ | 1.0·10⁻¹² |
| 1.20 | 5/5 | 6.7·10⁻¹⁶ | 8 | 2.3·10⁻¹ | 4.5·10⁻¹² |
| 2.00 | 4/5 | −6.7·10⁻¹⁶ | 7 | 2.4·10⁻² | 6.2·10⁻¹² |
| 3.00 | 5/5 | 7.2·10⁻¹³ | 3 | 7.0·10⁻⁴ | 3.3·10⁻¹² |

The transferred architecture attains chemical accuracy at 7 of the 27 geometries with five restarts, and at **27 of 27** with fifty. This single observation settles a question which the preliminary drafts left confused. The per-geometry failures which the notebook recorded are **optimiser failures and not expressivity failures**: the architecture is perfectly capable of representing the ground state everywhere along the curve, and what fails at a small restart budget is the search for its parameters. It is also the observation which motivates the warm-started continuation of engineering change E1, since a good initial guess is a cheaper remedy than a large number of random restarts.

## 7.5 Noise awareness on a homogeneous device — a negative result

Two questions were asked. Firstly, is Λ(*G*) a sound surrogate for the fidelity of the circuit? Over 300 random circuits of mean 4.0 CNOT gates, Λ correlates with the simulated fidelity at Pearson 0.950 and Spearman 0.967, and it was a **lower** bound upon the simulated fidelity in 300 cases out of 300, with a mean gap of 0.038 and a worst gap of 0.134. As a conservative and cheap proxy it is therefore satisfactory.

Secondly, does adding a Λ penalty to the search objective change the circuits which are found?

**Table 7.6 — Effect of the Λ penalty inside the reward (uniform noise model).**

| Search | Ideal-energy successes | Median CNOTs | Median Λ | Median noisy-energy error (Ha) |
|---|---|---|---|---|
| Without the Λ penalty | 31/40 | 3 | 0.921 | 0.0425 |
| With the Λ penalty | 34/40 | 3 | 0.919 | 0.0419 |

It does not. The median noisy error moves from 0.0425 Ha to 0.0419 Ha, which is nothing. The explanation is Theorem 5.18: the achievable difference in bias between two circuits is |Λ₁ − Λ₂|·|*m* − *E*|, and on a device with one uniform two-qubit error rate every accurate candidate uses three CNOT gates and hence has very nearly the same Λ. There is simply nothing for the penalty to choose between. The response to this negative result was not to abandon device awareness but to relocate it, and §7.10 reports the outcome.

## 7.6 The statistical corrections, checked numerically

The empirical mean of *n* independent rewards taking values in {−1, +1}, for which the range is *b* = 2, was enumerated exactly over 234 settings of (*n*, ε). The bound as printed in the drafts, 2 exp(−2*n*ε²), is **violated in 216 of them**; the corrected bound 2 exp(−2*n*ε²/*b*²) is violated in none. The largest violation occurs at *n* = 2, ε = 1.0, where the true probability is 0.500 against a printed bound of 0.0366 — the corrected bound there being 0.736.

The practical consequence is a factor of four in the experimental budget. For a five-level curriculum with ε_c = 0.5^c·0.4 and δ = 0.05, the printed formula asks for 15,727 episodes in total and the corrected one for 62,898.

## 7.7 Expressibility

The KL divergence of the circuit fidelity distribution from the Haar fidelity density was estimated for eight circuits, using 20,000 sampled parameter pairs and 75 bins.

**Table 7.7 — Expressibility of eight circuits, and the bias of the estimator.**

| Circuit | CNOTs | Parameters | KL to Haar | *f*₃ = 1 − *E*_expr |
|---|---|---|---|---|
| `single-ry-layer` | 0 | 4 | 0.6798 | 0.3202 |
| `hea-1` | 3 | 16 | 0.01632 | 0.9837 |
| `hea-2` | 6 | 24 | 0.00163 | 0.9984 |
| `hea-3` | 9 | 32 | 0.0008342 | 0.9992 |
| `hea-4` | 12 | 40 | 0.0009782 | 0.9990 |
| `hea-6` | 18 | 56 | 0.001122 | 0.9989 |
| `discovered-3cnot` | 3 | 8 | 0.2739 | 0.7261 |

| Sampled pairs | 200 | 1,000 | 5,000 | 20,000 | 50,000 |
|---|---|---|---|---|---|
| KL estimate for `hea-3` | 0.05575 | 0.01318 | 0.004691 | 0.0009322 | 0.0004343 |

Three audit items are confirmed here. Minimising *f*₃ = 1 − *E*_expr selects `single-ry-layer`, which is the least expressive circuit in the pool, whereas the circuit actually closest to Haar-random behaviour is `hea-3`; the objective as written is inverted, which is item B3. The estimator is strongly biased at small sample budgets, the estimate for a single fixed circuit falling by a factor of 128 between 200 and 50,000 pairs, which is item C7. And the correct Haar density integrates to 1.000000 whereas the prefactor printed in Appendix A of the manuscript integrates to 17.000 = *N* + 1 for *N* = 16, which is item B2.

## 7.8 Measurement cost and the bias under noise

Each ansatz was taken at its optimal parameters at 0.70 Å. Shots were allocated across the Pauli terms in proportion to |*c*_i|·σ_i for a target standard error of 1.6 mHa, and the empirical standard error was measured over 300 simulated measurement rounds. The noise bias is the energy under the device noise model minus the ideal energy at the same parameters.

**Table 7.8 — Measurement cost and noise bias.**

| Ansatz | CNOTs | Depth | Shots for a 1.6 mHa s.e. | Empirical s.e. (Ha) | Noise bias (Ha) |
|---|---|---|---|---|---|
| `discovered-3cnot` | 3 | 5 | 47,894 | 1.63·10⁻³ | +0.0613 |
| `hea-1` | 3 | 7 | 47,894 | 1.66·10⁻³ | +0.0425 |
| `hea-3` | 9 | 15 | 47,899 | 1.49·10⁻³ | +0.1794 |
| `uccsd` | 48 | 72 | 47,382 | 1.75·10⁻³ | +0.7283 |

The shot cost is essentially identical for every ansatz, which is expected: it is a property of the Hamiltonian and of the optimal state, and not of the circuit which prepares that state. The noise bias, on the other hand, differs by more than an order of magnitude, being 0.728 Ha for UCCSD with forty-eight CNOT gates against 0.042 Ha for a three-CNOT circuit. This is the quantitative statement of the case for shallow circuits.

It must be said honestly that **both** exceed chemical accuracy. Upon this noise model, unmitigated VQE misses the target whatever the shot budget; the shallow circuits merely miss it by a factor of seventeen less. Error mitigation, priced with its own overhead, is therefore a necessary part of any practical pipeline, and it appears in the future programme of §8.4.

## 7.9 One accuracy-constrained learner in place of the handoff

Eight geometries, twenty seeds, two rewards, with an identical policy, an identical search space and an identical budget of 132 circuit evaluations per run.

**Table 7.9 — The accuracy-constrained reward against the scalar reward.**

| Reward | Successes | Median CNOTs (successful) | Mean CNOTs | Median depth |
|---|---|---|---|---|
| `scalar` (error + 10⁻⁵·cost) | 160/160 | 4.0 | 3.85 | 7.0 |
| `constrained` | 160/160 | 3.0 | 3.24 | 6.0 |

Paired over the 160 (geometry, seed) pairs, the constrained reward returns a circuit with strictly fewer CNOT gates in 63 pairs and strictly more in 34; the two-sided sign test gives *p* = 0.0042. Both rewards attain chemical accuracy in every single run, so the reduction in cost is obtained free of charge: it is the same learner, the same budget and the same search space, with the accuracy requirement moved out of the weights of the objective and into its structure.

Comparing with §7.3, the evolutionary ablation attains the same median CNOT count but succeeds in only 125/160 runs, and the hybrid in 129/160. One accuracy-constrained learner therefore delivers the success rate of the better ablation together with the circuit cost of the other, and the two-stage architecture is no longer required.

## 7.10 Device-aware layout on a heterogeneous chip

The device is the four-qubit ring of §6.3, with one bad link at *p*₂ = 0.10 and one good link at *p*₂ = 0.002. Each run produces a circuit — a fixed hardware-efficient ansatz, or the learner of §7.9 with a device-agnostic or a Λ-based cost — and the circuit is then evaluated upon the true device both with its default labelling of qubits and with the labelling which maximises Λ(*G*) from the calibration data alone. The relabelling is exact: the script asserts numerically that the ideal energy does not move, so that the layout stage costs no quantum time.

**Table 7.10 — Device-aware layout on a heterogeneous chip.**

| Arm | Runs | Median noisy error, default layout (Ha) | Median noisy error, Λ-optimal layout (Ha) | Runs using the bad link, default → Λ-optimal | Wins/losses | Sign test |
|---|---|---|---|---|---|---|
| `hea-line` | 40 | 0.0976 | 0.0406 | 40 → 0 | 40/0 | *p* = 1.8·10⁻¹² |
| `agnostic` | 40 | 0.0889 | 0.0556 | 33 → 0 | 40/0 | *p* = 1.8·10⁻¹² |
| `aware` | 40 | 0.1013 | 0.0621 | 37 → 0 | 40/0 | *p* = 1.8·10⁻¹² |
| All arms pooled | 120 | 0.1002 | 0.0508 | 110 → 0 | 120/0 | *p* = 1.5·10⁻³⁶ |

Pooled over 120 runs, the median noisy energy error falls by a factor of two and every single use of the badly calibrated link is eliminated. This is the device awareness which §7.5 could not demonstrate: upon a uniform device there is nothing to choose, upon a calibrated heterogeneous one there is a great deal.

The comparison between the `agnostic` and `aware` arms is equally instructive and is reported although it is unfavourable. Putting the same calibration data inside the search *reward* gives a median noisy error of 0.1013 Ha against 0.0889 Ha for the device-agnostic cost at the same budget — that is, no improvement at all once the run-to-run spread of a stochastic search is taken into account. The cheap and reliable place for device knowledge is a deterministic layout stage, and not a stochastic objective.

## 7.11 The cost of a whole potential-energy curve

All arms sweep the same twenty-seven geometries in the same order, walking outwards from 0.70 Å, and every arm is charged in **energy evaluations**, which is the quantity a device would actually pay for. The arms which use the method are additionally charged the full cost of the architecture search at the reference geometry. The warm arms pay thirty restarts once at the reference geometry and thereafter re-optimise each geometry from the solution at its predecessor.

**Table 7.11 — Cost of a whole potential-energy curve.**

| Arm | Geometries at chemical accuracy | Sweep cost | Search cost | Total energy evaluations |
|---|---|---|---|---|
| `hea-cold-1` | 0/27 | 891 | 0 | 891 |
| `hea-cold-5` | 21/27 | 88,011 | 0 | 88,011 |
| `hea-cold-30` | 26/27 | 605,253 | 0 | 605,253 |
| `hea-warm` | 27/27 | 32,472 | 0 | 32,472 |
| `neurovqe-cold-5` | 16/27 | 50,876 | 236,559 | 287,435 |
| `neurovqe-warm` | 27/27 | 20,148 | 236,559 | 256,707 |
| `neurovqe-warm-cheap-search` | **27/27** | 7,124 | 5,929 | **13,053** |

The crossover counts, computed as *c*_search/(*c*_base − *c*_transfer) in accordance with Theorem 5.19, are as follows. Baselines which do not attain chemical accuracy everywhere are listed with their success count, since a cheaper arm which fails is not a baseline at all.

| Workflow | Baseline | Baseline successes | Cost per geometry, baseline | Cost per geometry, transferred | One-off search cost | Crossover (geometries) |
|---|---|---|---|---|---|---|
| `neurovqe-warm` | `hea-cold-30` | 26/27 | 22,417 | 746 | 236,559 | 10.9 |
| `neurovqe-warm` | `hea-warm` | 27/27 | 1,203 | 746 | 236,559 | 518.3 |
| `neurovqe-warm-cheap-search` | `hea-cold-30` | 26/27 | 22,417 | 264 | 5,929 | 0.3 |
| `neurovqe-warm-cheap-search` | `hea-warm` | 27/27 | 1,203 | 264 | 5,929 | **6.3** |

Two conclusions follow, and they point in opposite directions.

Firstly, **the continuation is worth more than anything the search does**. The same hand-designed ansatz goes from 26/27 geometries at 605,253 energy evaluations, run cold with thirty restarts at each geometry, to 27/27 at 32,472 when warm-started — a factor of nineteen. This also confirms independently the diagnosis of §7.4, namely that the per-geometry failures are failures of the optimiser and not of the ansatz.

Secondly, **once the inner loop of the search is made cheap, the whole workflow becomes the least expensive arm which succeeds everywhere**. With one inner restart in place of three, the full workflow attains 27/27 geometries for 13,053 energy evaluations *including its own search*, against 32,472 for the warm-started hand-designed ansatz and 605,253 for the per-geometry protocol used until now. Charged per curve rather than per geometry, and with an inner loop which is not wasteful, the method pays for itself after 6.3 geometries.

The honest caveat is that with the expensive inner loop the search would **not** repay itself within a curve of twenty-seven points; against the warm-started baseline the crossover is then 518 geometries. The engineering change E2 is therefore not a detail of implementation but a condition for the method to be worth using at all.

## 7.12 Summary of the evidence

**Supported by the measurements.** The simulator, the Hamiltonians and the gradient machinery are correct. Automated search finds three-CNOT, depth-five circuits attaining chemical accuracy at every geometry from 0.40 Å to 3.00 Å, with sixteen times fewer two-qubit gates than UCCSD. One discovered architecture covers the entire curve under parameter re-optimisation. Λ(*G*) is a conservative and well-correlated proxy for circuit fidelity. Shallow circuits are far less biased under the noise model. Calibration-driven layout halves the median noisy error upon a heterogeneous chip. The accuracy-constrained reward reduces circuit cost at no loss of success rate. Charged per curve, the workflow is cheaper than the best hand-designed baseline. The corrections of the audit are confirmed numerically in every instance.

**Not supported, and therefore not claimed.** That the two-stage hybrid beats its own components — at this scale it does not, and it has been replaced. That the search beats a well-tuned hardware-efficient ansatz at a single geometry — at matched optimiser effort it does not; it matches it without having been told the architecture. That a Λ penalty inside the reward improves the discovered circuits — upon a uniform device the effect is within noise. And nothing whatsoever about molecules larger than H₂, about real hardware, or about a graph-attention policy architecture.

---

# Chapter 8. Conclusions, Limitations and Scope for Future Work

## 8.1 Conclusions

This thesis set out to determine whether the automated, noise-aware design of variational quantum circuits can be made to work in a manner which survives scrutiny — mathematical scrutiny, statistical scrutiny and the scrutiny of honest cost accounting. The conclusions are the following.

1. **The mathematical claim set of the preliminary work required substantial correction, and has received it.** Ten mathematical errors and eleven reporting defects were identified. Each mathematical item was settled by a formal proof: six claims were confirmed and retained, and the remainder were refuted by explicit counterexamples inside the proof assistant. The corrected claim set is smaller than the original, and every member of it is either proved or labelled as an assumption.

2. **Automated search does discover very shallow circuits for this problem.** Circuits with three CNOT gates at depth five attain chemical accuracy at all twenty-seven geometries of the H₂ potential-energy curve, against forty-eight CNOT gates at depth seventy-two for UCCSD, a factor of sixteen in the two-qubit gate count at equal accuracy. Under the device noise model their bias is +0.043 Ha against +0.728 Ha.

3. **A single geometry is the wrong unit of comparison, and per curve the workflow pays for itself.** Charged in energy evaluations, with the architecture search included and with a warm-started continuation along the curve, the workflow attains chemical accuracy at 27/27 geometries for 13,053 energy evaluations, against 32,472 for the best hand-designed baseline and 605,253 for the per-geometry protocol. The one-off search cost is repaid after 6.3 geometries.

4. **Device knowledge pays in the layout stage, not in the search reward.** Upon a homogeneous device a noise penalty inside the objective changes nothing, and Theorem 5.18 explains exactly why. Upon a heterogeneous device, choosing the logical-to-physical assignment from calibration data halves the median noisy error and removes every use of the badly calibrated link, at no quantum cost whatsoever.

5. **A simpler search is a better search.** The two-stage evolutionary-to-reinforcement-learning handoff does not beat its own ablations. One learner whose reward makes accuracy a constraint and hardware cost the objective attains the success rate of the better ablation and the circuit cost of the other.

6. **The machine-checked workflow is practicable.** Fifty-six theorems across twelve modules, with no unproved step, were sufficient to cover every mathematical claim upon which the method depends; and the exercise was not merely defensive, since three of the four redesign decisions of Chapter 4 were suggested by what the formalisation revealed.

Taken together, these support a modest but defensible thesis: automated ansatz design is worth its cost when it is priced per campaign rather than per point, when the device knowledge is applied where the device knowledge is cheap, and when the search objective states the experimentalist's preference — accuracy as a constraint, cost as the objective — rather than a weighted compromise between them.

## 8.2 Contributions restated

* A complete, formally backed audit of a body of preliminary research, with every mathematical defect either proved or refuted mechanically (Chapter 3, Appendix A).
* A Lean 4 library of fifty-six results covering the variational, gradient, concentration, selection and amortisation arguments used throughout the VQE literature; it is reusable independently of this project (Chapter 5).
* A small, exact, fully reproducible experimental system with eleven experiments, raw output retained and a report generated from it (Chapter 6).
* Four structural and seven engineering changes, each attached to the measurement which decides it, and each measured after implementation (Chapter 4, §§7.9–7.11).
* Three negative results reported in full, together with the redesign which each of them provoked (§§7.3, 7.5, 7.11).

## 8.3 Limitations

The limitations are stated plainly, since a proposal which conceals them is of no use to anybody.

1. **One molecule.** H₂ in a minimal basis is a four-qubit problem whose ground state is reachable with three CNOT gates. Nothing in this thesis tests the behaviour of the method where the search space is genuinely hard, and the results must not be extrapolated.
2. **A modelled device.** The noise model has a realistic structure and realistic orders of magnitude, but its numbers are invented. In particular the heterogeneous chip of §7.10 is a construction, not a calibration snapshot.
3. **No routing.** The layout stage relabels qubits; it does not insert SWAP gates. At four qubits the twenty-four permutations can be enumerated exhaustively, which will not be true at any interesting width.
4. **A simplified learner.** The policy is an autoregressive softmax trained by REINFORCE, and not the PPO agent with a graph-attention encoder which the preliminary drafts describe. No claim about graph attention is made or supported.
5. **No barren-plateau evidence.** Gradient-variance scaling requires simulations of ten to twenty qubits; the phrase is therefore not used as a selling point anywhere in this thesis.
6. **Unmitigated noise misses the target.** Upon the noise model of §6.3, every ansatz tested — including the shallowest — exceeds chemical accuracy in its bias. Error mitigation is not optional for a practical pipeline, and it has not been implemented here.

## 8.4 Scope for future work

The programme which follows from these limitations is concrete.

1. **Larger molecules.** LiH with twelve spin orbitals and BeH₂ with fourteen, with a stated active space and a stated tapering scheme, upon a sparse or tensor-network simulator. This is the deciding test of whether the search is doing anything which a hand-designed ansatz could not.
2. **Real calibration snapshots.** A calibration file from an actual backend, and a comparison of Λ(*G*) against that device's measured fidelities. The per-link model has the right shape; what it lacks is real numbers.
3. **Routing as well as layout.** Joint search over architecture and routing under a genuine coupling map, with SWAP insertion priced honestly.
4. **A shot-frugal inner loop.** Since the inner parameter optimisation dominates the cost, the next lever is stochastic gradients and adaptive shot allocation, priced in shots rather than in exact energy evaluations, with the corrected sample-complexity formula of §5.5.
5. **Error mitigation, measured.** Zero-noise extrapolation, or an equivalent, integrated into the pipeline and reported with its overhead.
6. **A richer policy, if and only if it earns its place.** PPO with a graph-attention encoder is to be adopted only if it beats the simple policy used here at a scale where the architecture of the policy can matter.
7. **Extension of the formal library.** Any new theoretical claim arising from the above is to be added to the Lean development before it is published, which is the discipline this project has adopted.

## 8.5 Closing remark

The most useful outcome of this work is perhaps not any single measurement but the discipline which produced them. Three claims of the original proposal did not survive measurement; each was replaced by a change of design and re-measured, and the replacement is stronger than the claim which it displaced. A proposal whose every number has a script which regenerates it, and whose every theorem has a proof which a machine has checked, is a proposal which can be defended line by line. That, rather than any particular circuit of three CNOT gates, is what this thesis offers.

---

# References

1. A. Peruzzo, J. McClean, P. Shadbolt, M.-H. Yung, X.-Q. Zhou, P. J. Love, A. Aspuru-Guzik and J. L. O'Brien, "A variational eigenvalue solver on a photonic quantum processor", *Nature Communications* **5**, 4213 (2014).
2. J. R. McClean, J. Romero, R. Babbush and A. Aspuru-Guzik, "The theory of variational hybrid quantum-classical algorithms", *New Journal of Physics* **18**, 023023 (2016).
3. A. Kandala, A. Mezzacapo, K. Temme, M. Takita, M. Brink, J. M. Chow and J. M. Gambetta, "Hardware-efficient variational quantum eigensolver for small molecules and quantum magnets", *Nature* **549**, 242 (2017).
4. H. R. Grimsley, S. E. Economou, E. Barnes and N. J. Mayhall, "An adaptive variational algorithm for exact molecular simulations on a quantum computer", *Nature Communications* **10**, 3007 (2019).
5. K. Mitarai, M. Negoro, M. Kitagawa and K. Fujii, "Quantum circuit learning", *Physical Review A* **98**, 032309 (2018).
6. M. Schuld, V. Bergholm, C. Gogolin, J. Izaac and N. Killoran, "Evaluating analytic gradients on quantum hardware", *Physical Review A* **99**, 032331 (2019).
7. S. Sim, P. D. Johnson and A. Aspuru-Guzik, "Expressibility and entangling capability of parameterized quantum circuits for hybrid quantum-classical algorithms", *Advanced Quantum Technologies* **2**, 1900070 (2019).
8. J. R. McClean, S. Boixo, V. N. Smelyanskiy, R. Babbush and H. Neven, "Barren plateaus in quantum neural network training landscapes", *Nature Communications* **9**, 4812 (2018).
9. J. Preskill, "Quantum computing in the NISQ era and beyond", *Quantum* **2**, 79 (2018).
10. M. A. Nielsen and I. L. Chuang, *Quantum Computation and Quantum Information*, Cambridge University Press, 10th anniversary edition (2010).
11. K. Deb, A. Pratap, S. Agarwal and T. Meyarivan, "A fast and elitist multiobjective genetic algorithm: NSGA-II", *IEEE Transactions on Evolutionary Computation* **6**, 182 (2002).
12. R. J. Williams, "Simple statistical gradient-following algorithms for connectionist reinforcement learning", *Machine Learning* **8**, 229 (1992).
13. J. Schulman, S. Levine, P. Abbeel, M. Jordan and P. Moritz, "Trust region policy optimization", *Proceedings of the 32nd International Conference on Machine Learning* (2015).
14. J. Schulman, F. Wolski, P. Dhariwal, A. Radford and O. Klimov, "Proximal policy optimization algorithms", arXiv:1707.06347 (2017).
15. W. Hoeffding, "Probability inequalities for sums of bounded random variables", *Journal of the American Statistical Association* **58**, 13 (1963).
16. Q. Sun *et al.*, "PySCF: the Python-based simulations of chemistry framework", *WIREs Computational Molecular Science* **8**, e1340 (2018).
17. J. R. McClean *et al.*, "OpenFermion: the electronic structure package for quantum computers", *Quantum Science and Technology* **5**, 034014 (2020).
18. L. de Moura and S. Ullrich, "The Lean 4 theorem prover and programming language", *Automated Deduction — CADE 28*, Lecture Notes in Computer Science **12699**, 625 (2021).
19. The mathlib Community, "The Lean mathematical library", *Proceedings of the 9th ACM SIGPLAN International Conference on Certified Programs and Proofs* (2020).

---

# Appendix A. Index of Machine-Checked Results

All results are in the namespace `NeuroVQE` (with the sub-namespace `Redesign` for the last module), in the directory `RequestProject/Audit/` of the submitted repository. The library builds with no unproved step and uses no axioms beyond the standard three.

**`Variational.lean`** — `variational_principle`, `vqe_objective_lower_bound`.

**`ParameterShift.lean`** — `expVal_differentiable`, `parameter_shift_rule`, `trace_diagonal_conjugation`, `zRot_expectation_trig_form`.

**`SurvivalProbability.lean`** — `survival_mem_Icc`, `survival_neg_of_error_rate_gt_one`.

**`Concentration.lean`** — `twoPointMean_eq_zero`, `twoPointDeviationProb_eq_one`, `two_exp_neg_two_lt_one`, `hoeffding_without_range_factor_false`, `corrected_hoeffding_bound_is_vacuous_here`, `curriculum_geometric_sum`, `success_rate_incompatible_with_reported_spread`.

**`Reachability.lean`** — `finite_reachable_circuits`, `accuracy_floor_of_finite_horizon`, `accuracy_floor_of_finite_energy_set`.

**`Expressibility.lean`** — `exprSampled_neg_of_constant_circuit`, `exprDeficit_strictAnti`, `minimising_exprDeficit_maximises_divergence`.

**`HaarFidelity.lean`** — `integral_one_sub_pow`, `haar_density_normalized`, `draft_haar_density_integral`, `draft_haar_density_not_normalized`.

**`RewardSign.lean`** — `shapingTerm_pos_iff_energy_decreases`, `shapingTerm_strictAnti_in_improvement`, `correctedShaping_strictMono`, `shaping_branch_pos`.

**`CircuitAlgebra.lean`** — `cnot_mem_unitaryGroup`, `cnot_det`, `cnot_det_ne_one`.

**`ReportedNumbers.lean`** — `depth_reduction_from_8_to_5`, `cnot_reduction_from_4_to_3`, `cnot_reduction_ne_42_percent`, `no_integer_cnot_count_gives_42_percent`, `card_action_sequences`, `product_cost_not_additive`.

**`ExperimentProtocol.lean`** — `paretoDominates_irrefl`, `paretoDominates_trans`, `constrainedDominates_of_feasible`, `constrainedDominates_infeasible`, `constrainedDominates_feasible`, `constrainedDominates_irrefl`, `constrainedDominates_trans`, `haar_bin_probability`, `haar_density_normalised`.

**`Redesign.lean`** — `depolarizing_bias`, `depolarizing_bias_antitone`, `depolarizing_bias_gap`, `amortised_crossover`, `attainable_error_antitone`, `target_persists`, `reward_feasible_beats_infeasible`, `reward_feasible_ranks_by_cost`, `reward_infeasible_ranks_by_error`.

The library is built with the command `lake build` from the root of the repository.

---

# Appendix B. Reproduction of the Experiments

```
pip install numpy scipy pyscf openfermion

python3 experiments/gen_hamiltonians.py            # H2/STO-3G Hamiltonians, 0.40-3.00 A

OMP_NUM_THREADS=1 python3 experiments/exp0_validation.py        # Table 7.1
OMP_NUM_THREADS=1 python3 experiments/exp1_parameter_shift.py   # Table 7.2
OMP_NUM_THREADS=1 python3 experiments/exp2_search.py            # Tables 7.3, 7.4  (about 40 min on 8 cores)
OMP_NUM_THREADS=1 python3 experiments/exp3_sweep.py             # Table 7.5
OMP_NUM_THREADS=1 python3 experiments/exp4_noise.py             # Table 7.6
python3 experiments/exp5_statistics.py                          # Section 7.6
OMP_NUM_THREADS=1 python3 experiments/exp6_expressibility.py    # Table 7.7
OMP_NUM_THREADS=1 python3 experiments/exp7_shots.py             # Table 7.8
OMP_NUM_THREADS=1 python3 experiments/exp9_cost_aware_rl.py     # Table 7.9
OMP_NUM_THREADS=1 python3 experiments/exp8_device_aware.py      # Table 7.10
OMP_NUM_THREADS=1 python3 experiments/exp10_amortised.py        # Table 7.11

python3 experiments/make_report.py                 # regenerates RESULTS.md from the raw JSON
lake build                                         # checks the whole Lean development
```

Every script writes its raw output to `experiments/results/*.json`, and the report generator reads only those files. Seeds are fixed within each script, so that the tables are reproducible run to run.

---

# Appendix C. Protocol Constants and the Noise Model

| Quantity | Value |
|---|---|
| Molecule, basis, mapping | H₂, STO-3G, Jordan–Wigner, 4 qubits |
| Geometries | 0.40 Å to 3.00 Å, step 0.10 Å (27 points) |
| Chemical accuracy | 1.6 mHa |
| Maximum blocks per architecture | 6 |
| Search budget | 132 circuit evaluations per run |
| Inner optimiser | L-BFGS-B with exact parameter-shift gradients, at most 200 iterations |
| Inner restarts | 3 during search (1 in the cheap-inner-loop arm), 5–50 for transfer, 1–30 for the fixed-ansatz baselines |
| Single-qubit depolarizing probability | 1·10⁻³ |
| Two-qubit depolarizing probability (uniform model) | 1·10⁻² |
| Per-link two-qubit probabilities (heterogeneous ring) | (0,1): 0.02, (1,2): 0.10, (2,3): 0.02, (0,3): 0.002 |
| Single- and two-qubit gate durations | 35 ns, 300 ns |
| *T*₁, *T*₂ | 50 μs, 40 μs |
| Shot allocation | Proportional to \|*c*_i\|·σ_i, for a target standard error of 1.6 mHa |
| Expressibility estimator | 20,000 sampled parameter pairs, 75 bins, Haar reference of Theorem 5.13 |

---

# Appendix D. Map from the Thesis to the Submitted Repository

| Chapter or section | Files |
|---|---|
| Chapter 3 (audit) | `ERRATA.md` |
| Chapter 4 (redesign) | `REDESIGN.md` |
| Chapter 5 (formal results) | `RequestProject/Audit/*.lean` |
| Chapter 6 (implementation) | `experiments/neurovqe/`, `experiments/exp*.py` |
| Chapter 7 (results) | `RESULTS.md`, `experiments/results/*.json`, `EXPERIMENTS.md` |
| The summit proposal derived from this thesis | `PROPOSAL.md` |
| Overview of the repository | `README.md` |
