# A 100-paper reading programme for NeuroVQE + hardware error correction

**Purpose.** You asked for the literature you need to read before adding *real hardware error
correction* to NeuroVQE. This file is that programme: 100 papers, grouped into ten themes,
each with one line saying what you get from it and why it matters for this project. It is
followed by a suggested reading order (§11), a "core twelve" if you are short of time (§12),
and a design brief (§13) that says which error-correction elements the reading is meant to
let you build, and which of the project's current claims each would change.

**How to use the list.** Entries are given as authors – title – venue – year, which is enough
to find each paper by a title search on the publisher site, arXiv or Google Scholar. Before
citing any of them in the proposal or the thesis, pull the DOI and the final volume/page
numbers from the publisher record rather than copying them from here — bibliographic details
are the easiest thing in a proposal for a reviewer to check, and this project's whole selling
point (see `ERRATA.md`) is that its checkable claims check out.

**Note on what changes.** Sections 1–6 are the near-term/NISQ literature the current
repository already lives in: it is what justifies error *mitigation* and noise-aware design.
Sections 7–10 are the error-*correction* literature, which is a different regime with
different rules — it is where the new material has to come from, and it is also where the
biggest risk of over-claiming lies, because error correction on today's devices buys you one
or two logical qubits, not a 4-qubit chemistry experiment. §13 is written with that tension
in mind.

---

## 1. Foundations: VQE and NISQ variational algorithms (1–10)

1. A. Peruzzo, J. McClean, P. Shadbolt, M.-H. Yung, X.-Q. Zhou, P. J. Love, A. Aspuru-Guzik, J. L. O'Brien, "A variational eigenvalue solver on a photonic quantum processor", *Nature Communications* **5**, 4213 (2014). — The original VQE paper; the algorithm your whole pipeline optimises.
2. J. R. McClean, J. Romero, R. Babbush, A. Aspuru-Guzik, "The theory of variational hybrid quantum-classical algorithms", *New Journal of Physics* **18**, 023023 (2016). — The formal statement of the hybrid loop, measurement cost and the variational bound you machine-checked.
3. A. Kandala *et al.*, "Hardware-efficient variational quantum eigensolver for small molecules and quantum magnets", *Nature* **549**, 242 (2017). — The hardware-efficient ansatz; your main baseline and the source of the "shallow but inaccurate" framing.
4. P. J. J. O'Malley *et al.*, "Scalable quantum simulation of molecular energies", *Physical Review X* **6**, 031007 (2016). — H₂ on hardware, including the error-robustness argument for VQE over phase estimation.
5. J. Preskill, "Quantum computing in the NISQ era and beyond", *Quantum* **2**, 79 (2018). — Defines the regime your proposal targets, and explicitly contrasts it with the error-corrected regime you now want to touch.
6. M. Cerezo *et al.*, "Variational quantum algorithms", *Nature Reviews Physics* **3**, 625 (2021). — The standard review; use its taxonomy for your Chapter 2.
7. K. Bharti *et al.*, "Noisy intermediate-scale quantum algorithms", *Reviews of Modern Physics* **94**, 015004 (2022). — Broader and more critical review; good for honest limitation statements.
8. J. Tilly *et al.*, "The variational quantum eigensolver: a review of methods and best practices", *Physics Reports* **986**, 1 (2022). — The most complete VQE survey; its measurement-cost and ansatz sections are directly reusable.
9. S. McArdle, S. Endo, A. Aspuru-Guzik, S. C. Benjamin, X. Yuan, "Quantum computational chemistry", *Reviews of Modern Physics* **92**, 015003 (2020). — Maps the chemistry problem to circuits; the reference for Jordan–Wigner, active spaces and tapering (your Phase 2).
10. Y. Cao *et al.*, "Quantum chemistry in the age of quantum computing", *Chemical Reviews* **119**, 10856 (2019). — Chemistry-side companion to [9]; useful for stating what accuracy actually buys a chemist.

## 2. Ansatz families and adaptive construction (11–20)

11. D. Wecker, M. B. Hastings, M. Troyer, "Progress towards practical quantum variational algorithms", *Physical Review A* **92**, 042303 (2015). — Early, careful cost analysis of UCC-type ansätze; where the "too deep" claim comes from.
12. J. Romero, R. Babbush, J. R. McClean, C. Hempel, P. Love, A. Aspuru-Guzik, "Strategies for quantum computing molecular energies using the unitary coupled cluster ansatz", *Quantum Science and Technology* **4**, 014008 (2019). — UCCSD circuit construction and the gate counts you compare against.
13. H. R. Grimsley, S. E. Economou, E. Barnes, N. J. Mayhall, "An adaptive variational algorithm for exact molecular simulations on a quantum computer", *Nature Communications* **10**, 3007 (2019). — ADAPT-VQE: the main competitor to architecture search; know its cost model precisely.
14. H. L. Tang *et al.*, "qubit-ADAPT-VQE: an adaptive algorithm for constructing hardware-efficient ansätze on a quantum processor", *PRX Quantum* **2**, 020310 (2021). — Hardware-efficient operator pools; closest published thing to what your search produces.
15. I. G. Ryabinkin, T.-C. Yen, S. N. Genin, A. F. Izmaylov, "Qubit coupled cluster method: a systematic approach to quantum chemistry on a quantum computer", *Journal of Chemical Theory and Computation* **14**, 6317 (2018). — Qubit-space ansatz construction with explicit gate counting.
16. J. Lee, W. J. Huggins, M. Head-Gordon, K. B. Whaley, "Generalized unitary coupled cluster wave functions for quantum computation", *Journal of Chemical Theory and Computation* **15**, 311 (2019). — k-UpCCGSD: shallow, chemically motivated, a fair baseline.
17. P. Kl. Barkoutsos *et al.*, "Quantum algorithms for electronic structure calculations: particle–hole Hamiltonian and optimized wave-function expansions", *Physical Review A* **98**, 022322 (2018). — Particle–hole encodings and how they cut circuit depth.
18. B. T. Gard, L. Zhu, G. S. Barron, N. J. Mayhall, S. E. Economou, E. Barnes, "Efficient symmetry-preserving state preparation circuits for the variational quantum eigensolver algorithm", *npj Quantum Information* **6**, 10 (2020). — Symmetry-preserving ansätze; the natural way to restrict your search space, and the bridge to §10's symmetry-verification methods.
19. A. Anand *et al.*, "A quantum computing view on unitary coupled cluster theory", *Chemical Society Reviews* **51**, 1659 (2022). — Authoritative review of UCC variants; settles which baseline is fair.
20. S. Sim, P. D. Johnson, A. Aspuru-Guzik, "Expressibility and entangling capability of parameterized quantum circuits for hybrid quantum-classical algorithms", *Advanced Quantum Technologies* **2**, 1900070 (2019). — The source of the expressibility measure; read it closely, because the drafts' two conflicting definitions came from misreading it (`ERRATA.md` B3).

## 3. Trainability, gradients and optimisation (21–30)

21. J. R. McClean, S. Boixo, V. N. Smelyanskiy, R. Babbush, H. Neven, "Barren plateaus in quantum neural network training landscapes", *Nature Communications* **9**, 4812 (2018). — The trainability obstruction; the reason expressibility cannot simply be maximised.
22. M. Cerezo, A. Sone, T. Volkoff, L. Cincio, P. J. Coles, "Cost function dependent barren plateaus in shallow parametrized quantum circuits", *Nature Communications* **12**, 1791 (2021). — Local vs global cost functions; relevant if you ever measure a logical observable.
23. S. Wang *et al.*, "Noise-induced barren plateaus in variational quantum algorithms", *Nature Communications* **12**, 6961 (2021). — Noise flattens landscapes exponentially in depth. This is the single strongest theoretical argument for adding error correction/suppression rather than only shallower circuits.
24. Z. Holmes, K. Sharma, M. Cerezo, P. J. Coles, "Connecting ansatz expressibility to gradient magnitudes and barren plateaus", *PRX Quantum* **3**, 010313 (2022). — Makes the expressibility/trainability trade-off quantitative; directly relevant to your Pareto objective.
25. M. Larocca, P. Czarnik, K. Sharma, G. Muraleedharan, P. J. Coles, M. Cerezo, "Diagnosing barren plateaus with tools from quantum optimal control", *Quantum* **6**, 824 (2022). — Dynamical-Lie-algebra view; a principled way to choose a search space.
26. L. Bittel, M. Kliesch, "Training variational quantum algorithms is NP-hard", *Physical Review Letters* **127**, 120502 (2021). — Hardness of the inner loop; supports your refusal to claim global convergence (`ERRATA.md` B5).
27. K. Mitarai, M. Negoro, M. Kitagawa, K. Fujii, "Quantum circuit learning", *Physical Review A* **98**, 032309 (2018). — Origin of the parameter-shift rule.
28. M. Schuld, V. Bergholm, C. Gogolin, J. Izaac, N. Killoran, "Evaluating analytic gradients on quantum hardware", *Physical Review A* **99**, 032331 (2019). — The version of the shift rule you formalised; read the assumptions on the noise channel carefully.
29. D. Wierichs, J. Izaac, C. Wang, C. Y.-Y. Lin, "General parameter-shift rules for quantum gradients", *Quantum* **6**, 677 (2022). — Generalises [28] beyond involutory generators; tells you exactly how far your machine-checked lemma extends.
30. J. Stokes, J. Izaac, N. Killoran, G. Carleo, "Quantum natural gradient", *Quantum* **4**, 269 (2020). — Metric-aware optimisation; a cheap upgrade to your inner loop.

## 4. Quantum architecture search and machine-designed circuits (31–40)

31. B. Zoph, Q. V. Le, "Neural architecture search with reinforcement learning", *International Conference on Learning Representations* (2017). — The classical NAS template your method transposes.
32. K. Deb, A. Pratap, S. Agarwal, T. Meyarivan, "A fast and elitist multiobjective genetic algorithm: NSGA-II", *IEEE Transactions on Evolutionary Computation* **6**, 182 (2002). — The exact algorithm in your search stage; read §III on the domination relation, which is what your Lean `constrainedDominates` order generalises.
33. J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov, "Proximal policy optimization algorithms", arXiv:1707.06347 (2017). — Your learner; note it comes with no global guarantee, as the proposal now says.
34. Y. Du, T. Huang, S. You, M.-H. Hsieh, D. Tao, "Quantum circuit architecture search for variational quantum algorithms", *npj Quantum Information* **8**, 62 (2022). — Supernet-style QAS; the closest prior art, and the paper a reviewer will ask you to compare against.
35. S.-X. Zhang, C.-Y. Hsieh, S. Zhang, H. Yao, "Differentiable quantum architecture search", *Quantum Science and Technology* **7**, 045023 (2022). — Gradient-based alternative to your discrete search; a legitimate "why not this instead?" question.
36. M. Ostaszewski, L. M. Trenkwalder, W. Masarczyk, E. Scerri, V. Dunjko, "Reinforcement learning for optimization of variational quantum circuit architectures", *Advances in Neural Information Processing Systems* **34** (2021). — RL circuit construction on chemistry Hamiltonians; the direct precursor of your learner.
37. E.-J. Kuo, Y.-L. L. Fang, S. Y.-C. Chen, "Quantum architecture search via deep reinforcement learning", arXiv:2104.07715 (2021). — Alternative RL formulation of the same MDP; useful for the state/action design discussion.
38. T. Fösel, M. Y. Niu, F. Marquardt, L. Li, "Quantum circuit optimization with deep reinforcement learning", arXiv:2103.07585 (2021). — RL for circuit *optimisation* rather than design; the natural companion stage after your search.
39. H. Wang *et al.*, "QuantumNAS: noise-adaptive search for robust quantum circuits", *IEEE International Symposium on High-Performance Computer Architecture (HPCA)* (2022). — Noise-adaptive architecture *and* qubit-mapping co-search: the published work closest to your layout stage. Read it before writing your novelty claim.
40. A. G. Rattew, S. Hu, M. Pistoia, R. Chen, S. Wood, "A domain-agnostic, noise-resistant, hardware-efficient evolutionary variational quantum eigensolver", arXiv:1910.09694 (2019). — Evolutionary VQE; the GA-side prior art.

## 5. Noise characterisation, benchmarking and calibration-aware compilation (41–50)

41. E. Magesan, J. M. Gambetta, J. Emerson, "Scalable and robust randomized benchmarking of quantum processes", *Physical Review Letters* **106**, 180504 (2011). — Where the per-gate error rates `p_g` in your survival factor actually come from, and what they do and do not mean.
42. R. Blume-Kohout *et al.*, "Demonstration of qubit operations below a rigorous fault tolerance threshold with gate set tomography", *Nature Communications* **8**, 14485 (2017). — Gate set tomography; the rigorous way to get a noise model, and the first serious contact with threshold language.
43. A. Erhard *et al.*, "Characterizing large-scale quantum computers via cycle benchmarking", *Nature Communications* **10**, 5347 (2019). — Scalable characterisation of correlated errors; justifies per-link rather than uniform error rates.
44. R. Harper, S. T. Flammia, J. J. Wallman, "Efficient learning of quantum noise", *Nature Physics* **16**, 1184 (2020). — Learning a sparse Pauli noise model on a real device; the input format for a genuinely calibrated NeuroVQE noise model (your Phase 3).
45. A. W. Cross, L. S. Bishop, S. Sheldon, P. D. Nation, J. M. Gambetta, "Validating quantum computers using randomized model circuits", *Physical Review A* **100**, 032328 (2019). — Quantum volume; the standard device-capability number to quote.
46. J. J. Wallman, J. Emerson, "Noise tailoring for scalable quantum computation via randomized compiling", *Physical Review A* **94**, 052325 (2016). — Pauli twirling turns arbitrary noise into stochastic Pauli noise. This is the hinge between §6 mitigation and §7 correction, and it is the cheapest "real" error-suppression element you can add.
47. A. Hashim *et al.*, "Randomized compiling for scalable quantum computing on a noisy superconducting quantum processor", *Physical Review X* **11**, 041039 (2021). — The experimental demonstration of [46]; read it for the implementation details and the measured gains.
48. P. Murali, J. M. Baker, A. Javadi-Abhari, F. T. Chong, M. Martonosi, "Noise-adaptive compiler mappings for noisy intermediate-scale quantum computers", *ASPLOS* (2019). — Calibration-driven qubit mapping: your layout stage's ancestor. Cite it.
49. S. S. Tannu, M. K. Qureshi, "Not all qubits are created equal: a case for variability-aware policies for NISQ-era quantum computers", *ASPLOS* (2019). — Device heterogeneity is the reason your layout stage works and your homogeneous-device experiment did not.
50. G. Li, Y. Ding, Y. Xie, "Tackling the qubit mapping problem for NISQ-era quantum devices", *ASPLOS* (2019). — SABRE routing; what you need for the SWAP-insertion extension in Phase 4.

## 6. Quantum error mitigation (51–62)

51. K. Temme, S. Bravyi, J. M. Gambetta, "Error mitigation for short-depth quantum circuits", *Physical Review Letters* **119**, 180509 (2017). — Zero-noise extrapolation and probabilistic error cancellation; the founding paper of the field.
52. Y. Li, S. C. Benjamin, "Efficient variational quantum simulator incorporating active error minimization", *Physical Review X* **7**, 021050 (2017). — Independent invention of extrapolation, framed inside VQE.
53. S. Endo, S. C. Benjamin, Y. Li, "Practical quantum error mitigation for near-future applications", *Physical Review X* **8**, 031027 (2018). — Practical PEC with imperfect noise knowledge; the sampling-overhead formulas you will need for honest cost accounting.
54. A. Kandala, K. Temme, A. D. Córcoles, A. Mezzacapo, J. M. Chow, J. M. Gambetta, "Error mitigation extends the computational reach of a noisy quantum processor", *Nature* **567**, 491 (2019). — Mitigation applied to VQE chemistry on hardware; the template for what you would do experimentally.
55. T. Giurgica-Tiron, Y. Hindy, R. LaRose, A. Mari, W. J. Zeng, "Digital zero noise extrapolation for quantum error mitigation", *IEEE International Conference on Quantum Computing and Engineering (QCE)* (2020). — Unitary folding: how to do ZNE without pulse access, i.e. how you would actually implement it in simulation and on a cloud backend.
56. E. van den Berg, Z. K. Minev, A. Kandala, K. Temme, "Probabilistic error cancellation with sparse Pauli–Lindblad models on noisy quantum processors", *Nature Physics* **19**, 1116 (2023). — State-of-the-art PEC; also the best existing example of a *calibrated* noise model driving an algorithmic choice.
57. Y. Kim *et al.*, "Evidence for the utility of quantum computing before fault tolerance", *Nature* **618**, 500 (2023). — The large-scale mitigation experiment; read the rebuttals too, and note how careful the claim is worded.
58. X. Bonet-Monroig, R. Sagastizabal, M. Singh, T. E. O'Brien, "Low-cost error mitigation by symmetry verification", *Physical Review A* **98**, 062339 (2018). — Symmetry verification: error *detection* using the chemistry's own conserved quantities. The cheapest genuinely code-like element you can add to NeuroVQE.
59. S. McArdle, X. Yuan, S. Benjamin, "Error-mitigated digital quantum simulation", *Physical Review Letters* **122**, 180501 (2019). — Stabiliser-based error mitigation for simulation; explicitly bridges mitigation and small codes.
60. W. J. Huggins *et al.*, "Virtual distillation for quantum error mitigation", *Physical Review X* **11**, 041036 (2021). — Purification by copies; strong bias suppression at a stated overhead.
61. B. Koczor, "Exponential error suppression for near-term quantum devices", *Physical Review X* **11**, 031057 (2021). — Independent formulation of the same idea, with the error analysis.
62. Z. Cai *et al.*, "Quantum error mitigation", *Reviews of Modern Physics* **95**, 045005 (2023). — The definitive review, including the sampling-overhead lower bounds. Read this before claiming any mitigation is "free".

## 7. Error-correcting codes and fault tolerance: theory (63–76)

63. P. W. Shor, "Scheme for reducing decoherence in quantum computer memory", *Physical Review A* **52**, R2493 (1995). — The nine-qubit code; that error correction is possible at all.
64. A. M. Steane, "Error correcting codes in quantum theory", *Physical Review Letters* **77**, 793 (1996). — The seven-qubit code and the CSS construction from classical codes.
65. A. R. Calderbank, P. W. Shor, "Good quantum error-correcting codes exist", *Physical Review A* **54**, 1098 (1996). — CSS codes; the other half of the construction.
66. E. Knill, R. Laflamme, "Theory of quantum error-correcting codes", *Physical Review A* **55**, 900 (1997). — The Knill–Laflamme conditions: the exact criterion for a code to correct an error set. If you formalise anything in Lean from this section, formalise this.
67. D. Gottesman, "Stabilizer codes and quantum error correction", PhD thesis, California Institute of Technology (1997). — The stabiliser formalism; the language everything after 1997 is written in.
68. D. Aharonov, M. Ben-Or, "Fault-tolerant quantum computation with constant error rate", *SIAM Journal on Computing* **38**, 1207 (2008) (originally *STOC* 1997). — The threshold theorem. Note what it assumes; those assumptions are exactly what device papers in §9 try to meet.
69. A. Yu. Kitaev, "Fault-tolerant quantum computation by anyons", *Annals of Physics* **303**, 2 (2003). — The toric code; the origin of topological codes.
70. E. Dennis, A. Kitaev, A. Landahl, J. Preskill, "Topological quantum memory", *Journal of Mathematical Physics* **43**, 4452 (2002). — Surface codes as a memory, with the statistical-mechanics threshold analysis.
71. A. G. Fowler, M. Mariantoni, J. M. Martinis, A. N. Cleland, "Surface codes: towards practical large-scale quantum computation", *Physical Review A* **86**, 032324 (2012). — The engineering-level surface-code reference; read this one properly, it is the practical backbone of §9.
72. S. Bravyi, A. Kitaev, "Universal quantum computation with ideal Clifford gates and noisy ancillas", *Physical Review A* **71**, 022316 (2005). — Magic-state distillation; why non-Clifford gates (i.e. your rotation angles) are the expensive ones under a code. This single fact reshapes what "ansatz cost" means in a fault-tolerant setting.
73. B. M. Terhal, "Quantum error correction for quantum memories", *Reviews of Modern Physics* **87**, 307 (2015). — The review to read after [67]–[71] to consolidate.
74. D. Litinski, "A game of surface codes: large-scale quantum computing with lattice surgery", *Quantum* **3**, 128 (2019). — How logical operations are actually scheduled and costed; the source of realistic space–time cost models.
75. N. P. Breuckmann, J. N. Eberhardt, "Quantum low-density parity-check codes", *PRX Quantum* **2**, 040101 (2021). — The qLDPC review: lower-overhead alternatives to the surface code.
76. S. Bravyi, A. W. Cross, J. M. Gambetta, D. Maslov, P. Rall, T. J. Yoder, "High-threshold and low-overhead fault-tolerant quantum memory", *Nature* **627**, 778 (2024). — Bivariate-bicycle qLDPC codes with a concrete hardware proposal; the current state of the overhead question.

## 8. Decoders and error-correction software (77–83)

77. C. Gidney, "Stim: a fast stabilizer circuit simulator", *Quantum* **5**, 497 (2021). — The simulator you would use to build a circuit-level noise model and detector-error model. This is the practical entry point to doing QEC work at all.
78. O. Higgott, "PyMatching: a Python package for decoding quantum codes with minimum-weight perfect matching", *ACM Transactions on Quantum Computing* **3**, 16 (2022). — The standard matching decoder; pairs with Stim.
79. O. Higgott, C. Gidney, "Sparse Blossom: correcting a million errors per core second with minimum-weight matching", *Quantum* (2025); arXiv:2303.15933. — The fast modern matching decoder and the real-time decoding constraint.
80. N. Delfosse, N. H. Nickerson, "Almost-linear time decoding algorithm for topological codes", *Quantum* **5**, 595 (2021). — Union–find decoding; the speed/accuracy trade-off that matters for real-time use.
81. P. Panteleev, G. Kalachev, "Degenerate quantum LDPC codes with good finite length performance", *Quantum* **5**, 585 (2021). — BP+OSD decoding, the workhorse for qLDPC codes.
82. J. Roffe, D. R. White, S. Burton, E. Campbell, "Decoding across the quantum low-density parity-check code landscape", *Physical Review Research* **2**, 043423 (2020). — Systematic decoder benchmarking; a model for how to benchmark honestly.
83. J. Bausch *et al.*, "Learning high-accuracy error decoding for quantum processors", *Nature* **635**, 834 (2024). — A learned decoder beating matching on real surface-code data. Note the parallel with your own thesis: machine learning applied to a component of the stack, benchmarked against a strong classical baseline.

## 9. Error correction on real hardware (84–93)

84. Google Quantum AI, "Exponential suppression of bit or phase errors with cyclic error correction", *Nature* **595**, 383 (2021). — Repetition codes on a superconducting chip; the first clean exponential-suppression scaling.
85. Google Quantum AI, "Suppressing quantum errors by scaling a surface code logical qubit", *Nature* **614**, 676 (2023). — Distance-5 beats distance-3, barely. Read the error budget section; it tells you exactly which hardware parameters decide everything.
86. Google Quantum AI and Collaborators, "Quantum error correction below the surface code threshold", *Nature* **638**, 920 (2025). — Below-threshold operation with a real-time decoder. This is the paper to cite for "error correction is now a hardware reality", and the one that bounds how much of it you can realistically use.
87. S. Krinner *et al.*, "Realizing repeated quantum error correction in a distance-three surface code", *Nature* **605**, 669 (2022). — Independent distance-3 surface-code realisation, with a very clear description of the syndrome-extraction cycle.
88. Y. Zhao *et al.*, "Realization of an error-correcting surface code with superconducting qubits", *Physical Review Letters* **129**, 030501 (2022). — A third platform-level implementation; useful for cross-checking parameter claims.
89. C. Ryan-Anderson *et al.*, "Realization of real-time fault-tolerant quantum error correction", *Physical Review X* **11**, 041058 (2021). — Trapped-ion fault-tolerant QEC with mid-circuit measurement and feed-forward; the cleanest demonstration of the control requirements.
90. L. Postler *et al.*, "Demonstration of fault-tolerant universal quantum gate operations", *Nature* **605**, 675 (2022). — Fault-tolerant logical gates, including the non-Clifford one; connects directly to [72].
91. D. Bluvstein *et al.*, "Logical quantum processor based on reconfigurable atom arrays", *Nature* **626**, 58 (2024). — Many logical qubits with transversal gates on neutral atoms; the most plausible near-term route to *several* logical qubits, i.e. to an actually encoded small VQE.
92. V. V. Sivak *et al.*, "Real-time quantum error correction beyond break-even", *Nature* **616**, 50 (2023). — GKP bosonic code beating break-even; the hardware-efficient alternative encoding.
93. N. Ofek *et al.*, "Extending the lifetime of a quantum bit with error correction in superconducting circuits", *Nature* **536**, 441 (2016). — Cat codes; the first break-even-class result and the origin of the bosonic line.

## 10. Encoded, detected and fault-tolerant chemistry (94–100)

94. J. R. McClean, M. E. Kimchi-Schwartz, J. Carter, W. A. de Jong, "Hybrid quantum-classical hierarchy for mitigation of decoherence and determination of excited states", *Physical Review A* **95**, 042308 (2017). — Quantum subspace expansion; error mitigation and excited states from the same measurements.
95. R. Sagastizabal *et al.*, "Experimental error mitigation via symmetry verification in a variational quantum eigensolver", *Physical Review A* **100**, 010302(R) (2019). — Symmetry verification inside a real VQE run; the experiment your error-detection element would replicate.
96. M. Urbanek, B. Nachman, W. A. de Jong, "Error detection on quantum computers improving the accuracy of chemical calculations", *Physical Review A* **102**, 022427 (2020). — Explicit error *detection* for chemistry circuits, with measured accuracy gains and post-selection overhead. The single most directly reusable paper for your new element.
97. Google AI Quantum and Collaborators, "Hartree–Fock on a superconducting qubit quantum computer", *Science* **369**, 1084 (2020). — The largest careful VQE-class hardware experiment, with a full error-mitigation stack (purification, symmetry projection, calibration). Read its methods as a model for how to report yours.
98. M. Reiher, N. Wiebe, K. M. Svore, D. Wecker, M. Troyer, "Elucidating reaction mechanisms on quantum computers", *Proceedings of the National Academy of Sciences* **114**, 7555 (2017). — The first serious fault-tolerant resource estimate for chemistry; the number that started the overhead debate.
99. V. von Burg, G. H. Low, T. Häner, D. S. Steiger, M. Reiher, M. Roetteler, M. Troyer, "Quantum computing enhanced computational catalysis", *Physical Review Research* **3**, 033055 (2021). — Modern, much-improved resource estimates under a surface code.
100. J. Lee, D. W. Berry, C. Gidney, W. J. Huggins, J. R. McClean, N. Wiebe, R. Babbush, "Even more efficient quantum computations of chemistry through tensor hypercontraction", *PRX Quantum* **2**, 030305 (2021). — The current best fault-tolerant chemistry algorithm and its T-gate counts; the yardstick against which any "VQE will still matter" argument must be made.

---

## 11. A suggested order (six weeks, ~17 papers a week)

| Week | Read | Aim |
|---|---|---|
| 1 | 1–10, 20 | Re-ground the VQE baseline; fix terminology for Chapter 2. |
| 2 | 11–19, 21–30 | Ansätze and trainability. Finish able to state precisely why depth hurts (esp. 23). |
| 3 | 31–40, 48–50 | Prior art on architecture search and calibration-aware mapping. Write your novelty paragraph *after* 34, 39 and 48. |
| 4 | 41–47, 51–62 | Noise models and mitigation. End with 62 so the overhead lower bounds are fresh. |
| 5 | 63–76 | Codes and fault tolerance. Slow week — 66, 67, 71 and 72 deserve full attention with pen and paper. |
| 6 | 77–100 | Decoders, hardware demonstrations, encoded chemistry. Finish with 96, 97 and 100, which is where your new contribution has to sit. |

Take notes in one file per section with three columns: *claim*, *what it assumes*, *what was
measured*. That is the same discipline that produced `ERRATA.md`, and it is what will stop
the error-correction chapter from repeating the drafts' mistakes.

## 12. If you only read twelve

1 (VQE), 5 (NISQ regime), 13 (ADAPT-VQE), 21 and 23 (barren plateaus, noise-induced),
39 (QuantumNAS — closest prior art), 46 (randomized compiling), 62 (mitigation review and its
limits), 66 (Knill–Laflamme conditions), 71 (surface codes, practical), 86 (below threshold on
hardware), 96 (error detection for chemistry). These twelve are enough to defend the proposal
in a viva; the other 88 are what let you write the chapter.

---

## 13. Design brief: which error-correction elements the reading supports

This is the point of the exercise, so it is worth being blunt about what the literature will
and will not let you claim. Under a surface code, today's best devices hold on the order of one
logical qubit [85, 86]; neutral-atom arrays reach a few dozen with transversal gates [91]. A
4-qubit H₂ VQE fully encoded in a distance-3 surface code is not a near-term experiment, and
any proposal that implies otherwise will be marked down. What *is* defensible is a graded
ladder of elements, each of which is real, implementable in simulation now, and honestly
costed. In increasing order of ambition:

**E1 — Pauli twirling / randomized compiling in the noise model** [46, 47]. Replace the current
generic depolarizing-plus-`T₁/T₂` channel by a twirled, sparse Pauli–Lindblad model [44, 56].
Effect on the project: the survival factor `Λ(G)` acquires a defensible operational meaning
(it becomes the no-error probability of a stochastic Pauli channel rather than a heuristic
product), and the parameter-shift scope limit in `PROPOSAL.md` §3 becomes sharper, because
twirling is exactly what makes the channel parameter-independent. This is the cheapest element
and it strengthens a claim you already make.

**E2 — Symmetry verification and error detection as a search-visible cost** [18, 58, 59, 95, 96].
Particle number and `S_z` are conserved by the H₂ Hamiltonian, so a circuit's output can be
checked against them and off-symmetry shots discarded. This is genuine error *detection* using
hardware primitives (ancilla + mid-circuit measurement), it has measured accuracy gains in the
chemistry literature, and it has a cost — the post-selection survival rate — which your search
can optimise. Concretely: add a fourth objective (or a second constraint) equal to the expected
number of *accepted* shots, and let the search trade circuit cost against post-selection
overhead. Nothing in the current pipeline does this, and it is a real contribution.

**E3 — An error-detecting code as an ansatz constraint** [63–67, 90, 96]. Encode the four
qubits in a small detection code (the `[[4,2,2]]` code is the standard choice for this kind of
demonstration) and restrict the search space to gates that are fault-tolerant on that code.
This turns the architecture search into a *logical* architecture search: the action set is no
longer arbitrary CNOTs and rotations but the code's transversal operations, and the cost model
counts logical operations plus syndrome extraction. The Knill–Laflamme conditions [66] give a
precise, formalisable criterion for which error sets survive, and this is the natural next
Lean module.

**E4 — Circuit-level noise simulation and decoding in the loop** [77–83]. Build the detector
error model with a stabiliser simulator and decode it, so the reported error is a post-decoding
logical error rather than a raw physical one. This is what makes the phrase "real hardware
error correction" accurate rather than decorative, and it is entirely doable on classical
compute, which keeps the resource section of the proposal honest.

**E5 — Fault-tolerant cost accounting for the discovered circuits** [72, 74, 98–100]. Re-price
every architecture the search produces in logical terms: Clifford gates are cheap, arbitrary
rotations are not, because they need magic states [72]. Under that cost model the objective the
search should minimise changes character completely — rotation count and angle precision start
to dominate two-qubit-gate count. Reporting both prices (NISQ and fault-tolerant) for the same
discovered circuits would be a distinctive result, and it connects the work to [100], which is
the benchmark any chemistry proposal is eventually measured against.

**What each element would change in the current documents.** E1 and E2 are additions to
`experiments/` and to `RESULTS.md`, with new rows in the proposal's evidence table. E3 and E4
need a new chapter in `THESIS.md` and a new Lean module for the code conditions. E5 is a
recalculation of the cost claims in `PROPOSAL.md` §4, and it is the one most likely to
*weaken* an existing headline number — which, given the audit this project is built on, is a
reason to do it rather than a reason not to.

**Recommended scope for the summit.** E1 + E2 fully implemented and measured, E3 stated and
formalised for the `[[4,2,2]]` code with a small simulated demonstration, E4 and E5 as the
stated next phase. That is deliverable, it is genuinely hardware-error-correction content, and
every sentence of it is supported by papers in the list above.
