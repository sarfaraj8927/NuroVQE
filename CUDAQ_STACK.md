# Can the whole framework run on the NVIDIA quantum stack?

Yes. It is done: `cudaq_stack/` is a complete implementation of the framework on
**CUDA-Q** (NVIDIA's open-source quantum programming platform) with
**cuQuantum** (cuStateVec / cuTensorNet) under the simulation targets, and all
six stages have been run end to end. The measured output is in
[`cudaq_stack/RESULTS_CUDAQ.md`](cudaq_stack/RESULTS_CUDAQ.md), generated from
the raw JSON in `cudaq_stack/results/`. Everything below was produced by CUDA-Q
0.16.0; the machine used for these runs had no GPU, so the CPU targets
(`qpp-cpu`, `density-matrix-cpu`) were selected automatically. The GPU targets
are selected by the same code, with no edits, when a GPU is present.

## 1. The mapping, stage by stage

| Stage of the framework | Implementation | CUDA-Q / cuQuantum component |
|---|---|---|
| Electronic-structure input | `neurovqe_cudaq/hamiltonian.py` | `cudaq.SpinOperator` built from the Jordan–Wigner terms; `cudaq_solvers.create_molecule` (PySCF driver) for a new molecule |
| Reference state and ansatz | `neurovqe_cudaq/circuits.py` | `cudaq.make_kernel` builder; angles passed as a runtime `list[float]`, so an architecture is compiled once and re-used at every angle |
| Energy | `neurovqe_cudaq/vqe.py` | `cudaq.observe` (exact, or with `shots_count` for a sampled estimate, or with `noise_model` on the density-matrix target) |
| Gradient | `neurovqe_cudaq/vqe.py` | the exact parameter-shift rule; the `2p` shifted circuits are dispatched with `cudaq.observe_async(..., qpu_id=…)`, so they run concurrently across the virtual QPUs of `nvidia-mqpu` |
| Device model | `neurovqe_cudaq/noise.py` | `cudaq.NoiseModel` with explicit `cudaq.KrausChannel`s: depolarizing per gate (per **link** for two-qubit gates), amplitude damping and dephasing for the gate duration, and a channel **callback** for an angle-dependent calibration error |
| Architecture search | `neurovqe_cudaq/search.py` | random search, NSGA-II under accuracy-constrained domination, REINFORCE, and the pipeline — all paying for circuits through the same estimator |
| Layout | `neurovqe_cudaq/layout.py` | permutations of the register scored by the survival factor computed from the published calibration |
| Expressibility | `neurovqe_cudaq/expressibility.py` | `cudaq.get_state(...).overlap` for the fidelity samples, against the closed-form Haar bin probability |
| Backend selection | `neurovqe_cudaq/backend.py` | `nvidia`, `nvidia-fp64`, `nvidia-mqpu`, `nvidia-mgpu`, `tensornet`, `density-matrix-cpu`, `qpp-cpu`; override with `NEUROVQE_TARGET` |

Nothing in the framework had to be dropped or approximated to fit the stack.
The one thing the stack does *not* provide is a free lunch on the classical
side: the inner parameter optimisation is still SciPy's L-BFGS-B driving CUDA-Q
expectation values, which is the same arrangement CUDA-Q's own VQE examples use.

## 2. Scaling path on NVIDIA hardware

| Want | Change |
|---|---|
| Faster single-circuit simulation | `NEUROVQE_TARGET=nvidia` (cuStateVec, fp32) or `nvidia-fp64` |
| Gradients evaluated in parallel | `NEUROVQE_TARGET=nvidia-mqpu`; `Estimator.gradient` already dispatches asynchronously, one shifted circuit per virtual QPU |
| A molecule too wide for one GPU | `nvidia-mgpu` (state distributed across GPUs) |
| Shallow but wide circuits | `tensornet` / `tensornet-mps` (cuTensorNet) |
| Real hardware or NVQC | set `NEUROVQE_TARGET` to a QPU target (`ionq`, `iqm`, `quantinuum`, `oqc`, `braket`, …); only the target changes |

The search itself is embarrassingly parallel over candidate architectures, so on
a multi-GPU node the natural split is one candidate per virtual QPU; the
estimator's asynchronous path is already written for that.

## 3. What the CUDA-Q runs measured

All numbers below are from `cudaq_stack/RESULTS_CUDAQ.md`.

* **The implementation is right.** The Hartree–Fock energy from
  `cudaq.observe` matches PySCF RHF to 2·10⁻¹⁵ Ha and the lowest eigenvalue
  matches FCI to 2·10⁻¹⁵ Ha at all 27 bond lengths; the density-matrix target
  at zero error rates reproduces the state vector to 2·10⁻¹⁶ Ha; and the
  CUDA-Q device model reproduces the project's independent reference
  density-matrix simulation to 4·10⁻¹⁶ in every entry of ρ.
* **The parameter-shift rule** is exact to 10⁻¹² Ha both noiselessly and under a
  parameter-independent channel, and acquires a bias of 8.8·10⁻⁵ Ha when the
  error rate of a rotation depends on its angle — the hypothesis the rule needs,
  now measured rather than assumed.
* **Search at a matched budget** (32 circuit evaluations, 4 seeds × 3
  geometries): the REINFORCE policy reached chemical accuracy in 9 of 12 runs
  with a 5-CNOT median, against 3/12 for NSGA-II, 1/12 for random search, 1/12
  for the NSGA-II → REINFORCE pipeline and 6/12 for a restarted
  hardware-efficient ansatz. UCCSD reaches the target everywhere and costs 48
  CNOTs against 5. Twelve runs is a small sample and the ordering among the
  weaker methods moves between repetitions; what is stable is that the learned
  policy is the only search method that succeeds in a clear majority of runs at
  this budget, and that the evolutionary stage does not improve on it — the
  same negative result the earlier study of this project reported for the
  hybrid.
* **Layout pays, and it is free.** On a four-qubit ring with one bad link, the
  calibration-chosen relabelling moves every one of the 124 two-qubit gates off
  the bad link (124 → 0), halves the median noisy energy error (0.143 → 0.069
  Ha) and wins 73 of 120 paired comparisons with 10 losses — while changing the
  ideal energy by at most 7·10⁻¹⁶ Ha, which is the check that the relabelling is
  a genuine symmetry.
* **The survival factor is a usable surrogate.** Λ(G) correlates with the
  fidelity of the noisy state at Pearson 0.94 and was a lower bound in 40 of 40
  circuits. A 3-CNOT circuit carries a noise bias of 0.039 Ha against 0.506 Ha
  for UCCSD on the same device model.
* **Measurement cost.** The conservative allocation gives 7.7·10⁵ shots per
  Pauli term (1.2·10⁷ shots per energy) for a 1.6 mHa standard error; at that
  budget the sampled `cudaq.observe` estimator was measured at 1.0·10⁻⁴ Ha
  standard deviation, so the bound is conservative by about an order of
  magnitude.
* **A whole potential-energy curve.** Searching once at 0.70 Å (16,651 energy
  evaluations) and carrying the architecture to all 27 geometries with warm
  starts (2,301 evaluations) reaches chemical accuracy at 27/27 geometries for
  18,952 evaluations in total, against 45,012 for a hardware-efficient baseline
  re-optimised at every geometry that reaches only 15/27. The one-off search
  cost is repaid after 10.5 geometries.

## 4. One trap worth recording

CUDA-Q optimises kernels before simulating them, and that includes cancelling
redundant gate pairs. An architecture search proposes exactly such circuits, and
a cancelled gate pays no noise — so a noisy simulation would flatter the very
circuits the search produces. Kernels here are therefore built with
`disable_quantum_optimization()`; with it, the CUDA-Q device model agrees with
the reference model to machine precision, and without it the disagreement
reaches 2·10⁻² in ρ.

A second, smaller point: `cudaq.observe` appends its own basis-change gates
before measuring each Pauli word, and the noise model applies to those gates
too. That is the right model of a real measurement, but it means an observed
noisy energy contains a measurement contribution. The estimator therefore offers
both paths — `method="observe"` (hardware-faithful) and `method="density"`
(`Tr(ρH)`, the circuit's own error only) — and the validation uses the second.

## 5. How to run it

```
pip install -r cudaq_stack/requirements.txt
python3 cudaq_stack/run_all.py                     # six stages, then the report
python3 cudaq_stack/run_all.py 0 1                 # selected stages
NEUROVQE_TARGET=nvidia python3 cudaq_stack/run_all.py     # pin a GPU target
python3 cudaq_stack/example_minimal.py             # a thirty-line tour
```

Runtime of the full sweep on eight CPU cores is about an hour, dominated by
Stage 2; on a GPU target the same sweep is a few minutes.
