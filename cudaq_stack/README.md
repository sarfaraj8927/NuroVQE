# NeuroVQE on the NVIDIA quantum stack

A complete implementation of the framework on **CUDA-Q** (NVIDIA's open-source
quantum programming platform, formerly CUDA Quantum), with **cuQuantum**
(cuStateVec / cuTensorNet) underneath the GPU simulation targets. Every quantum
expectation value in this directory is produced by CUDA-Q; nothing is simulated
by hand.

```
pip install -r cudaq_stack/requirements.txt
python3 cudaq_stack/run_all.py               # all six stages, then the report
python3 cudaq_stack/run_all.py 0 1           # selected stages
NEUROVQE_TARGET=nvidia python3 cudaq_stack/run_all.py 2    # pin a backend
```

The measured output is written to `cudaq_stack/results/*.json` and collected
into [`RESULTS_CUDAQ.md`](RESULTS_CUDAQ.md) by `make_report.py`.

`example_minimal.py` is a thirty-line tour: Hamiltonian, VQE with
parameter-shift gradients, the same circuit under the device model, and the
layout chosen from calibration data.

## What runs where

| Framework stage | Module | CUDA-Q component used |
|---|---|---|
| Problem input | `neurovqe_cudaq/hamiltonian.py` | `cudaq.SpinOperator`; optionally `cudaq_solvers.create_molecule` (PySCF + Jordan–Wigner) |
| Circuit construction | `neurovqe_cudaq/circuits.py` | `cudaq.make_kernel` builder, angles as a runtime `list[float]` |
| Energy and gradients | `neurovqe_cudaq/vqe.py` | `cudaq.observe`, `cudaq.observe_async` (one circuit per virtual QPU), `cudaq.get_state` |
| Device model | `neurovqe_cudaq/noise.py` | `cudaq.NoiseModel`, `cudaq.KrausChannel`, per-link channels, angle-dependent channel callbacks |
| Architecture search | `neurovqe_cudaq/search.py` | the estimator above; block pool constrained by the coupling map |
| Layout | `neurovqe_cudaq/layout.py` | survival factor from calibration data; permutation of the register |
| Expressibility | `neurovqe_cudaq/expressibility.py` | `cudaq.get_state(...).overlap` |
| Backend selection | `neurovqe_cudaq/backend.py` | `nvidia`, `nvidia-mqpu`, `nvidia-mgpu`, `tensornet`, `density-matrix-cpu`, `qpp-cpu` |

## Targets

`backend.py` chooses the best target available and never hard-codes one:

* **`nvidia`** — single-GPU state vector through cuStateVec (`nvidia-fp64` for
  double precision). Used for all noiseless energies when a GPU is present.
* **`nvidia-mqpu`** — one virtual QPU per GPU. `Estimator.gradient` dispatches
  the `2p` parameter-shift circuits with `cudaq.observe_async`, so a gradient
  is evaluated concurrently across the GPUs of the node.
* **`nvidia-mgpu`** — one state distributed over several GPUs, for molecules
  too wide for one device.
* **`tensornet` / `tensornet-mps`** — cuTensorNet contraction, for shallow but
  wide circuits.
* **`density-matrix-cpu`** — exact noisy simulation of the calibrated device.
* **`qpp-cpu`** — CPU state vector; the fallback used when no GPU is visible,
  and the target these results were measured on.

Because the target is the only thing that changes, the same code submits to
real hardware (`ionq`, `iqm`, `quantinuum`, `oqc`, `braket`, …) or to NVIDIA
Quantum Cloud by setting `NEUROVQE_TARGET`.

## Stages

| Script | What it measures |
|---|---|
| `stage0_validate.py` | Hartree–Fock and FCI reproduction at 27 geometries, UCCSD reachability, noiseless/noisy consistency, agreement of the CUDA-Q device model with the project's reference model, the survival factor, parameter-shift vs finite differences |
| `stage1_gradients.py` | exactness of the parameter-shift rule under a parameter-independent channel, its bias under an angle-dependent calibration error, and the sinusoidal form of the energy in one angle |
| `stage2_search.py` | random search, NSGA-II, REINFORCE and the pipeline at a matched budget, against hardware-efficient and UCCSD baselines |
| `stage3_layout.py` | calibration-driven layout on a chip with one bad link: paired noisy energies, bad-link usage, and the check that relabelling leaves the ideal energy untouched |
| `stage4_noise_shots.py` | survival factor against simulated fidelity, noise bias of a short circuit against UCCSD, shots for a 1.6 mHa standard error, and expressibility against the Haar fidelity distribution |
| `stage5_curve.py` | cost of a whole potential-energy curve: search once, transfer with warm starts, against a per-geometry baseline, with the crossover |

## Two ways to evaluate a noisy energy

`Estimator(..., method="observe")` is the hardware-faithful path: CUDA-Q appends
its own basis-change gates before measuring each Pauli term, and the noise model
applies to those gates too, so the result includes a measurement contribution.
`method="density"` evaluates `Tr(ρH)` from the state returned by the
density-matrix target, which isolates the circuit's own error. Stage 0 uses the
second path to show that the model is exactly the intended one; the difference
between the two is the measurement contribution.

## A trap worth knowing

Kernels are built with `disable_quantum_optimization()`. Without it CUDA-Q
cancels redundant gate pairs (two identical adjacent CNOTs, say), and a
cancelled gate pays no noise — so a circuit that an architecture search
proposes would be simulated as cheaper and cleaner than the device will make
it. With the flag, the CUDA-Q device model agrees with the reference
density-matrix simulation of this project to machine precision (Stage 0, V4).

## Requirements

CUDA-Q ≥ 0.13 (`pip install cudaq`), NumPy and SciPy. A GPU is optional: with
no GPU visible the CPU targets are selected automatically. `cudaq-solvers` and
PySCF are needed only to build a Hamiltonian for a new molecule; the 27 stored
H₂/STO-3G Hamiltonians of this project are used otherwise.
