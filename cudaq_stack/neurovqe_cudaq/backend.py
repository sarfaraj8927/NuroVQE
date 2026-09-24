"""Target selection for the NVIDIA quantum stack.

The whole framework runs through CUDA-Q, so the only thing that changes between
a laptop, a single GPU workstation, a multi-GPU node and NVQC is the *target*
selected here.

Targets used
------------
``nvidia``            cuStateVec state-vector simulation on one GPU (fp32/fp64).
``nvidia-mqpu``       one virtual QPU per GPU; used to run the parameter-shift
                      circuits of one gradient concurrently.
``nvidia-mgpu``       one state distributed over several GPUs (for wide systems).
``tensornet``         cuTensorNet contraction, for shallow but wide circuits.
``density-matrix-cpu``exact noisy simulation of the calibrated device model.
``qpp-cpu``           CPU state vector; the fallback when no GPU is present.

Nothing else in the package refers to a target by name: call
:func:`use_ideal`, :func:`use_noisy` or :func:`target_scope` instead.
"""

from __future__ import annotations

import contextlib
import os
import warnings

warnings.filterwarnings("ignore", category=FutureWarning, module="cudaq")

import cudaq  # noqa: E402

#: preference order for noiseless simulation
IDEAL_PREFERENCE = ("nvidia", "qpp-cpu")
#: preference order for noisy (density-matrix) simulation
NOISY_PREFERENCE = ("density-matrix-cpu",)
#: preference order when many independent circuits are to be run at once
PARALLEL_PREFERENCE = ("nvidia-mqpu", "nvidia", "qpp-cpu")


def available_targets() -> set[str]:
    return {t.name for t in cudaq.get_targets()}


def _gpu_count() -> int:
    """Number of GPUs CUDA-Q can actually use (0 when the machine has none)."""
    try:
        return int(cudaq.num_available_gpus())
    except Exception:                                    # pragma: no cover
        return 0


def _first_usable(preference, allow_gpu: bool) -> str:
    have = available_targets()
    for name in preference:
        if name not in have:
            continue
        if name.startswith("nvidia") or name.startswith("tensornet"):
            if not allow_gpu:
                continue
        return name
    return "qpp-cpu"


def pick_target(kind: str = "ideal") -> str:
    """Return the best available target of the requested kind.

    ``NEUROVQE_TARGET`` overrides the choice, which is how a run is pinned to
    one backend for a reproducible measurement.
    """
    forced = os.environ.get("NEUROVQE_TARGET")
    if forced:
        return forced
    gpus = _gpu_count()
    if kind == "ideal":
        return _first_usable(IDEAL_PREFERENCE, gpus >= 1)
    if kind == "parallel":
        return _first_usable(PARALLEL_PREFERENCE, gpus >= 1)
    if kind == "noisy":
        return _first_usable(NOISY_PREFERENCE, False)
    raise ValueError(kind)


def _set_target(name: str) -> None:
    if name == "nvidia-fp64":
        cudaq.set_target("nvidia", option="fp64")
    else:
        cudaq.set_target(name)


def use_ideal() -> str:
    name = pick_target("ideal")
    _set_target(name)
    return name


def use_noisy() -> str:
    name = pick_target("noisy")
    _set_target(name)
    return name


@contextlib.contextmanager
def target_scope(kind: str):
    """Temporarily switch target, restoring the previous one afterwards."""
    previous = cudaq.get_target().name
    name = pick_target(kind)
    if name != previous:
        _set_target(name)
    try:
        yield name
    finally:
        if cudaq.get_target().name != previous:
            _set_target(previous)


def num_qpus() -> int:
    """Virtual QPUs of the current target (>1 only under ``nvidia-mqpu``)."""
    try:
        return int(cudaq.get_target().num_qpus())
    except Exception:                                    # pragma: no cover
        return 1


def describe() -> dict:
    """Machine and target description recorded in every results file."""
    return {
        "cudaq_version": cudaq.__version__.split("(")[0].strip(),
        "target": cudaq.get_target().name,
        "num_qpus": num_qpus(),
        "num_gpus": _gpu_count(),
        "available_targets": sorted(available_targets()),
    }
