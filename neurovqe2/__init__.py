"""NeuroVQE 2.0: leakage-controlled, budget-aware VQE architecture search.

Supports H2 (4 qubits), LiH (8 qubits), BeH2 (8 qubits) with active space.

Protocol fixes vs original:
* No FCI leakage into policy
* Train/test geometry split
* Learned policy generalizes across geometries
* Architecture selection + parameter optimization separated
* Top-k refinement prevents cheap-ranking failures
* Hardware-realistic cost accounting (shots, parameter-shift, measurement grouping)
* Strong baselines: random, HEA, ADAPT-style, compact UCCSD
"""

__version__ = "2.0.0"

# Main modules
from . import features, policy, runner, experiment, scaled_runner, baselines, ablations, noise_mitigation, orchestrator, gnn, gnn_policy, circuit_graph, molecules

__all__ = [
    "features", "policy", "runner", "experiment", "scaled_runner",
    "baselines", "ablations", "noise_mitigation", "orchestrator",
    "gnn", "gnn_policy", "circuit_graph", "molecules",
]