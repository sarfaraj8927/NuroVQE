"""Circuit DAG with node/edge features for GNN encoding."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional

import numpy as np

from neurovqe.search import build_pool, genome_to_circuit, Gate, Circuit, LINEAR_COUPLING


class GateType(IntEnum):
    RX = 0
    RY = 1
    RZ = 2
    CX = 3
    CZ = 4
    STOP = 5  # pseudo-gate for the STOP action


GATE_TO_TYPE = {
    "rx": GateType.RX,
    "ry": GateType.RY,
    "rz": GateType.RZ,
    "cx": GateType.CX,
    "cz": GateType.CZ,
}


@dataclass
class DAGNode:
    gate_type: GateType
    qubits: tuple[int, ...]
    layer: int
    param_idx: Optional[int] = None
    is_param: bool = False
    is_two_qubit: bool = False


@dataclass
class CircuitDAG:
    nodes: list[DAGNode] = field(default_factory=list)
    edges: list[tuple[int, int]] = field(default_factory=list)  # (src, dst) indices
    n_qubits: int = 4

    def add_node(self, node: DAGNode) -> int:
        idx = len(self.nodes)
        self.nodes.append(node)
        return idx

    def add_edge(self, src: int, dst: int):
        self.edges.append((src, dst))

    def to_gnn_inputs(self, max_nodes: int = 32):
        """Return padded node features, adjacency, edge features for GNN."""
        n = len(self.nodes)
        pad = max(0, max_nodes - n)
        n_total = n + pad

        # Node features: [gate_type_onehot(6), qubit_onehot(4), is_param, is_two_qubit, layer_norm, param_idx_norm]
        node_feats = np.zeros((n_total, 6 + 4 + 1 + 1 + 1 + 1), dtype=float)
        for i, node in enumerate(self.nodes):
            # gate type
            node_feats[i, node.gate_type] = 1.0
            # qubits
            for q in node.qubits:
                if q < 4:
                    node_feats[i, 6 + q] = 1.0
            # flags
            node_feats[i, 10] = 1.0 if node.is_param else 0.0
            node_feats[i, 11] = 1.0 if node.is_two_qubit else 0.0
            node_feats[i, 12] = node.layer / 12.0
            node_feats[i, 13] = (node.param_idx if node.param_idx is not None else -1) / 24.0

        # Adjacency
        adj = np.zeros((n_total, n_total), dtype=float)
        for src, dst in self.edges:
            if src < n_total and dst < n_total:
                adj[src, dst] = 1.0
                adj[dst, src] = 1.0  # undirected for message passing

        # Edge features: [is_data_dependency, is_control_flow, layer_diff_norm]
        edge_feats = np.zeros((n_total, n_total, 3), dtype=float)
        for src, dst in self.edges:
            if src < n_total and dst < n_total:
                edge_feats[src, dst, 0] = 1.0
                edge_feats[dst, src, 0] = 1.0
                layer_diff = abs(self.nodes[src].layer - self.nodes[dst].layer) / 12.0
                edge_feats[src, dst, 2] = layer_diff
                edge_feats[dst, src, 2] = layer_diff

        return node_feats, adj, edge_feats


def genome_to_dag(genome: list[int], pool: list, n_qubits: int = 4,
                  coupling=None) -> CircuitDAG:
    """Build a DAG from a genome (block sequence) with explicit layering."""
    coupling = coupling or LINEAR_COUPLING
    circuit = genome_to_circuit(genome, pool, n_qubits)

    dag = CircuitDAG(n_qubits=n_qubits)
    # Track the last node on each qubit for dependency edges
    last_on_qubit = [-1] * n_qubits
    current_layer = 0
    param_counter = 0

    for block_idx in genome:
        block_gates = pool[block_idx][1]
        for gate in block_gates:
            gtype = GATE_TO_TYPE.get(gate.kind)
            if gtype is None:
                continue
            node = DAGNode(
                gate_type=gtype,
                qubits=gate.qubits,
                layer=current_layer,
            )
            if gate.kind in ("rx", "ry", "rz"):
                node.is_param = True
                node.param_idx = param_counter
                param_counter += 1
            if gate.kind in ("cx", "cz"):
                node.is_two_qubit = True
            idx = dag.add_node(node)

            # Data dependencies: connect to last node on each involved qubit
            for q in gate.qubits:
                if last_on_qubit[q] >= 0:
                    dag.add_edge(last_on_qubit[q], idx)
                last_on_qubit[q] = idx

            # Next gate in same block gets same layer; layer increments between blocks
        current_layer += 1

    return dag


def dag_global_features(dag: CircuitDAG, n_qubits: int = None) -> np.ndarray:
    """Global graph-level features for policy conditioning."""
    n_qubits = n_qubits or dag.n_qubits
    print(f"[DEBUG dag_global_features] dag.n_qubits={dag.n_qubits}, using n_qubits={n_qubits}")
    n_nodes = len(dag.nodes)
    n_param = sum(1 for n in dag.nodes if n.is_param)
    n_two = sum(1 for n in dag.nodes if n.is_two_qubit)
    max_layer = max((n.layer for n in dag.nodes), default=0)
    qubit_usage = [0] * n_qubits
    for n in dag.nodes:
        for q in n.qubits:
            if q < n_qubits:
                qubit_usage[q] += 1
    feats = np.asarray([
        n_nodes / 32.0,
        n_param / 24.0,
        n_two / 12.0,
        max_layer / 12.0,
        *np.asarray(qubit_usage, dtype=float) / 8.0,
    ], dtype=float)
    print(f"[DEBUG dag_global_features] returning {len(feats)} features")
    return feats


# ---------------------------------------------------------------------------
# Action (block) features for the policy head
# ---------------------------------------------------------------------------

BLOCK_FEAT_DIM = 12


def build_block_features(pool: list, n_qubits: int = 4) -> np.ndarray:
    """(n_blocks + 1, 6 + n_qubits) including STOP."""
    n_blocks = len(pool)
    feat_dim = 6 + n_qubits
    feats = np.zeros((n_blocks + 1, feat_dim), dtype=float)
    for i, (_, gates) in enumerate(pool):
        kinds = [g.kind for g in gates]
        feats[i, 0] = len(gates) / 12.0
        feats[i, 1] = kinds.count("cx") / 6.0
        feats[i, 2] = kinds.count("cz") / 6.0
        feats[i, 3] = kinds.count("rx") / 6.0
        feats[i, 4] = kinds.count("ry") / 6.0
        feats[i, 5] = kinds.count("rz") / 6.0
        # qubit mask
        qmask = np.zeros(n_qubits, dtype=float)
        for g in gates:
            for q in g.qubits:
                if q < n_qubits:
                    qmask[q] = 1.0
        feats[i, 6:] = qmask
    # STOP action: all zeros
    return feats


# For the policy head that scores actions from embedding + global features
# we concatenate: graph_embedding + global_circuit_features + block_features
# The head is a simple linear layer: score_a = (embed + global) @ W_a + b_a

