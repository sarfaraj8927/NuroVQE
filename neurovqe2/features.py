"""Feature construction for the NeuroVQE 2.0 policy.

The features contain only information available before knowing the exact
ground-state energy: molecular geometry, classically computed Hartree-Fock
data, Hamiltonian coefficients, and the partial circuit chosen so far.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# ---------------------------------------------------------------------------
# Hamiltonian / molecular features
# ---------------------------------------------------------------------------

def hamiltonian_features(geom: dict) -> np.ndarray:
    """Return FCI-free features of one H2/STO-3G Hamiltonian."""
    terms = geom["terms"]
    coeffs = np.asarray([float(c) for _, c in terms], dtype=float)
    weights = np.asarray([len(t) for t, _ in terms], dtype=float)

    pauli_count = {"X": 0, "Y": 0, "Z": 0}
    for term, _ in terms:
        for _, pauli in term:
            if pauli in pauli_count:
                pauli_count[pauli] += 1

    r = float(geom["bond_length"])
    return np.asarray([
        r,
        r * r,
        1.0 / r,
        r - 1.7,
        float(geom["n_qubits"]) / 4.0,
        float(geom["hf_energy"]),
        float(geom["nuclear_repulsion"]),
        float(np.mean(np.abs(coeffs))),
        float(np.max(np.abs(coeffs))),
        float(np.sum(np.abs(coeffs))),
        len(terms) / 20.0,
        float(np.mean(weights)) / 4.0,
        float(np.max(weights)) / 4.0,
        pauli_count["X"] / 20.0,
        pauli_count["Y"] / 20.0,
        pauli_count["Z"] / 20.0,
    ], dtype=float)


@dataclass
class Standardizer:
    """Mean/std standardisation fitted on training geometries only."""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, rows: list[np.ndarray]) -> "Standardizer":
        x = np.asarray(rows, dtype=float)
        mean = x.mean(axis=0)
        std = x.std(axis=0)
        std[std < 1e-12] = 1.0
        return cls(mean=mean, std=std)

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, dtype=float) - self.mean) / self.std


# ---------------------------------------------------------------------------
# Circuit and action features
# ---------------------------------------------------------------------------

def _gate_stats(genome: list[int], pool: list, n_qubits: int = 4) -> dict:
    """Compute cheap structural statistics without simulating the circuit."""
    cnot = 0
    depth_layers = [0] * n_qubits
    n_params = 0
    n_gates = 0
    q_rot = [0] * n_qubits
    q_two = [0] * n_qubits
    kind_count = {"rx": 0, "ry": 0, "rz": 0, "cx": 0, "cz": 0}

    for block_idx in genome:
        for gate in pool[block_idx][1]:
            n_gates += 1
            kind_count[gate.kind] = kind_count.get(gate.kind, 0) + 1
            if gate.kind in ("rx", "ry", "rz"):
                n_params += 1
                q = gate.qubits[0]
                q_rot[q] += 1
                depth_layers[q] += 1
            elif gate.kind in ("cx", "cz"):
                cnot += 1
                a, b = gate.qubits
                q_two[a] += 1
                q_two[b] += 1
                layer = max(depth_layers[a], depth_layers[b]) + 1
                depth_layers[a] = layer
                depth_layers[b] = layer

    return {
        "cnot": cnot,
        "depth": max(depth_layers) if depth_layers else 0,
        "params": n_params,
        "gates": n_gates,
        "q_rot": q_rot,
        "q_two": q_two,
        "kind_count": kind_count,
    }


def block_feature_matrix(pool: list) -> np.ndarray:
    """Fixed features for every block plus one explicit STOP action."""
    n_blocks = len(pool)
    n_actions = n_blocks + 1
    block_dim = 12
    features = np.zeros((n_actions, n_actions + block_dim), dtype=float)

    for i, (_, gates) in enumerate(pool):
        features[i, i] = 1.0
        kinds = [g.kind for g in gates]
        cnot = sum(k in ("cx", "cz") for k in kinds)
        params = sum(k in ("rx", "ry", "rz") for k in kinds)
        qmask = np.zeros(4, dtype=float)
        for g in gates:
            for q in g.qubits:
                qmask[q] = 1.0

        block = np.asarray([
            len(gates) / 12.0,
            cnot / 3.0,
            params / 4.0,
            kinds.count("rx") / 4.0,
            kinds.count("ry") / 4.0,
            kinds.count("rz") / 4.0,
            kinds.count("cx") / 3.0,
            kinds.count("cz") / 3.0,
            *qmask,
        ], dtype=float)
        features[i, n_actions:] = block

    # STOP action: one-hot in the final row, all structural features zero.
    features[n_blocks, n_blocks] = 1.0
    return features


def state_features(
    ham_vec: np.ndarray,
    genome: list[int],
    pool: list,
    max_blocks: int,
    reference_occupancy=(1, 1, 0, 0),
) -> np.ndarray:
    """Encode the partial architecture and molecule for the policy."""
    n_blocks = len(pool)
    n_actions = n_blocks + 1
    stats = _gate_stats(genome, pool)

    progress = np.asarray([
        len(genome) / max_blocks,
        (max_blocks - len(genome)) / max_blocks,
    ], dtype=float)

    global_stats = np.asarray([
        stats["cnot"] / 9.0,
        stats["depth"] / 12.0,
        stats["params"] / 24.0,
        stats["gates"] / 24.0,
        stats["kind_count"]["rx"] / 12.0,
        stats["kind_count"]["rz"] / 12.0,
    ], dtype=float)

    block_counts = np.zeros(n_blocks, dtype=float)
    for idx in genome:
        block_counts[idx] += 1.0
    block_counts /= max_blocks

    qubit_features = []
    for q in range(4):
        qubit_features.extend([
            stats["q_rot"][q] / 8.0,
            stats["q_two"][q] / 3.0,
            min(stats["depth"], 12) / 12.0,
        ])
    qubit_features = np.asarray(qubit_features, dtype=float)

    last_action = np.zeros(n_actions, dtype=float)
    if genome:
        last_action[genome[-1]] = 1.0

    occupancy = np.asarray(reference_occupancy, dtype=float)
    if occupancy.size != 4:
        occupancy = np.zeros(4, dtype=float)

    return np.concatenate([
        np.asarray(ham_vec, dtype=float),
        progress,
        global_stats,
        block_counts,
        qubit_features,
        occupancy,
        last_action,
    ])
