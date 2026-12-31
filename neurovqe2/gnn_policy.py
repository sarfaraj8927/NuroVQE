"""GNN-based block selection policy with REINFORCE training."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .gnn import CircuitGNN, softmax, log_softmax, sample_action, policy_gradients
from .circuit_graph import (CircuitDAG, genome_to_dag, dag_global_features,
                            build_block_features)
from .features import hamiltonian_features


@dataclass
class OptimizerState:
    """Adam state for a parameter array."""
    m: np.ndarray
    v: np.ndarray
    t: int = 0

    @classmethod
    def create(cls, shape) -> "OptimizerState":
        return cls(m=np.zeros(shape), v=np.zeros(shape), t=0)

    def update(self, param: np.ndarray, grad: np.ndarray,
               lr: float = 1e-3, beta1: float = 0.9, beta2: float = 0.999,
               eps: float = 1e-8, max_norm: float = 1.0):
        # Gradient clipping
        norm = float(np.sqrt(np.sum(grad ** 2)))
        if norm > max_norm:
            grad = grad * (max_norm / norm)

        self.t += 1
        self.m = beta1 * self.m + (1 - beta1) * grad
        self.v = beta2 * self.v + (1 - beta2) * (grad ** 2)
        m_hat = self.m / (1 - beta1 ** self.t)
        v_hat = self.v / (1 - beta2 ** self.t)
        param -= lr * m_hat / (np.sqrt(v_hat) + eps)


@dataclass
class GNNPolicy:
    """Full policy: Hamiltonian encoder -> GNN -> action head."""
    gnn: CircuitGNN
    hamiltonian_encoder: np.ndarray  # (ham_feat_dim, hidden)
    head_W_shared: np.ndarray        # (2*hidden + global_dim, n_actions)
    head_W_block: np.ndarray         # (block_feat_dim, n_actions)
    head_b: np.ndarray               # (n_actions,)

    # Optimizer states
    opt_gnn_node_enc: OptimizerState
    opt_gnn_edge_enc: OptimizerState
    opt_gnn_layers: list
    opt_gnn_readout: OptimizerState
    opt_ham_enc: OptimizerState
    opt_head_W_shared: OptimizerState
    opt_head_W_block: OptimizerState
    opt_head_b: OptimizerState

    hidden: int = 64
    block_feat_dim: int = 12  # default for 4 qubits

    @classmethod
    def create(cls, ham_feat_dim: int, n_actions: int, global_dim: int,
               block_feat_dim: int = 12, hidden: int = 64, n_gnn_layers: int = 3, seed: int = 0) -> "GNNPolicy":
        rng = np.random.default_rng(seed)
        gnn = CircuitGNN.create(
            node_feat_dim=14, edge_feat_dim=3, hidden=hidden, n_layers=n_gnn_layers, seed=seed)
        shared_dim = 2 * hidden + global_dim
        print(f"[DEBUG] GNNPolicy.create: hidden={hidden}, global_dim={global_dim}, block_feat_dim={block_feat_dim}, n_actions={n_actions}")
        print(f"[DEBUG] head_W_shared shape: {(2*hidden + global_dim, n_actions)}, head_W_block: {(block_feat_dim, n_actions)}")

        return cls(
            gnn=gnn,
            hamiltonian_encoder=rng.normal(0, 0.1, (ham_feat_dim, hidden)),
            head_W_shared=rng.normal(0, 0.1, (2 * hidden + global_dim, n_actions)),
            head_W_block=rng.normal(0, 0.1, (block_feat_dim, n_actions)),
            head_b=np.zeros(n_actions),
            opt_gnn_node_enc=OptimizerState.create(gnn.node_encoder.shape),
            opt_gnn_edge_enc=OptimizerState.create(gnn.edge_encoder.shape),
            opt_gnn_layers=[{
                "W_self": OptimizerState.create(l.W_self.shape),
                "W_msg": OptimizerState.create(l.W_msg.shape),
                "W_edge": OptimizerState.create(l.W_edge.shape),
                "b": OptimizerState.create(l.b.shape),
            } for l in gnn.layers],
            opt_gnn_readout=OptimizerState.create((gnn.readout_W.shape[0],)),
            opt_ham_enc=OptimizerState.create((ham_feat_dim, hidden)),
            opt_head_W_shared=OptimizerState.create((2 * hidden + global_dim, n_actions)),
            opt_head_W_block=OptimizerState.create((block_feat_dim, n_actions)),
            opt_head_b=OptimizerState.create((n_actions,)),
            hidden=hidden,
        )

    def hamiltonian_embedding(self, ham_vec: np.ndarray) -> np.ndarray:
        return np.tanh(ham_vec @ self.hamiltonian_encoder)

    def forward(self, ham_vec: np.ndarray, dag: CircuitDAG,
                block_feats: np.ndarray, global_feats: np.ndarray):
        """Return logits for each action (block + STOP)."""
        # Encode Hamiltonian
        ham_emb = self.hamiltonian_embedding(ham_vec)  # (hidden,)

        # Encode circuit DAG
        node_feats, adj, edge_feats = dag.to_gnn_inputs()
        graph_emb = self.gnn.encode(node_feats, adj, edge_feats)  # (hidden,)

        # Combined state: graph_emb + ham_emb + global_feats
        combined = np.concatenate([graph_emb, ham_emb, global_feats])  # (2*hidden + global,)

        # Logits: combined @ W_shared + sum_f block_feats[a,f] * W_block[f,a] + b
        # block_feats: (n_actions, block_feat_dim), head_W_block: (block_feat_dim, n_actions)
        # Per-action: sum_f block_feats[a,f] * W_block[f,a] = sum_f block_feats[a,f] * W_block[f,:]
        # = diagonal of block_feats @ W_block, or sum(block_feats * W_block.T, axis=1)
        logits = combined @ self.head_W_shared + np.sum(block_feats * self.head_W_block.T, axis=1) + self.head_b
        return logits

    def forward_with_cache(self, ham_vec, dag, block_feats, global_feats):
        """Forward pass with full cache for backward."""
        n_actions = block_feats.shape[0]
        print(f"[DEBUG forward] head_W_shared.shape={self.head_W_shared.shape}, head_W_block.shape={self.head_W_block.shape}, n_actions={n_actions}, block_feats.shape={block_feats.shape}")
        # Hamiltonian embedding
        ham_emb_pre = ham_vec @ self.hamiltonian_encoder
        ham_emb = np.tanh(ham_emb_pre)

        # GNN encoding
        node_feats, adj, edge_feats = dag.to_gnn_inputs()
        graph_emb, gnn_cache = self.gnn.encode_with_grad(node_feats, adj, edge_feats)

        combined = np.concatenate([graph_emb, ham_emb, global_feats])  # (2*hidden + global,)
        print(f"[DEBUG forward] combined.shape={combined.shape}, block_feats.shape={block_feats.shape}")

        logits = combined @ self.head_W_shared + np.sum(block_feats * self.head_W_block.T, axis=1) + self.head_b

        cache = {
            "ham_vec": ham_vec, "ham_emb_pre": ham_emb_pre, "ham_emb": ham_emb,
            "dag": dag, "gnn_cache": gnn_cache,
            "global_feats": global_feats, "block_feats": block_feats,
            "combined": combined,
        }
        return logits, cache

    def backward(self, cache, grad_logits):
        """Full backward pass returning gradient dicts."""
        n_actions = grad_logits.shape[0]

        # Head gradients
        combined = cache["combined"]
        block_feats = cache["block_feats"]
        grad_W_shared = np.outer(combined, grad_logits)  # (2*hidden+global, n_actions)
        # grad_W_block[f,a] = block_feats[a,f] * grad_logits[a]
        grad_W_block = (block_feats * grad_logits[:, None]).T  # (block_feat_dim, n_actions)
        grad_b = grad_logits  # grad_b[a] = grad_logits[a]

        # Gradient wrt combined
        grad_combined = grad_logits @ self.head_W_shared.T  # (2*hidden + global,)

        # Split combined gradients: [graph_emb, ham_emb, global_feats]
        hidden = self.hidden
        grad_graph_emb = grad_combined[:hidden]
        grad_ham_emb = grad_combined[hidden:2*hidden]
        # global_feats grad not needed

        # GNN backward
        gnn_grads = self.gnn.backward(cache["gnn_cache"], grad_graph_emb)

        # Hamiltonian encoder backward
        d_tanh = 1.0 - np.tanh(cache["ham_emb_pre"]) ** 2
        grad_ham_emb_pre = grad_ham_emb * d_tanh
        grad_ham_encoder = np.outer(cache["ham_vec"], grad_ham_emb_pre)

        return {
            "head_W_shared": grad_W_shared, "head_W_block": grad_W_block, "head_b": grad_b,
            "gnn": gnn_grads,
            "ham_encoder": grad_ham_encoder,
        }

    def apply_gradients(self, grads, lr: float = 1e-3):
        """Apply Adam updates to all parameters."""
        # GNN
        self.opt_gnn_node_enc.update(self.gnn.node_encoder, grads["gnn"]["node_encoder"], lr=lr)
        self.opt_gnn_edge_enc.update(self.gnn.edge_encoder, grads["gnn"]["edge_encoder"], lr=lr)
        for i, layer_grad in enumerate(grads["gnn"]["layers"]):
            l = self.gnn.layers[i]
            opt = self.opt_gnn_layers[i]
            opt["W_self"].update(l.W_self, layer_grad[0], lr=lr)
            opt["W_msg"].update(l.W_msg, layer_grad[1], lr=lr)
            opt["W_edge"].update(l.W_edge, layer_grad[2], lr=lr)
            opt["b"].update(l.b, layer_grad[3], lr=lr)
        # Readout (only b since W is not in state? wait - readout_W is in gnn)
        self.opt_gnn_readout.update(self.gnn.readout_b, grads["gnn"].get("readout_b", 0), lr=lr)
        # Actually readout_W is also a parameter
        self.gnn.readout_W -= lr * grads["gnn"].get("readout_W", 0)

        # Hamiltonian encoder
        self.opt_ham_enc.update(self.hamiltonian_encoder, grads["ham_encoder"], lr=lr)

        # Action head
        self.opt_head_W_shared.update(self.head_W_shared, grads["head_W_shared"], lr=lr)
        self.opt_head_W_block.update(self.head_W_block, grads["head_W_block"], lr=lr)
        self.opt_head_b.update(self.head_b, grads["head_b"], lr=lr)

    def sample_action(self, logits: np.ndarray, rng: np.random.Generator) -> int:
        return sample_action(logits, rng)


# ---------------------------------------------------------------------------
# Episode runner
# ---------------------------------------------------------------------------

def run_gnn_episode(policy: GNNPolicy, ham_vec: np.ndarray, pool: list,
                    block_feats: np.ndarray, max_blocks: int,
                    rng: np.random.Generator) -> tuple[list, list, list, CircuitDAG]:
    """Run one episode, building a circuit step by step."""
    genome = []
    dag = CircuitDAG(n_qubits=4)
    states_logits = []
    actions = []
    rewards = []

    for step in range(max_blocks):
        global_feats = dag_global_features(dag)
        logits = policy.forward(ham_vec, dag, block_feats, global_feats)
        action = policy.sample_action(logits, rng)

        states_logits.append(logits)
        actions.append(action)

        if action == len(pool):  # STOP
            break

        genome.append(action)
        dag = genome_to_dag(genome, pool)  # rebuild DAG

    return states_logits, actions, genome, dag


def compute_reinforce_gradients(policy: GNNPolicy, states_logits: list,
                                actions: list, advantages: list) -> dict:
    """Accumulate REINFORCE gradients over an episode."""
    total_grads = None
    for logits, action, adv in zip(states_logits, actions, advantages):
        # Policy gradient: -adv * grad log pi(a|s)
        grad_logits = policy_gradients(logits, action) * adv
        grads = policy.backward({"action_inputs": None}, grad_logits)
        # Wait - need the cache for backward. Let me rethink.
        # The backward needs the full cache from forward_with_cache.
        pass


# Actually, I need to restructure. The backward needs the cache from forward_with_cache.
# Let me make a proper episode runner that collects caches.


def run_gnn_episode_with_cache(policy: GNNPolicy, ham_vec: np.ndarray, pool: list,
                                block_feats: np.ndarray, max_blocks: int,
                                rng: np.random.Generator, n_qubits: int = 4):
    """Run episode collecting full forward caches."""
    genome = []
    dag = CircuitDAG(n_qubits=n_qubits)
    caches = []
    actions = []

    for step in range(max_blocks):
        global_feats = dag_global_features(dag)
        logits, cache = policy.forward_with_cache(ham_vec, dag, block_feats, global_feats)
        action = policy.sample_action(logits, rng)

        caches.append(cache)
        actions.append(action)

        if action == len(pool):
            break

        genome.append(action)
        dag = genome_to_dag(genome, pool, n_qubits=n_qubits)

    return caches, actions, genome, dag


def accumulate_episode_gradients(policy: GNNPolicy, caches: list,
                                  actions: list, advantages: list) -> dict:
    """Sum REINFORCE gradients across episode steps."""
    total = None
    for cache, action, adv in zip(caches, actions, advantages):
        grad_logits = policy_gradients(
            cache["action_inputs"] @ policy.action_head_W + policy.action_head_b,
            action) * adv
        grads = policy.backward(cache, grad_logits)
        if total is None:
            total = {k: (v.copy() if isinstance(v, np.ndarray) else v)
                     for k, v in grads.items()}
        else:
            for k in total:
                if isinstance(total[k], dict):
                    for kk in total[k]:
                        total[k][kk] += grads[k][kk]
                elif isinstance(total[k], list):
                    for i in range(len(total[k])):
                        for kk in total[k][i]:
                            total[k][i][kk] += grads[k][i][kk]
                else:
                    total[k] += grads[k]
    return total


def average_gradients(grads: dict, n: int) -> dict:
    for k in grads:
        if isinstance(grads[k], dict):
            for kk in grads[k]:
                grads[k][kk] /= n
        elif isinstance(grads[k], list):
            for i in range(len(grads[k])):
                for kk in grads[k][i]:
                    grads[k][i][kk] /= n
        else:
            grads[k] /= n
    return grads

