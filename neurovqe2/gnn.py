"""Pure-NumPy Graph Neural Network for circuit state encoding.

Message-passing GNN with edge features, used to embed the partial circuit
into a fixed-dimensional vector that conditions the block-selection policy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def glorot_init(fan_in: int, fan_out: int, rng: np.random.Generator) -> np.ndarray:
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-limit, limit, (fan_in, fan_out))


def zeros(shape) -> np.ndarray:
    return np.zeros(shape, dtype=float)


@dataclass
class GNNLayer:
    """One message-passing layer: h_v' = σ(W_self h_v + Σ_u W_msg h_u + W_edge e_uv)."""
    W_self: np.ndarray   # (hidden, hidden)
    W_msg: np.ndarray    # (hidden, hidden)
    W_edge: np.ndarray   # (edge_dim, hidden)
    b: np.ndarray        # (hidden,)

    @classmethod
    def create(cls, hidden: int, edge_dim: int, rng: np.random.Generator) -> "GNNLayer":
        return cls(
            W_self=glorot_init(hidden, hidden, rng),
            W_msg=glorot_init(hidden, hidden, rng),
            W_edge=glorot_init(edge_dim, hidden, rng),
            b=zeros(hidden),
        )

    def forward(self, h: np.ndarray, adj: np.ndarray, edge_feat: np.ndarray) -> np.ndarray:
        """h: (n_nodes, hidden), adj: (n_nodes, n_nodes), edge_feat: (n_nodes, n_nodes, edge_dim_or_hidden)"""
        # Self contribution
        out = h @ self.W_self
        # Neighbour messages
        msg = adj @ (h @ self.W_msg)
        # Edge features: sum over neighbours
        if edge_feat.size > 0:
            # edge_feat can be (n, n, edge_dim) or (n, n, hidden)
            # If last dim == hidden, it's already encoded; otherwise apply W_edge
            if edge_feat.shape[-1] == self.W_edge.shape[1]:
                # Already encoded to hidden dimension
                edge_sum = np.sum(edge_feat, axis=1)  # sum over neighbors
            else:
                # Raw edge features: apply W_edge then sum
                edge_sum = np.einsum('nij,jk->ni', edge_feat, self.W_edge)
            out = out + msg + edge_sum + self.b
        else:
            out = out + msg + self.b
        return np.tanh(out)

    def backward(self, h, adj, edge_feat, grad_out):
        """Manual gradients for one layer. Returns (grad_h, grad_params)."""
        n, hidden = h.shape
        pre = h @ self.W_self + adj @ (h @ self.W_msg)
        if edge_feat.size > 0:
            pre = pre + np.einsum('nij,jk->ni', edge_feat, self.W_edge)
        pre = pre + self.b
        tanh_pre = np.tanh(pre)
        d_tanh = 1.0 - tanh_pre ** 2
        delta = grad_out * d_tanh  # (n, hidden)

        grad_W_self = h.T @ delta
        grad_W_msg = h.T @ (adj.T @ delta)
        grad_b = delta.sum(axis=0)
        if edge_feat.size > 0:
            grad_W_edge = np.einsum('nij,ni->jk', edge_feat, delta)
        else:
            grad_W_edge = zeros(self.W_edge.shape)

        # Gradient wrt h
        grad_h = delta @ self.W_self.T + (adj.T @ delta) @ self.W_msg.T

        return grad_h, (grad_W_self, grad_W_msg, grad_W_edge, grad_b)


@dataclass
class CircuitGNN:
    """3-layer GNN encoding circuit DAG into graph embedding."""
    layers: list[GNNLayer]
    node_encoder: np.ndarray   # (node_feat_dim, hidden)
    edge_encoder: np.ndarray   # (edge_feat_dim, hidden)
    readout_W: np.ndarray      # (hidden, hidden)
    readout_b: np.ndarray      # (hidden,)

    @classmethod
    def create(cls, node_feat_dim: int, edge_feat_dim: int, hidden: int = 64,
               n_layers: int = 3, seed: int = 0) -> "CircuitGNN":
        rng = np.random.default_rng(seed)
        layers = [GNNLayer.create(hidden, hidden, rng) for _ in range(n_layers)]
        return cls(
            layers=layers,
            node_encoder=glorot_init(node_feat_dim, hidden, rng),
            edge_encoder=glorot_init(edge_feat_dim, hidden, rng),
            readout_W=glorot_init(hidden, hidden, rng),
            readout_b=zeros(hidden),
        )

    def encode(self, node_feats: np.ndarray, adj: np.ndarray, edge_feats: np.ndarray) -> np.ndarray:
        """node_feats: (n_nodes, node_dim), adj: (n, n), edge_feats: (n, n, edge_dim) -> (hidden,)"""
        h = node_feats @ self.node_encoder
        if edge_feats.size > 0:
            edge_feats = np.einsum('nij,jk->nik', edge_feats, self.edge_encoder)
        for layer in self.layers:
            h = layer.forward(h, adj, edge_feats)
        # Global mean pooling
        graph_emb = h.mean(axis=0)
        return np.tanh(graph_emb @ self.readout_W + self.readout_b)

    def encode_with_grad(self, node_feats, adj, edge_feats):
        """Forward pass returning embedding and cache for backward."""
        h = node_feats @ self.node_encoder
        h_pre_enc = h.copy()
        if edge_feats.size > 0:
            edge_enc = np.einsum('nij,jk->nik', edge_feats, self.edge_encoder)
        else:
            edge_enc = edge_feats

        layer_inputs = [h.copy()]
        for layer in self.layers:
            h = layer.forward(h, adj, edge_enc)
            layer_inputs.append(h.copy())

        graph_emb = h.mean(axis=0)
        emb_pre = graph_emb.copy()
        out = np.tanh(graph_emb @ self.readout_W + self.readout_b)

        cache = {
            "node_feats": node_feats, "adj": adj, "edge_feats": edge_feats,
            "edge_enc": edge_enc, "layer_inputs": layer_inputs,
            "graph_emb": graph_emb, "emb_pre": emb_pre,
        }
        return out, cache

    def backward(self, cache, grad_out):
        """Backward pass. Returns dict of parameter gradients."""
        n = cache["layer_inputs"][0].shape[0]
        # Readout gradients
        d_tanh = 1.0 - np.tanh(cache["emb_pre"] @ self.readout_W + self.readout_b) ** 2
        delta = grad_out * d_tanh  # (hidden,)
        grad_readout_W = np.outer(cache["emb_pre"], delta)
        grad_readout_b = delta
        delta = delta @ self.readout_W.T  # (hidden,)

        # Pooling gradient
        delta_h = np.repeat(delta[None, :] / n, n, axis=0)  # (n, hidden)

        grad_node_encoder = zeros(self.node_encoder.shape)
        grad_edge_encoder = zeros(self.edge_encoder.shape)
        layer_grads = []

        for layer_idx in reversed(range(len(self.layers))):
            layer = self.layers[layer_idx]
            h_in = cache["layer_inputs"][layer_idx]
            grad_h, (g_Ws, g_Wm, g_We, g_b) = layer.backward(
                h_in, cache["adj"], cache["edge_enc"], delta_h)
            layer_grads.append((g_Ws, g_Wm, g_We, g_b))
            delta_h = grad_h

        # Input encoder gradients
        grad_node_encoder = cache["node_feats"].T @ delta_h
        if cache["edge_feats"].size > 0:
            # edge_enc = einsum('nij,jk->nik', edge_feats, edge_encoder)
            # d edge_encoder = einsum('nij,nik->jk', edge_feats, delta_h)
            grad_edge_encoder = np.einsum('nij,nik->jk', cache["edge_feats"], delta_h)

        layer_grads.reverse()
        return {
            "node_encoder": grad_node_encoder,
            "edge_encoder": grad_edge_encoder,
            "layers": layer_grads,
            "readout_W": grad_readout_W,
            "readout_b": grad_readout_b,
        }


@dataclass
class BlockPolicyHead:
    """Scores each block + STOP from graph embedding + global features."""
    W: np.ndarray       # (embed_dim + global_dim, n_actions)
    b: np.ndarray       # (n_actions,)

    @classmethod
    def create(cls, embed_dim: int, global_dim: int, n_actions: int,
               rng: np.random.Generator) -> "BlockPolicyHead":
        return cls(
            W=glorot_init(embed_dim + global_dim, n_actions, rng),
            b=zeros(n_actions),
        )

    def forward(self, embed: np.ndarray, global_feats: np.ndarray) -> np.ndarray:
        x = np.concatenate([embed, global_feats])
        return x @ self.W + self.b

    def forward_with_grad(self, embed, global_feats):
        x = np.concatenate([embed, global_feats])
        logits = x @ self.W + self.b
        return logits, x

    def backward(self, x, grad_logits):
        grad_W = np.outer(x, grad_logits)
        grad_b = grad_logits
        grad_x = grad_logits @ self.W.T
        grad_embed = grad_x[:len(grad_x) - grad_x.shape[0] + len(grad_x)]  # wrong; fix
        # Actually x = [embed, global]; grad_x splits accordingly
        # We'll handle split in the full model backward
        return grad_W, grad_b, grad_x


def softmax(logits: np.ndarray) -> np.ndarray:
    logits = logits - logits.max()
    exp = np.exp(logits)
    return exp / exp.sum()


def log_softmax(logits: np.ndarray) -> np.ndarray:
    logits = logits - logits.max()
    return logits - np.log(np.sum(np.exp(logits)))


def sample_action(logits: np.ndarray, rng: np.random.Generator) -> int:
    return int(rng.choice(len(logits), p=softmax(logits)))


def policy_gradients(logits: np.ndarray, action: int) -> np.ndarray:
    """Gradient of -log pi(action) wrt logits."""
    probs = softmax(logits)
    grad = probs.copy()
    grad[action] -= 1.0
    return grad

