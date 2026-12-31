"""A small state-conditioned neural policy trained with REINFORCE.

PyTorch is not required.  The network is a two-layer tanh MLP that scores each
available block/STOP action given the molecular and partial-circuit state.
The score-function gradient is computed explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def softmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.sum(e)


@dataclass
class AdamState:
    m: list[np.ndarray]
    v: list[np.ndarray]
    t: int = 0


class NeuralBlockPolicy:
    """Scores actions with an MLP: state+action features -> scalar score."""

    def __init__(self, state_dim: int, action_dim: int, hidden: int = 24,
                 seed: int = 0):
        rng = np.random.default_rng(seed)
        input_dim = state_dim + action_dim
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden = hidden

        self.params = [
            rng.normal(0.0, np.sqrt(2.0 / input_dim), (input_dim, hidden)),
            np.zeros(hidden),
            rng.normal(0.0, np.sqrt(2.0 / hidden), hidden),
            np.zeros(1),
        ]
        self.adam = AdamState(
            m=[np.zeros_like(p) for p in self.params],
            v=[np.zeros_like(p) for p in self.params],
        )

    # ------------------------------------------------------------------
    def _forward(self, state: np.ndarray, action_matrix: np.ndarray):
        repeated_state = np.repeat(state[None, :], action_matrix.shape[0], axis=0)
        x = np.concatenate([repeated_state, action_matrix], axis=1)
        h_pre = x @ self.params[0] + self.params[1]
        h = np.tanh(h_pre)
        scores = h @ self.params[2] + self.params[3][0]
        return scores, x, h

    def scores(self, state: np.ndarray, action_matrix: np.ndarray) -> np.ndarray:
        scores, _, _ = self._forward(state, action_matrix)
        return scores

    def action_probabilities(self, state: np.ndarray,
                             action_matrix: np.ndarray) -> np.ndarray:
        return softmax(self.scores(state, action_matrix))

    def sample_action(self, state: np.ndarray, action_matrix: np.ndarray,
                     rng: np.random.Generator) -> tuple[int, np.ndarray]:
        probs = self.action_probabilities(state, action_matrix)
        action = int(rng.choice(len(probs), p=probs))
        return action, probs

    # ------------------------------------------------------------------
    def action_gradients(self, state: np.ndarray, action_matrix: np.ndarray,
                         action: int, advantage: float) -> list[np.ndarray]:
        """Gradient of -A*log pi(action) for one state/action pair."""
        scores, x, h = self._forward(state, action_matrix)
        probs = softmax(scores)

        d_scores = advantage * probs
        d_scores[action] -= advantage  # A * (p - one_hot)

        d_w2 = h.T @ d_scores
        d_b2 = np.asarray([np.sum(d_scores)])
        d_h = d_scores[:, None] * self.params[2][None, :]
        d_h_pre = d_h * (1.0 - h ** 2)
        d_w1 = x.T @ d_h_pre
        d_b1 = np.sum(d_h_pre, axis=0)
        return [d_w1, d_b1, d_w2, d_b2]

    def apply_gradients(self, gradients: list[np.ndarray], lr: float = 0.02,
                        beta1: float = 0.9, beta2: float = 0.999,
                        eps: float = 1e-8, max_norm: float = 5.0) -> None:
        # Global gradient clipping keeps the tiny NumPy implementation stable.
        total_norm = float(np.sqrt(sum(np.sum(g ** 2) for g in gradients)))
        if total_norm > max_norm:
            scale = max_norm / total_norm
            gradients = [g * scale for g in gradients]

        self.adam.t += 1
        t = self.adam.t
        for i, (p, g) in enumerate(zip(self.params, gradients)):
            self.adam.m[i] = beta1 * self.adam.m[i] + (1.0 - beta1) * g
            self.adam.v[i] = beta2 * self.adam.v[i] + (1.0 - beta2) * (g ** 2)
            m_hat = self.adam.m[i] / (1.0 - beta1 ** t)
            v_hat = self.adam.v[i] / (1.0 - beta2 ** t)
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)
