"""Training, search and baseline runners for NeuroVQE 2.0."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "experiments"))

from neurovqe.ansatz import hardware_efficient  # noqa: E402
from neurovqe.core import hamiltonian_matrix, hf_state  # noqa: E402
from neurovqe.search import (  # noqa: E402
    CHEM_ACC,
    build_pool,
    genome_to_circuit,
    optimise,
)

from .features import hamiltonian_features, state_features  # noqa: E402
from .policy import NeuralBlockPolicy  # noqa: E402

N_QUBITS = 4
HF_INIT = hf_state(N_QUBITS, 2)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def make_hamiltonian_cache(geometries: list[dict]) -> dict[float, np.ndarray]:
    return {float(g["bond_length"]): hamiltonian_matrix(g) for g in geometries}


def evaluate_genome(genome: list[int], geom: dict, H: np.ndarray, pool: list,
                    seed: int, restarts: int = 1, maxiter: int = 80) -> dict:
    circuit = genome_to_circuit(list(genome), pool, N_QUBITS)
    rng = np.random.default_rng(seed)
    ev = optimise(
        circuit, H, float(geom["fci_energy"]), HF_INIT, rng,
        restarts=restarts, maxiter=maxiter,
    )
    return {
        "energy": float(ev.energy),
        "error_Ha": float(ev.error),
        "success": bool(ev.error <= CHEM_ACC),
        "cnots": int(ev.circuit.cnot_count),
        "depth": int(ev.circuit.depth),
        "n_params": int(ev.circuit.n_params),
        "energy_evals": int(ev.n_energy_evals),
        "genome": list(genome),
    }


def evaluate_hea(geom: dict, H: np.ndarray, seed: int, maxiter: int = 80,
                 energy_budget: int | None = None,
                 min_restarts: int = 1) -> dict:
    """Run the one-layer HEA.

    With ``energy_budget=None`` this is one deterministic zero-start run.
    Otherwise it performs independent restarts until the cumulative exact
    energy-evaluation count reaches the supplied search budget.
    """
    circuit = hardware_efficient(N_QUBITS, 1)
    rng = np.random.default_rng(seed)
    best = None
    total = 0
    restarts = 0
    started = time.perf_counter()

    while True:
        warm = None if restarts == 0 else rng.uniform(-np.pi, np.pi,
                                                      circuit.n_params)
        ev = optimise(
            circuit, H, float(geom["fci_energy"]), HF_INIT, rng,
            restarts=1, maxiter=maxiter, warm_start=warm,
        )
        total += int(ev.n_energy_evals)
        restarts += 1
        candidate = {
            "energy": float(ev.energy),
            "error_Ha": float(ev.error),
            "success": bool(ev.error <= CHEM_ACC),
            "cnots": int(ev.circuit.cnot_count),
            "depth": int(ev.circuit.depth),
            "n_params": int(ev.circuit.n_params),
            "energy_evals": int(ev.n_energy_evals),
            "restart": restarts,
        }
        if best is None or (candidate["energy"], candidate["cnots"]) < \
                (best["energy"], best["cnots"]):
            best = candidate

        if energy_budget is None and restarts >= min_restarts:
            break
        if energy_budget is not None and total >= int(energy_budget):
            break
        if restarts >= 100:
            break

    best["energy_evals"] = total
    best["restarts"] = restarts
    best["wall_time_sec"] = time.perf_counter() - started
    return best


# ---------------------------------------------------------------------------
# Policy episodes
# ---------------------------------------------------------------------------

def sample_policy_genome(policy: NeuralBlockPolicy, ham_vec: np.ndarray,
                         pool: list, action_matrix: np.ndarray,
                         max_blocks: int, rng: np.random.Generator):
    genome = []
    states = []
    actions = []
    for _ in range(max_blocks):
        state = state_features(ham_vec, genome, pool, max_blocks)
        action, _ = policy.sample_action(state, action_matrix, rng)
        states.append(state)
        actions.append(action)
        if action == len(pool):  # explicit STOP
            break
        genome.append(int(action))
    return genome, states, actions


def run_training_episode(policy, geom, H, ham_vec, pool, action_matrix,
                         max_blocks, restarts, maxiter, cost_weight,
                         rng, opt_seed):
    genome, states, actions = sample_policy_genome(
        policy, ham_vec, pool, action_matrix, max_blocks, rng)
    result = evaluate_genome(
        genome, geom, H, pool, opt_seed,
        restarts=restarts, maxiter=maxiter)

    gain = float(geom["hf_energy"] - result["energy"])
    hardware_cost = result["cnots"] + 0.1 * result["depth"]
    reward = gain - cost_weight * hardware_cost
    result.update({
        "reward": float(reward),
        "energy_gain_Ha": gain,
        "hardware_cost": float(hardware_cost),
    })
    return {
        "states": states,
        "actions": actions,
        "reward": float(reward),
        "result": result,
    }


def train_policy(policy, train_geoms, h_cache, standardizer, pool,
                 action_matrix, config, rng):
    history = []
    max_blocks = config["max_blocks"]
    cost_weight = config["cost_weight"]
    restarts = config["train_restarts"]
    maxiter = config["train_maxiter"]

    for epoch in range(config["train_epochs"]):
        episodes = []
        epoch_start = time.perf_counter()
        for geom_idx, geom in enumerate(train_geoms):
            bond = float(geom["bond_length"])
            H = h_cache[bond]
            ham_vec = standardizer.transform(hamiltonian_features(geom))
            for ep in range(config["train_episodes"]):
                episode_rng = np.random.default_rng(
                    config["seed"] + epoch * 100000 + geom_idx * 1000 + ep)
                opt_seed = config["seed"] + epoch * 100000 + \
                    geom_idx * 1000 + ep + 500000
                episodes.append(run_training_episode(
                    policy, geom, H, ham_vec, pool, action_matrix,
                    max_blocks, restarts, maxiter, cost_weight,
                    episode_rng, opt_seed))

        rewards = np.asarray([e["reward"] for e in episodes], dtype=float)
        advantage = (rewards - rewards.mean()) / (rewards.std() + 1e-8)

        grad_sum = None
        for episode, adv in zip(episodes, advantage):
            for state, action in zip(episode["states"], episode["actions"]):
                grads = policy.action_gradients(
                    state, action_matrix, action, float(adv))
                if grad_sum is None:
                    grad_sum = [np.zeros_like(g) for g in grads]
                for i, g in enumerate(grads):
                    grad_sum[i] += g

        n_episodes = max(1, len(episodes))
        grad_mean = [g / n_episodes for g in grad_sum]
        policy.apply_gradients(grad_mean, lr=config["learning_rate"])

        results = [e["result"] for e in episodes]
        history.append({
            "epoch": epoch,
            "episodes": len(episodes),
            "mean_reward": float(rewards.mean()),
            "mean_energy_gain_Ha": float(np.mean(
                [r["energy_gain_Ha"] for r in results])),
            "mean_error_Ha": float(np.mean([r["error_Ha"] for r in results])),
            "successes": int(sum(r["success"] for r in results)),
            "mean_cnots": float(np.mean([r["cnots"] for r in results])),
            "total_energy_evals": int(sum(r["energy_evals"] for r in results)),
            "wall_time_sec": time.perf_counter() - epoch_start,
        })
    return history


# ---------------------------------------------------------------------------
# Search arms
# ---------------------------------------------------------------------------

def _best_key(result: dict):
    return result["energy"], result["cnots"] + 0.1 * result["depth"]


def refine_top_candidates(candidates: list[dict], geom: dict, H: np.ndarray,
                          pool: list, seed: int, top_k: int,
                          final_restarts: int, final_maxiter: int):
    """Refine the best cheap candidates rather than trusting one noisy rank."""
    top_k = max(1, min(top_k, len(candidates)))
    shortlist = sorted(candidates, key=_best_key)[:top_k]
    refined = []
    for rank, candidate in enumerate(shortlist):
        result = evaluate_genome(
            list(candidate["genome"]), geom, H, pool,
            seed=seed * 100000 + 900 + rank,
            restarts=final_restarts, maxiter=final_maxiter)
        result["selection_rank"] = rank
        refined.append(result)

    best = min(refined, key=_best_key)
    selection_cost = int(sum(c["energy_evals"] for c in candidates))
    refinement_cost = int(sum(r["energy_evals"] for r in refined))
    best["selection_energy_evals"] = selection_cost
    best["final_refine_energy_evals"] = refinement_cost
    best["total_search_energy_evals"] = selection_cost + refinement_cost
    return best, refined


def policy_search(policy, geom, H, ham_vec, pool, action_matrix, config,
                  seed: int, final_restarts: int = 20,
                  final_maxiter: int = 300):
    rng = np.random.default_rng(seed)
    candidates = []
    best = None
    total_evals = 0
    start = time.perf_counter()

    for j in range(config["search_candidates"]):
        genome, _, _ = sample_policy_genome(
            policy, ham_vec, pool, action_matrix,
            config["max_blocks"], rng)
        result = evaluate_genome(
            genome, geom, H, pool,
            seed=seed * 100000 + j,
            restarts=config["search_restarts"],
            maxiter=config["search_maxiter"])
        result["candidate"] = j
        candidates.append(result)
        total_evals += result["energy_evals"]
        if best is None or _best_key(result) < _best_key(best):
            best = result

    refined, _ = refine_top_candidates(
        candidates, geom, H, pool, seed,
        top_k=int(config.get("top_k", 3)),
        final_restarts=final_restarts,
        final_maxiter=final_maxiter)
    refined["wall_time_sec"] = time.perf_counter() - start
    return refined, candidates


def random_search(geom, H, pool, config, seed: int,
                  final_restarts: int = 20, final_maxiter: int = 300):
    rng = np.random.default_rng(seed)
    candidates = []
    best = None
    total_evals = 0
    start = time.perf_counter()
    max_blocks = config["max_blocks"]

    for j in range(config["search_candidates"]):
        length = int(rng.integers(1, max_blocks + 1))
        genome = [int(rng.integers(len(pool))) for _ in range(length)]
        result = evaluate_genome(
            genome, geom, H, pool,
            seed=seed * 100000 + j,
            restarts=config["search_restarts"],
            maxiter=config["search_maxiter"])
        result["candidate"] = j
        candidates.append(result)
        total_evals += result["energy_evals"]
        if best is None or _best_key(result) < _best_key(best):
            best = result

    refined, _ = refine_top_candidates(
        candidates, geom, H, pool, seed,
        top_k=int(config.get("top_k", 3)),
        final_restarts=final_restarts,
        final_maxiter=final_maxiter)
    refined["wall_time_sec"] = time.perf_counter() - start
    return refined, candidates
