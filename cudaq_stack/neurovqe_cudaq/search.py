"""Stage 3 of the framework: architecture search over a device-aware pool.

All search methods act on the same space -- sequences of blocks drawn from a
fixed pool whose two-qubit gates respect the device coupling map -- and all of
them pay for every circuit they try through the same :class:`~.vqe.Estimator`,
so a comparison between them is a comparison of search strategy at equal cost.

Provided here:

* :func:`build_pool`         the block pool for a given coupling map;
* :func:`random_search`      the budget-matched baseline;
* :func:`nsga2`              multi-objective evolutionary search under the
  accuracy-constrained domination rule;
* :func:`reinforce`          a per-step softmax policy trained with REINFORCE,
  usable from scratch or as local refinement of an elite architecture;
* :func:`neurovqe`           the pipeline: evolutionary search then refinement;
* :func:`constrained_fitness` the accuracy-constrained scalar reward that lets a
  single learner replace that handoff.

The domination rule and the reward are the ones whose properties are proved in
the project's formal development (``RequestProject/Audit``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .circuits import Circuit, Gate, LINEAR_COUPLING
from .noise import survival_factor
from .vqe import CHEM_ACC, Estimator, VQEResult

#: hardware-cost weight applied once a circuit is feasible, and the bonus that
#: puts every feasible circuit ahead of every infeasible one
COST_WEIGHT_FEASIBLE = 1e-2
FEASIBLE_BONUS = 1.0


# --------------------------------------------------------------------------
# Block pool
# --------------------------------------------------------------------------

def build_pool(n_qubits: int = 4, coupling=None) -> list:
    """``(name, gates)`` pairs; two-qubit gates only on coupled pairs."""
    coupling = list(coupling or LINEAR_COUPLING)
    pool = []
    for kind in ("ry", "rz", "rx"):
        pool.append((f"{kind}-all", [Gate(kind, (q,)) for q in range(n_qubits)]))
    pool.append(("cx-ladder-fwd", [Gate("cx", (a, b)) for a, b in coupling]))
    pool.append(("cx-ladder-rev", [Gate("cx", (b, a)) for a, b in reversed(coupling)]))
    pool.append(("cz-ladder", [Gate("cz", (a, b)) for a, b in coupling]))
    for q in range(n_qubits):
        pool.append((f"ry-{q}", [Gate("ry", (q,))]))
    for a, b in coupling:
        pool.append((f"cx-{a}{b}", [Gate("cx", (a, b))]))
        pool.append((f"cx-{b}{a}", [Gate("cx", (b, a))]))
    return pool


def genome_to_circuit(genome, pool, n_qubits: int = 4) -> Circuit:
    gates = []
    for g in genome:
        gates += list(pool[g][1])
    return Circuit(n_qubits, gates)


def genome_names(genome, pool) -> list:
    return [pool[g][0] for g in genome]


# --------------------------------------------------------------------------
# Problem
# --------------------------------------------------------------------------

@dataclass
class SearchProblem:
    """One molecule, one device, one budget policy."""

    estimator: Estimator
    calibration: object = None          # DeviceCalibration, enables Lambda
    n_qubits: int = 4
    max_blocks: int = 6
    pool: list = None
    coupling: tuple = tuple(LINEAR_COUPLING)
    lam_weight: float = 0.0
    cost_weight: float = 1e-5
    feasible_cost_weight: float = COST_WEIGHT_FEASIBLE
    feasible_bonus: float = FEASIBLE_BONUS
    restarts: int = 3
    maxiter: int = 200
    target: float = CHEM_ACC
    stats: dict = field(default_factory=lambda: {"energy_evals": 0,
                                                 "circuit_evals": 0})

    def __post_init__(self):
        if self.pool is None:
            self.pool = build_pool(self.n_qubits, self.coupling)


def evaluate_genome(genome, prob: SearchProblem, rng) -> VQEResult:
    circ = genome_to_circuit(genome, prob.pool, prob.n_qubits)
    ev = prob.estimator.minimise(circ, rng, restarts=prob.restarts,
                                 maxiter=prob.maxiter)
    ev.genome = list(genome)
    prob.stats["energy_evals"] += ev.n_energy_evals
    prob.stats["circuit_evals"] += 1
    return ev


# --------------------------------------------------------------------------
# Objectives and rewards
# --------------------------------------------------------------------------

def objectives(ev: VQEResult, prob: SearchProblem):
    """``(energy error, hardware cost, 1 - Lambda)``, all to be minimised."""
    cost = ev.circuit.cnot_count + 0.1 * ev.circuit.depth
    lam = (survival_factor(ev.circuit, prob.calibration)
           if prob.calibration is not None else 1.0)
    return (max(ev.error, 0.0), cost, 1.0 - lam)


def scalar_fitness(ev: VQEResult, prob: SearchProblem) -> float:
    e, cost, one_minus_lam = objectives(ev, prob)
    return e + prob.cost_weight * cost + prob.lam_weight * one_minus_lam


def constrained_fitness(ev: VQEResult, prob: SearchProblem) -> float:
    """Accuracy-constrained scalar reward, minimised.

    An infeasible circuit (error above the target) scores its error; a feasible
    one scores ``-(B - w*cost - lam_weight*(1-Lambda))``, so every feasible
    circuit outranks every infeasible one and feasible circuits are then ordered
    by hardware cost.
    """
    e, cost, one_minus_lam = objectives(ev, prob)
    if e <= prob.target:
        return -(prob.feasible_bonus - prob.feasible_cost_weight * cost
                 - prob.lam_weight * one_minus_lam)
    return e


# --------------------------------------------------------------------------
# Random search
# --------------------------------------------------------------------------

def random_genome(rng, prob: SearchProblem) -> list:
    k = int(rng.integers(1, prob.max_blocks + 1))
    return [int(rng.integers(len(prob.pool))) for _ in range(k)]


def random_search(prob: SearchProblem, rng, budget: int):
    best, history = None, []
    for _ in range(budget):
        ev = evaluate_genome(random_genome(rng, prob), prob, rng)
        if best is None or scalar_fitness(ev, prob) < scalar_fitness(best, prob):
            best = ev
        history.append(best.error)
    return best, history, budget


# --------------------------------------------------------------------------
# NSGA-II under accuracy-constrained domination
# --------------------------------------------------------------------------

def dominates(a, b, target: float = 0.0) -> bool:
    """Accuracy-constrained domination (plain Pareto when ``target = 0``).

    With a positive target, a circuit that meets the accuracy target dominates
    one that does not, and two circuits that both miss it are compared on error
    alone.  Plain three-objective domination never dominates the cheap and
    inaccurate corner of the front, so the population collapses onto it.
    """
    if target > 0:
        a_ok, b_ok = a[0] <= target, b[0] <= target
        if a_ok != b_ok:
            return a_ok
        if not a_ok:
            return a[0] < b[0]
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def fast_nondominated_sort(objs, target: float = 0.0):
    fronts = [[]]
    dominated = [[] for _ in objs]
    counts = [0] * len(objs)
    for p in range(len(objs)):
        for q in range(len(objs)):
            if p == q:
                continue
            if dominates(objs[p], objs[q], target):
                dominated[p].append(q)
            elif dominates(objs[q], objs[p], target):
                counts[p] += 1
        if counts[p] == 0:
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        nxt = []
        for p in fronts[i]:
            for q in dominated[p]:
                counts[q] -= 1
                if counts[q] == 0:
                    nxt.append(q)
        i += 1
        fronts.append(nxt)
    return fronts[:-1]


def crowding_distance(objs, front):
    d = {i: 0.0 for i in front}
    for k in range(len(objs[0])):
        order = sorted(front, key=lambda i: objs[i][k])
        d[order[0]] = d[order[-1]] = float("inf")
        lo, hi = objs[order[0]][k], objs[order[-1]][k]
        if hi - lo < 1e-15:
            continue
        for j in range(1, len(order) - 1):
            d[order[j]] += (objs[order[j + 1]][k] - objs[order[j - 1]][k]) / (hi - lo)
    return d


def mutate(genome, rng, prob: SearchProblem) -> list:
    g = list(genome)
    op = int(rng.integers(3))
    if op == 0 and len(g) < prob.max_blocks:
        g.insert(int(rng.integers(len(g) + 1)), int(rng.integers(len(prob.pool))))
    elif op == 1 and len(g) > 1:
        del g[int(rng.integers(len(g)))]
    else:
        g[int(rng.integers(len(g)))] = int(rng.integers(len(prob.pool)))
    return g


def crossover(a, b, rng) -> list:
    i = int(rng.integers(len(a) + 1))
    j = int(rng.integers(len(b) + 1))
    child = list(a[:i]) + list(b[j:])
    return child if child else [0]


def nsga2(prob: SearchProblem, rng, pop_size: int = 16, generations: int = 10,
          target: float = None):
    target = prob.target if target is None else target
    pop = [random_genome(rng, prob) for _ in range(pop_size)]
    evals = [evaluate_genome(g, prob, rng) for g in pop]
    n_evaluated = len(evals)
    history = [min(e.error for e in evals)]
    for _ in range(generations):
        children = []
        while len(children) < pop_size:
            i, j = int(rng.integers(len(pop))), int(rng.integers(len(pop)))
            child = mutate(crossover(pop[i], pop[j], rng), rng, prob)
            children.append(child[:prob.max_blocks])
        child_evals = [evaluate_genome(c, prob, rng) for c in children]
        n_evaluated += len(child_evals)
        allev = evals + child_evals
        objs = [objectives(e, prob) for e in allev]
        fronts = fast_nondominated_sort(objs, target)
        newpop, newev = [], []
        for front in fronts:
            if len(newpop) + len(front) <= pop_size:
                sel = front
            else:
                d = crowding_distance(objs, front)
                sel = sorted(front, key=lambda i: -d[i])[:pop_size - len(newpop)]
            for i in sel:
                newpop.append(allev[i].genome)
                newev.append(allev[i])
            if len(newpop) >= pop_size:
                break
        pop, evals = newpop, newev
        history.append(min(min(e.error for e in evals), history[-1]))
    best = min(evals, key=lambda e: scalar_fitness(e, prob))
    pareto = fast_nondominated_sort([objectives(e, prob) for e in evals])[0]
    return best, [evals[i] for i in pareto], history, n_evaluated


# --------------------------------------------------------------------------
# REINFORCE
# --------------------------------------------------------------------------

def reinforce(prob: SearchProblem, rng, episodes: int = 100, horizon: int = None,
              lr: float = 0.5, prefix=None, entropy_bonus: float = 0.01,
              fitness=None):
    """Autoregressive per-step softmax policy over the block pool.

    ``prefix`` freezes an elite architecture at the start of every episode
    (local refinement); with ``prefix=None`` the agent builds from scratch.
    """
    fit = fitness or scalar_fitness
    horizon = horizon or prob.max_blocks
    prefix = list(prefix or [])
    npool = len(prob.pool)
    logits = np.zeros((horizon, npool))
    baseline = None
    best, history = None, []
    for _ in range(episodes):
        acts, genome = [], list(prefix)
        for t in range(horizon):
            p = np.exp(logits[t] - logits[t].max())
            p /= p.sum()
            a = int(rng.choice(npool, p=p))
            acts.append((t, a, p))
            genome.append(a)
        ev = evaluate_genome(genome, prob, rng)
        reward = -fit(ev, prob)
        baseline = reward if baseline is None else 0.9 * baseline + 0.1 * reward
        advantage = reward - baseline
        for (t, a, p) in acts:
            grad = -p.copy()
            grad[a] += 1.0
            logits[t] += lr * (advantage * grad
                               - entropy_bonus * p * np.log(p + 1e-12))
        if best is None or fit(ev, prob) < fit(best, prob):
            best = ev
        history.append(best.error)
    return best, history, episodes


def neurovqe(prob: SearchProblem, rng, pop_size: int = 12, generations: int = 6,
             episodes: int = 40, n_elites: int = 2):
    """Evolutionary global search followed by learned local refinement."""
    best, pareto, history, n_ev = nsga2(prob, rng, pop_size, generations)
    elites = sorted(pareto, key=lambda e: scalar_fitness(e, prob))[:n_elites]
    per = max(episodes // max(len(elites), 1), 1)
    for el in elites:
        keep = el.genome[:max(prob.max_blocks - 2, 1)]
        refined, h, used = reinforce(prob, rng, episodes=per, horizon=2,
                                     prefix=keep)
        n_ev += used
        history += [min(x, history[-1]) for x in h]
        if scalar_fitness(refined, prob) < scalar_fitness(best, prob):
            best = refined
    return best, pareto, history, n_ev
