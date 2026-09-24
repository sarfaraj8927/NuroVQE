"""Search algorithms: VQE inner optimisation, random search, NSGA-II, and a
REINFORCE agent for local refinement.

All search methods act on the *same* space of circuits -- sequences drawn from
a fixed, device-aware block pool -- so that a comparison between them is a
comparison of search strategy only.  A genome is flattened to elementary gates
for simulation and for all cost accounting (CNOT count, depth, survival
factor), so no method can hide gates inside a block.

The reduced-scale RL agent is an autoregressive per-step softmax policy over
the block pool trained with REINFORCE and a moving-average baseline.  It plays
the role of the PPO/graph-attention agent of the full proposal; what the
experiments test is the pipeline claim (evolutionary global search + learned
local refinement, at equal budget), not a particular network architecture.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

from .core import (Circuit, Gate, energy, energy_noisy,
                   parameter_shift_gradient, survival_factor)

CHEM_ACC = 1.6e-3  # Hartree, ~1 kcal/mol
LINEAR_COUPLING = [(0, 1), (1, 2), (2, 3)]


# --------------------------------------------------------------------------
# Block pool
# --------------------------------------------------------------------------

def build_pool(n_qubits: int = 4, coupling=None) -> list:
    """(name, gates) pairs.  Only nearest-neighbour two-qubit gates appear."""
    coupling = coupling or LINEAR_COUPLING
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
        gates += [Gate(x.kind, x.qubits) for x in pool[g][1]]
    return Circuit(n_qubits, gates)


def genome_names(genome, pool) -> list:
    return [pool[g][0] for g in genome]


# --------------------------------------------------------------------------
# Inner (parameter) optimisation
# --------------------------------------------------------------------------

@dataclass
class Evaluation:
    circuit: Circuit
    params: np.ndarray
    energy: float
    error: float
    n_energy_evals: int
    genome: list = field(default_factory=list)


def optimise(circ: Circuit, ham, e_ref: float, init, rng,
             restarts: int = 3, maxiter: int = 200,
             warm_start=None) -> Evaluation:
    """L-BFGS-B on the exact energy with exact parameter-shift gradients.

    `warm_start`, when given, replaces the all-zero initialisation of the first
    restart by a supplied parameter vector (typically the solution at the
    neighbouring geometry).  This is the continuation strategy measured in
    `exp10_amortised.py`.
    """
    n = circ.n_params
    counter = {"n": 0}

    def f(p):
        counter["n"] += 1
        return energy(circ, p, ham, init)

    if n == 0:
        e = f(np.zeros(0))
        return Evaluation(circ, np.zeros(0), e, e - e_ref, counter["n"])

    x_warm = None
    if warm_start is not None and len(np.asarray(warm_start)) == n:
        x_warm = np.asarray(warm_start, dtype=float)

    best = None
    for r in range(restarts):
        if r == 0:
            x0 = x_warm if x_warm is not None else np.zeros(n)
        else:
            x0 = rng.uniform(-np.pi, np.pi, n)
        res = minimize(f, x0, jac=lambda p: parameter_shift_gradient(f, p),
                       method="L-BFGS-B", options={"maxiter": maxiter})
        if best is None or res.fun < best.fun:
            best = res
    return Evaluation(circ, best.x, float(best.fun), float(best.fun - e_ref),
                      counter["n"])


# --------------------------------------------------------------------------
# Problem definition and objectives
# --------------------------------------------------------------------------

@dataclass
class Problem:
    ham: object
    e_ref: float
    init: object
    n_qubits: int = 4
    max_blocks: int = 6
    pool: list = None
    noise: object = None        # NoiseModel; enables the Lambda objective
    lam_weight: float = 0.0
    cost_weight: float = 1e-5
    feasible_cost_weight: float = None   # w in constrained_fitness (default below)
    feasible_bonus: float = None         # B in constrained_fitness (default below)
    restarts: int = 3
    target: float = CHEM_ACC
    keep_archive: bool = False  # retain every feasible circuit already paid for
    archive: list = field(default_factory=list)
    stats: dict = field(default_factory=lambda: {"energy_evals": 0,
                                                 "circuit_evals": 0})

    def __post_init__(self):
        if self.pool is None:
            self.pool = build_pool(self.n_qubits)


def evaluate_genome(genome, prob: Problem, rng) -> Evaluation:
    circ = genome_to_circuit(genome, prob.pool, prob.n_qubits)
    ev = optimise(circ, prob.ham, prob.e_ref, prob.init, rng,
                  restarts=prob.restarts)
    ev.genome = list(genome)
    prob.stats["energy_evals"] += ev.n_energy_evals
    prob.stats["circuit_evals"] += 1
    if prob.keep_archive and ev.error <= prob.target:
        prob.archive.append(ev)
    return ev


def objectives(ev: Evaluation, prob: Problem):
    """(energy error, hardware cost, 1 - Lambda), all minimised."""
    cost = ev.circuit.cnot_count + 0.1 * ev.circuit.depth
    lam = survival_factor(ev.circuit, prob.noise) if prob.noise is not None else 1.0
    return (max(ev.error, 0.0), cost, 1.0 - lam)


def scalar_fitness(ev: Evaluation, prob: Problem) -> float:
    e, cost, one_minus_lam = objectives(ev, prob)
    return e + prob.cost_weight * cost + prob.lam_weight * one_minus_lam


# Hardware-cost weight applied once a circuit is feasible, and the feasibility
# bonus.  Only their ratio matters; the bonus has to exceed the largest cost
# term so that every feasible circuit outranks every infeasible one.
COST_WEIGHT_FEASIBLE = 1e-2
FEASIBLE_BONUS = 1.0


def constrained_fitness(ev: Evaluation, prob: Problem) -> float:
    """Accuracy-constrained scalarisation, minimised.

    An infeasible circuit (error above the target) is scored by its error alone;
    a feasible one is scored by -(B - w*cost - lam_weight*(1-Lambda)), so it
    always outranks every infeasible circuit and feasible circuits are then
    ranked by hardware cost.  This is the single-learner replacement for the
    NSGA-II -> RL handoff: it gives one agent the cost pressure that previously
    only the evolutionary stage supplied.  The three facts about this reward are
    machine-checked in RequestProject/Audit/Redesign.lean, and the induced
    preference is the strict partial order of ExperimentProtocol.lean.
    """
    e, cost, one_minus_lam = objectives(ev, prob)
    w = COST_WEIGHT_FEASIBLE if prob.feasible_cost_weight is None \
        else prob.feasible_cost_weight
    B = FEASIBLE_BONUS if prob.feasible_bonus is None else prob.feasible_bonus
    if e <= prob.target:
        return -(B - w * cost - prob.lam_weight * one_minus_lam)
    return e


# --------------------------------------------------------------------------
# Baseline: random search over genomes (same space, same budget)
# --------------------------------------------------------------------------

def random_genome(rng, prob: Problem) -> list:
    k = int(rng.integers(1, prob.max_blocks + 1))
    return [int(rng.integers(len(prob.pool))) for _ in range(k)]


def random_search(prob: Problem, rng, budget: int):
    best, history = None, []
    for _ in range(budget):
        ev = evaluate_genome(random_genome(rng, prob), prob, rng)
        if best is None or scalar_fitness(ev, prob) < scalar_fitness(best, prob):
            best = ev
        history.append(best.error)
    return best, history


# --------------------------------------------------------------------------
# NSGA-II
# --------------------------------------------------------------------------

def _dominates(a, b, target: float = 0.0) -> bool:
    """Accuracy-constrained domination.

    With target = 0 this is ordinary Pareto domination.  With target > 0
    (chemical accuracy) a circuit that meets the accuracy target dominates one
    that does not, and two circuits that both miss it are compared on error
    alone.  Plain three-objective domination is measurably unstable here: the
    cheap-but-inaccurate corner of the front is never dominated and the
    population collapses onto it (see experiments/results/exp2_search.json).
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
    S = [[] for _ in objs]
    n = [0] * len(objs)
    for p in range(len(objs)):
        for q in range(len(objs)):
            if p == q:
                continue
            if _dominates(objs[p], objs[q], target):
                S[p].append(q)
            elif _dominates(objs[q], objs[p], target):
                n[p] += 1
        if n[p] == 0:
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        nxt = []
        for p in fronts[i]:
            for q in S[p]:
                n[q] -= 1
                if n[q] == 0:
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


def mutate(genome, rng, prob: Problem) -> list:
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


def nsga2(prob: Problem, rng, pop_size: int = 16, generations: int = 10,
          seeds: list = None):
    pop = [random_genome(rng, prob) for _ in range(pop_size)]
    if seeds:
        pop[:len(seeds)] = [list(s) for s in seeds[:pop_size]]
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
        fronts = fast_nondominated_sort(objs, prob.target)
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
    pareto_idx = fast_nondominated_sort([objectives(e, prob) for e in evals])[0]

    return best, [evals[i] for i in pareto_idx], history, n_evaluated


# --------------------------------------------------------------------------
# REINFORCE
# --------------------------------------------------------------------------

def reinforce(prob: Problem, rng, episodes: int = 100, horizon: int = None,
              lr: float = 0.5, prefix: list = None, entropy_bonus: float = 0.01,
              fitness=None):
    """Autoregressive per-step softmax policy over the block pool.

    `prefix` freezes an elite architecture at the start of every episode (this
    is the local-refinement mode); with prefix=None the agent builds circuits
    from scratch (the RL-only ablation).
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
        adv = reward - baseline
        for (t, a, p) in acts:
            grad = -p.copy()
            grad[a] += 1.0
            logits[t] += lr * (adv * grad - entropy_bonus * p * np.log(p + 1e-12))
        if best is None or fit(ev, prob) < fit(best, prob):
            best = ev
        history.append(best.error)
    return best, history, episodes


def neurovqe(prob: Problem, rng, pop_size: int = 12, generations: int = 6,
             episodes: int = 40, n_elites: int = 2):
    """Full pipeline: NSGA-II global search, then RL refinement of elites."""
    best, pareto, hist, n_ev = nsga2(prob, rng, pop_size, generations)
    elites = sorted(pareto, key=lambda e: scalar_fitness(e, prob))[:n_elites]
    per = max(episodes // max(len(elites), 1), 1)
    for el in elites:
        keep = el.genome[:max(prob.max_blocks - 2, 1)]
        ref, h, used = reinforce(prob, rng, episodes=per, horizon=2, prefix=keep)
        n_ev += used
        hist += [min(x, hist[-1]) for x in h]
        if scalar_fitness(ref, prob) < scalar_fitness(best, prob):
            best = ref
    return best, pareto, hist, n_ev
