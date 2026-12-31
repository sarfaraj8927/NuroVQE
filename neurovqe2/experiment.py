"""Run the leakage-controlled NeuroVQE 2.0 H2 benchmark.

Example:
    python -m neurovqe2.experiment --quick
    python -m neurovqe2.experiment --tag full \
        --train-epochs 8 --train-episodes 2 \
        --search-candidates 16 --test-seeds 5
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .features import (
    Standardizer,
    block_feature_matrix,
    hamiltonian_features,
    state_features,
)
from .policy import NeuralBlockPolicy
from .runner import (
    build_pool,
    make_hamiltonian_cache,
    policy_search,
    random_search,
    train_policy,
    evaluate_hea,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(__file__).resolve().parent / "results"

# Pre-registered H2 split.  Validation bonds are reserved for hyperparameter
# selection; the first reference study uses fixed hyperparameters.
TRAIN_BONDS = [0.5, 0.9, 1.3, 1.7, 2.1, 2.5, 2.9]
VALIDATION_BONDS = [0.7, 1.5, 2.3, 2.7]
TEST_BONDS = [0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.8, 2.0, 2.2, 2.6, 2.8, 3.0]


def parse_args():
    p = argparse.ArgumentParser(description="NeuroVQE 2.0 H2 benchmark")
    p.add_argument("--tag", default="h2_reference")
    p.add_argument("--quick", action="store_true",
                   help="Very small smoke-test configuration")
    p.add_argument("--seed", type=int, default=20261231)
    p.add_argument("--max-blocks", type=int, default=6)
    p.add_argument("--hidden", type=int, default=24)
    p.add_argument("--learning-rate", type=float, default=0.02)
    p.add_argument("--cost-weight", type=float, default=1e-3)
    p.add_argument("--train-epochs", type=int, default=6)
    p.add_argument("--train-episodes", type=int, default=2)
    p.add_argument("--train-restarts", type=int, default=1)
    p.add_argument("--train-maxiter", type=int, default=60)
    p.add_argument("--search-candidates", type=int, default=12)
    p.add_argument("--top-k", type=int, default=3,
                   help="Number of cheaply ranked candidates given full refinement")
    p.add_argument("--search-restarts", type=int, default=1)
    p.add_argument("--search-maxiter", type=int, default=80)
    p.add_argument("--final-restarts", type=int, default=20)
    p.add_argument("--final-maxiter", type=int, default=300)
    p.add_argument("--test-seeds", type=int, default=3)
    p.add_argument("--train-bonds", default=",".join(map(str, TRAIN_BONDS)))
    p.add_argument("--test-bonds", default=",".join(map(str, TEST_BONDS)))
    p.add_argument("--no-budget-hea", action="store_true",
                   help="Skip the energy-budget-matched HEA arm")
    args = p.parse_args()

    if args.quick:
        args.tag = "smoke"
        args.train_epochs = 1
        args.train_episodes = 1
        args.train_bonds = [0.9, 1.5]
        args.test_bonds = [0.7, 2.0]
        args.search_candidates = 3
        args.top_k = 1
        args.test_seeds = 1
        args.train_maxiter = 20
        args.search_maxiter = 20
        args.final_restarts = 1
        args.final_maxiter = 20
    else:
        args.train_bonds = [float(x) for x in args.train_bonds.split(",") if x]
        args.test_bonds = [float(x) for x in args.test_bonds.split(",") if x]
    return args


def select_geometries(geoms, bonds):
    by_r = {round(float(g["bond_length"]), 2): g for g in geoms}
    missing = [r for r in bonds if round(r, 2) not in by_r]
    if missing:
        raise ValueError(f"Missing bond lengths: {missing}")
    return [by_r[round(r, 2)] for r in bonds]


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    phat = k / n
    denom = 1 + z * z / n
    centre = (phat + z * z / (2 * n)) / denom
    half = z * np.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def row_from_best(method: str, bond: float, seed: int, best: dict,
                  total_cost: int | None = None) -> dict:
    return {
        "method": method,
        "bond_length": bond,
        "seed": seed,
        "success": best["success"],
        "error_Ha": best["error_Ha"],
        "energy_Ha": best["energy"],
        "cnots": best["cnots"],
        "depth": best["depth"],
        "n_params": best["n_params"],
        "best_candidate_energy_evals": best["energy_evals"],
        "total_workflow_energy_evals": (
            total_cost if total_cost is not None
            else best.get("total_search_energy_evals", best["energy_evals"])),
        "wall_time_sec": best.get("wall_time_sec"),
        "genome": best.get("genome"),
    }


def summarise(rows: list[dict]) -> list[dict]:
    out = []
    for method in sorted({r["method"] for r in rows}):
        sub = [r for r in rows if r["method"] == method]
        n = len(sub)
        k = sum(bool(r["success"]) for r in sub)
        lo, hi = wilson_interval(k, n)
        out.append({
            "method": method,
            "runs": n,
            "successes": k,
            "success_rate": k / n if n else None,
            "success_ci95": [lo, hi],
            "median_error_Ha": float(np.median([r["error_Ha"] for r in sub])),
            "median_cnots": float(np.median([r["cnots"] for r in sub])),
            "median_depth": float(np.median([r["depth"] for r in sub])),
            "median_params": float(np.median([r["n_params"] for r in sub])),
            "median_total_energy_evals": float(np.median(
                [r["total_workflow_energy_evals"] for r in sub])),
        })
    return out


def paired_comparison(rows: list[dict], method_a: str, method_b: str) -> dict:
    index = {(r["bond_length"], r["seed"]): r for r in rows
              if r["method"] == method_a}
    pairs = []
    for r in rows:
        if r["method"] != method_b:
            continue
        a = index.get((r["bond_length"], r["seed"]))
        if a is None:
            continue
        pairs.append((a, r))

    energy_wins = sum(a["energy_Ha"] < b["energy_Ha"] for a, b in pairs)
    success_wins = sum(a["success"] and not b["success"] for a, b in pairs)
    success_losses = sum(b["success"] and not a["success"] for a, b in pairs)
    cheaper = sum(a["total_workflow_energy_evals"] <
                  b["total_workflow_energy_evals"] for a, b in pairs)
    return {
        "comparison": f"{method_a} vs {method_b}",
        "pairs": len(pairs),
        "energy_wins_a": int(energy_wins),
        "success_only_wins_a": int(success_wins),
        "success_only_losses_a": int(success_losses),
        "cheaper_a": int(cheaper),
        "median_cost_a": float(np.median(
            [a["total_workflow_energy_evals"] for a, _ in pairs])) if pairs else None,
        "median_cost_b": float(np.median(
            [b["total_workflow_energy_evals"] for _, b in pairs])) if pairs else None,
    }


def write_markdown(path: Path, payload: dict) -> None:
    cfg = payload["config"]
    lines = [
        "# NeuroVQE 2.0 — leakage-controlled H2 reference run",
        "",
        "## Protocol",
        "",
        f"- Tag: `{cfg['tag']}`",
        f"- Training bonds: {cfg['train_bonds']}",
        f"- Reserved validation bonds: {VALIDATION_BONDS}",
        f"- Test bonds: {cfg['test_bonds']}",
        f"- Search candidates per geometry/seed: {cfg['search_candidates']}",
        f"- Candidates fully refined after cheap ranking: top {cfg['top_k']}",
        f"- Test seeds: {cfg['test_seeds']}",
        f"- Inner restarts during candidate search: {cfg['search_restarts']}; "
        f"candidate max iterations: {cfg['search_maxiter']}",
        f"- Selected architectures are finally refined with "
        f"{cfg['final_restarts']} restarts and {cfg['final_maxiter']} max iterations; "
        "this refinement is included in total cost.",
        "- FCI energy is used only for final success/error reporting; it is "
        "not an input to the policy or training reward.",
        "- Training reward uses the classically available Hartree-Fock energy "
        "and a structural hardware-cost term.",
        "",
        "## Training history",
        "",
        "| epoch | episodes | mean reward | mean gain (Ha) | mean error (Ha) | successes | mean CNOT | energy evals |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for h in payload["training_history"]:
        lines.append(
            f"| {h['epoch']} | {h['episodes']} | {h['mean_reward']:.5f} | "
            f"{h['mean_energy_gain_Ha']:.5f} | {h['mean_error_Ha']:.2e} | "
            f"{h['successes']}/{h['episodes']} | {h['mean_cnots']:.2f} | "
            f"{h['total_energy_evals']:,} |")

    lines += [
        "",
        "## Test summary",
        "",
        "| method | runs | success | 95% CI | median error (Ha) | median CNOT | median depth | median params | median total energy evals |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for s in payload["summary"]:
        lo, hi = s["success_ci95"]
        lines.append(
            f"| `{s['method']}` | {s['runs']} | {s['successes']}/{s['runs']} "
            f"({s['success_rate']:.1%}) | [{lo:.1%}, {hi:.1%}] | "
            f"{s['median_error_Ha']:.2e} | {s['median_cnots']:.1f} | "
            f"{s['median_depth']:.1f} | {s['median_params']:.1f} | "
            f"{s['median_total_energy_evals']:,.0f} |")

    lines += ["", "## Paired comparisons", ""]
    for c in payload["paired_comparisons"]:
        cost_a = "n/a" if c["median_cost_a"] is None else f"{c['median_cost_a']:,.0f}"
        cost_b = "n/a" if c["median_cost_b"] is None else f"{c['median_cost_b']:,.0f}"
        lines += [
            f"### {c['comparison']}",
            "",
            f"- Paired runs: {c['pairs']}",
            f"- Lower energy in A: {c['energy_wins_a']}/{c['pairs']}",
            f"- Success only in A: {c['success_only_wins_a']}; "
            f"success only in B: {c['success_only_losses_a']}",
            f"- Cheaper in total energy evaluations: {c['cheaper_a']}/{c['pairs']}",
            f"- Median cost A/B: {cost_a} / {cost_b}",
            "",
        ]

    lines += [
        "## Interpretation guardrails",
        "",
        "This is still a 4-qubit H2/STO-3G study.  It can validate the "
        "protocol and implementation, but it cannot establish scaling, "
        "barren-plateau behaviour, real-device performance, or superiority "
        "over compact UCCSD/ADAPT-VQE.  Those require the LiH/BeH2 and "
        "shot/noise/mitigation stages.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    args = parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)

    # Imported here so --help works without the generated data path being used.
    from neurovqe.core import load_h2

    all_geoms = load_h2()
    train_geoms = select_geometries(all_geoms, args.train_bonds)
    test_geoms = select_geometries(all_geoms, args.test_bonds)
    h_cache = make_hamiltonian_cache(all_geoms)

    ham_rows = [hamiltonian_features(g) for g in train_geoms]
    standardizer = Standardizer.fit(ham_rows)
    pool = build_pool(4)
    action_matrix = block_feature_matrix(pool)

    dummy_ham = standardizer.transform(np.zeros_like(standardizer.mean))
    state_dim = len(state_features(dummy_ham, [], pool, args.max_blocks))
    action_dim = action_matrix.shape[1]
    policy = NeuralBlockPolicy(
        state_dim=state_dim, action_dim=action_dim,
        hidden=args.hidden, seed=args.seed)

    config = vars(args).copy()
    config["train_bonds"] = args.train_bonds
    config["test_bonds"] = args.test_bonds

    rng = np.random.default_rng(args.seed)
    history = train_policy(
        policy, train_geoms, h_cache, standardizer, pool,
        action_matrix, config, rng)

    rows = []
    for geom_idx, geom in enumerate(test_geoms):
        bond = float(geom["bond_length"])
        H = h_cache[bond]
        ham_vec = standardizer.transform(hamiltonian_features(geom))

        for seed in range(args.test_seeds):
            run_seed = 30000 + geom_idx * 1000 + seed
            neuro_best, _ = policy_search(
                policy, geom, H, ham_vec, pool, action_matrix,
                config, seed=run_seed,
                final_restarts=args.final_restarts,
                final_maxiter=args.final_maxiter)
            rows.append(row_from_best(
                "neurovqe2", bond, seed, neuro_best))

            random_best, _ = random_search(
                geom, H, pool, config, seed=run_seed,
                final_restarts=args.final_restarts,
                final_maxiter=args.final_maxiter)
            rows.append(row_from_best(
                "random", bond, seed, random_best))

            hea_full = evaluate_hea(
                geom, H, seed=50000 + geom_idx * 1000 + seed,
                maxiter=args.final_maxiter,
                min_restarts=args.final_restarts)
            rows.append(row_from_best("hea-full", bond, seed, hea_full))

            if not args.no_budget_hea:
                budget = int(neuro_best["total_search_energy_evals"])
                hea_budget = evaluate_hea(
                    geom, H, seed=51000 + geom_idx * 1000 + seed,
                    maxiter=args.final_maxiter,
                    energy_budget=budget)
                rows.append(row_from_best(
                    "hea-budget-matched", bond, seed, hea_budget,
                    total_cost=hea_budget["energy_evals"]))

    summary = summarise(rows)
    comparisons = [
        paired_comparison(rows, "neurovqe2", "random"),
        paired_comparison(rows, "neurovqe2", "hea-budget-matched"),
    ]

    payload = {
        "config": config,
        "split": {
            "train": args.train_bonds,
            "validation_reserved": VALIDATION_BONDS,
            "test": args.test_bonds,
        },
        "training_history": history,
        "summary": summary,
        "paired_comparisons": comparisons,
        "runs": rows,
    }

    out_json = RESULTS / f"{args.tag}.json"
    out_md = RESULTS / f"{args.tag}_report.md"
    out_json.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    write_markdown(out_md, payload)
    print(f"Wrote {out_json}")
    print(f"Wrote {out_md}")
    for s in summary:
        print(f"{s['method']:22s} {s['successes']}/{s['runs']} "
              f"median error {s['median_error_Ha']:.2e} Ha, "
              f"cost {s['median_total_energy_evals']:.0f}")


if __name__ == "__main__":
    main()
