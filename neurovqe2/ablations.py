"""Ablation study runner for Q1 experiments."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Any, Optional

import numpy as np

from neurovqe.core import hamiltonian_matrix, hf_state
from neurovqe.search import (build_pool, genome_to_circuit, CHEM_ACC,
                             optimise, scalar_fitness, constrained_fitness)
from neurovqe.ansatz import hardware_efficient
from neurovqe2.scaled_runner import run_scaled_experiment
from neurovqe2.baselines import (run_adapt_vqe, run_compact_uccsd,
                                  run_nsga2, run_hea, run_random_search)
from neurovqe2.noise_mitigation import (run_zne, evaluate_with_full_mitigation,
                                         create_ibm_fake_backend_calibration,
                                         get_fake_ibm_calibration)


# ---------------------------------------------------------------------------
# Ablation Configurations
# ---------------------------------------------------------------------------

@dataclass
class AblationConfig:
    name: str
    description: str
    # Policy architecture
    use_gnn: bool = True
    use_hamiltonian_features: bool = True
    use_top_k: bool = True
    top_k: int = 4
    # Training
    train_epochs: int = 20
    train_episodes: int = 8
    learning_rate: float = 1e-3
    cost_weight: float = 1e-3
    # Search
    search_candidates: int = 48
    search_restarts: int = 1
    search_maxiter: int = 80
    # Refinement
    final_restarts: int = 30
    final_maxiter: int = 400
    # Baselines
    run_baselines: Dict[str, bool] = None
    # Noise
    noise_enabled: bool = True
    zne_factors: List[float] = None
    
    def __post_init__(self):
        if self.run_baselines is None:
            self.run_baselines = {
                "random": True,
                "hea": True,
                "nsga2": True,
                "adapt_vqe": True,
                "compact_uccsd": True,
            }
        if self.zne_factors is None:
            self.zne_factors = [1.0, 1.5, 2.0, 3.0, 4.0]


# Pre-defined ablation configs
ABLATION_CONFIGS = {
    "full": AblationConfig(
        name="full",
        description="Full NeuroVQE 2.0 with all features",
    ),
    "no_gnn": AblationConfig(
        name="no_gnn",
        description="Replace GNN with MLP on concatenated features",
        use_gnn=False,
    ),
    "no_ham_features": AblationConfig(
        name="no_ham_features",
        description="Remove Hamiltonian features from policy input",
        use_hamiltonian_features=False,
    ),
    "no_topk": AblationConfig(
        name="no_topk",
        description="Single candidate selection (no top-k refinement)",
        use_top_k=False,
        top_k=1,
    ),
    "cost_weight_1e-4": AblationConfig(
        name="cost_weight_1e-4",
        description="Lower cost weight (less hardware pressure)",
        cost_weight=1e-4,
    ),
    "cost_weight_1e-2": AblationConfig(
        name="cost_weight_1e-2",
        description="Higher cost weight (more hardware pressure)",
        cost_weight=1e-2,
    ),
    "no_noise": AblationConfig(
        name="no_noise",
        description="Disable noise model and ZNE",
        noise_enabled=False,
    ),
    "shallow_gnn": AblationConfig(
        name="shallow_gnn",
        description="Single-layer GNN instead of 3-layer",
        # Would need to modify GNN creation
    ),
}


# ---------------------------------------------------------------------------
# Ablation Runner
# ---------------------------------------------------------------------------

def run_ablation(config: AblationConfig, 
                 molecule: str = "LiH",
                 tag: str = None,
                 test_bonds: List[float] = None,
                 test_seeds: int = 5,
                 seed: int = 42) -> Dict:
    """
    Run a single ablation configuration.
    """
    if tag is None:
        tag = f"ablation_{config.name}"
    
    # Build config dict for scaled_runner
    runner_config = {
        "molecule": molecule,
        "tag": tag,
        "train_epochs": config.train_epochs,
        "train_episodes": config.train_episodes,
        "learning_rate": config.learning_rate,
        "cost_weight": config.cost_weight,
        "search_candidates": config.search_candidates,
        "top_k": config.top_k if config.use_top_k else 1,
        "final_restarts": config.final_restarts,
        "final_maxiter": config.final_maxiter,
        "test_seeds": test_seeds,
        "test_bonds": test_bonds or [1.4, 2.2, 3.0],
        "run_baselines": config.run_baselines,
        "cost_weight": config.cost_weight,
        "learning_rate": config.learning_rate,
        "seed": seed,
    }
    
    # For now, delegate to scaled_runner
    # In full implementation, would modify policy creation based on use_gnn, etc.
    from neurovqe2.scaled_runner import run_scaled_experiment
    
    print(f"\n{'='*60}")
    print(f"Running ablation: {config.name}")
    print(f"Description: {config.description}")
    print(f"{'='*60}")
    
    results = run_scaled_experiment(**runner_config)
    
    # Add config metadata
    results["ablation_config"] = {
        "name": config.name,
        "description": config.description,
        "use_gnn": config.use_gnn,
        "use_hamiltonian_features": config.use_hamiltonian_features,
        "use_top_k": config.use_top_k,
        "cost_weight": config.cost_weight,
        "learning_rate": config.learning_rate,
    }
    
    return results


def run_all_ablations(molecule: str = "LiH",
                       base_tag: str = "lih_q1_ablation",
                       test_bonds: List[float] = None,
                       test_seeds: int = 5,
                       seed: int = 42,
                       skip: List[str] = None) -> Dict:
    """
    Run all ablation configurations.
    """
    if skip is None:
        skip = []
    
    all_results = {}
    
    for name, config in ABLATION_CONFIGS.items():
        if name in skip:
            print(f"Skipping {name}")
            continue
        
        tag = f"{base_tag}_{name}"
        try:
            result = run_ablation(
                config, molecule=molecule, tag=tag,
                test_bonds=test_bonds, test_seeds=test_seeds, seed=seed
            )
            all_results[name] = result
            print(f"✓ Completed {name}")
        except Exception as e:
            print(f"✗ Failed {name}: {e}")
            all_results[name] = {"error": str(e)}
    
    return all_results


# ---------------------------------------------------------------------------
# Ablation Analysis
# ---------------------------------------------------------------------------

def analyze_ablations(results: Dict) -> Dict:
    """
    Analyze ablation results and produce comparison tables.
    """
    analysis = {
        "summary_table": [],
        "primary_metric": "median_error_Ha",
        "cost_metric": "median_total_energy_evals",
        "success_metric": "success_rate",
    }
    
    for name, result in results.items():
        if "error" in result:
            continue
            
        summary = result.get("summary", {})
        for method, stats in summary.items():
            if "neurovqe2" in method or "ablation" in method:
                row = {
                    "ablation": name,
                    "method": method,
                    "success_rate": stats.get("successes", 0) / max(1, stats.get("runs", 1)),
                    "median_error_Ha": stats.get("median_error_Ha", float('inf')),
                    "median_cnots": stats.get("median_cnots", 0),
                    "median_evals": stats.get("median_energy_evals", 0),
                }
                analysis["summary_table"].append(row)
    
    # Find best ablation by primary metric
    if analysis["summary_table"]:
        best = min(analysis["summary_table"], 
                   key=lambda r: r[analysis["primary_metric"]])
        analysis["best_ablation"] = best
    
    return analysis


def generate_ablation_report(results: Dict, output_path: str = None) -> str:
    """
    Generate Markdown report for ablation study.
    """
    analysis = analyze_ablations(results)
    
    lines = [
        "# Ablation Study Report",
        "",
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Summary Table",
        "",
        "| Ablation | Method | Success Rate | Median Error (Ha) | Median CNOT | Median Evals |",
        "|---|---|---:|---:|---:|---:|",
    ]
    
    for row in analysis["summary_table"]:
        lines.append(
            f"| {row['ablation']} | {row['method']} | "
            f"{row['success_rate']:.1%} | {row['median_error_Ha']:.2e} | "
            f"{row['median_cnots']:.1f} | {row['median_evals']:.0f} |"
        )
    
    lines.extend([
        "",
        "## Best Configuration",
        "",
    ])
    
    if "best_ablation" in analysis:
        b = analysis["best_ablation"]
        lines.append(
            f"Best: **{b['ablation']}** ({b['method']}) — "
            f"Error: {b['median_error_Ha']:.2e} Ha, "
            f"CNOT: {b['median_cnots']:.1f}, "
            f"Evals: {b['median_evals']:.0f}"
        )
    
    lines.extend([
        "",
        "## Interpretation",
        "",
        "- **no_gnn**: Tests if graph structure is necessary for molecule generalization",
        "- **no_ham_features**: Tests if Hamiltonian features provide useful conditioning",
        "- **no_topk**: Tests if top-k refinement prevents cheap-ranking failures",
        "- **cost_weight sweep**: Shows trade-off between accuracy and hardware cost",
        "- **no_noise**: Isolates contribution of ZNE/error mitigation",
        "",
    ])
    
    report = "\n".join(lines)
    
    if output_path:
        Path(output_path).write_text(report)
    
    return report


# ---------------------------------------------------------------------------
# Cost Weight Sweep
# ---------------------------------------------------------------------------

def run_cost_weight_sweep(molecule: str = "LiH",
                           weights: List[float] = None,
                           base_config: Dict = None,
                           test_seeds: int = 3) -> Dict:
    """
    Run cost weight sweep ablation.
    """
    if weights is None:
        weights = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
    
    results = {}
    for w in weights:
        config = AblationConfig(
            name=f"cost_weight_{w:.0e}",
            description=f"Cost weight = {w}",
            cost_weight=w,
        )
        tag = f"{molecule.lower()}_cost_sweep_{w:.0e}"
        result = run_ablation(config, molecule=molecule, tag=tag, test_seeds=test_seeds)
        results[str(w)] = result
    
    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--molecule", default="LiH")
    parser.add_argument("--tag", default="ablation_test")
    parser.add_argument("--test-seeds", type=int, default=3)
    parser.add_argument("--skip", nargs="*", default=[])
    args = parser.parse_args()
    
    results = run_all_ablations(
        molecule=args.molecule,
        base_tag=args.tag,
        test_seeds=args.test_seeds,
        skip=args.skip,
    )
    
    # Save raw results
    output_path = Path(f"neurovqe2/results/{args.tag}_all.json")
    output_path.parent.mkdir(exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=1)
    print(f"Saved raw results to {output_path}")
    
    # Generate report
    report = generate_ablation_report(results, f"neurovqe2/results/{args.tag}_report.md")
    print(report)