#!/usr/bin/env python3
"""
Generate publication-ready LaTeX tables for PRX Quantum submission.
Reads neurovqe2/results/lih_q1_v1.json and outputs .tex tables.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Any

METHOD_LABELS = {
    'neurovqe2_gnn': r'NeuroVQE 2.0',
    'neurovqe2_gnn_zne': r'NeuroVQE 2.0 + ZNE',
    'random': 'Random Search',
    'hea': 'HEA (2-layer)',
    'hea_full': 'HEA (full restart)',
    'nsga2': 'NSGA-II',
    'adapt_vqe': 'ADAPT-VQE',
    'compact_uccsd': 'Compact UCCSD',
}

METHOD_ORDER = [
    'neurovqe2_gnn',
    'neurovqe2_gnn_zne',
    'random',
    'hea',
    'nsga2',
    'adapt_vqe',
    'compact_uccsd',
]


def load_results(json_path: str) -> dict:
    with open(json_path) as f:
        return json.load(f)


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z*z/n
    centre = (p + z*z/(2*n)) / denom
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def format_sci(val: float, precision: int = 2) -> str:
    """Format as scientific notation with \times 10^{}."""
    if val == 0:
        return "0"
    exp = int(math.floor(math.log10(abs(val))))
    mantissa = val / (10 ** exp)
    return f"{mantissa:.{precision}f} \\times 10^{{{exp}}}"


def generate_table1_primary(data: dict) -> str:
    """Table 1: Primary results on held-out geometries."""
    runs = data.get('runs', [])
    summary = data.get('summary', {})
    
    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Primary results on held-out LiH geometries (1.4, 2.2, 3.0 Å). "
                 r"Success rate with Wilson 95\% CI; median absolute energy error, CNOT count, "
                 r"and total energy evaluations across 3 test geometries $\times$ 10 seeds. "
                 r"Chemical accuracy = 1.6 mHa.}")
    lines.append(r"\label{tab:primary}")
    lines.append(r"\begin{tabular}{@{}lccccc@{}}")
    lines.append(r"\toprule")
    lines.append(r"Method & Success Rate & Median Error (Ha) & Median CNOT & Median Evals & Wall Time (s) \\")
    lines.append(r"\midrule")
    
    for method in METHOD_ORDER:
        if method not in summary:
            continue
        stats = summary[method]
        k = stats.get('successes', 0)
        n = stats.get('runs', 0)
        rate = k / n if n > 0 else 0
        lo, hi = wilson_ci(k, n)
        
        med_err = stats.get('median_error_Ha', float('inf'))
        med_cnot = stats.get('median_cnots', 0)
        med_evals = stats.get('median_energy_evals', 0)
        # Wall time not in current schema - placeholder
        wall_time = stats.get('median_wall_time_sec', 0)
        
        lines.append(
            f"{METHOD_LABELS[method]} & "
            f"{k}/{n} ({rate:.1\%}) [{lo:.1\%}--{hi:.1\%}] & "
            f"{format_sci(med_err)} & "
            f"{med_cnot:.0f} & "
            f"{med_evals:,.0f} & "
            f"{wall_time:.0f} \\\\"
        )
    
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    
    return "\n".join(lines)


def generate_table2_ablation(data: dict) -> str:
    """Table 2: Ablation study."""
    ablations = data.get('ablations', {})
    
    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Ablation study on held-out LiH geometries. "
                 r"Each row removes or modifies one component of the full NeuroVQE 2.0 framework. "
                 r"Reported: success rate, median error, median CNOT, median energy evaluations.}")
    lines.append(r"\label{tab:ablation}")
    lines.append(r"\begin{tabular}{@{}lcccc@{}}")
    lines.append(r"\toprule")
    lines.append(r"Ablation & Success Rate & Median Error (Ha) & Median CNOT & Median Evals \\")
    lines.append(r"\midrule")
    
    ablation_order = [
        ('full', 'Full Model'),
        ('no_gnn', 'No GNN (MLP)'),
        ('no_ham_features', 'No Hamiltonian Features'),
        ('no_topk', 'No Top-k (k=1)'),
        ('cost_weight_1e-4', r'$\lambda=10^{-4}$'),
        ('cost_weight_1e-2', r'$\lambda=10^{-2}$'),
        ('no_noise', 'No Noise/ZNE'),
    ]
    
    for key, label in ablation_order:
        if key not in ablations:
            continue
        abl = ablations[key]
        if 'error' in abl:
            continue
        
        # Find neurovqe2 method in ablation results
        neurovqe_method = None
        for m in abl.get('summary', []):
            if 'neurovqe2' in m['method']:
                neurovqe_method = m
                break
        
        if not neurovqe_method:
            continue
        
        k = neurovqe_method.get('successes', 0)
        n = neurovqe_method.get('runs', 0)
        rate = k / n if n > 0 else 0
        lo, hi = wilson_ci(k, n)
        med_err = neurovqe_method.get('median_error_Ha', float('inf'))
        med_cnot = neurovqe_method.get('median_cnots', 0)
        med_evals = neurovqe_method.get('median_energy_evals', 0)
        
        lines.append(
            f"{label} & "
            f"{k}/{n} ({rate:.1\%}) [{lo:.1\%}--{hi:.1\%}] & "
            f"{format_sci(med_err)} & "
            f"{neurovqe_method.get('median_cnots', 0):.0f} & "
            f"{neurovqe_method.get('median_energy_evals', 0):,.0f} \\\\"
        )
    
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    
    return "\n".join(lines)


def generate_table3_cost_sweep(data: dict) -> str:
    """Table 3: Cost weight sweep."""
    sweep = data.get('cost_sweep', {})
    
    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Cost weight sweep ($\lambda$) on held-out LiH geometries. "
                 r"$\lambda$ controls hardware cost pressure in the accuracy-constrained reward.}")
    lines.append(r"\label{tab:cost_sweep}")
    lines.append(r"\begin{tabular}{@{}ccccc@{}}")
    lines.append(r"\toprule")
    lines.append(r"$\lambda$ & Success Rate & Median Error (Ha) & Median CNOT & Median Evals \\")
    lines.append(r"\midrule")
    
    for w_str in ['1e-05', '1e-04', '1e-03', '1e-02', '1e-01']:
        if w_str not in sweep:
            continue
        s = sweep[w_str]
        # Find neurovqe2 method
        neurovqe_method = None
        for m in s.get('summary', []):
            if 'neurovqe2' in m['method']:
                neurovqe_method = m
                break
        if not neurovqe_method:
            continue
        
        k = neurovqe_method.get('successes', 0)
        n = neurovqe_method.get('runs', 0)
        rate = k / n if n > 0 else 0
        lo, hi = wilson_ci(k, n)
        med_err = neurovqe_method.get('median_error_Ha', float('inf'))
        
        # Format lambda
        if w_str == '1e-05':
            lam = r'$10^{-5}$'
        elif w_str == '1e-04':
            lam = r'$10^{-4}$'
        elif w_str == '1e-03':
            lam = r'$10^{-3}$'
        elif w_str == '1e-02':
            lam = r'$10^{-2}$'
        else:
            lam = r'$10^{-1}$'
        
        lines.append(
            f"{lam} & "
            f"{k}/{n} ({rate:.1\%}) [{lo:.1\%}--{hi:.1\%}] & "
            f"{format_sci(med_err)} & "
            f"{neurovqe_method.get('median_cnots', 0):.0f} & "
            f"{neurovqe_method.get('median_energy_evals', 0):,.0f} \\\\"
        )
    
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    
    return "\n".join(lines)


def generate_table4_lean_theorems(data: dict) -> str:
    """Table 4: Lean 4 theorem index (supplementary)."""
    # This is static - the Lean 4 theorems don't change with experiments
    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Machine-checked theorems in Lean 4. "
                 r"Each theorem in the manuscript has a corresponding Lean 4 proof with no \texttt{sorry}.}")
    lines.append(r"\label{tab:lean_theorems}")
    lines.append(r"\begin{tabular}{@{}lll@{}}")
    lines.append(r"\toprule")
    lines.append(r"Manuscript Theorem & Lean 4 Name & Module \\")
    lines.append(r"\midrule")
    
    theorems = [
        ("Variational Bound", "variational_principle", "Variational"),
        ("Parameter-Shift Rule (Exact)", "parameter_shift_rule", "ParameterShift"),
        ("Parameter-Shift Scope Limit", "parameter_shift_bias_under_angle_dep", "ParameterShift"),
        ("Survival Factor Range", "survival_mem_Icc", "SurvivalProbability"),
        ("Survival Factor Monotonicity", "survival_antitone_in_gate_set", "SurvivalProbability"),
        ("Depolarizing Bias Formula", "depolarizing_bias_formula", "Redesign"),
        ("Depolarizing Bias Gap", "depolarizing_bias_gap", "Redesign"),
        ("Accuracy-Constrained Domination = Strict Partial Order", "accuracy_constrained_strict_partial_order", "ExperimentProtocol"),
        ("Constrained Reward Induces Preference", "constrained_reward_feasible_beats_infeasible", "Redesign"),
        ("Constrained Reward Ranks Feasible by Cost", "constrained_reward_feasible_ranks_by_cost", "Redesign"),
        ("Constrained Reward Ranks Infeasible by Error", "constrained_reward_infeasible_ranks_by_error", "Redesign"),
        ("Amortization Crossover", "amortised_crossover", "Redesign"),
        ("Budget Escalation $\to$ Attainable Error Antitone", "attainable_error_antitone", "Redesign"),
        ("Curriculum Geometric Sum", "curriculum_geometric_sum", "Concentration"),
        ("Corrected Hoeffding with Range Factor", "hoeffding_with_range", "Concentration"),
        ("Haar Fidelity Density Normalization", "haar_density_normalized", "HaarFidelity"),
        ("Haar Bin Probability", "haar_bin_prob", "HaarFidelity"),
        ("Expressibility KL Orientation", "exprDeficit_strictAnti", "Expressibility"),
        ("Action Sequence Cardinality", "card_action_sequences", "CircuitAlgebra"),
        ("CNOT $\notin$ SU(2^n)", "cnot_det_ne_one", "CircuitAlgebra"),
    ]
    
    for name, lean_name, module in theorems:
        lines.append(f"{name} & \texttt{{{lean_name}}} & {module} \\\\")
    
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    
    return "\n".join(lines)


def generate_table5_per_geometry(data: dict) -> str:
    """Table 5: Per-geometry breakdown (supplementary)."""
    runs = data.get('runs', [])
    test_bonds = [1.4, 2.2, 3.0]
    methods = ['neurovqe2_gnn', 'neurovqe2_gnn_zne', 'random', 'hea', 'nsga2', 'adapt_vqe', 'compact_uccsd']
    
    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Per-geometry results on held-out LiH geometries. "
                 r"Each cell: success rate (k/n) / median error (Ha) / median CNOT.}")
    lines.append(r"\label{tab:per_geometry}")
    lines.append(r"\begin{tabular}{@{}l" + "c" * len(test_bonds) + r"@{}}")
    lines.append(r"\toprule")
    lines.append("Method & " + " & ".join([f"{b} Å" for b in test_bonds]) + r" \\")
    lines.append(r"\midrule")
    
    for method in methods:
        if method not in METHOD_LABELS:
            continue
        
        row = [METHOD_LABELS[method]]
        for bond in test_bonds:
            sub = [r for r in runs 
                   if r.get('method') == method and abs(r.get('bond_length', 0) - bond) < 1e-6]
            if not sub:
                row.append("--")
                continue
            
            k = sum(1 for r in sub if r.get('success', False))
            n = len(sub)
            med_err = np.median([r['error_Ha'] for r in sub]) if sub else float('inf')
            med_cnot = np.median([r['cnots'] for r in sub]) if sub else 0
            
            row.append(f"{k}/{n} / {med_err:.1e} / {med_cnot:.0f}")
        
        lines.append(" & ".join(row) + r" \\")
    
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    
    return "\n".join(lines)


def generate_all_tables(results_path: str, output_dir: str):
    """Generate all LaTeX tables."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    data = load_results(results_path)
    
    print("Generating Table 1: Primary Results...")
    table1 = generate_table1_primary(data)
    (output_path / "table1_primary.tex").write_text(table1)
    
    print("Generating Table 2: Ablation Study...")
    table2 = generate_table2_ablation(data)
    (output_path / "table2_ablation.tex").write_text(table2)
    
    print("Generating Table 3: Cost Sweep...")
    table3 = generate_table3_cost_sweep(data)
    (output_path / "table3_cost_sweep.tex").write_text(table3)
    
    print("Generating Table 4: Lean Theorems...")
    table4 = generate_table4_lean_theorems(data)
    (output_path / "table4_lean_theorems.tex").write_text(table4)
    
    print("Generating Table 5: Per-Geometry Breakdown...")
    table5 = generate_table5_per_geometry(data)
    (output_path / "table5_per_geometry.tex").write_text(table5)
    
    # Master file including all tables
    master = r"""\documentclass{article}
\usepackage{booktabs}
\usepackage{amsmath}
\usepackage{amssymb}
\usepackage{siunitx}
\usepackage{graphicx}
\usepackage{hyperref}

\begin{document}

\input{table1_primary.tex}
\input{table2_ablation.tex}
\input{table3_cost_sweep.tex}
\input{table4_lean_theorems.tex}
\input{table5_per_geometry.tex}

\end{document}
"""
    (output_path / "tables_master.tex").write_text(master)
    
    print(f"\nAll tables saved to {output_path}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', default='neurovqe2/results/lih_q1_v1.json')
    parser.add_argument('--output', default='neurovqe2/tables')
    args = parser.parse_args()
    
    generate_all_tables(args.results, args.output)