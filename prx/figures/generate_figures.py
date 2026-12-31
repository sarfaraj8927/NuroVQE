#!/usr/bin/env python3
"""
Generate publication-ready figures for PRX Quantum submission.
Reads neurovqe2/results/lih_q1_v1.json and outputs PDF figures.
"""

from __future__ import annotations

import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import ScalarFormatter
from pathlib import Path
import math

# PRX Quantum style
PRX_STYLE = {
    'font.family': 'serif',
    'font.serif': ['Computer Modern Roman', 'DejaVu Serif'],
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
    'text.usetex': False,
    'axes.linewidth': 0.8,
    'xtick.major.width': 0.6,
    'ytick.major.width': 0.6,
    'grid.linewidth': 0.4,
    'lines.linewidth': 1.5,
    'lines.markersize': 5,
}

# Color palette (colorblind-safe, PRX-compatible)
COLORS = {
    'neurovqe2': '#0072B2',      # blue
    'neurovqe2_zne': '#009E73',  # green
    'random': '#D55E00',         # vermillion
    'hea': '#CC79A7',            # reddish purple
    'nsga2': '#F0E442',          # yellow
    'adapt_vqe': '#56B4E9',      # sky blue
    'compact_uccsd': '#E69F00',  # orange
    'hea_full': '#999999',       # gray
}

METHOD_LABELS = {
    'neurovqe2_gnn': 'NeuroVQE 2.0',
    'neurovqe2_gnn_zne': 'NeuroVQE 2.0 + ZNE',
    'random': 'Random Search',
    'hea': 'HEA (2-layer)',
    'hea_full': 'HEA (full restart)',
    'nsga2': 'NSGA-II',
    'adapt_vqe': 'ADAPT-VQE',
    'compact_uccsd': 'Compact UCCSD',
}

METHOD_MARKERS = {
    'neurovqe2_gnn': 'o',
    'neurovqe2_gnn_zne': 's',
    'random': '^',
    'hea': 'D',
    'hea_full': 'v',
    'nsga2': 'P',
    'adapt_vqe': 'X',
    'compact_uccsd': '*',
}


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


def fig1_protocol_schematic(output_dir: Path):
    """Figure 1: Protocol schematic - schematic diagram, not data-driven."""
    fig, ax = plt.subplots(figsize=(7.5, 3.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.axis('off')
    
    # Boxes
    boxes = [
        (0.5, 2.5, 2.0, 1.0, "Train Geometries\n(6 bonds)", '#E8F4FD'),
        (0.5, 1.0, 2.0, 1.0, "Val Geometries\n(2 bonds)", '#FFF3E0'),
        (0.5, -0.5, 2.0, 1.0, "Test Geometries\n(3 bonds)", '#E8F5E9'),
        
        (3.0, 1.0, 2.5, 1.5, "Hamiltonian-Conditioned\nGNN Policy\n(3-layer MPNN)", '#F3E5F5'),
        
        (6.0, 1.5, 2.0, 1.0, "Top-k=4\nSelection\n(1 restart)", '#FFF8E1'),
        (6.0, 0.2, 2.0, 1.0, "Full Refinement\n(k×30 restarts)", '#FFF8E1'),
        
        (8.5, 1.0, 1.8, 1.5, "ZNE Pipeline\n(Richardson + Meas.\nGrouping + Readout\nMitigation)", '#E0F2F1'),
    ]
    
    for x, y, w, h, label, color in boxes:
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                                        facecolor=color, edgecolor='#333', linewidth=1)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, label, ha='center', va='center', fontsize=9, fontweight='bold')
    
    # Arrows
    arrows = [
        ((2.5, 3.0), (3.0, 2.0)),   # Train -> GNN
        ((2.5, 1.5), (3.0, 1.75)),  # Val -> GNN
        ((2.5, 0.0), (3.0, 1.0)),   # Test -> GNN
        ((5.5, 1.75), (6.0, 1.75)), # GNN -> Top-k
        ((5.5, 1.0), (6.0, 0.7)),   # GNN -> Full Ref
        ((8.0, 1.75), (8.5, 1.75)), # Top-k -> ZNE
        ((8.0, 0.7), (8.5, 1.0)),   # Full Ref -> ZNE
    ]
    
    for (x1, y1), (x2, y2) in arrows:
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='->', lw=1.5, color='#555'))
    
    # Labels
    ax.text(1.5, 3.7, "Leakage-Controlled Split", ha='center', fontsize=11, fontweight='bold')
    ax.text(4.25, 3.0, "Hamiltonian-Conditioned GNN\n(No FCI Leakage)", ha='center', fontsize=11, fontweight='bold')
    ax.text(7.0, 3.0, "Top-k Refinement\n(Cost Separation)", ha='center', fontsize=11, fontweight='bold')
    ax.text(9.4, 2.0, "Hardware-Aware\nMitigation", ha='center', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'fig1_protocol.pdf', dpi=300)
    plt.close()


def fig2_heldout_generalization(data: dict, output_dir: Path):
    """Figure 2: Held-out geometry generalization."""
    runs = data.get('runs', [])
    
    # Group by method and bond length
    methods = ['neurovqe2_gnn', 'neurovqe2_gnn_zne', 'random', 'hea', 'nsga2', 'adapt_vqe', 'compact_uccsd']
    test_bonds = [1.4, 2.2, 3.0]
    
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.8), sharey=True)
    
    for idx, bond in enumerate(test_bonds):
        ax = axes[idx]
        
        for method in methods:
            if method not in METHOD_LABELS:
                continue
            sub = [r for r in runs if r.get('method') == method and abs(r.get('bond_length', 0) - bond) < 1e-6]
            if not sub:
                continue
            
            errors = [r['error_Ha'] for r in sub]
            cnots = [r['cnots'] for r in sub]
            
            # Plot error bars (median + IQR)
            med = np.median(errors)
            q25, q75 = np.percentile(errors, [25, 75])
            
            color = COLORS.get(method, '#000')
            marker = METHOD_MARKERS.get(method, 'o')
            
            # Jitter x position for multiple methods
            method_idx = methods.index(method)
            x_pos = method_idx + np.random.uniform(-0.15, 0.15, len(errors))
            
            ax.scatter([method_idx] * len(errors), errors, 
                      c=color, marker=marker, s=30, alpha=0.6, label=METHOD_LABELS[method] if idx==0 else "")
            
            # Median + IQR bar
            ax.errorbar(method_idx, med, yerr=[[med - q25], [q75 - med]], 
                       fmt='none', c=color, capsize=3, linewidth=1.5)
            
            # Chemical accuracy line
            ax.axhline(1.6e-3, color='red', linestyle='--', linewidth=0.8, alpha=0.7)
        
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels([METHOD_LABELS[m] for m in methods], rotation=45, ha='right', fontsize=8)
        ax.set_yscale('log')
        ax.set_ylabel('Energy Error (Ha)' if idx == 0 else '')
        ax.set_title(f'Bond = {bond} Å', fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_ylim(1e-6, 1e-1)
    
    # Legend
    handles = [plt.Line2D([0], [0], marker=METHOD_MARKERS[m], color='w',
                          markerfacecolor=COLORS[m], markersize=8, label=METHOD_LABELS[m])
               for m in methods if m in METHOD_LABELS]
    axes[2].legend(handles=handles, loc='upper left', fontsize=7, framealpha=0.9, 
                   bbox_to_anchor=(1.02, 1), ncol=1)
    
    fig.suptitle('Held-Out Geometry Generalization (LiH, 8 qubits)', fontsize=11, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_dir / 'fig2_generalization.pdf', dpi=300)
    plt.close()


def fig3_pareto_frontier(data: dict, output_dir: Path):
    """Figure 3: Cost-accuracy Pareto frontiers."""
    runs = data.get('runs', [])
    methods = ['neurovqe2_gnn', 'neurovqe2_gnn_zne', 'random', 'hea', 'nsga2', 'adapt_vqe', 'compact_uccsd']
    
    fig, ax = plt.subplots(figsize=(5.5, 4))
    
    for method in methods:
        if method not in METHOD_LABELS:
            continue
        sub = [r for r in runs if r.get('method') == method]
        if not sub:
            continue
        
        errors = np.array([r['error_Ha'] for r in sub])
        cnots = np.array([r['cnots'] for r in sub])
        evals = np.array([r['energy_evals'] for r in sub])
        
        # Pareto frontier (non-dominated)
        pareto_mask = np.ones(len(sub), dtype=bool)
        for i in range(len(sub)):
            for j in range(len(sub)):
                if i != j:
                    if errors[j] <= errors[i] and cnots[j] <= cnots[i] and \
                       (errors[j] < errors[i] or cnots[j] < cnots[i]):
                        pareto_mask[i] = False
                        break
        
        color = COLORS.get(method, '#000')
        marker = METHOD_MARKERS.get(method, 'o')
        
        # All points
        ax.scatter(cnots, errors, c=color, marker=marker, s=25, alpha=0.4, 
                  label=METHOD_LABELS[method])
        # Pareto frontier
        pareto_cnots = cnots[pareto_mask]
        pareto_errors = errors[pareto_mask]
        sort_idx = np.argsort(pareto_cnots)
        ax.plot(pareto_cnots[sort_idx], pareto_errors[sort_idx], 
               c=color, linewidth=2, linestyle='-', alpha=0.8)
        ax.scatter(pareto_cnots, pareto_errors, c=color, marker=marker, s=60, 
                  edgecolors='white', linewidth=0.8, zorder=5)
    
    # Chemical accuracy line
    ax.axhline(1.6e-3, color='red', linestyle='--', linewidth=1, label='Chemical accuracy (1.6 mHa)')
    
    ax.set_xlabel('CNOT Count')
    ax.set_ylabel('Energy Error (Ha)')
    ax.set_yscale('log')
    ax.set_xlim(-0.5, max(10, max(r['cnots'] for r in runs if 'cnots' in r) + 1))
    ax.legend(fontsize=8, framealpha=0.9, loc='upper right', ncol=1)
    ax.grid(True, alpha=0.3)
    ax.set_title('Cost-Accuracy Trade-off (Held-out Geometries)', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'fig3_pareto.pdf', dpi=300)
    plt.close()


def fig4_ablation_radar(data: dict, output_dir: Path):
    """Figure 4: Ablation study radar plot."""
    # This requires ablation results - placeholder for now
    fig, ax = plt.subplots(figsize=(5, 5), subplot_kw=dict(polar=True))
    
    categories = ['Full Model', 'No GNN', 'No Ham\nFeatures', 'No Top-k', 'λ=1e-4', 'λ=1e-2', 'No Noise']
    N = len(categories)
    
    # Dummy data - replace with actual ablation results
    values = {
        'Full': [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        'Median Error\n(normalized)': [1.0, 1.8, 2.2, 3.5, 1.2, 2.8, 2.5],
        'Median CNOT\n(normalized)': [1.0, 1.1, 1.0, 1.0, 0.9, 1.3, 1.0],
        'Success Rate': [1.0, 0.7, 0.6, 0.4, 0.95, 0.7, 0.8],
    }
    
    angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
    angles += angles[:1]
    
    for label, vals in values.items():
        vals_norm = [v / max(vals) if max(vals) > 0 else 0 for v in vals]
        vals_norm += vals_norm[:1]
        ax.plot(angles, vals_norm, 'o-', linewidth=1.5, label=label)
        ax.fill(angles, vals_norm, alpha=0.15)
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=8)
    ax.set_ylim(0, 1.2)
    ax.set_title('Ablation Study: Component Contributions', fontsize=10, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=8)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'fig4_ablation.pdf', dpi=300)
    plt.close()


def fig5_zne_extrapolation(data: dict, output_dir: Path):
    """Figure 5: ZNE extrapolation diagnostics."""
    # This requires ZNE raw data - placeholder
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.5))
    
    # Dummy data for three test geometries
    bonds = [1.4, 2.2, 3.0]
    noise_factors = [1.0, 1.5, 2.0, 3.0, 4.0]
    
    for idx, bond in enumerate(bonds):
        ax = axes[idx]
        
        # Dummy raw energies (replace with actual ZNE results)
        raw_energies = [-8.012 + 0.005*i + 0.002*i**2 for i, _ in enumerate(noise_factors)]
        
        # Richardson extrapolation
        x = np.array(noise_factors[:3])
        y = np.array(raw_energies[:3])
        coeffs = np.polyfit(x, y, 1)
        zne_energy = np.polyval(coeffs, 0)
        
        # Plot
        ax.scatter(noise_factors, raw_energies, c='blue', s=50, zorder=5, label='Raw')
        
        x_fit = np.linspace(0, 4.5, 100)
        for order in [1, 2]:
            if len(noise_factors) >= order + 1:
                coeffs = np.polyfit(noise_factors[:order+1], raw_energies[:order+1], order)
                y_fit = np.polyval(coeffs, x_fit)
                ax.plot(x_fit, y_fit, '--', alpha=0.6, label=f'Poly {order}')
        
        # ZNE point
        ax.scatter([0], [zne_energy], c='red', s=80, marker='*', zorder=10, label=f'ZNE ({zne_energy:.6f})')
        
        ax.axhline(-8.0, color='green', linestyle=':', label='FCI')
        ax.set_xlabel('Noise Factor λ')
        ax.set_ylabel('Energy (Ha)')
        ax.set_title(f'Bond = {bond} Å')
        ax.legend(fontsize=7, framealpha=0.9)
        ax.grid(True, alpha=0.3)
    
    axes[0].set_ylabel('Energy (Ha)')
    fig.suptitle('ZNE Extrapolation Diagnostics (Richardson)', fontsize=11, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_dir / 'fig5_zne.pdf', dpi=300)
    plt.close()


def generate_all_figures(results_path: str, output_dir: str):
    """Generate all figures for PRX Quantum."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    data = load_results(results_path)
    
    print("Generating Figure 1: Protocol Schematic...")
    fig1_protocol_schematic(output_path)
    
    print("Generating Figure 2: Held-out Generalization...")
    fig2_heldout_generalization(data, output_path)
    
    print("Generating Figure 3: Pareto Frontier...")
    fig3_pareto_frontier(data, output_path)
    
    print("Generating Figure 4: Ablation Study...")
    fig4_ablation_radar(data, output_path)
    
    print("Generating Figure 5: ZNE Extrapolation...")
    fig5_zne_extrapolation(data, output_path)
    
    print(f"\nAll figures saved to {output_path}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', default='neurovqe2/results/lih_q1_v1.json')
    parser.add_argument('--output', default='neurovqe2/figures')
    args = parser.parse_args()
    
    generate_all_figures(args.results, args.output)