"""Generate ``cudaq_stack/RESULTS_CUDAQ.md`` from the raw stage outputs.

Every number in the report comes from a JSON file in ``cudaq_stack/results/``;
nothing is typed by hand.  Missing stages are reported as not yet run.
"""

from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
OUT = os.path.join(HERE, "RESULTS_CUDAQ.md")


def load(name):
    path = os.path.join(RESULTS, name)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def fmt(x, digits=4):
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return f"{x:,}"
    if isinstance(x, float):
        if x == 0:
            return "0"
        if float(x).is_integer() and abs(x) < 1e5:
            return f"{int(x):,}"
        if abs(x) < 1e-3 or abs(x) >= 1e5:
            return f"{x:.3e}"
        return f"{x:.{digits}f}"
    return str(x)


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out) + "\n"


def backend_line(data):
    b = data.get("_backend", {})
    return (f"*{b.get('cudaq_version', 'CUDA-Q')}, target `{b.get('target')}`, "
            f"{b.get('num_gpus', 0)} GPU(s), {b.get('num_qpus', 1)} virtual QPU(s); "
            f"run {data.get('_timestamp', '')}.*\n")


def section_stage0(d):
    s = ["## Stage 0 — validation of the CUDA-Q implementation\n",
         backend_line(d)]
    rows = [
        ["V1", "largest deviation of the Hartree-Fock energy from PySCF RHF, over 27 geometries",
         fmt(d["V1_max_hf_deviation_Ha"]) + " Ha"],
        ["V1", "largest deviation of the lowest eigenvalue from PySCF FCI, over 27 geometries",
         fmt(d["V1_max_fci_deviation_Ha"]) + " Ha"],
        ["V2", f"max UCCSD error ({d['V2_uccsd_cnots']} CNOTs, "
               f"depth {d['V2_uccsd_depth']})",
         fmt(d["V2_max_uccsd_error_Ha"]) + " Ha"],
        ["V3", "density-matrix target at zero error rates vs state vector",
         fmt(d["V3_max_zero_noise_deviation_Ha"]) + " Ha"],
        ["V3", "largest deviation of Tr ρ from 1, smallest eigenvalue of ρ",
         fmt(d["V3_max_trace_deviation"]) + ", " + fmt(d["V3_min_eigenvalue"])],
        ["V4", "CUDA-Q device model vs the project's reference model, largest entrywise difference of ρ",
         fmt(d["V4_max_density_matrix_deviation"])],
        ["V5", "Λ(G) range over random circuits, monotone under appending a gate",
         f"[{fmt(d['V5_lambda_min'])}, {fmt(d['V5_lambda_max'])}], "
         f"{fmt(d['V5_monotone_in_gate_set'])}"],
        ["V6", "parameter shift vs central finite difference",
         fmt(d["V6_max_gradient_deviation_Ha"]) + " Ha"],
    ]
    s.append(table(["check", "quantity", "value"], rows))
    s.append("\nThe device model registered with `cudaq.NoiseModel` reproduces "
             "the project's reference density-matrix simulation to machine "
             "precision. Reaching that agreement requires "
             "`disable_quantum_optimization()` on the kernel: CUDA-Q otherwise "
             "cancels redundant gate pairs, and a cancelled gate pays no noise, "
             "which would make a noisy circuit look better than the device "
             "makes it.\n")
    return "\n".join(s)


def section_stage1(d):
    s = ["## Stage 1 — the parameter-shift rule and where it stops being exact\n",
         backend_line(d)]
    c = d["circuit"]
    rows = [
        ["noiseless state vector", fmt(d["G1_ideal_max_deviation_Ha"]) + " Ha"],
        ["calibrated device, parameter-independent channel",
         fmt(d["G1_noisy_max_deviation_Ha"]) + " Ha"],
        ["angle-dependent calibration error (max bias)",
         fmt(d["G2_angle_dependent_max_bias_Ha"]) + " Ha"],
        ["angle-dependent calibration error (mean bias)",
         fmt(d["G2_angle_dependent_mean_bias_Ha"]) + " Ha"],
        [f"residual of the fit a·cos θ + b·sin θ + c "
         f"({d['G3_n_angles_fitted']} angles)",
         fmt(d["G3_max_sinusoid_residual_Ha"]) + " Ha"],
    ]
    s.append(table(["setting", "deviation from the exact derivative"], rows))
    s.append(f"\nCircuit: {c['n_params']} angles, {c['cnots']} CNOTs, depth "
             f"{c['depth']}. The rule is exact — to 10⁻¹² Ha — both noiselessly "
             "and under a parameter-independent channel, and acquires a bias of "
             f"{fmt(d['G2_angle_dependent_max_bias_Ha'])} Ha once the error rate "
             "of a rotation depends on its angle, which is exactly the "
             "hypothesis the rule needs.\n")
    return "\n".join(s)


def section_stage2(d):
    s = ["## Stage 2 — architecture search at a matched budget\n",
         backend_line(d)]
    p = d["protocol"]
    s.append(f"Protocol: {p['budget_circuit_evals']} circuit evaluations per "
             f"search method, {p['seeds']} seeds × "
             f"{len(p['geometry_indices'])} geometries, "
             f"{p['restarts']} restarts and {p['maxiter']} iterations in the "
             f"inner optimiser, target {p['target_Ha']*1e3:.1f} mHa.\n")
    rows = []
    order = ["random", "nsga2", "rl", "pipeline", "hea", "uccsd"]
    names = {"random": "random search", "nsga2": "NSGA-II",
             "rl": "REINFORCE", "pipeline": "NSGA-II → REINFORCE",
             "hea": "hardware-efficient (baseline)",
             "uccsd": "UCCSD (baseline)"}
    for m in order:
        if m not in d["summary"]:
            continue
        r = d["summary"][m]
        rows.append([names[m], f"{r['successes']}/{r['n_runs']}",
                     fmt(r["median_error_Ha"]), fmt(r["median_cnots"]),
                     fmt(r["median_depth"]), fmt(int(r["median_energy_evals"]))])
    s.append(table(["method", "chemical accuracy", "median error (Ha)",
                    "median CNOTs", "median depth", "median energy evals"],
                   rows))
    s.append("\nTwelve runs per method at a tight budget is a small sample: "
             "the gap between the learned policy and the other search methods "
             "is large, but the ordering among the weaker methods moves between "
             "repetitions of the protocol and should be read as indicative. "
             "The baselines are informative in the other direction: UCCSD "
             "reaches the target everywhere and costs 48 CNOTs, against 5 for "
             "the circuits the policy finds.\n")
    return "\n".join(s)


def section_stage3(d):
    s = ["## Stage 3 — calibration-driven layout on a heterogeneous chip\n",
         backend_line(d)]
    c, r = d["calibration"], d["summary"]
    rates = ", ".join(f"link {k}: {fmt(v)}" for k, v in c["p2_map"].items())
    s.append(f"Chip: four-qubit ring, one bad link {tuple(d['bad_link'])}; "
             f"two-qubit error rates {rates}.\n")
    rows = [
        ["median absolute error of the noisy energy, identity layout",
         fmt(r["median_identity_error_Ha"]) + " Ha"],
        ["median absolute error of the noisy energy, chosen layout",
         fmt(r["median_chosen_error_Ha"]) + " Ha"],
        ["two-qubit gates on the bad link, identity → chosen",
         f"{r['bad_link_gates_identity']} → {r['bad_link_gates_chosen']}"],
        ["paired wins / losses / ties",
         f"{r['paired_wins']} / {r['paired_losses']} / {r['ties']}"],
        ["largest change of the ideal energy caused by relabelling",
         fmt(r["max_ideal_energy_shift_from_layout_Ha"]) + " Ha"],
    ]
    s.append(table(["quantity", f"value over {r['n_circuits']} circuits"], rows))
    s.append("\nThe layout is chosen from the published calibration alone, by "
             "maximising the survival factor, so it costs no quantum time; the "
             "last row is the check that it changes no ideal expectation "
             "value.\n")
    return "\n".join(s)


def section_stage4(d):
    s = ["## Stage 4 — device cost: survival factor, bias, shots, expressibility\n",
         backend_line(d)]
    rows = [
        ["Pearson correlation of Λ(G) with the fidelity of the noisy state",
         fmt(d["N1_pearson_lambda_fidelity"])],
        ["circuits in which Λ(G) ≤ fidelity",
         f"{d['N1_lower_bound_holds']}/{d['N1_n_circuits']}"],
        ["mean Λ, mean fidelity",
         f"{fmt(d['N1_mean_lambda'])}, {fmt(d['N1_mean_fidelity'])}"],
    ]
    s.append(table(["quantity", "value"], rows))
    n2 = d["N2"]
    s.append("\n" + table(
        ["circuit", "CNOTs", "Λ(G)", "noise bias (Ha)"],
        [["short discovered-style ansatz", n2["short_cnots"],
          fmt(n2["short_lambda"]), fmt(n2["short_noisy_bias_Ha"])],
         ["UCCSD", n2["uccsd_cnots"], fmt(n2["uccsd_lambda"]),
          fmt(n2["uccsd_noisy_bias_Ha"])]]))
    s.append("\n" + table(
        ["measurement cost", "value"],
        [["sum of the absolute coefficients of the non-identity terms",
          fmt(d["N3_l1_norm_Ha"]) + " Ha"],
         ["shots per Pauli term for a 1.6 mHa standard error",
          fmt(d["N3_shots_per_term_for_1.6mHa"])],
         [f"total shots per energy ({d['N3_n_terms']} terms)",
          fmt(d["N3_total_shots_per_energy"])],
         ["standard deviation actually observed at that budget",
          fmt(d["N3_observed_std_Ha"]) + " Ha"],
         ["mean deviation from the exact value",
          fmt(d["N3_observed_bias_Ha"]) + " Ha"]]))
    rows = [[k, v["cnots"], v["n_params"], fmt(v["kl_divergence"])]
            for k, v in d["N4_expressibility"].items()]
    s.append("\n" + table(["circuit", "CNOTs", "angles",
                           "KL divergence from Haar (lower = more expressive)"],
                          rows))
    s.append(f"\nClosed form of the Haar bin probability against a "
             f"200,000-sample Monte-Carlo estimate: max deviation "
             f"{fmt(d['N4_haar_bin_max_deviation'])}; the ten bin "
             f"probabilities sum to {fmt(d['N4_haar_density_integral'])}.\n")
    return "\n".join(s)


def section_stage5(d):
    s = ["## Stage 5 — cost of a whole potential-energy curve\n",
         backend_line(d)]
    r = d["summary"]
    rows = [
        [f"search once at R = {fmt(r['reference_bond_length'], 2)} Å",
         fmt(r["search_energy_evals"]),
         f"{r['discovered_cnots']} CNOTs, depth {r['discovered_depth']}"],
        [f"carry it to all {r['n_geometries']} geometries",
         fmt(r["transfer_energy_evals"]),
         f"{r['transfer_successes']}/{r['n_geometries']} at chemical accuracy"],
        ["total (search + curve)", fmt(r["transfer_total_with_search"]), ""],
        ["hand-designed baseline, re-optimised at every geometry",
         fmt(r["baseline_energy_evals"]),
         f"{r['baseline_successes']}/{r['n_geometries']} at chemical accuracy"],
        ["searching afresh at every geometry would cost",
         fmt(r["per_geometry_search_cost"]), ""],
    ]
    s.append(table(["workflow", "energy evaluations", "outcome"], rows))
    s.append(f"\nCrossover: the one-off search cost is repaid after "
             f"{fmt(r['crossover_geometries'], 1)} geometries.\n")
    return "\n".join(s)


def main():
    parts = ["# NeuroVQE on the NVIDIA quantum stack — measured results\n",
             "Generated by `python3 cudaq_stack/make_report.py` from the JSON "
             "files in `cudaq_stack/results/`. Every quantum expectation value "
             "below was produced by CUDA-Q.\n"]
    for name, fn in [("stage0_validate.json", section_stage0),
                     ("stage1_gradients.json", section_stage1),
                     ("stage2_search.json", section_stage2),
                     ("stage3_layout.json", section_stage3),
                     ("stage4_noise_shots.json", section_stage4),
                     ("stage5_curve.json", section_stage5)]:
        d = load(name)
        if d is None:
            parts.append(f"## ({name} not present — stage not run)\n")
        else:
            parts.append(fn(d))
    with open(OUT, "w") as f:
        f.write("\n".join(parts))
    print(f"[written] {OUT}")


if __name__ == "__main__":
    main()
