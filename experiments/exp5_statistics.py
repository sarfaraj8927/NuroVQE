"""Experiment 5 -- the statistics of the claims.

Part A  Reporting.  Clopper-Pearson (exact binomial) 95% intervals for every
        method's success count from exp2, bootstrap intervals for the median
        CNOT count of successful runs, and Fisher exact tests for the
        head-to-head comparisons that the proposal wants to make.

Part B  The Hoeffding correction.  The draft applied Hoeffding's inequality to
        a reward with range b = R_success + R_fail as if the reward were in
        [0,1].  Part B enumerates the exact distribution of the empirical mean
        of n i.i.d. rewards in {-1,+1} (b = 2) and exhibits (n, eps) pairs at
        which the printed bound 2exp(-2 n eps^2) is *violated*, while the
        corrected bound 2exp(-2 n eps^2 / b^2) holds.  It then prints the
        episode counts the two formulas demand for the curriculum.

Requires: experiments/results/exp2_search.json
Run:      python3 experiments/exp5_statistics.py
"""

import json
import math
import os
import sys
from itertools import combinations

import numpy as np
from scipy.stats import beta, fisher_exact

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def clopper_pearson(k, n, alpha=0.05):
    lo = beta.ppf(alpha / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - alpha / 2, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def bootstrap_median(xs, n_boot=10000, seed=0):
    rng = np.random.default_rng(seed)
    if not xs:
        return (float("nan"), float("nan"))
    xs = np.asarray(xs, dtype=float)
    meds = [np.median(rng.choice(xs, size=len(xs), replace=True))
            for _ in range(n_boot)]
    return (float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5)))


def part_a():
    with open(os.path.join(RESULTS, "exp2_search.json")) as fh:
        data = json.load(fh)
    rows = data["runs"]
    methods = sorted({r["method"] for r in rows})
    summary = {}
    for m in methods:
        sub = [r for r in rows if r["method"] == m]
        k, n = sum(r["success"] for r in sub), len(sub)
        cn = [r["cnots"] for r in sub if r["success"]]
        errs = sorted(r["error_Ha"] for r in sub)
        summary[m] = {
            "successes": k, "runs": n, "rate": k / n,
            "clopper_pearson_95": clopper_pearson(k, n),
            "median_cnots_of_successes": float(np.median(cn)) if cn else None,
            "bootstrap_95_median_cnots": bootstrap_median(cn),
            "median_error_Ha": float(np.median(errs)),
            "iqr_error_Ha": [float(np.percentile(errs, 25)),
                             float(np.percentile(errs, 75))],
            "median_energy_evaluations":
                float(np.median([r["energy_evaluations"] for r in sub])),
        }
    tests = {}
    interesting = [("rl", "ga"), ("rl", "neurovqe"), ("neurovqe", "ga"),
                   ("ga", "ga_plain_pareto"), ("neurovqe", "random"),
                   ("rl", "random")]
    hea = [m for m in methods if m.startswith("hea")]
    interesting += [("neurovqe", h) for h in hea] + [("rl", h) for h in hea]
    for a, b in interesting:
        if a not in summary or b not in summary:
            continue
        ka, na = summary[a]["successes"], summary[a]["runs"]
        kb, nb = summary[b]["successes"], summary[b]["runs"]
        odds, p = fisher_exact([[ka, na - ka], [kb, nb - kb]])
        tests[f"{a} vs {b}"] = {"successes": [ka, kb], "n": [na, nb],
                                "fisher_p": float(p)}
    return {"per_method": summary, "fisher_tests": tests}


def exact_tail_pm1(n, eps):
    """P(|mean of n iid uniform +-1| >= eps), exact by enumeration."""
    total = 0.0
    for s in range(n + 1):                      # s = number of +1
        mean = (2 * s - n) / n
        if abs(mean) >= eps - 1e-15:
            total += math.comb(n, s) / 2 ** n
    return total


def part_b():
    b = 2.0                                     # reward range, R_succ + R_fail
    violations, rows = [], []
    for n in range(2, 41):
        for eps in (0.25, 0.4, 0.5, 0.6, 0.75, 1.0):
            emp = exact_tail_pm1(n, eps)
            printed = 2 * math.exp(-2 * n * eps ** 2)          # as in the draft
            corrected = 2 * math.exp(-2 * n * eps ** 2 / b ** 2)
            row = {"n": n, "eps": eps, "exact_probability": emp,
                   "printed_bound": printed, "corrected_bound": corrected,
                   "printed_violated": bool(emp > printed + 1e-15),
                   "corrected_violated": bool(emp > corrected + 1e-15)}
            rows.append(row)
            if row["printed_violated"]:
                violations.append(row)
    worst = max(violations, key=lambda r: r["exact_probability"] / r["printed_bound"])
    worst_gap = max(violations,
                    key=lambda r: r["exact_probability"] - r["printed_bound"])

    # curriculum sample counts: eps_c = eta^c eps_0, confidence 1 - delta
    eta, eps0, delta, levels = 0.5, 0.4, 0.05, 5
    total_printed = total_corrected = 0
    per_level = []
    for c in range(levels):
        eps_c = eta ** c * eps0
        n_printed = math.ceil(math.log(2 / delta) / (2 * (eps_c / 2) ** 2))
        n_corrected = math.ceil(b ** 2 * math.log(2 / delta) / (2 * (eps_c / 2) ** 2))
        total_printed += n_printed
        total_corrected += n_corrected
        per_level.append({"level": c, "eps_c": eps_c,
                          "episodes_printed_formula": n_printed,
                          "episodes_corrected_formula": n_corrected})
    return {"reward_range_b": b,
            "n_settings_checked": len(rows),
            "n_printed_bound_violations": len(violations),
            "n_corrected_bound_violations":
                sum(r["corrected_violated"] for r in rows),
            "worst_printed_violation_by_ratio": worst,
            "worst_printed_violation_by_absolute_gap": worst_gap,
            "curriculum": {"eta": eta, "eps0": eps0, "delta": delta,
                           "levels": levels, "per_level": per_level,
                           "total_printed": total_printed,
                           "total_corrected": total_corrected,
                           "ratio": total_corrected / total_printed}}


def main():
    out = {"part_a_reporting": part_a(), "part_b_hoeffding": part_b()}
    with open(os.path.join(RESULTS, "exp5_statistics.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    for m, s in out["part_a_reporting"]["per_method"].items():
        lo, hi = s["clopper_pearson_95"]
        print(f"{m:18s} {s['successes']:3d}/{s['runs']:<3d} "
              f"[{lo:.3f}, {hi:.3f}]  median CNOTs "
              f"{s['median_cnots_of_successes']}")
    print()
    for k, v in out["part_a_reporting"]["fisher_tests"].items():
        print(f"{k:32s} p = {v['fisher_p']:.3g}")
    print()
    pb = out["part_b_hoeffding"]
    print("printed-bound violations:", pb["n_printed_bound_violations"],
          "  corrected-bound violations:", pb["n_corrected_bound_violations"])
    print("worst by ratio:", pb["worst_printed_violation_by_ratio"])
    print("worst by gap:  ", pb["worst_printed_violation_by_absolute_gap"])
    print("curriculum episodes: printed", pb["curriculum"]["total_printed"],
          "corrected", pb["curriculum"]["total_corrected"])


if __name__ == "__main__":
    main()
