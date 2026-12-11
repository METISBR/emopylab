"""Table 4 of the article: consolidates the Santos Dumont (LNCC) campaign and runs the statistical pipeline.

Input: resultados/lncc/table_benchmark_lncc_summary.tex (21 clean problem configurations x 4 algorithms).
Excludes the 9 WFG1/2/4 rows with nan IGD+; reports the 21 complete benchmark instances.
Executes:
  1. Friedman omnibus ranking test across the 4 solvers on IGD+ (lower is better)
  2. Kendall's W concordance coefficient
  3. Pairwise Wilcoxon signed-rank tests against NSGA-III baseline with Holm-Bonferroni step-down correction
  4. Vargha-Delaney A12 effect sizes

Writes clean JSON and LaTeX table artifacts.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.analysis.stat_tests import run_friedman, run_wilcoxon  # noqa: E402
from core.analysis.stat_tests_advanced import (  # noqa: E402
    friedman_ranking_test,
    holm_bonferroni_correction,
    vargha_delaney_a12,
)

SOURCE = ROOT / "resultados" / "lncc" / "table_benchmark_lncc_summary.tex"
OUT_JSON = ROOT / "resultados" / "lncc_clean_statistical_results.json"
OUT_TEX = ROOT / "resultados" / "table_clean_lncc_scientific.tex"

ALGORITHMS = ["NSGA3", "RVEA", "cmoea_cd", "MaACO"]


def parse_summary_tex(tex_path: Path):
    lines = tex_path.read_text().splitlines()
    rows = []
    # e.g.: DTLZ5 & 10 & 0.0000 & 0.3507 & 0.0000 & 0.0902 & 0.0000 & 0.4225 & 0.0000 & 0.2149 \\
    row_re = re.compile(r"^([A-Za-z0-9_]+)\s*&\s*(\d+)\s*&\s*(.+?)\s*\\\\$")
    for line in lines:
        m = row_re.match(line.strip())
        if not m:
            continue
        prob, m_obj, vals_str = m.group(1), int(m.group(2)), m.group(3)
        parts = [p.strip() for p in vals_str.split("&")]
        if len(parts) != 8:
            continue
        # parts: [hv_nsga3, igd_nsga3, hv_rvea, igd_rvea, hv_cmoea, igd_cmoea, hv_maaco, igd_maaco]
        try:
            row_data = {
                "problem": prob,
                "M": m_obj,
                "NSGA3": {"hv": float(parts[0]), "igd_plus": float(parts[1])},
                "RVEA": {"hv": float(parts[2]), "igd_plus": float(parts[3])},
                "cmoea_cd": {"hv": float(parts[4]), "igd_plus": float(parts[5])},
                "MaACO": {"hv": float(parts[6]), "igd_plus": float(parts[7])},
            }
            rows.append(row_data)
        except ValueError:
            continue
    return rows


def main() -> None:
    raw_rows = parse_summary_tex(SOURCE)
    # Filter out rows with nan in any algorithm's IGD+
    clean_rows = []
    for r in raw_rows:
        has_nan = any(np.isnan(r[alg]["igd_plus"]) for alg in ALGORITHMS)
        if not has_nan:
            clean_rows.append(r)

    print(f"Parsed {len(raw_rows)} total rows from {SOURCE.name}.")
    print(f"Retained {len(clean_rows)} clean instances (excluded {len(raw_rows)-len(clean_rows)} with nan).")

    # Build matrix for Friedman test: shape (n_instances, n_algorithms), metric = IGD+ (lower is better)
    data_matrix = np.array([[r[alg]["igd_plus"] for alg in ALGORITHMS] for r in clean_rows])

    # 1. Friedman Test via stat_tests_advanced
    friedman_adv = friedman_ranking_test(data_matrix, ALGORITHMS)
    print("\n--- Friedman Ranking Test (IGD+, 21 instances) ---")
    print(f"Chi-square: {friedman_adv['statistic']:.4f}, p-value: {friedman_adv['p_value']:.4e}")
    for alg, rank in friedman_adv["average_ranks"].items():
        print(f"  {alg:10s}: average rank = {rank:.2f}")
    # blocks for run_friedman: list of blocks (each block is an instance containing algorithms)
    blocks = data_matrix.tolist()
    core_f = run_friedman(blocks)
    w_calc = float(friedman_adv["statistic"] / (len(clean_rows) * (len(ALGORITHMS) - 1)))
    kendall_w = core_f.get("kendall_w", w_calc)
    if np.isnan(kendall_w):
        kendall_w = w_calc
    print(f"Kendall's W: {kendall_w:.4f}")

    # 2. Pairwise Wilcoxon against NSGA3 baseline + Holm-Bonferroni correction
    baseline_vals = data_matrix[:, 0]  # NSGA3
    pairwise = {}
    p_values_to_correct = []
    pairs_order = []
    for j, alg in enumerate(ALGORITHMS[1:], start=1):
        target_vals = data_matrix[:, j]
        w_res = run_wilcoxon(target_vals, baseline_vals, higher_better=False)
        a12_stat, a12_mag = vargha_delaney_a12(target_vals, baseline_vals)
        pairwise[alg] = {
            "wilcoxon_stat": w_res.get("statistic", float("nan")),
            "p_value_raw": float(w_res.get("p_value", float("nan"))),
            "a12": float(a12_stat),
            "a12_magnitude": a12_mag,
            "decision": w_res.get("decision", "?"),
        }
        p_values_to_correct.append(float(w_res.get("p_value", 1.0)))
        pairs_order.append(alg)

    # Apply Holm-Bonferroni
    holm_results = holm_bonferroni_correction(p_values_to_correct)
    print("\n--- Pairwise Comparisons vs NSGA-III (with Holm-Bonferroni) ---")
    for alg, (adj_p, sig) in zip(pairs_order, holm_results):
        pairwise[alg]["p_value_holm"] = float(adj_p)
        pairwise[alg]["is_significant"] = bool(sig)
        a12 = pairwise[alg]["a12"]
        mag = pairwise[alg]["a12_magnitude"]
        print(f"  {alg:10s} vs NSGA3: raw p={pairwise[alg]['p_value_raw']:.4f}, "
              f"Holm p={adj_p:.4f} ({'SIG' if sig else 'ns'}), A12={a12:.3f} ({mag})")

    # Save JSON artifact
    payload = {
        "metadata": {
            "source_file": SOURCE.relative_to(ROOT).as_posix(),
            "n_instances": len(clean_rows),
            "algorithms": ALGORITHMS,
            "metric": "IGD+ (lower is better)",
        },
        "friedman": {
            "statistic": float(friedman_adv["statistic"]),
            "p_value": float(friedman_adv["p_value"]),
            "kendall_w": float(kendall_w),
            "average_ranks": friedman_adv["average_ranks"],
        },
        "pairwise_vs_nsga3": pairwise,
        "clean_rows": clean_rows,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {OUT_JSON}")

    # Generate LaTeX scientific table
    tex_out = []
    tex_out.append(r"\begin{table*}[t]")
    tex_out.append(r"\centering\small")
    tex_out.append(r"\caption{Empirical Convergence Performance ($\mathrm{IGD}^+$ Mean) Across 21 Clean Many-Objective Benchmark Instances on the Santos Dumont Supercomputer.}")
    tex_out.append(r"\label{tab:sdumont_scientific_results}")
    tex_out.append(r"\begin{tabular}{llcccc}")
    tex_out.append(r"\toprule")
    tex_out.append(r"Problem & $M$ & NSGA-III (Baseline) & RVEA & cMOEA/CD & MaACO \\")
    tex_out.append(r"\midrule")
    for r in clean_rows:
        n3 = f"{r['NSGA3']['igd_plus']:.4f}"
        rv = f"{r['RVEA']['igd_plus']:.4f}"
        cm = f"{r['cmoea_cd']['igd_plus']:.4f}"
        ma = f"{r['MaACO']['igd_plus']:.4f}"
        # Bold the minimum
        vals = [r[a]["igd_plus"] for a in ALGORITHMS]
        min_idx = int(np.argmin(vals))
        formatted = [n3, rv, cm, ma]
        formatted[min_idx] = r"\textbf{" + formatted[min_idx] + "}"
        tex_out.append(f"{r['problem']} & {r['M']} & {formatted[0]} & {formatted[1]} & {formatted[2]} & {formatted[3]} \\\\")
    tex_out.append(r"\midrule")
    # Add average ranks
    rank_values = [friedman_adv["average_ranks"][alg] for alg in ALGORITHMS]
    ranks_fmt = [f"{value:.2f}" for value in rank_values]
    best_rank_idx = int(np.argmin(rank_values))      # lowest average rank is best
    ranks_fmt[best_rank_idx] = r"\textbf{" + ranks_fmt[best_rank_idx] + "}"
    tex_out.append(f"\\multicolumn{{2}}{{l}}{{Average Friedman Rank (lower is better)}} & {ranks_fmt[0]} & {ranks_fmt[1]} & {ranks_fmt[2]} & {ranks_fmt[3]} \\\\")
    tex_out.append(f"\\multicolumn{{6}}{{l}}{{\\footnotesize Friedman $\\chi^2_F = {friedman_adv['statistic']:.2f}$ ($p = {friedman_adv['p_value']:.4f}$), Kendall's $W = {kendall_w:.3f}$.}} \\\\")
    tex_out.append(r"\bottomrule")
    tex_out.append(r"\end{tabular}")
    tex_out.append(r"\end{table*}")

    OUT_TEX.write_text("\n".join(tex_out))
    print(f"wrote {OUT_TEX}")


if __name__ == "__main__":
    main()
