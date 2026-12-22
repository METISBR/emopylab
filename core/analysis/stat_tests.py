from __future__ import annotations

import importlib.util
import math
from typing import Any, Sequence

import numpy as np

# ``scipy.stats`` takes most of a second to load, so only its presence is checked here; the first test imports it.
try:
    if importlib.util.find_spec("scipy.stats") is None:
        raise ImportError("No module named 'scipy.stats'")
    SCIPY_STATS_AVAILABLE = True
    SCIPY_STATS_ERROR = ""
except Exception as exc:  # noqa: BLE001
    SCIPY_STATS_AVAILABLE = False
    SCIPY_STATS_ERROR = str(exc)


def _scipy_wilcoxon(*args: Any, **kwargs: Any) -> Any:
    from scipy.stats import wilcoxon

    return wilcoxon(*args, **kwargs)


def _scipy_friedmanchisquare(*args: Any, **kwargs: Any) -> Any:
    from scipy.stats import friedmanchisquare

    return friedmanchisquare(*args, **kwargs)


def _float_or_nan(value: Any) -> float:
    try:
        return float(value)
    except Exception:  # noqa: BLE001
        return float("nan")


def _finite_array(values: Sequence[float] | np.ndarray) -> np.ndarray:
    data = np.asarray(values, dtype=float).reshape(-1)
    if data.size == 0:
        return np.asarray([], dtype=float)
    return data[np.isfinite(data)]


def _mean_std(values: Sequence[float] | np.ndarray) -> tuple[float, float]:
    data = _finite_array(values)
    if data.size == 0:
        return float("nan"), float("nan")
    return float(np.mean(data)), float(np.std(data, ddof=0))


def _rank_average(values: Sequence[float] | np.ndarray, *, descending: bool = False) -> np.ndarray:
    data = np.asarray(values, dtype=float).reshape(-1)
    if descending:
        data = -data
    order = np.argsort(data, kind="mergesort")
    ranks = np.empty(data.size, dtype=float)
    i = 0
    while i < data.size:
        j = i
        left = float(data[order[i]])
        while j + 1 < data.size and math.isclose(
            float(data[order[j + 1]]),
            left,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            j += 1
        avg_rank = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def _rank_biserial(oriented_diff: np.ndarray) -> float:
    diff = np.asarray(oriented_diff, dtype=float).reshape(-1)
    diff = diff[np.isfinite(diff)]
    if diff.size == 0:
        return float("nan")
    non_zero = ~np.isclose(diff, 0.0, rtol=1e-12, atol=1e-12)
    diff = diff[non_zero]
    if diff.size == 0:
        return 0.0
    ranks = _rank_average(np.abs(diff))
    w_plus = float(np.sum(ranks[diff > 0]))
    w_minus = float(np.sum(ranks[diff < 0]))
    total = w_plus + w_minus
    if not math.isfinite(total) or total <= 0.0:
        return float("nan")
    return (w_plus - w_minus) / total


def _format_float(value: float, *, fmt: str) -> str:
    if value is None or not math.isfinite(float(value)):
        return "--"
    return format(float(value), fmt)


def run_wilcoxon(
    values_algo: Sequence[float],
    values_ref: Sequence[float],
    *,
    alpha: float = 0.05,
    higher_better: bool = False,
    min_samples: int = 5,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "available": bool(SCIPY_STATS_AVAILABLE),
        "n": 0,
        "mean": float("nan"),
        "std": float("nan"),
        "ref_mean": float("nan"),
        "ref_std": float("nan"),
        "statistic": float("nan"),
        "p_value": float("nan"),
        "effect": float("nan"),
        "decision": "?",
        "error": "",
    }

    algo = np.asarray(values_algo, dtype=float).reshape(-1)
    ref = np.asarray(values_ref, dtype=float).reshape(-1)
    if algo.size == 0 or ref.size == 0:
        result["error"] = "No data available for Wilcoxon."
        return result

    n = min(algo.size, ref.size)
    algo = algo[:n]
    ref = ref[:n]
    valid = np.isfinite(algo) & np.isfinite(ref)
    algo = algo[valid]
    ref = ref[valid]
    result["n"] = int(algo.size)
    result["mean"], result["std"] = _mean_std(algo)
    result["ref_mean"], result["ref_std"] = _mean_std(ref)

    min_required = max(2, int(min_samples))
    if algo.size < min_required:
        result["error"] = f"Insufficient paired samples (n={algo.size}, required>={min_required})."
        return result

    oriented_diff = (algo - ref) if higher_better else (ref - algo)
    result["effect"] = _rank_biserial(oriented_diff)

    if np.all(np.isclose(oriented_diff, 0.0, rtol=1e-12, atol=1e-12)):
        result["p_value"] = 1.0
        result["decision"] = "="
        return result

    if not SCIPY_STATS_AVAILABLE:
        result["error"] = "scipy is not available."
        return result

    try:
        _stat, p_raw = _scipy_wilcoxon(
            algo,
            ref,
            alternative="two-sided",
            zero_method="wilcox",
            correction=False,
        )
        p_value = _float_or_nan(p_raw)
    except Exception as exc:  # noqa: BLE001
        result["error"] = str(exc)
        return result

    # W = min(W+, W-): the smaller of the two signed-rank sums (two-sided test, zero differences dropped).
    result["statistic"] = _float_or_nan(_stat)
    result["p_value"] = p_value
    if not math.isfinite(p_value):
        result["error"] = "Wilcoxon returned non-finite p-value."
        return result

    if p_value >= float(alpha):
        result["decision"] = "="
        return result

    diff_mean = float(np.mean(oriented_diff))
    if diff_mean > 0:
        result["decision"] = "+"
    elif diff_mean < 0:
        result["decision"] = "-"
    else:
        result["decision"] = "="
    return result


def run_friedman(
    blocks: Sequence[Sequence[float]],
    *,
    alpha: float = 0.05,
    higher_better: bool = False,
    min_blocks: int = 5,
) -> dict[str, Any]:
    data = np.asarray(blocks, dtype=float)
    if data.ndim != 2:
        data = np.asarray([], dtype=float).reshape(0, 0)

    if data.size > 0:
        valid_rows = np.all(np.isfinite(data), axis=1)
        data = data[valid_rows]

    n_blocks = int(data.shape[0]) if data.ndim == 2 else 0
    n_algorithms = int(data.shape[1]) if data.ndim == 2 else 0

    result: dict[str, Any] = {
        "available": bool(SCIPY_STATS_AVAILABLE),
        "n_blocks": n_blocks,
        "n_algorithms": n_algorithms,
        "statistic": float("nan"),
        "df": max(0, n_algorithms - 1),
        "p_value": float("nan"),
        "kendall_w": float("nan"),
        "avg_ranks": [],
        "decisions": [],
        "control_index": -1,
        "posthoc": [],
        "posthoc_method": "",
        "error": "",
    }

    if n_algorithms < 3:
        result["error"] = "Friedman requires at least 3 algorithms."
        return result

    min_required = max(2, int(min_blocks))
    if n_blocks < min_required:
        result["error"] = f"Insufficient aligned blocks (n={n_blocks}, required>={min_required})."
        return result

    rank_sum: np.ndarray = np.zeros(n_algorithms, dtype=float)
    for row in data:
        rank_sum += _rank_average(row, descending=higher_better)
    avg_ranks = rank_sum / float(n_blocks)
    result["avg_ranks"] = [float(v) for v in avg_ranks]

    centered = rank_sum - (n_blocks * (n_algorithms + 1) / 2.0)
    # Ties lower the largest sum of squares that the ranks can reach (same correction as in the Friedman statistic).
    ties = sum(float(np.sum(count**3 - count)) for count in (np.unique(row, return_counts=True)[1] for row in data))
    denom = (n_blocks**2) * (n_algorithms**3 - n_algorithms) - n_blocks * ties
    if denom > 0:
        result["kendall_w"] = float(12.0 * np.sum(centered * centered) / denom)

    if not SCIPY_STATS_AVAILABLE:
        result["error"] = "scipy is not available."
        result["decisions"] = ["="] * n_algorithms
        return result

    try:
        cols = [np.asarray(data[:, i], dtype=float) for i in range(n_algorithms)]
        _stat, p_raw = _scipy_friedmanchisquare(*cols)
        p_value = _float_or_nan(p_raw)
    except Exception as exc:  # noqa: BLE001
        result["error"] = str(exc)
        result["decisions"] = ["="] * n_algorithms
        return result

    result["statistic"] = _float_or_nan(_stat)
    result["p_value"] = p_value
    if not math.isfinite(p_value) or p_value >= float(alpha):
        result["decisions"] = ["="] * n_algorithms
        return result

    # Post-hoc: the algorithm with the best average rank is the control; every other algorithm is compared with it
    # by a Wilcoxon signed-rank test over the blocks, with Holm's step-down correction over the family.
    #   "-"  significantly worse than the control;
    #   "="  not distinguishable from the control;
    #   "+"  the control, when at least one algorithm is significantly worse than it.
    from core.analysis.stat_tests_advanced import holm_bonferroni_correction

    control = int(np.argmin(avg_ranks))
    others = [i for i in range(n_algorithms) if i != control]
    raw: list[float] = []
    for i in others:
        try:
            diff = data[:, i] - data[:, control]
            p_i = 1.0 if not np.any(diff != 0.0) else _float_or_nan(_scipy_wilcoxon(data[:, i], data[:, control]).pvalue)
        except Exception:  # noqa: BLE001
            p_i = float("nan")
        raw.append(p_i if math.isfinite(p_i) else 1.0)
    corrected = holm_bonferroni_correction(raw, alpha=float(alpha))
    decisions = ["="] * n_algorithms
    posthoc: list[dict[str, Any]] = []
    for i, p_raw, (p_holm, significant) in zip(others, raw, corrected):
        if significant:
            decisions[i] = "-"
        posthoc.append({"algorithm_index": int(i), "p_value": float(p_raw), "p_value_holm": float(p_holm),
                        "significant": bool(significant)})
    if any(d == "-" for d in decisions):
        decisions[control] = "+"
    result["decisions"] = decisions
    result["control_index"] = control
    result["posthoc"] = posthoc
    result["posthoc_method"] = "Wilcoxon signed-rank vs best-ranked algorithm, Holm correction"
    return result


def summarize_stat_results(
    *,
    method: str,
    metric_name: str,
    alpha: float,
    backend_label: str,
    rows: Sequence[dict[str, Any]],
    higher_better: bool,
    reference_algorithm: str = "",
    note: str = "",
    global_p_value: float | None = None,
    global_effect: float | None = None,
) -> dict[str, Any]:
    method_norm = str(method).strip().lower() or "none"
    if method_norm == "wilcoxon":
        method_label = "Wilcoxon vs reference"
    elif method_norm == "friedman":
        method_label = "Friedman rank global"
    else:
        method_label = "Detailed trials"

    direction_text = "higher-better" if higher_better else "lower-better"
    header_parts = [
        "EmoPyLab | Statistical Validation",
        f"Method={method_label}",
        f"Metric={metric_name}",
        f"alpha={float(alpha):.3g}",
        f"Backend={backend_label}",
        f"Direction={direction_text}",
    ]
    if reference_algorithm:
        header_parts.append(f"Reference={reference_algorithm}")
    if global_p_value is not None and math.isfinite(float(global_p_value)):
        header_parts.append(f"global p={float(global_p_value):.4g}")
    if global_effect is not None and math.isfinite(float(global_effect)):
        header_parts.append(f"global effect={float(global_effect):.4g}")
    if note:
        header_parts.append(note)
    header_text = " | ".join(header_parts)

    normalized_rows: list[dict[str, Any]] = []
    for raw in rows:
        mean = _float_or_nan(raw.get("mean"))
        std = _float_or_nan(raw.get("std"))
        p_value = _float_or_nan(raw.get("p_value"))
        effect = _float_or_nan(raw.get("effect"))
        normalized_rows.append(
            {
                "algorithm": str(raw.get("algorithm", "")),
                "n": int(raw.get("n", 0)),
                "mean": mean,
                "std": std,
                "p_value": p_value,
                "effect": effect,
                "decision": str(raw.get("decision", "?")),
                "mean_std_text": "--" if not math.isfinite(mean) else f"{mean:.4g} +- {std:.2g}",
                "p_value_text": _format_float(p_value, fmt=".4g"),
                "effect_text": _format_float(effect, fmt=".4g"),
            }
        )

    return {
        "method": method_norm,
        "metric_name": metric_name,
        "alpha": float(alpha),
        "backend_label": backend_label,
        "higher_better": bool(higher_better),
        "reference_algorithm": reference_algorithm,
        "columns": ["Algorithm", "N", "Mean+-Std", "p-value", "Effect", "Decision"],
        "rows": normalized_rows,
        "header_text": header_text,
        "note": note,
        "global_p_value": _float_or_nan(global_p_value) if global_p_value is not None else float("nan"),
        "global_effect": _float_or_nan(global_effect) if global_effect is not None else float("nan"),
    }


def export_latex_statistical_table(
    table_data: dict[str, Any],
    caption: str = "Statistical comparison of algorithm performance.",
    label: str = "tab:stat_comparison",
) -> str:
    """Converts statistical test outcomes into publication-ready IEEE/Elsevier LaTeX tables."""
    rows = table_data.get("rows", [])
    metric = table_data.get("metric", "Indicator")
    method = table_data.get("method", "Statistical Test")

    latex_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\resizebox{\textwidth}{!}{",
        r"\begin{tabular}{lccccr}",
        r"\toprule",
        r"\textbf{Algorithm} & \textbf{Sample Size ($N$)} & \textbf{Mean $\pm$ Std. Dev.} & \textbf{$p$-value} & \textbf{Effect Size} & \textbf{Decision} \\",
        r"\midrule",
    ]

    for row in rows:
        algo = row.get("algorithm", "").replace("_", r"\_")
        n = row.get("n", "--")
        mean_std = row.get("mean_std_text", "--").replace("+-", r"\pm")
        p_val = row.get("p_value_text", "--")
        effect = row.get("effect_text", "--")
        decision = row.get("decision", "=")

        dec_symbol = decision
        if decision == "+":
            dec_symbol = r"\textbf{+}"
        elif decision == "-":
            dec_symbol = r"\textbf{--}"
        elif decision == "=":
            dec_symbol = r"$\approx$"

        latex_lines.append(f"{algo} & {n} & {mean_std} & {p_val} & {effect} & {dec_symbol} \\\\")

    latex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"}",
        r"\end{table*}",
    ])
    return "\n".join(latex_lines)


HIGHER_IS_BETTER_METRICS = frozenset({"hv", "hv_fast", "hypervolume", "nhv"})


def _instance_label(problem: str, n_obj: Any) -> str:
    try:
        return f"{problem} (M={int(n_obj)})"
    except (TypeError, ValueError):
        return str(problem)


def load_campaign_samples(results_dir: str, metric: str = "igd_plus") -> dict[str, dict[str, dict[int, float]]]:
    """Read run sidecars (``meta_*.json``, searched recursively) into ``{instance: {algorithm: {seed: value}}}``.

    An instance is a problem at a given number of objectives. Runs without a finite value of ``metric`` are skipped.
    """
    import json
    from pathlib import Path

    samples: dict[str, dict[str, dict[int, float]]] = {}
    for meta_file in sorted(Path(results_dir).rglob("meta_*.json")):
        try:
            with open(meta_file, "r", encoding="utf-8") as handle:
                record = json.load(handle)
            value = float(record.get("metrics", {}).get(metric, float("nan")))
            seed = int(record.get("seed", record.get("run_index", 0)))
        except Exception:  # noqa: BLE001
            continue
        if not math.isfinite(value):
            continue
        instance = _instance_label(str(record.get("problem_name", "Unknown")), record.get("n_obj"))
        algorithm = str(record.get("algorithm_name", "Unknown"))
        samples.setdefault(instance, {}).setdefault(algorithm, {})[seed] = value
    return samples


def analyze_campaign(
    results_dir: str,
    *,
    metric: str = "igd_plus",
    reference: str | None = None,
    alpha: float = 0.05,
    higher_better: bool | None = None,
) -> dict[str, Any]:
    """Full non-parametric analysis of a campaign directory.

    Per instance, every algorithm is compared with the ``reference`` algorithm by a Wilcoxon signed-rank test on
    the runs that share a seed, the p-values of the instance are Holm-Bonferroni corrected, and the Vargha-Delaney
    A12 effect size is reported (probability that the algorithm's value exceeds the reference's). Decisions:
    ``+`` significantly better than the reference, ``-`` significantly worse, ``=`` no significant difference.
    Across instances, the mean values feed a Friedman test with average ranks and Kendall's W, and the decisions
    are tallied into win/tie/loss counts.
    """
    from core.analysis.stat_tests_advanced import holm_bonferroni_correction, vargha_delaney_a12

    if higher_better is None:
        higher_better = metric.lower() in HIGHER_IS_BETTER_METRICS
    samples = load_campaign_samples(results_dir, metric)
    algorithms = sorted({algo for per_algo in samples.values() for algo in per_algo})
    report: dict[str, Any] = {
        "metric": metric,
        "higher_better": bool(higher_better),
        "alpha": float(alpha),
        "algorithms": algorithms,
        "reference": None,
        "instances": [],
        "win_tie_loss": {},
        "friedman": {},
    }
    if not algorithms:
        report["error"] = f"No run sidecar with a finite '{metric}' value was found in {results_dir}."
        return report

    if reference is None or reference not in algorithms:
        if reference is not None:
            report["warning"] = f"Reference '{reference}' not found; using '{algorithms[0]}'."
        reference = algorithms[0]
    report["reference"] = reference
    tallies = {algo: {"win": 0, "tie": 0, "loss": 0} for algo in algorithms if algo != reference}

    mean_blocks: list[list[float]] = []
    for instance in sorted(samples):
        per_algo = samples[instance]
        row: dict[str, Any] = {"instance": instance, "algorithms": {}}
        ref_runs = per_algo.get(reference, {})
        pending: list[tuple[str, float]] = []
        for algo in algorithms:
            runs = per_algo.get(algo, {})
            values = [runs[seed] for seed in sorted(runs)]
            mean, std = _mean_std(values)
            cell: dict[str, Any] = {"n": len(values), "mean": mean, "std": std,
                                    "median": float(np.median(values)) if values else float("nan")}
            if algo != reference and runs and ref_runs:
                common = sorted(set(runs) & set(ref_runs))
                test = run_wilcoxon([runs[s] for s in common], [ref_runs[s] for s in common],
                                    alpha=alpha, higher_better=bool(higher_better))
                a12, magnitude = vargha_delaney_a12(np.asarray(values), np.asarray(list(ref_runs.values())))
                cell.update({
                    "n_paired": len(common),
                    "wilcoxon_statistic": test["statistic"],
                    "p_value": test["p_value"],
                    "rank_biserial": test["effect"],
                    "a12": float(a12),
                    "a12_magnitude": magnitude,
                    "raw_decision": test["decision"],
                    "error": test["error"],
                })
                pending.append((algo, test["p_value"]))
            row["algorithms"][algo] = cell

        corrected = holm_bonferroni_correction([p for _, p in pending], alpha=alpha)
        for (algo, _), (p_holm, significant) in zip(pending, corrected):
            cell = row["algorithms"][algo]
            cell["p_value_holm"] = float(p_holm)
            decision = cell["raw_decision"] if significant and cell["raw_decision"] in {"+", "-"} else "="
            cell["decision"] = decision
            tallies[algo]["win" if decision == "+" else "loss" if decision == "-" else "tie"] += 1

        means = [row["algorithms"][algo]["mean"] for algo in algorithms]
        finite = [m for m in means if math.isfinite(m)]
        if finite:
            best = max(finite) if higher_better else min(finite)
            row["best"] = [algo for algo, m in zip(algorithms, means)
                           if math.isfinite(m) and math.isclose(m, best, rel_tol=1e-12, abs_tol=1e-15)]
        if len(finite) == len(algorithms):
            mean_blocks.append(means)
        report["instances"].append(row)

    report["win_tie_loss"] = tallies
    friedman = run_friedman(mean_blocks, alpha=alpha, higher_better=bool(higher_better)) if len(algorithms) >= 3 \
        else {"error": "Friedman requires at least 3 algorithms.", "avg_ranks": []}
    report["friedman"] = {
        "n_blocks": len(mean_blocks),
        "statistic": friedman.get("statistic", float("nan")),
        "df": friedman.get("df", max(0, len(algorithms) - 1)),
        "p_value": friedman.get("p_value", float("nan")),
        "kendall_w": friedman.get("kendall_w", float("nan")),
        "average_ranks": dict(zip(algorithms, friedman.get("avg_ranks", []))),
        "error": friedman.get("error", ""),
    }
    return report


def _latex_escape(text: str) -> str:
    return str(text).replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


def campaign_latex_table(
    report: dict[str, Any],
    caption: str | None = None,
    label: str = "tab:campaign_statistics",
) -> str:
    """Booktabs table of a campaign report: mean and standard deviation per instance and algorithm, best mean in
    bold, Holm-corrected Wilcoxon decision against the reference (+, $\\approx$, $-$), then win/tie/loss counts,
    average Friedman ranks and the omnibus statistics."""
    algorithms: list[str] = list(report.get("algorithms", []))
    reference = report.get("reference")
    metric = _latex_escape(str(report.get("metric", "metric")))
    symbol = {"+": "$+$", "-": "$-$", "=": r"$\approx$"}
    if caption is None:
        direction = "higher" if report.get("higher_better") else "lower"
        caption = (f"Mean and standard deviation of {metric} ({direction} is better). Symbols give the "
                   f"Holm-corrected Wilcoxon signed-rank decision against {_latex_escape(str(reference))} "
                   f"at $\\alpha={float(report.get('alpha', 0.05)):g}$.")

    lines = [
        r"\begin{table*}[t]",
        r"\centering\small",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\begin{tabular}{l" + "c" * len(algorithms) + "}",
        r"\toprule",
        "Instance & " + " & ".join(
            _latex_escape(a) + (" (ref.)" if a == reference else "") for a in algorithms) + r" \\",
        r"\midrule",
    ]
    for row in report.get("instances", []):
        cells = []
        for algo in algorithms:
            cell = row["algorithms"].get(algo, {})
            mean, std = cell.get("mean", float("nan")), cell.get("std", float("nan"))
            if not math.isfinite(float(mean)):
                cells.append("--")
                continue
            text = f"{mean:.4e} $\\pm$ {std:.2e}"
            if algo in row.get("best", []):
                text = r"\textbf{" + text + "}"
            if algo != reference and "decision" in cell:
                text += " " + symbol.get(cell["decision"], "")
            cells.append(text)
        lines.append(_latex_escape(row["instance"]) + " & " + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")

    wtl = report.get("win_tie_loss", {})
    lines.append("$+/\\approx/-$ & " + " & ".join(
        "--" if algo == reference or algo not in wtl
        else f"{wtl[algo]['win']}/{wtl[algo]['tie']}/{wtl[algo]['loss']}" for algo in algorithms) + r" \\")
    friedman = report.get("friedman", {})
    ranks = friedman.get("average_ranks", {})
    if ranks:
        best_rank = min(ranks.values())
        lines.append("Average rank & " + " & ".join(
            (r"\textbf{" + f"{ranks[a]:.2f}" + "}") if math.isclose(ranks[a], best_rank) else f"{ranks[a]:.2f}"
            for a in algorithms) + r" \\")
    stat, p_value, w = (friedman.get(k, float("nan")) for k in ("statistic", "p_value", "kendall_w"))
    if all(math.isfinite(float(v)) for v in (stat, p_value, w)):
        lines.append(
            f"\\multicolumn{{{len(algorithms) + 1}}}{{l}}{{\\footnotesize Friedman $\\chi^2_F = {stat:.2f}$ "
            f"(df $= {int(friedman.get('df', 0))}$, $p = {p_value:.4g}$) over {int(friedman.get('n_blocks', 0))} "
            f"instances; Kendall's $W = {w:.3f}$.}} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    return "\n".join(lines)


def analyze_directory_and_export_latex(
    results_dir: str,
    export_latex: bool | str = True,
    metric: str = "igd_plus",
    reference: str | None = None,
    alpha: float = 0.05,
) -> str:
    """Run :func:`analyze_campaign` on a directory of run sidecars and return the LaTeX table.

    ``export_latex`` may be a file path: the table is then written there (and a JSON report next to it) instead of
    being printed.
    """
    import json
    from pathlib import Path

    if not Path(results_dir).exists():
        print(f"[!] Directory '{results_dir}' does not exist.")
        return ""
    report = analyze_campaign(results_dir, metric=metric, reference=reference, alpha=alpha)
    if report.get("error"):
        print(f"[!] {report['error']}")
        return ""

    print(f"[*] {metric}: {len(report['instances'])} instance(s), {len(report['algorithms'])} algorithm(s), "
          f"reference = {report['reference']}")
    for algo, tally in report["win_tie_loss"].items():
        print(f"    {algo} vs {report['reference']}: +{tally['win']} / ={tally['tie']} / -{tally['loss']}")
    friedman = report["friedman"]
    if friedman.get("error"):
        print(f"    Friedman: {friedman['error']}")
    else:
        print(f"    Friedman chi2 = {friedman['statistic']:.4f} (df = {friedman['df']}), "
              f"p = {friedman['p_value']:.4g}, Kendall's W = {friedman['kendall_w']:.4f}")

    latex_table = campaign_latex_table(report)
    if isinstance(export_latex, str) and export_latex.strip():
        out_path = Path(export_latex)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(latex_table + "\n", encoding="utf-8")
        out_path.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[+] LaTeX table written to {out_path} (report: {out_path.with_suffix('.json')})")
    elif export_latex:
        print(latex_table)
    return latex_table
