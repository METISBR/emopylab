"""Reproducible HV/IGD comparison of SSWCMA, NSGA-II and NSGA-III on DTLZ.

HV is a seeded Monte Carlo estimate for M >= 4. The framework's DTLZ5
Pareto-front sample is heuristic; neither caveat supports a claim of superiority.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.engine.runner import run_single_optimization  # noqa: E402
from metrics.indicators import HV, IGD  # noqa: E402
from problems.many.dtlz import DTLZ1, DTLZ2, DTLZ5  # noqa: E402

PROBLEMS = ("DTLZ1", "DTLZ2", "DTLZ5")
OBJECTIVE_COUNTS = (5, 10)
ALGORITHMS = ("sswcma", "nsga2", "nsga3")
POP_SIZE = 100
HV_SAMPLE_NUM = 32768
NOTES = (
    "HV is seeded approximate Monte Carlo for M>=4, sampled in a per-front box; "
    "DTLZ5's native Pareto front is heuristic; framework DTLZ definitions and this shared evaluation "
    "budget are not a reproduction of the paper's experiment. Do not infer superiority from this campaign."
)


def _validate_axes(problems: list[str], ms: list[int], reps: int, budget: int) -> None:
    if not isinstance(problems, list) or not problems or any(p not in PROBLEMS for p in problems):
        raise ValueError(f"problems must be a nonempty list selected from {PROBLEMS}")
    if len(set(problems)) != len(problems):
        raise ValueError("problems must be unique")
    if not isinstance(ms, list) or not ms or any(type(m) is not int or m not in OBJECTIVE_COUNTS for m in ms):
        raise ValueError(f"ms must be a nonempty list selected from {OBJECTIVE_COUNTS}")
    if len(set(ms)) != len(ms):
        raise ValueError("ms must be unique")
    if type(reps) is not int or reps < 1:
        raise ValueError("reps must be an integer >= 1")
    if type(budget) is not int or budget < 100:
        raise ValueError("budget must be an integer >= 100")


def _pareto_front(problem: str, m: int) -> np.ndarray:
    problem_type = {"DTLZ1": DTLZ1, "DTLZ2": DTLZ2, "DTLZ5": DTLZ5}[problem]
    instance = problem_type(n_var=m + 4, n_obj=m)
    pf = np.asarray(instance.pareto_front(), dtype=float)
    if pf.ndim != 2 or pf.shape[0] == 0 or pf.shape[1] != m or not np.isfinite(pf).all():
        raise RuntimeError(f"Invalid Pareto front for {problem} M={m}")
    return pf


def run_quality(problems: list[str], ms: list[int], reps: int, budget: int) -> dict[str, Any]:
    """Run all requested cases and return strict-JSON-compatible scores and metadata."""
    _validate_axes(problems, ms, reps, budget)
    cases: list[dict[str, Any]] = []
    for problem in problems:
        for m in ms:
            n_var = m + 4
            pf = _pareto_front(problem, m)
            ref = np.full(m, 0.55 if problem == "DTLZ1" else 1.1, dtype=float)
            igd = IGD(pf)
            hv = HV(ref_point=ref, sample_num=HV_SAMPLE_NUM)
            rows: list[dict[str, Any]] = []
            for algorithm in ALGORITHMS:
                for seed in range(reps):
                    result = run_single_optimization(
                        algorithm, problem, pop_size=POP_SIZE, n_var=n_var, n_obj=m,
                        seed=seed, termination=("n_eval", budget),
                    )
                    context = f"{problem} M={m} {algorithm} seed={seed}"
                    if not result.success:
                        raise RuntimeError(f"Optimization failed: {context}: {result.error_message}")
                    F = np.asarray(result.F, dtype=float)
                    X = np.asarray(result.X, dtype=float)
                    n_eval = int(result.n_eval)
                    if n_eval <= 0 or n_eval > budget:
                        raise RuntimeError(f"Invalid evaluation count {n_eval} (budget={budget}): {context}")
                    if (F.ndim != 2 or F.shape[0] == 0 or F.shape[1] != m
                            or not np.isfinite(F).all()):
                        raise RuntimeError(f"Invalid objective result: {context}")
                    if X.ndim != 2 or X.shape != (F.shape[0], n_var) or not np.isfinite(X).all():
                        raise RuntimeError(
                            f"Invalid decision result: X shape {X.shape} != {(F.shape[0], n_var)}: {context}")
                    hv_value = float(hv.do(F))
                    igd_value = float(igd.do(F))
                    if (not math.isfinite(hv_value) or not math.isfinite(igd_value)
                            or hv_value < 0.0 or igd_value < 0.0):
                        raise RuntimeError(f"Invalid HV/IGD metrics: {context}")
                    rows.append({
                        "algorithm": algorithm,
                        "seed": seed,
                        "n_eval": n_eval,
                        "n_solutions": int(len(F)),
                        "hv": hv_value,
                        "igd": igd_value,
                    })
            summary = {
                algorithm: {
                    "median_hv": float(np.median([r["hv"] for r in rows if r["algorithm"] == algorithm])),
                    "median_igd": float(np.median([r["igd"] for r in rows if r["algorithm"] == algorithm])),
                }
                for algorithm in ALGORITHMS
            }
            cases.append({
                "problem": problem,
                "n_obj": m,
                "n_var": n_var,
                "hv_ref_point": ref.tolist(),
                "runs": rows,
                "summary": summary,
            })
    return {
        "budget": budget,
        "pop_size": POP_SIZE,
        "hv_sample_num": HV_SAMPLE_NUM,
        "notes": NOTES,
        "cases": cases,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problems", nargs="+", choices=PROBLEMS, default=list(PROBLEMS))
    parser.add_argument("--ms", nargs="+", type=int, choices=OBJECTIVE_COUNTS, default=list(OBJECTIVE_COUNTS))
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--budget", type=int, default=25000)
    parser.add_argument("--out", type=Path, default=ROOT / "resultados" / "sswcma_quality_benchmark.json")
    args = parser.parse_args(argv)
    if len(set(args.problems)) != len(args.problems):
        parser.error("--problems values must be unique")
    if len(set(args.ms)) != len(args.ms):
        parser.error("--ms values must be unique")
    try:
        payload = run_quality(args.problems, args.ms, args.reps, args.budget)
        encoded = json.dumps(payload, indent=2, allow_nan=False) + "\n"
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(encoded, encoding="utf-8")
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
