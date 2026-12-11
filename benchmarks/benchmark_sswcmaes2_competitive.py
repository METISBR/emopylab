"""Three-stage competitive benchmark for SSWCMAES2 on native DTLZ1 M=5."""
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

BASELINE_SOURCE = Path("/tmp/sswcmaes2-competitive/baseline.json")
CONFIGS = [
    {"sigma0": 0.1, "grad_batch": 8},
    {"sigma0": 0.1, "grad_batch": 0},
    {"sigma0": 0.2, "grad_batch": 8},
    {"sigma0": 0.2, "grad_batch": 0},
]
POP_SIZE, BUDGET, N_VAR, N_OBJ = 100, 40000, 9, 5
REF_POINT = np.full(N_OBJ, 0.55)
SCHEMA = "sswcmaes2-competitive-v1"


def _strict_load(path: Path) -> dict[str, Any]:
    def reject_constant(value: str) -> None:
        raise ValueError(f"non-finite JSON constant {value}")
    data = json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top-level JSON value must be an object")
    return data


def _validate_run(row: Any, *, context: str) -> None:
    required = {"algorithm", "seed", "n_eval", "n_solutions", "X", "F", "delta_p", "hv_fast"}
    if not isinstance(row, dict) or not required.issubset(row):
        raise ValueError(f"{context}: invalid run record or missing {sorted(required)}")
    if type(row["seed"]) is not int or type(row["n_eval"]) is not int or not POP_SIZE <= row["n_eval"] <= BUDGET:
        raise ValueError(f"{context}: invalid seed/evaluation count")
    X, F = np.asarray(row["X"], dtype=float), np.asarray(row["F"], dtype=float)
    if X.ndim != 2 or X.shape != (row["n_solutions"], N_VAR) or not np.isfinite(X).all():
        raise ValueError(f"{context}: invalid X shape or values")
    if F.ndim != 2 or F.shape != (row["n_solutions"], N_OBJ) or not np.isfinite(F).all():
        raise ValueError(f"{context}: invalid F shape or values")
    for key in ("delta_p", "hv_fast"):
        if not isinstance(row[key], (int, float)) or not math.isfinite(row[key]) or row[key] < 0:
            raise ValueError(f"{context}: invalid {key}")


def _read_pf() -> np.ndarray:
    from problems.many.dtlz import DTLZ1
    pf = np.asarray(DTLZ1(n_obj=N_OBJ, n_var=N_VAR).pareto_front(), dtype=float)
    if pf.ndim != 2 or pf.shape[1] != N_OBJ or not len(pf) or not np.isfinite(pf).all():
        raise RuntimeError("native DTLZ1 returned invalid Pareto front")
    return pf


def _metrics(F: np.ndarray, pf: np.ndarray) -> tuple[float, float]:
    from metrics.community_metrics import _deltap_value
    from metrics.hv_fast_mc import HV_fast_MC
    return (float(_deltap_value(F, pf)),
            float(HV_fast_MC(F, pf, sample_num=100000, seed=1, ref_point=REF_POINT, mode="raw")))


def _run(algorithm: str, seed: int, config: dict[str, Any] | None = None, pf: np.ndarray | None = None) -> dict[str, Any]:
    from core.optimize import minimize
    from problems.many.dtlz import DTLZ1
    from algorithms.sswcmaes2.sswcmaes2 import SSWCMAES2
    from algorithms.nsga3.nsga3 import NSGA3
    from util.ref_dirs import get_reference_directions

    if algorithm == "nsga3":
        dirs = get_reference_directions("mud", n_obj=N_OBJ, n_points=POP_SIZE)
        if len(dirs) != POP_SIZE:
            raise RuntimeError(f"NSGA-III reference direction count {len(dirs)} != {POP_SIZE}")
        solver = NSGA3(ref_dirs=dirs, pop_size=POP_SIZE)
    elif algorithm == "sswcmaes2":
        if config is None:
            raise ValueError("SSWCMAES2 run requires config")
        solver = SSWCMAES2(pop_size=POP_SIZE, n_obj=N_OBJ, lam_per_niche=4, **config)
    else:
        raise ValueError(f"unknown algorithm: {algorithm}")
    problem = DTLZ1(n_obj=N_OBJ, n_var=N_VAR)
    pf = _read_pf() if pf is None else pf
    result = minimize(problem, solver, ("n_eval", BUDGET), seed=seed, verbose=False)
    if result.opt is None or len(result.opt) == 0:
        raise RuntimeError(f"{algorithm} seed={seed}: empty result.opt")
    F, X = np.asarray(result.F, dtype=float), np.asarray(result.X, dtype=float)
    n_eval = int(result.algorithm.evaluator.n_eval)
    if n_eval != int(problem.n_fe) or not 0 < n_eval <= BUDGET:
        raise RuntimeError(f"{algorithm} seed={seed}: n_eval={n_eval}, problem.n_fe={problem.n_fe}, budget={BUDGET}")
    delta_p, hv_fast = _metrics(F, pf)
    row = {"algorithm": algorithm, "params": config or {}, "seed": int(seed), "n_eval": n_eval,
           "n_solutions": int(len(F)), "X": X.tolist(), "F": F.tolist(), "delta_p": delta_p,
           "hv_fast": hv_fast, "stats": dict(getattr(result.algorithm, "stats", {})) if algorithm == "sswcmaes2" else {}}
    _validate_run(row, context=f"{algorithm} seed={seed}")
    return row


def _summarize(runs: list[dict[str, Any]], keys: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    out = []
    for algorithm, params in keys:
        rows = [r for r in runs if r["algorithm"] == algorithm and r.get("params", {}) == params]
        if not rows:
            raise ValueError(f"missing summary group {algorithm} {params}")
        out.append({"algorithm": algorithm, "params": params,
                    "median_delta_p": float(np.median([r["delta_p"] for r in rows])),
                    "median_hv_fast": float(np.median([r["hv_fast"] for r in rows])),
                    "mean_delta_p": float(np.mean([r["delta_p"] for r in rows])),
                    "std_delta_p": float(np.std([r["delta_p"] for r in rows], ddof=1)) if len(rows)>1 else 0.0,
                    "mean_hv_fast": float(np.mean([r["hv_fast"] for r in rows])),
                    "std_hv_fast": float(np.std([r["hv_fast"] for r in rows], ddof=1)) if len(rows)>1 else 0.0})
    return out


def _permutation_p(x: np.ndarray, y: np.ndarray, *, seed: int = 1, draws: int = 99999) -> float:
    """Two-sided independent permutation test on difference of means, batched to bound memory."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if np.array_equal(x, np.full_like(x, x[0])) and np.array_equal(y, np.full_like(y, y[0])) and x[0] == y[0]:
        return 1.0
    obs = abs(float(np.mean(x) - np.mean(y)))
    pooled = np.concatenate([x, y])
    rng = np.random.default_rng(seed)
    extreme = 0
    done = 0
    while done < draws:
        b = min(1024, draws - done)
        keys = rng.random((b, len(pooled)))
        order = np.argsort(keys, axis=1)
        a_idx, b_idx = order[:, :len(x)], order[:, len(x):]
        diffs = np.abs(np.mean(pooled[a_idx], axis=1) - np.mean(pooled[b_idx], axis=1))
        extreme += int(np.sum(diffs >= obs - 1e-15))
        done += b
    return float((extreme + 1) / (draws + 1))


def _holm(ps: list[float]) -> list[float]:
    order = np.argsort(ps)
    adj = [0.0] * len(ps)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[int(idx)]))
        adj[int(idx)] = running
    return adj


def _a12_better(x: np.ndarray, y: np.ndarray) -> float:
    wins = sum(a > b for a in x for b in y)
    ties = sum(a == b for a in x for b in y)
    return float((wins + 0.5 * ties) / (len(x) * len(y)))


def _compare(candidate: list[dict[str, Any]], reference: list[dict[str, Any]]) -> list[dict[str, Any]]:
    specs = [("delta_p", True), ("hv_fast", False)]
    rows, ps = [], []
    for metric, lower in specs:
        x0 = np.asarray([r[metric] for r in candidate])
        y0 = np.asarray([r[metric] for r in reference])
        x, y = (-x0, -y0) if lower else (x0, y0)
        p = _permutation_p(x, y, seed=1 + len(ps))
        ps.append(p)
        rows.append({"metric": metric, "p_raw": p,
                     "a12_candidate_better": _a12_better(x, y),
                     "candidate_median": float(np.median(x0)),
                     "nsga3_median": float(np.median(y0)),
                     "candidate_direction_better": bool(np.median(x) > np.median(y))})
    for row, p in zip(rows, _holm(ps)):
        row["p_holm"] = float(p)
    return rows


def _dump(out: Path, data: dict[str, Any]) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _load_baseline() -> list[dict[str, Any]]:
    payload = _strict_load(BASELINE_SOURCE)
    if payload.get("stage") != "baseline" or payload.get("problem") != "DTLZ1" or payload.get("n_obj") != N_OBJ or payload.get("n_var") != N_VAR:
        raise ValueError("captured baseline metadata does not match DTLZ1 M=5 n_var=9")
    runs = payload.get("runs")
    if not isinstance(runs, list) or len(runs) != 10:
        raise ValueError("captured baseline must have exactly ten runs")
    expected = {("sswcmaes2_baseline", s) for s in range(5)} | {("nsga3", s) for s in range(5)}
    seen = set()
    for row in runs:
        _validate_run(row, context="captured baseline")
        seen.add((row["algorithm"], row["seed"]))
    if seen != expected:
        raise ValueError("captured baseline algorithm/seed set is incorrect")
    return runs


def _baseline(out: Path) -> None:
    runs = _load_baseline()
    _dump(out, {"schema": SCHEMA, "stage": "baseline", "problem": "DTLZ1", "n_obj": N_OBJ,
                "n_var": N_VAR, "pop_size": POP_SIZE, "budget": BUDGET, "hv_ref_point": REF_POINT.tolist(),
                "hv_sample_num": 100000, "runs": runs,
                "summary": _summarize(runs, [("sswcmaes2_baseline", {}), ("nsga3", {})])})


def _screen(out: Path) -> None:
    pf = _read_pf()
    runs = [_run("sswcmaes2", seed, cfg, pf) for cfg in CONFIGS for seed in range(5)]
    runs += [_run("nsga3", seed, None, pf) for seed in range(5)]
    candidate_rows = []
    for i, cfg in enumerate(CONFIGS):
        rows = [r for r in runs if r["algorithm"] == "sswcmaes2" and r["params"] == cfg]
        candidate_rows.append((float(np.median([r["delta_p"] for r in rows])),
                               -float(np.median([r["hv_fast"] for r in rows])), i, cfg))
    selected = min(candidate_rows)[-1]
    _dump(out, {"schema": SCHEMA, "stage": "screen", "problem": "DTLZ1", "n_obj": N_OBJ,
                "n_var": N_VAR, "pop_size": POP_SIZE, "budget": BUDGET,
                "seeds": list(range(5)), "configs": CONFIGS, "selected_params": selected,
                "runs": runs, "summary": _summarize(runs, [("sswcmaes2", c) for c in CONFIGS] + [("nsga3", {})])})


def _confirm(screen_file: Path, out: Path) -> None:
    screen = _strict_load(screen_file)
    if screen.get("schema") != SCHEMA or screen.get("stage") != "screen":
        raise ValueError("screen artifact schema/stage mismatch")
    runs = screen.get("runs")
    if not isinstance(runs, list) or len(runs) != 25:
        raise ValueError("screen artifact must contain 25 runs")
    for row in runs:
        _validate_run(row, context="screen artifact")
    expected = {(cfg["sigma0"], cfg["grad_batch"], seed) for cfg in CONFIGS for seed in range(5)}
    seen = {(r["params"].get("sigma0"), r["params"].get("grad_batch"), r["seed"])
            for r in runs if r["algorithm"] == "sswcmaes2"}
    if seen != expected or {r["seed"] for r in runs if r["algorithm"] == "nsga3"} != set(range(5)):
        raise ValueError("screen artifact does not contain exactly the expected configurations/seeds")
    selected = screen.get("selected_params")
    if selected not in (CONFIGS[0], CONFIGS[2]):
        raise ValueError("selected_params must choose one of the two gradient-enabled configurations")
    pf = _read_pf()
    candidate = [_run("sswcmaes2", s, selected, pf) for s in range(100, 120)]
    reference = [_run("nsga3", s, None, pf) for s in range(200, 220)]
    comparisons = _compare(candidate, reference)
    med_v = float(np.median([r["hv_fast"] for r in candidate]))
    med_ref_v = float(np.median([r["hv_fast"] for r in reference]))
    med_d = float(np.median([r["delta_p"] for r in candidate]))
    med_ref_d = float(np.median([r["delta_p"] for r in reference]))
    competitive = bool(med_d <= 2.0 * med_ref_d and med_ref_v > 0.0 and med_v >= 0.8 * med_ref_v)
    _dump(out, {"schema": SCHEMA, "stage": "confirm", "problem": "DTLZ1", "n_obj": N_OBJ,
                "n_var": N_VAR, "pop_size": POP_SIZE, "budget": BUDGET, "selected_params": selected,
                "seeds": {"sswcmaes2": list(range(100, 120)), "nsga3": list(range(200, 220))},
                "runs": candidate + reference,
                "summary": _summarize(candidate + reference, [("sswcmaes2", selected), ("nsga3", {})]),
                "comparisons": comparisons, "competitive": competitive})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("baseline", "screen", "confirm"), required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--screen-file", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.stage == "baseline":
            _baseline(args.out_dir / "baseline.json")
        elif args.stage == "screen":
            _screen(args.out_dir / "screen.json")
        else:
            if args.screen_file is None:
                parser.error("--screen-file is required for confirm")
            _confirm(args.screen_file, args.out_dir / "confirm.json")
    except (ValueError, RuntimeError, OSError, ImportError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
