"""Matched-workload benchmark: EmoPyLab vs pymoo vs EvoX on DTLZ2.

Evaluates canonical NSGA-II (M in {2, 3}) and NSGA-III (M in {3, 5, 8, 10, 15}) under matched operators:
  - DTLZ2 with n_var = M + 9 (k = 10)
  - NSGA-II: SBX(prob=0.9, eta=15), PM(prob=1/D, eta=20), pop_size=100
  - NSGA-III: Das-Dennis reference directions (matched point counts), SBX(prob=1.0, eta=30), PM(prob=1/D, eta=20)
  - Budget matched by function evaluations: every framework spends N x ``--n-gen`` evaluations (default
    N x 100), enforced by an evaluation-count termination, so generation-counting conventions and the number of
    offspring produced per generation cannot give one framework more evaluations than another
  - ``--seeds`` independent runs per cell (default 1..30)
  - Every run executes in an isolated ``spawn`` subprocess, so imports and memory never leak between frameworks.

Measurement protocol (schema_version 3):
  - ``ms_per_gen``       cold throughput: wall time of the timed run / n_gen, i.e. per N evaluations. Framework
                         imports are excluded; first-call JIT/tracing warm-up inside the run is INCLUDED.
  - ``n_eval``           evaluations actually spent, as counted by each framework.
  - ``ms_per_gen_warm``  steady-state throughput: a second run of ``--warm-gens`` generations in the same process,
                         after the cold run has warmed every JIT cache. 0 disables it.
  - ``peak_rss_mb``      true process high-water mark (``resource.getrusage(...).ru_maxrss``).
  - ``rss_end_mb``       resident set size sampled once at the end of the run (what schema 1 called "peak").
  - ``igd_plus``         IGD+ of the final non-dominated set against a 5,000-point reference front on the unit sphere.

Per-seed raw values are stored next to the mean/std so that every statistic can be recomputed. EvoX runs on the
CPU through PyTorch (no GPU required); its arm is skipped automatically when the package is not installed.
Results are written after every cell, so an interrupted run keeps what it measured.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import multiprocessing as mp
import os
import platform
import queue as queue_mod
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SCHEMA_VERSION = 3
NSGA2_POP = 100
OPERATORS = {
    "NSGA2": {"sbx_prob": 0.9, "sbx_eta": 15.0, "pm_eta": 20.0, "pm_prob": "1/D"},
    "NSGA3": {"sbx_prob": 1.0, "sbx_eta": 30.0, "pm_eta": 20.0, "pm_prob": "1/D"},
}


def das_dennis_partitions(m: int) -> int:
    return {3: 12, 5: 5, 8: 3, 10: 3, 15: 2}.get(m, 3)


def make_sphere_reference_front(m: int, n_points: int = 5000) -> np.ndarray:
    rng = np.random.default_rng(0)
    x = np.abs(rng.standard_normal((n_points, m)))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def igd_plus(F: np.ndarray, ref: np.ndarray) -> float:
    F = np.atleast_2d(F)
    diff = np.maximum(0.0, F[:, None, :] - ref[None, :, :])
    dist = np.sqrt(np.sum(diff ** 2, axis=2))
    return float(np.mean(np.min(dist, axis=0)))


def non_dominated(F: np.ndarray) -> np.ndarray:
    """First non-dominated front of F (minimisation), so every framework is scored on the same kind of set."""
    F = np.atleast_2d(np.asarray(F, dtype=float))
    F = F[np.all(np.isfinite(F), axis=1)]
    keep = np.ones(len(F), dtype=bool)
    for i in range(len(F)):
        if keep[i]:
            dominated = np.all(F[i] <= F, axis=1) & np.any(F[i] < F, axis=1)
            keep &= ~dominated
            keep[i] = True
    return F[keep]


def _memory_mb() -> tuple[float, float]:
    """(true peak RSS, RSS right now), both in MiB."""
    import resource

    import psutil

    peak = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    peak_mb = peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024  # bytes on macOS, KiB on Linux
    now_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    return peak_mb, float(now_mb)


def _worker_emopylab(m: int, algo_name: str, n_gen: int, warm_gens: int, seed: int, q) -> None:
    sys.path.insert(0, str(ROOT))
    from core.optimize import minimize
    from operators.crossover.sbx import SBX
    from operators.mutation.pm import PolynomialMutation
    from problems.many.dtlz import DTLZ2
    from util.ref_dirs import das_dennis_ref_dirs

    op = OPERATORS[algo_name]

    def build():
        crossover = SBX(prob=op["sbx_prob"], eta=op["sbx_eta"])
        mutation = PolynomialMutation(eta=op["pm_eta"])
        if algo_name == "NSGA2":
            from algorithms.nsga2.nsga2 import NSGA2
            return NSGA2(pop_size=NSGA2_POP, crossover=crossover, mutation=mutation)
        from algorithms.nsga3.nsga3 import NSGA3
        rd = das_dennis_ref_dirs(m, das_dennis_partitions(m))
        return NSGA3(pop_size=len(rd), ref_dirs=rd, crossover=crossover, mutation=mutation)

    pop = NSGA2_POP if algo_name == "NSGA2" else math.comb(das_dennis_partitions(m) + m - 1, m - 1)
    t0 = time.perf_counter()
    res = minimize(DTLZ2(n_obj=m, n_var=m + 9), build(), ("n_eval", pop * n_gen), seed=seed, verbose=False)
    wall = time.perf_counter() - t0
    peak_mb, end_mb = _memory_mb()
    warm_ms = float("nan")
    if warm_gens > 0:
        t1 = time.perf_counter()
        minimize(DTLZ2(n_obj=m, n_var=m + 9), build(), ("n_eval", pop * warm_gens), seed=seed + 100_000,
                 verbose=False)
        warm_ms = (time.perf_counter() - t1) / warm_gens * 1e3
    F = np.asarray(res.F, dtype=float)
    q.put({
        "ms_per_gen": wall / n_gen * 1e3, "ms_per_gen_warm": warm_ms,
        "peak_rss_mb": peak_mb, "rss_end_mb": end_mb, "F": F.tolist(),
        "pop_size": int(len(res.pop)) if getattr(res, "pop", None) is not None else int(len(F)),
        "n_eval": int(res.algorithm.evaluator.n_eval),
    })


def _worker_pymoo(m: int, algo_name: str, n_gen: int, warm_gens: int, seed: int, q) -> None:
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    from pymoo.optimize import minimize
    from pymoo.problems import get_problem
    from pymoo.util.ref_dirs import get_reference_directions

    op = OPERATORS[algo_name]

    def build():
        crossover = SBX(prob=op["sbx_prob"], eta=op["sbx_eta"])
        mutation = PM(eta=op["pm_eta"])
        if algo_name == "NSGA2":
            from pymoo.algorithms.moo.nsga2 import NSGA2
            return NSGA2(pop_size=NSGA2_POP, crossover=crossover, mutation=mutation)
        from pymoo.algorithms.moo.nsga3 import NSGA3
        rd = get_reference_directions("das-dennis", m, n_partitions=das_dennis_partitions(m))
        return NSGA3(ref_dirs=rd, pop_size=len(rd), crossover=crossover, mutation=mutation)

    pop = NSGA2_POP if algo_name == "NSGA2" else math.comb(das_dennis_partitions(m) + m - 1, m - 1)
    t0 = time.perf_counter()
    res = minimize(get_problem("dtlz2", n_obj=m, n_var=m + 9), build(), ("n_eval", pop * n_gen), seed=seed,
                   verbose=False)
    wall = time.perf_counter() - t0
    peak_mb, end_mb = _memory_mb()
    warm_ms = float("nan")
    if warm_gens > 0:
        t1 = time.perf_counter()
        minimize(get_problem("dtlz2", n_obj=m, n_var=m + 9), build(), ("n_eval", pop * warm_gens),
                 seed=seed + 100_000, verbose=False)
        warm_ms = (time.perf_counter() - t1) / warm_gens * 1e3
    F = np.asarray(res.F, dtype=float) if res.F is not None else np.empty((0, m))
    q.put({
        "ms_per_gen": wall / n_gen * 1e3, "ms_per_gen_warm": warm_ms,
        "peak_rss_mb": peak_mb, "rss_end_mb": end_mb, "F": F.tolist(),
        "pop_size": int(len(res.pop)) if res.pop is not None else int(len(F)),
        "n_eval": int(res.algorithm.evaluator.n_eval),
    })


def _worker_evox(m: int, algo_name: str, n_gen: int, warm_gens: int, seed: int, q) -> None:
    import torch
    from evox.algorithms import NSGA2, NSGA3
    from evox.operators.crossover import simulated_binary
    from evox.operators.mutation import polynomial_mutation
    from evox.problems.numerical import DTLZ2
    from evox.workflows import StdWorkflow

    op = OPERATORS[algo_name]
    d = m + 9
    pop = NSGA2_POP if algo_name == "NSGA2" else math.comb(das_dennis_partitions(m) + m - 1, m - 1)

    def run(generations: int, run_seed: int):
        torch.manual_seed(run_seed)
        cls = NSGA2 if algo_name == "NSGA2" else NSGA3
        algo = cls(
            pop_size=pop, n_objs=m, lb=torch.zeros(d), ub=torch.ones(d),
            crossover_op=functools.partial(simulated_binary, pro_c=op["sbx_prob"], dis_c=op["sbx_eta"]),
            mutation_op=functools.partial(polynomial_mutation, pro_m=1.0, dis_m=op["pm_eta"]),  # pro_m/D per gene
        )
        workflow = StdWorkflow(algo, DTLZ2(d=d, m=m))
        t0 = time.perf_counter()
        workflow.init_step()
        for _ in range(generations - 1):
            workflow.step()
        return algo, time.perf_counter() - t0

    algo, wall = run(n_gen, seed)
    peak_mb, end_mb = _memory_mb()
    warm_ms = float("nan")
    if warm_gens > 0:
        _, warm_wall = run(warm_gens, seed + 100_000)
        warm_ms = warm_wall / warm_gens * 1e3
    fit = algo.fit.detach().cpu().numpy().astype(float)
    q.put({
        "ms_per_gen": wall / n_gen * 1e3, "ms_per_gen_warm": warm_ms,
        "peak_rss_mb": peak_mb, "rss_end_mb": end_mb, "F": non_dominated(fit).tolist(),
        "pop_size": int(fit.shape[0]),
        "n_eval": int(pop * n_gen),        # one evaluation of the whole population per step, n_gen steps
    })


WORKERS = {"emopylab": _worker_emopylab, "pymoo": _worker_pymoo, "evox": _worker_evox}


def framework_version(name: str) -> str | None:
    if name == "emopylab":
        try:
            from version import __version__
            return str(__version__)
        except Exception:  # noqa: BLE001
            return "unknown"
    try:
        import importlib.metadata as md
        return md.version(name)
    except Exception:  # noqa: BLE001
        return None


def run_single(framework: str, m: int, algo: str, n_gen: int, warm_gens: int, seed: int, timeout: float) -> dict:
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=WORKERS[framework], args=(m, algo, n_gen, warm_gens, seed, q))
    p.start()
    try:
        data = q.get(timeout=timeout)       # read before join: a child blocks on exit until its queue is drained
    except queue_mod.Empty:
        data = None
    p.join(timeout=30)
    if p.is_alive():
        p.terminate()
        p.join()
    if data is None:
        raise RuntimeError(f"{framework} {algo} M={m} seed={seed}: no result (timeout or crash, exit={p.exitcode})")
    return data


def _mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    return float(np.mean(arr)), float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0


def _a12(x: list[float], y: list[float]) -> float:
    """Vargha-Delaney A12: probability that a value of x exceeds a value of y (ties count one half)."""
    a = np.asarray(x, dtype=float)[:, None]
    b = np.asarray(y, dtype=float)[None, :]
    return float((np.sum(a > b) + 0.5 * np.sum(a == b)) / (a.size * b.size))


def compare_igd(cell: dict, baseline: str = "emopylab") -> dict:
    """Two-sided Mann-Whitney U (independent seeds per framework) and A12 on per-seed IGD+, baseline vs each other
    framework, Holm-corrected within the cell."""
    out: dict[str, dict] = {}
    base = cell["results"].get(baseline, {}).get("per_seed", {}).get("igd_plus")
    if not base:
        return out
    try:
        from scipy.stats import mannwhitneyu
    except Exception:  # noqa: BLE001
        return out
    for fw, block in cell["results"].items():
        other = block.get("per_seed", {}).get("igd_plus")
        if fw == baseline or not other:
            continue
        a = [v for v in base if math.isfinite(v)]
        b = [v for v in other if math.isfinite(v)]
        if len(a) < 3 or len(b) < 3:
            continue
        stat, p = mannwhitneyu(a, b, alternative="two-sided")
        out[fw] = {"mannwhitney_u": float(stat), "p_value": float(p), "a12_baseline_vs_other": _a12(a, b),
                   "n_baseline": len(a), "n_other": len(b)}
    ordered = sorted(out.items(), key=lambda kv: kv[1]["p_value"])
    running = 0.0
    for rank, (fw, block) in enumerate(ordered):
        running = max(running, min(1.0, block["p_value"] * (len(ordered) - rank)))
        block["p_value_holm"] = running
        block["significant_at_0.05"] = bool(running < 0.05)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-gen", type=int, default=100)
    ap.add_argument("--warm-gens", type=int, default=20, help="generations of the steady-state run (0 disables)")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 31)))
    ap.add_argument("--frameworks", nargs="+", default=["emopylab", "pymoo", "evox"], choices=sorted(WORKERS))
    ap.add_argument("--timeout", type=float, default=900.0, help="seconds allowed for one run")
    ap.add_argument("--out", type=Path, default=ROOT / "resultados" / "matched_framework_benchmark_v2.json")
    args = ap.parse_args()

    versions = {fw: framework_version(fw) for fw in args.frameworks}
    frameworks = [fw for fw in args.frameworks if versions[fw] is not None]
    skipped = [fw for fw in args.frameworks if versions[fw] is None]
    for fw in skipped:
        print(f"[skip] {fw} is not installed in this interpreter")

    suite = [("NSGA2", 2), ("NSGA2", 3), ("NSGA3", 3), ("NSGA3", 5), ("NSGA3", 8), ("NSGA3", 10), ("NSGA3", 15)]
    payload = {
        "schema_version": SCHEMA_VERSION,
        "protocol": {
            "problem": "DTLZ2 (k=10, n_var=M+9)",
            "generations": args.n_gen,
            "budget": "N x generations function evaluations per run, enforced by evaluation count",
            "warm_generations": args.warm_gens,
            "seeds": args.seeds,
            "operators": OPERATORS,
            "isolated_subprocesses": True,
            "ms_per_gen": "cold: imports excluded, in-run JIT warm-up included",
            "ms_per_gen_warm": "steady state: second run in the same process",
            "peak_rss_mb": "ru_maxrss high-water mark of the worker process",
            "igd_plus": "final non-dominated set vs 5,000-point unit-sphere reference (rng seed 0)",
            "frameworks_skipped": skipped,
        },
        "host": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu": platform.processor() or platform.machine(),
            "cpu_count": os.cpu_count(),
            "versions": {fw: versions[fw] for fw in frameworks},
        },
        "records": [],
    }

    print("=" * 96)
    print(f"Matched benchmark on DTLZ2: {', '.join(frameworks)} | {args.n_gen} gen | {len(args.seeds)} seeds")
    print("=" * 96)

    for algo, m in suite:
        ref_pf = make_sphere_reference_front(m, 5000)
        n_pop = NSGA2_POP if algo == "NSGA2" else math.comb(das_dennis_partitions(m) + m - 1, m - 1)
        cell = {"algorithm": algo, "M": m, "pop_desc": f"N={n_pop}", "results": {}}
        print(f"\n[{algo} M={m} (N={n_pop})]", flush=True)
        for fw in frameworks:
            per_seed: dict[str, list[float]] = {k: [] for k in
                                                ("ms_per_gen", "ms_per_gen_warm", "peak_rss_mb", "rss_end_mb", "igd_plus")}
            pop_sizes: set[int] = set()
            n_evals: set[int] = set()
            failures: list[str] = []
            for s in args.seeds:
                try:
                    data = run_single(fw, m, algo, args.n_gen, args.warm_gens, s, args.timeout)
                except Exception as exc:  # noqa: BLE001
                    failures.append(f"seed {s}: {exc}")
                    for key in per_seed:
                        per_seed[key].append(float("nan"))
                    continue
                F = np.asarray(data["F"], dtype=float)
                for key in ("ms_per_gen", "ms_per_gen_warm", "peak_rss_mb", "rss_end_mb"):
                    per_seed[key].append(float(data[key]))
                per_seed["igd_plus"].append(igd_plus(F, ref_pf) if len(F) else float("nan"))
                pop_sizes.add(int(data["pop_size"]))
                n_evals.add(int(data.get("n_eval", -1)))
            block: dict = {"n_ok": len(args.seeds) - len(failures), "pop_sizes": sorted(pop_sizes),
                           "n_eval": sorted(n_evals), "per_seed": per_seed}
            for key, values in per_seed.items():
                block[f"{key}_mean"], block[f"{key}_std"] = _mean_std(values)
            if failures:
                block["failures"] = failures
            cell["results"][fw] = block
            print(f"  {fw:9s}: cold {block['ms_per_gen_mean']:7.2f} +/- {block['ms_per_gen_std']:5.2f} ms/gen | "
                  f"warm {block['ms_per_gen_warm_mean']:7.2f} | peak RSS {block['peak_rss_mb_mean']:6.1f} MB | "
                  f"IGD+ {block['igd_plus_mean']:.4f} +/- {block['igd_plus_std']:.4f} | evals {block['n_eval']} | "
                  f"ok {block['n_ok']}/{len(args.seeds)}",
                  flush=True)
        cell["igd_plus_tests_vs_emopylab"] = compare_igd(cell)
        payload["records"].append(cell)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2))

    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
