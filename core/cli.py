"""Headless CLI entry point for EmoPyLab.

Runs deterministic EMO/MaOP benchmark campaigns in parallel, writes sealed reproducibility records, runs the
non-parametric statistical pipeline and exports LaTeX tables, from a terminal or an HPC batch job, without
initializing PySide6.

    emopylab benchmark --algorithms nsga2,nsga3,moead,rvea --problems maf1,maf2 --objectives 5,10,15 \\
        --seeds 30 --backend cuda --workers 36 --export-latex results.tex --manifest-dir ./manifests
    emopylab verify ./manifests
    emopylab stats --results-dir ./manifests --metric igd_plus --export-latex table.tex

The same commands are available as ``python -m emopylab.cli ...``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# Ensure root directory is on sys.path for standalone invocations
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.execution.provenance import build_campaign_manifest, build_run_sidecar, verify_directory
from core.execution.reproducibility import (
    SEED_MODE_FIXED,
    SEED_MODE_RANDOM,
    SEED_MODE_SEQUENCE,
    create_run_sidecar_metadata,
    generate_experiment_manifest,
    plan_run_seeds,
)
from core.execution.threads import plan_worker_count, single_threaded_workers, warm_up_engine, worker_initializer
from version import __version__

#: ``--backend`` values and the tensor backend each one asks for (``None`` = automatic discovery).
BACKEND_ALIASES: dict[str, str | None] = {
    "auto": None,
    "cpu": "numpy",
    "numpy": "numpy",
    "cuda": "torch",
    "rocm": "torch",
    "torch": "torch",
    "mlx": "mlx",
    "jax": "jax",
    "cupy": "cupy",
}


def __getattr__(name: str) -> Any:
    """Keep the historical runner import available without loading it on startup."""
    if name == "run_single_optimization":
        from core.engine.runner import run_single_optimization

        return run_single_optimization
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | {"run_single_optimization"})


def _csv_list(text: str) -> list[str]:
    return [chunk for chunk in re.split(r"[,\s]+", str(text).strip()) if chunk]


def _csv_ints(text: str) -> list[int]:
    return [int(chunk) for chunk in _csv_list(text)]


def _json_object(text: str | None) -> dict[str, dict[str, Any]] | None:
    """Parse ``--algo-params``: a JSON object whose values are constructor kwargs."""
    if not text:
        return None
    payload = json.loads(text)
    if not isinstance(payload, dict):
        raise SystemExit("--algo-params must be a JSON object of {algorithm: {kwargs}}")
    return {str(k): dict(v) for k, v in payload.items()}


def parse_args(args: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="emopylab",
        description=f"EmoPyLab v{__version__}: Unified Scientific Laboratory for EMO/MaOP Research",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # Command: run (Headless single/multi-run optimization)
    run_parser = subparsers.add_parser("run", help="Execute an optimization run or benchmark campaign headlessly")
    run_parser.add_argument("--algo", type=str, required=True, help="Algorithm name (e.g. NSGA2, NSGA3, GCS_MaOEA)")
    run_parser.add_argument("--problem", type=str, required=True, help="Problem name (e.g. ZDT1, DTLZ2, WFG4, MaF1)")
    run_parser.add_argument("--n-var", type=int, default=None, help="Number of decision variables")
    run_parser.add_argument("--n-obj", type=int, default=None, help="Number of objectives")
    run_parser.add_argument("--pop-size", type=int, default=100, help="Population size")
    run_parser.add_argument("--n-gen", type=int, default=250, help="Number of generations")
    run_parser.add_argument("--max-evals", type=int, default=None,
                            help="Function-evaluation budget; when given it is the stopping criterion instead of --n-gen")
    run_parser.add_argument("--seed", type=int, default=42, help="Initial random seed")
    run_parser.add_argument("--seed-mode", choices=["random", "fixed", "sequence"], default="sequence", help="Seed sequence planning mode")
    run_parser.add_argument("--n-runs", type=int, default=1, help="Number of independent runs")
    run_parser.add_argument("--n-workers", type=int, default=1, help="Number of parallel worker processes (default: 1)")
    run_parser.add_argument("--backend", choices=sorted(BACKEND_ALIASES), default="auto", help="Tensor backend to request")
    run_parser.add_argument("--out-dir", type=str, default="results", help="Output directory for sidecar JSON and Pareto fronts")

    # Command: benchmark (multi-algorithm x multi-problem x multi-objective campaign)
    bench_parser = subparsers.add_parser(
        "benchmark",
        help="Run an algorithms x problems x objectives x seeds campaign with statistics and LaTeX export",
    )
    bench_parser.add_argument("--algorithms", type=str, required=True, help="Comma-separated algorithm names")
    bench_parser.add_argument("--problems", type=str, required=True, help="Comma-separated problem names")
    bench_parser.add_argument("--objectives", type=str, default="",
                              help="Comma-separated numbers of objectives (default: each problem's own)")
    bench_parser.add_argument("--seeds", type=int, default=30, help="Number of independent seeds per cell (default: 30)")
    bench_parser.add_argument("--seed-base", type=int, default=1, help="First seed of the arithmetic schedule")
    bench_parser.add_argument("--seed-step", type=int, default=1, help="Step of the arithmetic seed schedule")
    bench_parser.add_argument("--pop-size", type=int, default=100, help="Population size")
    bench_parser.add_argument("--n-gen", type=int, default=250, help="Number of generations")
    bench_parser.add_argument("--max-evals", type=int, default=None,
                              help="Function-evaluation budget; when given it is the stopping criterion instead of --n-gen")
    bench_parser.add_argument("--n-var", type=int, default=None, help="Number of decision variables (default: problem's own)")
    bench_parser.add_argument("--backend", choices=sorted(BACKEND_ALIASES), default="auto", help="Tensor backend to request")
    bench_parser.add_argument("--workers", type=int, default=0,
                              help="Worker processes; 0 = all cores but a 10%% reserve for the OS and I/O")
    bench_parser.add_argument("--manifest-dir", type=str, default=None,
                              help="Directory for the campaign manifest and run sidecars (default: --out-dir)")
    bench_parser.add_argument("--manifest-name", type=str, default=None,
                              help="Base name of the campaign manifest (default: manifest_campaign.json)")
    bench_parser.add_argument("--out-dir", type=str, default="results", help="Directory for Pareto fronts and decision matrices")
    bench_parser.add_argument("--export-latex", type=str, default=None, help="Write the statistical LaTeX table to this file")
    bench_parser.add_argument("--metric", type=str, default="igd_plus", help="Indicator analysed by the statistical pipeline")
    bench_parser.add_argument("--reference", type=str, default=None, help="Reference algorithm of the pairwise tests")
    bench_parser.add_argument("--alpha", type=float, default=0.05, help="Significance level")
    bench_parser.add_argument("--algo-params", type=str, default=None,
                              help='JSON object of per-algorithm constructor kwargs, e.g. \'{"aos_apd_maoea": {"use_llm": false}}\'')

    # Command: list (Inspect available algorithms and problems)
    list_parser = subparsers.add_parser("list", help="List registered catalog elements")
    list_parser.add_argument("--category", choices=["algorithms", "problems", "metrics", "taxonomy"], default="algorithms")

    # Command: stats (Statistical tests and LaTeX generation)
    stats_parser = subparsers.add_parser("stats", help="Compute statistical tests from experimental runs")
    stats_parser.add_argument("--results-dir", type=str, required=True, help="Directory containing run sidecars (meta_*.json)")
    stats_parser.add_argument("--export-latex", nargs="?", const=True, default=False,
                              help="Print the LaTeX table, or write it to the given file")
    stats_parser.add_argument("--metric", type=str, default="igd_plus", help="Indicator to analyse")
    stats_parser.add_argument("--reference", type=str, default=None, help="Reference algorithm of the pairwise tests")
    stats_parser.add_argument("--alpha", type=float, default=0.05, help="Significance level")

    # Command: verify (audit parser for manifests and sidecars)
    verify_parser = subparsers.add_parser("verify", help="Verify the SHA-256 checksums of manifests, sidecars and artifacts")
    verify_parser.add_argument("directory", type=str, help="Directory written by 'run' or 'benchmark'")
    verify_parser.add_argument("--json", action="store_true", help="Print the full report as JSON")

    return parser.parse_args(args)


def list_catalog(category: str) -> None:
    if category == "algorithms":
        from core.registry.taxonomy import SHARED_UTILITY_ENTRIES, count_adaptations, list_algorithm_entries

        algos = list_algorithm_entries(ROOT_DIR)
        print(f"EmoPyLab Algorithm Catalog ({len(algos)} entries, {count_adaptations(algos)} of them "
              f"algorithms published by the scientific community):")
        for i, a in enumerate(algos, 1):
            note = "  (shared utility package)" if a in SHARED_UTILITY_ENTRIES else ""
            print(f"  [{i:03d}] {a}{note}")
    elif category == "problems":
        from core.registry.taxonomy import list_problem_classes

        probs = list_problem_classes()
        print(f"EmoPyLab Benchmark Problem Classes ({len(probs)} total):")
        for i, p in enumerate(probs, 1):
            print(f"  [{i:03d}] {p}")
    elif category == "metrics":
        print("EmoPyLab Quality Indicators:")
        print("  - Hypervolume (HV, Exact & Fast Monte-Carlo via JAX/MLX/CPU)")
        print("  - Generational Distance (GD, GD+)")
        print("  - Inverted Generational Distance (IGD, IGD+)")
        print("  - Averaged Hausdorff Distance (Delta_p)")
        print("  - Spacing & Spread")
    elif category == "taxonomy":
        from core.registry.taxonomy import print_taxonomy_summary
        print_taxonomy_summary()


_BACKEND_INFO_CACHE: dict[str, dict[str, Any]] = {}


def _activate_backend(requested: str) -> dict[str, Any]:
    """Initialize the tensor backend once per process and report what is actually active."""
    key = str(requested or "auto").lower()
    if key not in _BACKEND_INFO_CACHE:
        info: dict[str, Any] = {"backend": "numpy", "platform": "cpu"}
        try:
            from core.tensor.backend import init_tensor_backend

            info = dict(init_tensor_backend(BACKEND_ALIASES.get(key)))
        except Exception as exc:  # noqa: BLE001
            info["error"] = str(exc)
        _BACKEND_INFO_CACHE[key] = {
            "requested": key,
            "effective": str(info.get("backend", "numpy")),
            "platform": str(info.get("platform", "cpu")),
            "accelerated": bool(info.get("accelerated", False)),
        }
    return _BACKEND_INFO_CACHE[key]


def _run_tag(task: dict[str, Any]) -> str:
    obj = f"_M{task['n_obj']}" if task.get("tag_objectives") and task.get("n_obj") else ""
    return f"{task['algo']}_{task['problem']}{obj}_run{task['run_idx']}_seed{task['run_seed']}"


def _worker_task(task_payload: dict[str, Any]) -> dict[str, Any]:
    """Independent worker task: one optimization run, its artifacts and its sealed sidecar."""
    # Resolve the lazy export here so callers can still override the CLI runner.
    run_single_optimization = sys.modules[__name__].run_single_optimization

    algo = task_payload["algo"]
    problem = task_payload["problem"]
    pop_size = task_payload["pop_size"]
    n_gen = task_payload["n_gen"]
    max_evals = task_payload.get("max_evals")
    run_seed = task_payload["run_seed"]
    run_idx = task_payload["run_idx"]
    n_var = task_payload["n_var"]
    n_obj = task_payload["n_obj"]
    out_path = Path(task_payload["out_dir"])
    sidecar_path = Path(task_payload.get("manifest_dir") or task_payload["out_dir"])

    backend = _activate_backend(task_payload.get("backend", "auto"))
    termination = ("n_eval", int(max_evals)) if max_evals else None
    warm_up_engine()  # loading the engine is not part of the run time
    t0 = time.perf_counter()
    opt_res = run_single_optimization(
        algorithm_name=algo,
        problem_name=problem,
        pop_size=pop_size,
        n_gen=n_gen,
        seed=run_seed,
        n_var=n_var,
        n_obj=n_obj,
        custom_algo_params=task_payload.get("custom_algo_params"),
        termination=termination,
    )
    elapsed = time.perf_counter() - t0
    label = {"algo": algo, "problem": problem, "n_obj": n_obj, "run_idx": run_idx, "seed": run_seed}

    if not opt_res.success:
        return {"success": False, "error": opt_res.error_message, **label}

    tag = _run_tag(task_payload)
    F = np.atleast_2d(np.asarray(opt_res.F, dtype=float))
    X = np.atleast_2d(np.asarray(opt_res.X, dtype=float)) if opt_res.X is not None and np.size(opt_res.X) else None

    files: list[Path] = []
    pf_file = out_path / f"front_{tag}.csv"
    np.savetxt(pf_file, F, delimiter=",", header=",".join(f"f{i + 1}" for i in range(F.shape[1])), comments="")
    files.append(pf_file)
    if X is not None and X.shape[0] == F.shape[0]:
        x_file = out_path / f"x_{tag}.csv"      # row i is the decision vector of row i of the front (back-mapping)
        np.savetxt(x_file, X, delimiter=",", header=",".join(f"x{i + 1}" for i in range(X.shape[1])), comments="")
        files.append(x_file)

    n_eval = int(opt_res.n_eval) if int(getattr(opt_res, "n_eval", -1)) >= 0 else int(pop_size) * int(n_gen)
    sidecar = build_run_sidecar(
        algorithm_name=algo,
        problem_name=problem,
        run_index=run_idx,
        seed=run_seed,
        n_eval=n_eval,
        n_gen=int(opt_res.n_gen),
        pop_size=int(opt_res.pop_size),
        runtime_seconds=elapsed,
        metrics=opt_res.metrics,
        backend=backend["effective"],
        F=F,
        X=X,
        files=files,
        base_dir=sidecar_path,
        n_obj=int(opt_res.n_obj) if int(getattr(opt_res, "n_obj", -1)) > 0 else (n_obj or F.shape[1]),
        n_var=int(opt_res.n_var) if int(getattr(opt_res, "n_var", -1)) > 0 else n_var,
        parameters={
            "pop_size_requested": int(pop_size),
            "n_gen_requested": int(n_gen),
            "max_evals": int(max_evals) if max_evals else None,
            "stopping_criterion": "n_eval" if max_evals else "n_gen",
            "backend": backend,
            **({"algo_params": task_payload["custom_algo_params"]} if task_payload.get("custom_algo_params") else {}),
        },
        manifest_sha256=task_payload.get("manifest_sha256"),
    )
    sidecar_file = sidecar_path / f"meta_{tag}.json"
    with open(sidecar_file, "w", encoding="utf-8") as f:
        json.dump(sidecar, f, indent=2)

    return {"success": True, "sidecar": sidecar, "elapsed": elapsed, "metrics": opt_res.metrics, **label}


def _report(res: dict[str, Any], done: int, total: int) -> None:
    obj = f" M={res['n_obj']}" if res.get("n_obj") else ""
    head = f"  [{done:0{len(str(total))}d}/{total}] {res['algo']} on {res['problem']}{obj} | seed {res['seed']}"
    if res["success"]:
        metric_str = ", ".join(f"{k}={v:.4e}" for k, v in res["metrics"].items())
        print(f"{head} | {res['elapsed']:.2f}s | {metric_str}", flush=True)
    else:
        print(f"{head} | FAILED: {res['error']}", flush=True)


def _run_tasks(tasks: list[dict[str, Any]], n_workers: int) -> list[dict[str, Any]]:
    """Run tasks sequentially or on a pool of single-threaded workers; returns the results in completion order."""
    results: list[dict[str, Any]] = []
    total = len(tasks)
    if n_workers <= 1:
        for task in tasks:
            results.append(_worker_task(task))
            _report(results[-1], len(results), total)
        return results

    # 'spawn' gives every worker a fresh interpreter, so the pinned BLAS variables are read when NumPy loads.
    context = multiprocessing.get_context("spawn")
    with single_threaded_workers(1), concurrent.futures.ProcessPoolExecutor(
        max_workers=n_workers, mp_context=context, initializer=worker_initializer, initargs=(1,)
    ) as executor:
        futures = {executor.submit(_worker_task, task): task for task in tasks}
        for future in concurrent.futures.as_completed(futures):
            task = futures[future]
            try:
                res = future.result()
            except Exception as exc:  # noqa: BLE001
                res = {"success": False, "error": f"worker crashed: {exc}", "algo": task["algo"],
                       "problem": task["problem"], "n_obj": task["n_obj"], "run_idx": task["run_idx"],
                       "seed": task["run_seed"]}
            results.append(res)
            _report(res, len(results), total)
    return results


def execute_benchmark(
    *,
    algorithms: list[str],
    problems: list[str],
    objectives: list[int] | None,
    n_runs: int,
    pop_size: int = 100,
    n_gen: int = 250,
    max_evals: int | None = None,
    seed: int = 1,
    seed_mode: str = SEED_MODE_SEQUENCE,
    seed_step: int = 1,
    n_var: int | None = None,
    out_dir: str = "results",
    manifest_dir: str | None = None,
    n_workers: int = 1,
    backend: str = "auto",
    tag_objectives: bool = True,
    manifest_name: str = "manifest_campaign.json",
    algo_params: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run every (algorithm, problem, number of objectives, seed) combination.

    All algorithms share the same seed list on every instance, so their runs are paired. Writes one campaign
    manifest, and per run a Pareto-front CSV, a row-aligned decision-matrix CSV and a sealed sidecar.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(manifest_dir) if manifest_dir else out_path
    manifest_path.mkdir(parents=True, exist_ok=True)

    seeds = plan_run_seeds(n_runs=n_runs, seed_mode=seed_mode, seed_base=seed, seed_step=seed_step)
    objective_list: list[int | None] = list(objectives) if objectives else [None]
    n_tasks = len(algorithms) * len(problems) * len(objective_list) * len(seeds)
    effective_workers = plan_worker_count(n_workers, n_tasks)

    manifest = build_campaign_manifest({
        "algorithms": list(algorithms),
        "problems": list(problems),
        "objectives": [m for m in objective_list if m is not None],
        "n_runs": n_runs,
        "pop_size": pop_size,
        "n_gen": n_gen,
        "max_evals": max_evals,
        "stopping_criterion": "n_eval" if max_evals else "n_gen",
        "seed_base": seed,
        "seed_step": seed_step,
        "seed_mode": seed_mode,
        "n_var": n_var,
        "n_obj": objective_list[0] if len(objective_list) == 1 else None,
        "n_workers": n_workers,  # as requested: the number started depends on the machine and is kept outside the digest
        "threads_per_worker": 1,
        "backend": backend,
        "backend_label": backend,
        **({"algo_params": algo_params} if algo_params else {}),
    })
    manifest["workers_started"] = effective_workers
    with open(manifest_path / manifest_name, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    tasks = [
        {
            "algo": algo,
            "problem": problem,
            "pop_size": pop_size,
            "n_gen": n_gen,
            "max_evals": max_evals,
            "run_seed": r_seed,
            "run_idx": r_idx,
            "n_var": n_var,
            "n_obj": m,
            "out_dir": str(out_path),
            "manifest_dir": str(manifest_path),
            "backend": backend,
            "tag_objectives": tag_objectives,
            "custom_algo_params": (algo_params or {}).get(algo),
            "manifest_sha256": manifest.get("manifest_sha256"),
        }
        for problem in problems
        for m in objective_list
        for algo in algorithms
        for r_idx, r_seed in enumerate(seeds, start=1)
    ]

    budget = f"{max_evals} evaluations" if max_evals else f"{n_gen} generations"
    print(f"[*] Campaign: {len(algorithms)} algorithm(s) x {len(problems)} problem(s) x {len(objective_list)} "
          f"objective setting(s) x {len(seeds)} seed(s) = {n_tasks} runs | N={pop_size}, {budget} | "
          f"workers={effective_workers} (1 numerical thread each) | backend={backend}")
    print(f"[*] Manifest {manifest['manifest_sha256'][:16]}... -> {(manifest_path / manifest_name).resolve()}")

    t_start_all = time.perf_counter()
    results = _run_tasks(tasks, effective_workers)
    total_time = time.perf_counter() - t_start_all
    n_ok = sum(1 for r in results if r["success"])
    print(f"[+] Campaign completed in {total_time:.2f}s: {n_ok}/{n_tasks} runs succeeded. "
          f"Fronts: {out_path.resolve()} | sidecars: {manifest_path.resolve()}")
    return {
        "manifest": manifest,
        "results": results,
        "n_tasks": n_tasks,
        "n_ok": n_ok,
        "n_workers": effective_workers,
        "wall_seconds": total_time,
        "out_dir": str(out_path),
        "manifest_dir": str(manifest_path),
    }


def execute_campaign(
    algo: str,
    problem: str,
    n_runs: int,
    pop_size: int,
    n_gen: int,
    seed: int,
    seed_mode: str,
    n_var: int | None,
    n_obj: int | None,
    out_dir: str,
    n_workers: int = 1,
    max_evals: int | None = None,
    backend: str = "auto",
) -> list[dict[str, Any]]:
    """Runs a batch campaign of one algorithm on one problem and returns the sidecars of the successful runs."""
    outcome = execute_benchmark(
        algorithms=[algo],
        problems=[problem],
        objectives=[n_obj] if n_obj else None,
        n_runs=n_runs,
        pop_size=pop_size,
        n_gen=n_gen,
        max_evals=max_evals,
        seed=seed,
        seed_mode=seed_mode,
        n_var=n_var,
        out_dir=out_dir,
        n_workers=max(1, int(n_workers)),
        backend=backend,
        tag_objectives=False,
        manifest_name=f"manifest_{algo}_{problem}.json",
    )
    return [r["sidecar"] for r in outcome["results"] if r["success"]]


def print_verification(report: dict[str, Any], as_json: bool = False) -> int:
    if as_json:
        print(json.dumps(report, indent=2))
    else:
        for record in report["records"]:
            status = "OK  " if record.get("ok") else "FAIL"
            print(f"  [{status}] {record.get('file', '?')}")
            for issue in record.get("issues", []):
                print(f"         - {issue}")
        if report["n_records"] == 0:
            print(f"[!] No manifest or sidecar found in {report['directory']}.")
        else:
            verdict = "all records verified" if report["ok"] else f"{report['n_failed']} record(s) FAILED"
            print(f"[{'+' if report['ok'] else '!'}] {report['n_records']} record(s) checked: {verdict}.")
    return 0 if report["ok"] else 1


def main(args_list: list[str] | None = None) -> int:
    args = parse_args(args_list)
    if not args.command:
        print(f"EmoPyLab v{__version__} - Scientific Optimization Framework.")
        print("Use 'emopylab --help' or 'emopylab <command> --help' for CLI options.")
        print("To launch the GUI, run: emopylab-gui (or python EmoPyLab.py)")
        return 0

    if args.command == "list":
        list_catalog(args.category)
        return 0

    if args.command == "run":
        sidecars = execute_campaign(
            algo=args.algo,
            problem=args.problem,
            n_runs=args.n_runs,
            pop_size=args.pop_size,
            n_gen=args.n_gen,
            seed=args.seed,
            seed_mode=args.seed_mode,
            n_var=args.n_var,
            n_obj=args.n_obj,
            out_dir=args.out_dir,
            n_workers=args.n_workers,
            max_evals=args.max_evals,
            backend=args.backend,
        )
        return 0 if len(sidecars) == args.n_runs else 1

    if args.command == "benchmark":
        outcome = execute_benchmark(
            algorithms=_csv_list(args.algorithms),
            problems=_csv_list(args.problems),
            objectives=_csv_ints(args.objectives) if args.objectives else None,
            n_runs=args.seeds,
            pop_size=args.pop_size,
            n_gen=args.n_gen,
            max_evals=args.max_evals,
            seed=args.seed_base,
            seed_step=args.seed_step,
            n_var=args.n_var,
            out_dir=args.out_dir,
            manifest_dir=args.manifest_dir,
            manifest_name=args.manifest_name or "manifest_campaign.json",
            n_workers=args.workers,
            backend=args.backend,
            algo_params=_json_object(args.algo_params),
        )
        if outcome["n_ok"] == 0:
            print("[!] No run succeeded; statistics skipped.")
            return 1
        from core.analysis.stat_tests import analyze_directory_and_export_latex
        analyze_directory_and_export_latex(
            outcome["manifest_dir"],
            export_latex=args.export_latex if args.export_latex else False,
            metric=args.metric,
            reference=args.reference,
            alpha=args.alpha,
        )
        return 0 if outcome["n_ok"] == outcome["n_tasks"] else 1

    if args.command == "stats":
        from core.analysis.stat_tests import analyze_directory_and_export_latex
        table = analyze_directory_and_export_latex(
            args.results_dir,
            export_latex=args.export_latex,
            metric=args.metric,
            reference=args.reference,
            alpha=args.alpha,
        )
        return 0 if table else 1

    if args.command == "verify":
        return print_verification(verify_directory(args.directory), as_json=args.json)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
