"""Worker-count scaling of a fixed campaign, with and without thread-oversubscription control.

A fixed workload (``--runs`` independent optimizations of one algorithm on one problem) is executed on pools of
W = 1, 2, 4, ... worker processes. For each W the wall-clock time of the whole workload is measured and reported as
parallel speedup S_W = T_1 / T_W and parallel efficiency E_W = S_W / W.

Two policies are compared:
  - ``pinned``    every worker runs on one numerical thread (the EmoPyLab default, core.execution.threads);
  - ``unpinned``  the BLAS/OpenMP thread variables are removed, so every worker lets its numerical runtime start
                  as many threads as it wants (the configuration that oversubscribes a node).

Workers are started with ``spawn``; the time of each pool includes worker start-up (interpreter, imports and JIT
warm-up), which is part of what a campaign really costs. Each (policy, W) point is repeated ``--repeats`` times and
the median is reported; all repetitions are stored.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import os
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.cli import _worker_task  # noqa: E402
from core.execution.threads import (  # noqa: E402
    BLAS_THREAD_ENV_VARS,
    restore_environment,
    single_threaded_workers,
    worker_initializer,
)


def build_tasks(args: argparse.Namespace, out_dir: str) -> list[dict]:
    return [
        {
            "algo": args.algo, "problem": args.problem, "pop_size": args.pop_size, "n_gen": args.n_gen,
            "max_evals": args.max_evals, "run_seed": seed, "run_idx": seed, "n_var": None, "n_obj": args.n_obj,
            "out_dir": out_dir, "manifest_dir": out_dir, "backend": "cpu", "tag_objectives": True,
            "manifest_sha256": None,
        }
        for seed in range(1, args.runs + 1)
    ]


def run_pool(tasks: list[dict], workers: int, pinned: bool) -> tuple[float, int]:
    context = multiprocessing.get_context("spawn")
    start = time.perf_counter()
    if pinned:
        with single_threaded_workers(1), concurrent.futures.ProcessPoolExecutor(
            max_workers=workers, mp_context=context, initializer=worker_initializer, initargs=(1,)
        ) as pool:
            results = list(pool.map(_worker_task, tasks))
    else:
        previous = {name: os.environ.pop(name, None) for name in BLAS_THREAD_ENV_VARS}
        try:
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
                results = list(pool.map(_worker_task, tasks))
        finally:
            restore_environment(previous)
    return time.perf_counter() - start, sum(1 for r in results if r.get("success"))


def main() -> None:
    cores = os.cpu_count() or 1
    default_workers = sorted({w for w in (1, 2, 4, 8, 16, 32, 36, 40, cores) if w <= cores})
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algo", default="NSGA3")
    ap.add_argument("--problem", default="DTLZ2")
    ap.add_argument("--n-obj", type=int, default=5)
    ap.add_argument("--pop-size", type=int, default=100)
    ap.add_argument("--n-gen", type=int, default=100)
    ap.add_argument("--max-evals", type=int, default=None)
    ap.add_argument("--runs", type=int, default=48, help="independent runs in the fixed workload")
    ap.add_argument("--workers", type=int, nargs="+", default=default_workers)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--policies", nargs="+", default=["pinned", "unpinned"], choices=["pinned", "unpinned"])
    ap.add_argument("--out", type=Path, default=ROOT / "resultados" / "worker_scaling_benchmark.json")
    args = ap.parse_args()

    payload = {
        "protocol": {
            "workload": f"{args.runs} runs of {args.algo} on {args.problem} (M={args.n_obj}, N={args.pop_size}, "
                        + (f"{args.max_evals} evaluations" if args.max_evals else f"{args.n_gen} generations") + ")",
            "start_method": "spawn",
            "timing": "wall-clock of the whole workload, worker start-up included; median of the repetitions",
            "repeats": args.repeats,
            "thread_variables": list(BLAS_THREAD_ENV_VARS),
        },
        "host": {"platform": platform.platform(), "python": platform.python_version(),
                 "machine": platform.machine(), "logical_cpus": cores},
        "policies": {},
    }

    print(f"Workload: {payload['protocol']['workload']} | logical CPUs: {cores}")
    for policy in args.policies:
        rows = []
        baseline = None
        print(f"\n[{policy}]")
        for workers in args.workers:
            times = []
            for _ in range(args.repeats):
                with tempfile.TemporaryDirectory(prefix="emopylab_scaling_") as tmp:
                    wall, n_ok = run_pool(build_tasks(args, tmp), workers, pinned=(policy == "pinned"))
                if n_ok != args.runs:
                    raise RuntimeError(f"{policy} W={workers}: only {n_ok}/{args.runs} runs succeeded")
                times.append(wall)
            median = statistics.median(times)
            baseline = median if baseline is None else baseline
            speedup = baseline / median
            rows.append({"workers": workers, "wall_seconds": times, "wall_seconds_median": median,
                         "speedup": speedup, "efficiency": speedup / workers * args.workers[0]})
            print(f"  W={workers:3d}: {median:7.2f} s (runs: {', '.join(f'{t:.2f}' for t in times)}) | "
                  f"speedup {speedup:5.2f}x | efficiency {rows[-1]['efficiency'] * 100:5.1f}%", flush=True)
        payload["policies"][policy] = rows
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2))

    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
