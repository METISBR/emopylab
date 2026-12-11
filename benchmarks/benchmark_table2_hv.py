"""Table 3, Panel A of the article: exact WFG hypervolume vs Fast-MC (Sobol QMC) on synthetic spherical fronts.

The file and its output keep the table number of the first submission (Table 2).

Protocol: unit-sphere front (|x_i| of a Gaussian, L2-normalised), N points, reference point 1.1 * 1_M.
Each configuration (M, N) is measured over `--reps` independent fronts (seed = rep). One untimed warm-up call per
estimator is made before timing so import / lazy-init / JIT cost is excluded. Fast-MC is run with every K in `--ks`.
The relative error is measured against the exact WFG value of the *same* front.

Writes a JSON artifact with raw per-rep values and summary statistics (median time, mean/max relative error).
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from metrics.hv_fast_mc import hv_mc_raw  # noqa: E402
from util.hv import hypervolume as hv_exact  # noqa: E402


def make_front(m: int, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = np.abs(rng.standard_normal((n, m)))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, (time.perf_counter() - t0) * 1e3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ms", type=int, nargs="+", default=[3, 4, 5, 6, 8])
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--ks", type=int, nargs="+", default=[10_000, 100_000])
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--exact-timeout-m", type=int, default=5,
                    help="Largest M for which exact WFG is evaluated (M>=6 exact is exponentially slow).")
    ap.add_argument("--out", type=Path, default=ROOT / "resultados" / "table2_hv_benchmark.json")
    args = ap.parse_args()

    warm = make_front(3, 20, 12345)
    hv_exact(warm, np.full(3, 1.1))
    for k in args.ks:
        hv_mc_raw(warm, np.full(3, 1.1), sample_num=k, seed=0)

    rows = []

    def flush_payload():
        payload = {
            "protocol": "unit-sphere fronts, ref=1.1*1_M, 1 untimed warm-up, per-rep fresh front, error vs exact WFG",
            "host": {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "numpy": np.__version__,
                "machine": platform.machine(),
            },
            "rows": rows,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2))

    for m in args.ms:
        ref = np.full(m, 1.1)
        t_exact, hv_true = [], []
        mc = {k: {"t_ms": [], "rel_err_pct": []} for k in args.ks}
        do_exact = m <= args.exact_timeout_m
        for rep in range(args.reps):
            f = make_front(m, args.n, rep)
            if do_exact:
                v, dt = timed(lambda: hv_exact(f, ref))
                t_exact.append(dt)
                hv_true.append(v)
            for k in args.ks:
                est, dt = timed(lambda: hv_mc_raw(f, ref, sample_num=k, seed=rep))
                mc[k]["t_ms"].append(dt)
                if do_exact:
                    mc[k]["rel_err_pct"].append(abs(est - hv_true[-1]) / hv_true[-1] * 100.0)
        row = {"M": m, "N": args.n, "reps": args.reps, "exact_evaluated": do_exact}
        if do_exact:
            row["exact_ms"] = {
                "median": float(np.median(t_exact)),
                "min": float(np.min(t_exact)),
                "max": float(np.max(t_exact)),
            }
        else:
            row["exact_ms"] = {"median": None, "note": "exact skipped (M > exact_timeout_m; exponential in M)"}
        row["fast_mc"] = {}
        for k in args.ks:
            e = mc[k]["rel_err_pct"]
            row["fast_mc"][str(k)] = {
                "median_ms": float(np.median(mc[k]["t_ms"])),
                "mean_rel_err_pct": float(np.mean(e)) if e else None,
                "max_rel_err_pct": float(np.max(e)) if e else None,
            }
        rows.append(row)
        flush_payload()
        ex = f"{row['exact_ms']['median']:.2f} ms" if do_exact else "skipped (M > timeout_m)"
        print(f"M={m} N={args.n} exact median: {ex}", flush=True)
        for k in args.ks:
            s = row["fast_mc"][str(k)]
            err = (
                f"{s['mean_rel_err_pct']:.4f}% (max {s['max_rel_err_pct']:.4f}%)"
                if s["mean_rel_err_pct"] is not None
                else "n/a"
            )
            print(f"    K={k:>7}: median {s['median_ms']:.2f} ms, rel.err {err}", flush=True)
    print(f"wrote {args.out}")

if __name__ == "__main__":
    main()
