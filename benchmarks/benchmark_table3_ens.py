"""Table 3, Panel C of the article: ENS with binary search against classical fast non-dominated sorting.

Three kernels of the platform are timed on the same uniformly random objective matrices:

* ``fnds``        ``util.nds.non_dominated_sorting.fast_non_dominated_sort`` (interpreted, O(M N^2));
* ``ens_bs``      ``core.nds.ens.efficient_non_dominated_sort_reference`` (interpreted ENS-BS, the kernel measured
                  in the article);
* ``ens_bs_jit``  ``core.nds.ens.efficient_non_dominated_sort`` (the compiled ENS-BS kernel used by default since
                  release 1.0.8; one untimed call compiles it before timing).

Every configuration (N, M) is measured over ``--reps`` matrices (seed = rep) and the median is reported. The fronts
of the three kernels are checked to be the same partition. ``comparisons_saved_pct`` counts solution-to-solution
dominance checks: N (N - 1) / 2 for FNDS against the checks ENS-BS performs with early exit at the first dominating
member of a front.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.nds.ens import efficient_non_dominated_sort, efficient_non_dominated_sort_reference  # noqa: E402
from util.nds.non_dominated_sorting import fast_non_dominated_sort  # noqa: E402


def count_ens_bs_checks(F: np.ndarray) -> int:
    """Number of solution-to-solution dominance checks of ENS-BS (sequential scan of a front, early exit)."""
    n, m = F.shape
    order = np.lexsort([F[:, k] for k in reversed(range(m))])
    fronts: list[list[int]] = []
    checks = 0
    for p in order:
        lo, hi = 0, len(fronts)
        while lo < hi:
            mid = (lo + hi) // 2
            dominated = False
            for q in fronts[mid]:
                checks += 1
                if np.all(F[q] <= F[p]) and np.any(F[q] < F[p]):
                    dominated = True
                    break
            if dominated:
                lo = mid + 1
            else:
                hi = mid
        if lo == len(fronts):
            fronts.append([])
        fronts[lo].append(int(p))
    return checks


def _partition(fronts) -> list[frozenset[int]]:
    return [frozenset(int(i) for i in f) for f in fronts]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", type=str, nargs="+", default=["500x5", "1000x3", "1000x5", "2000x3"],
                    help="configurations as NxM")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", type=Path, default=ROOT / "resultados" / "table3_panel_c_ens.json")
    args = ap.parse_args()

    efficient_non_dominated_sort(np.random.default_rng(0).random((16, 3)))       # compile outside the timings
    kernels = (("fnds", fast_non_dominated_sort), ("ens_bs", efficient_non_dominated_sort_reference),
               ("ens_bs_jit", efficient_non_dominated_sort))
    rows = []
    for cfg in args.configs:
        n, m = (int(v) for v in cfg.lower().split("x"))
        times: dict[str, list[float]] = {name: [] for name, _ in kernels}
        saved, same = [], True
        for rep in range(args.reps):
            F = np.random.default_rng(rep).random((n, m))
            parts = []
            for name, fn in kernels:
                t0 = time.perf_counter()
                fronts = fn(F)
                times[name].append((time.perf_counter() - t0) * 1e3)
                parts.append(_partition(fronts))
            same = same and parts[0] == parts[1] == parts[2]
            saved.append(100.0 * (1.0 - count_ens_bs_checks(F) / (n * (n - 1) / 2)))
        med = {name: float(np.median(v)) for name, v in times.items()}
        row = {"N": n, "M": m, "reps": args.reps, "median_ms": med,
               "speedup_ens_bs_vs_fnds": med["fnds"] / med["ens_bs"],
               "speedup_ens_bs_jit_vs_fnds": med["fnds"] / med["ens_bs_jit"],
               "comparisons_saved_pct": float(np.mean(saved)), "identical_fronts": bool(same)}
        rows.append(row)
        print(f"N={n:5d} M={m}: FNDS {med['fnds']:9.2f} ms | ENS-BS {med['ens_bs']:8.2f} ms "
              f"(x{row['speedup_ens_bs_vs_fnds']:.2f}) | ENS-BS jit {med['ens_bs_jit']:7.3f} ms "
              f"(x{row['speedup_ens_bs_jit_vs_fnds']:.0f}) | saved {row['comparisons_saved_pct']:.1f}% | "
              f"same fronts: {same}")

    artifact = {
        "protocol": "uniform random objective matrices in [0, 1]^M, per-rep fresh matrix, median wall time",
        "measured_on": _dt.date.today().isoformat(),
        "host": {"platform": platform.platform(), "python": platform.python_version(), "machine": platform.machine(),
                 "numpy": np.__version__},
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
