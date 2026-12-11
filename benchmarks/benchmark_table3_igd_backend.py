"""Table 3, Panel B of the article: IGD+ on the NumPy baseline against the tensor backends.

Protocol: a front of ``--n`` points and a reference set of ``--ref`` points, both drawn on the unit sphere
(|x_i| of a Gaussian, L2-normalised; the front is pushed outward by 5% so that the indicator is not zero).
Each (M, backend) pair is timed over ``--reps`` independent fronts (seed = rep) after one untimed warm-up call,
so imports, lazy initialisation and kernel compilation are excluded. The value returned by every backend is
compared with the NumPy value of the same front (``max_abs_delta``).

Backends are the metric modules of the platform: ``metrics.community_metrics`` (NumPy) and its MLX, PyTorch and
JAX counterparts. A backend that is not installed is reported as skipped. Timings depend on the machine; the JSON
artifact records the host and the date of the measurement.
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


def _sphere(rng: np.random.Generator, n: int, m: int) -> np.ndarray:
    pts = np.abs(rng.normal(size=(n, m)))
    return pts / np.linalg.norm(pts, axis=1, keepdims=True)


def _backends() -> dict[str, object]:
    """Name -> IGD+ callable (front, context) of every installed backend."""
    from metrics import community_metrics as cpu

    found: dict[str, object] = {"numpy": cpu._metric_IGDp}
    for name, module, func, flag in (("mlx", "metrics.community_metrics_MLX", "_metric_IGDp_MLX", "_HAS_MLX"),
                                     ("torch", "metrics.community_metrics_Torch", "_metric_IGDp_Torch", "_HAS_TORCH"),
                                     ("jax", "metrics.community_metrics_JAX", "_metric_IGDp_JAX", "_HAS_JAX")):
        try:
            mod = __import__(module, fromlist=[func])
        except Exception:
            continue
        if getattr(mod, flag, True):
            found[name] = getattr(mod, func)
    return found


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ms", type=int, nargs="+", default=[3, 5, 8, 15], help="objective dimensions")
    ap.add_argument("--n", type=int, default=1000, help="points of the evaluated front")
    ap.add_argument("--ref", type=int, default=1000, help="points of the reference set")
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--out", type=Path, default=ROOT / "resultados" / "table3_panel_b_igd_backends.json")
    args = ap.parse_args()

    backends = _backends()
    rows = []
    for m in args.ms:
        fronts = [(1.05 * _sphere(np.random.default_rng(rep), args.n, m),
                   _sphere(np.random.default_rng(10_000 + rep), args.ref, m)) for rep in range(args.reps)]
        base_values: list[float] = []
        row = {"M": m, "N": args.n, "reference_points": args.ref, "reps": args.reps, "backends": {}}
        for name, fn in backends.items():
            fn(fronts[0][0], {"pareto_front": fronts[0][1]})                      # untimed warm-up
            times, values = [], []
            for front, ref in fronts:
                t0 = time.perf_counter()
                value = float(fn(front, {"pareto_front": ref}))
                times.append((time.perf_counter() - t0) * 1e3)
                values.append(value)
            if name == "numpy":
                base_values = values
            row["backends"][name] = {
                "median_ms": float(np.median(times)), "min_ms": float(np.min(times)), "max_ms": float(np.max(times)),
                "max_abs_delta_vs_numpy": float(np.max(np.abs(np.asarray(values) - np.asarray(base_values)))),
            }
        base = row["backends"]["numpy"]["median_ms"]
        for name, rec in row["backends"].items():
            rec["speedup_vs_numpy"] = float(base / rec["median_ms"])
            print(f"M={m:2d} {name:6s} {rec['median_ms']:8.3f} ms  x{rec['speedup_vs_numpy']:6.2f}  "
                  f"delta {rec['max_abs_delta_vs_numpy']:.2e}")
        rows.append(row)

    artifact = {
        "protocol": "unit-sphere front (x1.05) vs unit-sphere reference set, 1 untimed warm-up, per-rep fresh fronts",
        "measured_on": _dt.date.today().isoformat(),
        "host": {"platform": platform.platform(), "python": platform.python_version(), "machine": platform.machine(),
                 "numpy": np.__version__},
        "backends_available": sorted(backends),
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
