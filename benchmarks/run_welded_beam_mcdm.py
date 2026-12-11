"""Table 6 of the article (welded beam case study): 4-objective welded beam -> NSGA-II -> TOPSIS / PROMETHEE II / Compromise (L2) -> x*.

Protocol: NSGA-II (pop 100, 500 generations) on WeldedBeam4Obj. The decision front is the feasible non-dominated set
returned by the run. Weights follow the order of the objectives [cost, shear, bending, deflection].
The primary run uses --seed (default 42); --stability-seeds extra seeds quantify how stable each method's pick is.
Everything printed is also written to a JSON artifact; nothing is hand-edited.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from algorithms.nsga2.nsga2 import NSGA2  # noqa: E402
from core.mcdm.decision import select_compromise_solution  # noqa: E402
from core.optimize import minimize  # noqa: E402
from problems.constrained import WeldedBeam4Obj  # noqa: E402

OBJ_NAMES = ["cost", "shear", "bending", "deflection"]
VAR_NAMES = ["h", "l", "t", "b"]
WEIGHTS = np.array([0.40, 0.15, 0.15, 0.30])
METHODS = {"TOPSIS": "topsis", "PROMETHEE II": "promethee", "Compromise (L2)": "l2"}


def run_front(seed: int, pop_size: int, n_gen: int):
    problem = WeldedBeam4Obj()
    res = minimize(problem, NSGA2(pop_size=pop_size), ("n_gen", n_gen), seed=seed, verbose=False)
    X, F, G = (np.asarray(a, dtype=float) for a in (res.X, res.F, res.G))
    feas = (G <= 0.0).all(axis=1)
    if not feas.any():
        raise RuntimeError(f"seed {seed}: no feasible solution returned")
    return X[feas], F[feas]


def pick(front_F: np.ndarray, front_X: np.ndarray) -> dict:
    out = {}
    for label, method in METHODS.items():
        r = select_compromise_solution(front_F, method=method, weights_array=WEIGHTS, X=front_X)
        out[label] = {
            "index": int(r["index"]),
            "objectives": dict(zip(OBJ_NAMES, map(float, r["selected"]))),
            "x_star": dict(zip(VAR_NAMES, map(float, r["x_selected"]))),
            "score": float(r["score"]),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pop-size", type=int, default=100)
    ap.add_argument("--n-gen", type=int, default=500)
    ap.add_argument("--stability-seeds", type=int, default=9, help="extra seeds (seed+1 .. seed+k) for stability")
    ap.add_argument("--out", type=Path, default=ROOT / "resultados" / "welded_beam_mcdm.json")
    args = ap.parse_args()

    X, F = run_front(args.seed, args.pop_size, args.n_gen)
    primary = pick(F, X)
    print(f"seed={args.seed}: |front|={len(F)}; weights={dict(zip(OBJ_NAMES, WEIGHTS.tolist()))}")
    for label, row in primary.items():
        o = row["objectives"]
        x = row["x_star"]
        print(f"  {label:16s} idx={row['index']:3d}  cost={o['cost']:.3f} shear={o['shear']:.1f} "
              f"bend={o['bending']:.1f} defl={o['deflection']:.5f} | h={x['h']:.4f} l={x['l']:.4f} t={x['t']:.4f} b={x['b']:.4f}")

    stability = {label: [] for label in METHODS}
    seeds = [args.seed + i for i in range(1, args.stability_seeds + 1)]
    for s in seeds:
        Xs, Fs = run_front(s, args.pop_size, args.n_gen)
        picks = pick(Fs, Xs)
        for label in METHODS:
            stability[label].append(picks[label]["objectives"])
    summary = {}
    for label, rows in stability.items():
        arr = np.array([[r[k] for k in OBJ_NAMES] for r in rows])
        summary[label] = {"seeds": seeds,
                          "mean": dict(zip(OBJ_NAMES, arr.mean(0).tolist())),
                          "std": dict(zip(OBJ_NAMES, arr.std(0, ddof=1).tolist()))}
        print(f"  stability {label:16s} cost {arr[:,0].mean():.3f}+/-{arr[:,0].std(ddof=1):.3f}  "
              f"defl {arr[:,3].mean():.5f}+/-{arr[:,3].std(ddof=1):.5f}  (n={len(seeds)})")

    payload = {"protocol": {"algorithm": "NSGA2", "pop_size": args.pop_size, "n_gen": args.n_gen,
                            "primary_seed": args.seed, "stability_seeds": seeds,
                            "weights": dict(zip(OBJ_NAMES, WEIGHTS.tolist())),
                            "front_size_primary": int(len(F))},
               "primary": primary, "stability": summary}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
