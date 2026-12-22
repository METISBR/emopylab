"""Compute indicators from sealed EmoPyLab records without rerunning a solver."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from core.execution.provenance import array_sha256, seal, verify_record
from metrics import community_metrics, iqhv, ndtree_hv, norm_r2_hv
from metrics.evaluator import MetricEvaluator
from metrics.indicators import GDPlus
from problems.registry import get_problem

_REFERENCE = {"CPF", "DeltaP", "DM", "GD", "HV", "IGD", "IGDp", "Spread",
              "GDPlus", "Task1_HV", "Task2_HV", "Task1_IGD", "Task2_IGD"}
_POINT = {"IQHV": iqhv, "NDTreeHV": ndtree_hv, "NormR2HV": norm_r2_hv}
_NAMES = (*community_metrics.METRICS, "GDPlus", "hv_fast", *_POINT)
_ALIASES = {"igd_plus": "IGDp", "igdplus": "IGDp", "hv_fast_mc": "hv_fast",
            "hausdorff": "DeltaP", "gd_plus": "GDPlus", **{n.lower(): n for n in _NAMES}}


def reconstruct(record):
    """Only replay known deterministic sampling contracts with explicit settings."""
    name = record["problem_name"].lower()
    count = record.get("parameters", {}).get("n_pareto_points")
    if (name not in {"zdt1", "zdt2", "zdt4", "zdt6"} or record.get("n_obj") != 2
            or type(count) is not int or not 2 <= count <= 1_000_000
            or type(record.get("n_var")) is not int or record["n_var"] < 2):
        return None
    problem = get_problem(name, n_var=record["n_var"])
    return problem.pareto_front(n_pareto_points=count)


def _matrix(data, columns=None):
    values = np.asarray(data, dtype=float)
    if (values.ndim != 2 or not values.size or not np.isfinite(values).all()
            or (columns is not None and values.shape[1] != columns)):
        raise ValueError("Expected a finite, non-empty matrix with matching dimensions")
    return values


def _score(name, front, ctx):
    pf = ctx.get("pareto_front")
    if name in _REFERENCE and pf is None:
        raise ValueError("reference front required")
    if name in _POINT or name == "hv_fast":
        point = ctx.get("ref_point")
        if point is None and pf is None:
            raise ValueError("reference front or reference point required")
        if name == "hv_fast":
            return MetricEvaluator.evaluate("hv_fast", front, ctx)
        if point is None:
            point = np.max(pf, axis=0) * 1.1
        return _POINT[name](front, ref_point=point)
    if name == "GDPlus":
        return GDPlus(pf)(front)
    if name.startswith(("Task1_", "Task2_")) and not ctx.get("multitask"):
        raise ValueError("task labels required")
    if name.startswith(("Upper_level_", "Lower_level_")) and not ctx.get("bilevel"):
        raise ValueError("bilevel problem required")
    if name == "Min_value" and front.shape[1] != 1:
        raise ValueError("single objective required")
    if name in {"H_old", "H_adap", "Mean_HV", "Mean_IGD", "Worst_HV", "Worst_IGD"}:
        raise ValueError("additional objective evaluations required")
    if name in {"PD", "Feasible_rate"} and ctx.get("current_population_F") is None:
        raise ValueError("full population required")
    if name == "IGDX" and (ctx.get("pareto_set") is None or ctx.get("current_population_X") is None):
        raise ValueError("reference set and population decisions required")
    return community_metrics.METRICS[name](front, ctx)


def indicators(front, names=None, *, context=None):
    """Return finite results and a reason for every unavailable indicator."""
    front = _matrix(front)
    ctx = {"backend": "numpy", **(context or {})}
    values, missing = {}, {}
    for requested in names or _NAMES:
        name = _ALIASES.get(requested.strip().lower())
        if name is None:
            raise ValueError(f"Unknown metric {requested}")
        if name in values or name in missing:
            continue
        try:
            value = float(_score(name, front, ctx))
            if not np.isfinite(value):
                raise ValueError("undefined for these inputs")
            values[name] = value
        except (ValueError, TypeError, ArithmeticError, IndexError, RuntimeError) as exc:
            missing[name] = str(exc) or type(exc).__name__
    return {"metrics": values, "unavailable": missing}


def analyze(meta, names=None, *, reference=None):
    """Analyze one sidecar using a supplied, saved or reproducibly sampled front."""
    path = Path(meta)
    record = json.loads(path.read_text(encoding="utf-8"))
    check = verify_record(record, base_dir=path.parent)
    if not check["ok"]:
        raise ValueError(", ".join(check["issues"]))
    artifacts = record["artifacts"]
    saved = artifacts.get("arrays", {})
    data = saved.get("F", {}).get("values")
    if data is None:
        files = [path.parent / f["file"] for f in artifacts["files"]
                 if Path(f["file"]).name.startswith("front_")]
        if len(files) != 1:
            raise ValueError("Expected one front artifact")
        data = np.loadtxt(files[0], delimiter=",", skiprows=1, ndmin=2)
    front = _matrix(data, record.get("n_obj"))
    if saved.get("F", {}).get("sha256", array_sha256(front)) != array_sha256(front):
        raise ValueError("Front differs from recorded objectives")
    source = "provided"
    if reference is None:
        reference = saved.get("PF", {}).get("values")
        source = "saved"
    if reference is None:
        reference = reconstruct(record)
        source = "reconstructed" if reference is not None else "unavailable"
    details = {"source": source}
    ctx = {}
    if reference is not None:
        pf = _matrix(reference, front.shape[1])
        ctx["pareto_front"] = pf
        details.update(sha256=array_sha256(pf), points=len(pf))
        if source == "reconstructed":
            details.update(method="pareto_front", n_var=record["n_var"],
                           n_pareto_points=record["parameters"]["n_pareto_points"])
    return seal({"source_file": path.name, "source_sha256": record["payload_sha256"],
                 "problem": record["problem_name"], "algorithm": record["algorithm_name"],
                 "seed": record["seed"], "reference": details, **indicators(front, names, context=ctx)})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="Numeric CSV without a header, for one problem")
    parser.add_argument("--metrics", help="Comma-separated indicators, default all")
    args = parser.parse_args(argv)
    paths = sorted(args.source.glob("meta_*.json")) if args.source.is_dir() else [args.source]
    if not paths or args.output.name.startswith(("meta_", "manifest_")):
        parser.error("Expected run records and a separate output filename")
    pf = None
    if args.reference:
        identities = set()
        for path in paths:
            rec = json.loads(path.read_text(encoding="utf-8"))
            identities.add((rec["problem_name"], rec.get("n_var"), rec.get("n_obj")))
        if len(identities) != 1:
            parser.error("A shared reference requires the same problem and dimensions")
        pf = np.loadtxt(args.reference, delimiter=",", ndmin=2)
    names = args.metrics.split(",") if args.metrics else None
    records = [analyze(path, names, reference=pf) for path in paths]
    with args.output.open("x", encoding="utf-8") as dest:
        json.dump(records, dest, indent=2, allow_nan=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
