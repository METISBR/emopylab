"""Deep Performance Metric Evaluator and Quality Indicator Suite for EmoPyLab.

This module unifies metric evaluation (HV, IGD, IGD+, GD, GD+, Delta_p, R2 and Spacing)
behind a minimal, deep interface with adaptive hardware/dimension dispatching.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union
import numpy as np

from metrics._distances import distance_minima as _distance_minima
from metrics._distances import spacing_minima as _spacing_minima
from metrics.indicators import GDPlus as _NativeGDPlus, HV as _NativeHV, R2 as _NativeR2

try:
    from util.nds.non_dominated_sorting import NonDominatedSorting
    _NDS = NonDominatedSorting()
except Exception:  # noqa: BLE001
    _NDS = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Numerical helper routines
# ---------------------------------------------------------------------------

def _as_2d_float(values: Any) -> np.ndarray:
    """Ensure array is at least 2D float64 with finite values."""
    if values is None:
        return np.empty((0, 0), dtype=float)
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 0:
        return np.empty((0, 0), dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


def _non_dominated_front(F: np.ndarray) -> np.ndarray:
    """Extract first non-dominated front using efficient non-dominated sort."""
    if F.size == 0 or F.shape[0] <= 1:
        return F
    if _NDS is None:
        return F
    try:
        fronts = _NDS.do(F, n_stop_if_ranked=1)
        if fronts and len(fronts[0]) > 0:
            return F[fronts[0]]
    except Exception:
        pass
    return F


# ---------------------------------------------------------------------------
# Core Quality Indicator Algorithms
# ---------------------------------------------------------------------------

def generational_distance(F: np.ndarray, PF: np.ndarray, p: float = 1.0) -> float:
    """Calculate Generational Distance (GD_p) from approximated front F to true PF."""
    F = _as_2d_float(F)
    PF = _as_2d_float(PF)
    if F.size == 0 or PF.size == 0:
        return float("nan")
    p_val = float(max(1e-6, p))
    # Distance from each solution in F to nearest solution in PF
    dists, _ = _distance_minima(F, PF)
    return float(np.mean(dists ** p_val) ** (1.0 / p_val))


def inverted_generational_distance(F: np.ndarray, PF: np.ndarray, p: float = 1.0) -> float:
    """Calculate Inverted Generational Distance (IGD_p) from true PF to approximated front F."""
    F = _as_2d_float(F)
    PF = _as_2d_float(PF)
    if F.size == 0 or PF.size == 0:
        return float("nan")
    p_val = float(max(1e-6, p))
    # Distance from each point in PF to nearest solution in F
    _, dists = _distance_minima(F, PF)
    return float(np.mean(dists ** p_val) ** (1.0 / p_val))


def averaged_hausdorff_distance(F: np.ndarray, PF: np.ndarray, p: float = 1.0) -> Tuple[float, float, float]:
    """Calculate Averaged Hausdorff Distance Delta_p = max(GD_p, IGD_p).

    Returns (Delta_p, GD_p, IGD_p).
    """
    F, PF = _as_2d_float(F), _as_2d_float(PF)
    if F.size == 0 or PF.size == 0:
        return (float("nan"),) * 3
    p_val = float(max(1e-6, p))
    rows, cols = _distance_minima(F, PF)
    gd = float(np.mean(rows ** p_val) ** (1.0 / p_val))
    igd = float(np.mean(cols ** p_val) ** (1.0 / p_val))
    if math.isnan(gd) or math.isnan(igd):
        return float("nan"), gd, igd
    return float(max(gd, igd)), gd, igd


#: Exact hypervolume is used up to this number of objectives; Fast-MC is the default above it.
HV_EXACT_MAX_OBJECTIVES = 5
#: Largest non-dominated set evaluated exactly for M in {4, 5} (pure-NumPy WFG: roughly one second at the limit).
HV_EXACT_MAX_POINTS = {4: 400, 5: 100}


def hypervolume(F: np.ndarray,
                PF: Optional[np.ndarray] = None,
                ref_point: Optional[Sequence[float] | np.ndarray] = None,
                n_obj: Optional[int] = None,
                sample_num: int = 10_000,
                seed: int = 1,
                context: Optional[Mapping[str, Any]] = None) -> float:
    """Hypervolume with the dimension-aware dispatch policy of EmoPyLab.

    When the true Pareto front ``PF`` is given, objectives are first normalized by its range (reference point
    1.1 x the nadir, mapped to the unit point), so the value lies in [0, 1] and is comparable across problems for
    every number of objectives. Then:

    - M <= 5: exact computation (sweep for M <= 3, WFG recursion for M in {4, 5}), as long as the non-dominated
      set has at most ``HV_EXACT_MAX_POINTS[M]`` points, which keeps a call around one second;
    - M >= 6, or larger fronts: Fast-MC, the scrambled-Sobol quasi-Monte Carlo estimator, with ``sample_num``
      points (10^4 for online tracking, 10^5 for reported results).

    ``context["hv_mode"]`` overrides the policy: ``"exact"`` (always exact, any M) or ``"mc"`` (always Fast-MC).
    """
    F = _as_2d_float(F)
    if F.size == 0:
        return 0.0

    M = int(n_obj or F.shape[1])
    PF_arr = _as_2d_float(PF) if PF is not None else None

    # Step 1: Normalization if true Pareto front is provided
    if PF_arr is not None and PF_arr.size > 0:
        fmin = np.min(PF_arr, axis=0)
        fmax = np.max(PF_arr, axis=0)
        den = (fmax - fmin) * 1.1
        den = np.where(np.abs(den) <= 1e-12, 1.0, den)
        norm_F = (F - fmin) / den
        # Exclude solutions out of bounds (> 1.0)
        norm_F = norm_F[~np.any(norm_F > 1.0, axis=1)]
        if norm_F.size == 0:
            return 0.0
        canonical_ref = np.ones(M)
    else:
        norm_F = F
        if ref_point is not None:
            canonical_ref = np.asarray(ref_point, dtype=float)
        else:
            canonical_ref = np.max(norm_F, axis=0) * 1.1

    # Step 2: exact or quasi-Monte Carlo, in the same (normalized or user-referenced) space for every M.
    ctx = dict(context or {})
    mode = str(ctx.get("hv_mode", "auto")).strip().lower()
    valid_idx = np.all(norm_F <= canonical_ref, axis=1)
    if not np.any(valid_idx):
        return 0.0
    points = norm_F[valid_idx]

    if mode not in {"mc", "fast_mc", "montecarlo"}:
        use_exact = mode == "exact" or M <= 3
        if not use_exact and M <= HV_EXACT_MAX_OBJECTIVES:
            # Only the non-dominated points bound the dominated region; the exact cost depends on their number.
            points = _non_dominated_front(points)
            use_exact = points.shape[0] <= HV_EXACT_MAX_POINTS.get(M, 0)
        if use_exact:
            if M <= 3 and _NativeHV is not None:
                try:
                    return float(_NativeHV(ref_point=canonical_ref)(points))
                except Exception:
                    pass
            try:
                from util.hv import hypervolume as _exact_wfg
                return float(_exact_wfg(points, canonical_ref))
            except Exception:
                pass

    try:
        from metrics.hv_fast_mc import _tensor_mc_core
        lo = np.min(points, axis=0)
        if np.any(canonical_ref < lo):
            return 0.0
        samples = int(ctx.get("hv_mc_samples", sample_num))
        return float(_tensor_mc_core(points, lo, canonical_ref, sample_num=samples, seed=int(ctx.get("hv_seed", seed))))
    except Exception:
        pass

    # Last resort: the native indicator
    if _NativeHV is not None:
        try:
            return float(_NativeHV(ref_point=canonical_ref)(points))
        except Exception:
            pass

    return float("nan")


def spacing(F: np.ndarray) -> float:
    """Calculate Spacing metric (Schott, 1995) measuring uniformity of front spread."""
    F = _as_2d_float(F)
    n_points = F.shape[0]
    if n_points <= 1:
        return 0.0
    # Pairwise Manhattan/L1 distance
    min_dists = _spacing_minima(F)
    d_mean = np.mean(min_dists)
    if d_mean <= 1e-12:
        return 0.0
    return float(np.sqrt(np.sum((min_dists - d_mean) ** 2) / (n_points - 1)))


def r2_indicator(
    F: np.ndarray,
    PF: Optional[np.ndarray] = None,
    W: Optional[np.ndarray] = None,
    n_partitions: Optional[int] = None,
) -> float:
    """Calculate R2 indicator using native tensor vectorization."""
    return float(_NativeR2(pf=PF, ref_dirs=W, n_partitions=n_partitions).do(F))


# ---------------------------------------------------------------------------
# Deep Metric Evaluator
# ---------------------------------------------------------------------------

class UnknownMetricError(ValueError):
    """The name is not one of the indicators of :class:`MetricEvaluator`."""


class MetricEvaluator:
    """Deep Module presenting a single unified seam for metric evaluation.

    Interface:
      evaluate(metric_name: str, front: np.ndarray, context: Mapping[str, Any] | None = None) -> float
    """

    @classmethod
    def evaluate(cls,
                 metric_name: str,
                 front: Any,
                 context: Optional[Mapping[str, Any]] = None) -> float:
        """Evaluate a given metric name against an approximated Pareto front."""
        name = str(metric_name).strip()
        ctx = dict(context or {})
        F = _as_2d_float(front)

        pf = ctx.get("pareto_front")
        if pf is None:
            pf = ctx.get("optimum")
        if pf is None:
            pf = ctx.get("reference_front")
        pf_arr = _as_2d_float(pf) if pf is not None else None

        normalized_name = name.upper().replace("_", "").replace("-", "")

        # The accelerated versions of Delta_p only have the default, p = 1.
        mean_distances = float(ctx.get("p", 1.0)) == 1.0

        # Check for active hardware accelerator (MLX on Apple Silicon or PyTorch on CUDA/MPS)
        backend = ctx.get("backend")
        if backend is None:
            try:
                from core.tensor.backend import get_backend_type
                backend = get_backend_type()
            except Exception:
                backend = "numpy"

        if backend == "mlx":
            try:
                from metrics.community_metrics_MLX import METRICS as MLX_METRICS
                if normalized_name in {"IGD", "INVERTEDGENERATIONALDISTANCE"} and "IGD_MLX" in MLX_METRICS:
                    val = MLX_METRICS["IGD_MLX"](front, ctx)
                    if not np.isnan(val):
                        return val
                elif normalized_name in {"IGDP", "IGDPLUS"} and "IGDp_MLX" in MLX_METRICS:
                    val = MLX_METRICS["IGDp_MLX"](front, ctx)
                    if not np.isnan(val):
                        return val
                elif normalized_name in {"GD", "GENERATIONALDISTANCE"} and "GD_MLX" in MLX_METRICS:
                    val = MLX_METRICS["GD_MLX"](front, ctx)
                    if not np.isnan(val):
                        return val
                elif normalized_name in {"SPACING"} and "Spacing_MLX" in MLX_METRICS:
                    val = MLX_METRICS["Spacing_MLX"](front, ctx)
                    if not np.isnan(val):
                        return val
                elif mean_distances and normalized_name in {"DELTAP", "DELTAPLUS", "HAUSDORFF"} and "DeltaP_MLX" in MLX_METRICS:
                    val = MLX_METRICS["DeltaP_MLX"](front, ctx)
                    if not np.isnan(val):
                        return val
            except Exception:
                pass

        elif backend == "torch":
            try:
                from metrics.community_metrics_Torch import METRICS as TORCH_METRICS
                if normalized_name in {"IGD", "INVERTEDGENERATIONALDISTANCE"} and "IGD_Torch" in TORCH_METRICS:
                    val = TORCH_METRICS["IGD_Torch"](front, ctx)
                    if not np.isnan(val):
                        return val
                elif normalized_name in {"IGDP", "IGDPLUS"} and "IGDp_Torch" in TORCH_METRICS:
                    val = TORCH_METRICS["IGDp_Torch"](front, ctx)
                    if not np.isnan(val):
                        return val
                elif normalized_name in {"GD", "GENERATIONALDISTANCE"} and "GD_Torch" in TORCH_METRICS:
                    val = TORCH_METRICS["GD_Torch"](front, ctx)
                    if not np.isnan(val):
                        return val
                elif normalized_name in {"SPACING"} and "Spacing_Torch" in TORCH_METRICS:
                    val = TORCH_METRICS["Spacing_Torch"](front, ctx)
                    if not np.isnan(val):
                        return val
                elif mean_distances and normalized_name in {"DELTAP", "DELTAPLUS", "HAUSDORFF"} and "DeltaP_Torch" in TORCH_METRICS:
                    val = TORCH_METRICS["DeltaP_Torch"](front, ctx)
                    if not np.isnan(val):
                        return val
            except Exception:
                pass

        elif backend == "jax":
            try:
                from metrics.community_metrics_JAX import METRICS as JAX_METRICS
                if normalized_name in {"IGD", "INVERTEDGENERATIONALDISTANCE"} and "IGD_JAX" in JAX_METRICS:
                    val = JAX_METRICS["IGD_JAX"](front, ctx)
                    if not np.isnan(val):
                        return val
                elif normalized_name in {"IGDP", "IGDPLUS"} and "IGDp_JAX" in JAX_METRICS:
                    val = JAX_METRICS["IGDp_JAX"](front, ctx)
                    if not np.isnan(val):
                        return val
                elif normalized_name in {"GD", "GENERATIONALDISTANCE"} and "GD_JAX" in JAX_METRICS:
                    val = JAX_METRICS["GD_JAX"](front, ctx)
                    if not np.isnan(val):
                        return val
                elif normalized_name in {"SPACING"} and "Spacing_JAX" in JAX_METRICS:
                    val = JAX_METRICS["Spacing_JAX"](front, ctx)
                    if not np.isnan(val):
                        return val
                elif mean_distances and normalized_name in {"DELTAP", "DELTAPLUS", "HAUSDORFF"} and "DeltaP_JAX" in JAX_METRICS:
                    val = JAX_METRICS["DeltaP_JAX"](front, ctx)
                    if not np.isnan(val):
                        return val
            except Exception:
                pass
        # Standard CPU NumPy fallback paths
        if normalized_name in {"IGD", "INVERTEDGENERATIONALDISTANCE"}:
            if pf_arr is None or pf_arr.size == 0:
                return float("nan")
            return inverted_generational_distance(F, pf_arr, p=1.0)

        if normalized_name in {"IGDP", "IGDPLUS"}:
            if pf_arr is None or pf_arr.size == 0:
                return float("nan")
            from metrics.community_metrics import _igdp_p_from_context, _igdp_value
            return _igdp_value(F, pf_arr, p=_igdp_p_from_context(ctx, default=2.0))

        if normalized_name in {"GD", "GENERATIONALDISTANCE"}:
            if pf_arr is None or pf_arr.size == 0:
                return float("nan")
            from metrics.community_metrics import _gd_value
            return _gd_value(F, pf_arr)

        if normalized_name in {"GDP", "GDPLUS"}:
            if pf_arr is None or pf_arr.size == 0 or F.size == 0 or F.shape[1] != pf_arr.shape[1]:
                return float("nan")
            return _NativeGDPlus(pf_arr)(F)

        if normalized_name in {"DELTAP", "DELTAPLUS", "HAUSDORFF"}:
            if pf_arr is None or pf_arr.size == 0:
                return float("nan")
            p = float(ctx.get("p", 1.0))
            return averaged_hausdorff_distance(F, pf_arr, p=p)[0]
        if normalized_name in {"HVFAST", "HVFASTMC", "FASTMCHV"}:
            # Fast-MC estimator on its own (online-tracking setting: 10^4 Sobol points unless overridden).
            fast_ctx = dict(ctx)
            fast_ctx["hv_mode"] = "mc"
            sample_num = int(ctx.get("hv_mc_samples", 10_000))
            fast_ctx["hv_mc_samples"] = sample_num
            seed = int(ctx.get("hv_seed", ctx.get("seed", 1)))
            return hypervolume(F, PF=pf_arr, ref_point=ctx.get("ref_point"), sample_num=sample_num, seed=seed,
                               context=fast_ctx)

        if normalized_name in {"HV", "HYPERVOLUME"}:
            sample_num = int(ctx.get("hv_mc_samples", 100_000))
            seed = int(ctx.get("hv_seed", ctx.get("seed", 1)))
            engine = ctx.get("hv_engine") or ctx.get("engine")
            ref = ctx.get("ref_point")
            if ref is None:
                ref = np.ones(F.shape[1]) if pf_arr is not None else np.max(F, axis=0) * 1.1
            return hypervolume(F, PF=pf_arr, ref_point=ctx.get("ref_point"), sample_num=sample_num, seed=seed, context=ctx)

        if normalized_name in {"SPACING"}:
            return spacing(F)

        if normalized_name in {"R2", "R2INDICATOR"}:
            W = next((ctx[key] for key in ("ref_dirs", "weights", "W") if ctx.get(key) is not None), None)
            p_part = ctx.get("r2_partitions")
            return r2_indicator(
                F,
                PF=pf_arr if (pf_arr is not None and pf_arr.size > 0) else None,
                W=W,
                n_partitions=p_part,
            )

        raise UnknownMetricError(f"Unknown metric {metric_name!r}.")

def evaluate_front(
    F: np.ndarray,
    pf_true: Optional[np.ndarray] = None,
    metrics: Optional[Sequence[str]] = None,
    context: Optional[dict[str, Any]] = None,
) -> dict[str, float]:
    """Computes a standard dictionary of quality indicators for an approximation front F."""
    evaluator = MetricEvaluator()
    ctx = dict(context or {})
    if pf_true is not None:
        ctx["pareto_front"] = pf_true
        ctx["reference_front"] = pf_true

    target_metrics = list(metrics) if metrics else ["hv_fast", "hv", "igd_plus", "spacing"]
    results: dict[str, float] = {}

    for m in target_metrics:
        try:
            val = evaluator.evaluate(m, F, context=ctx)
            if not np.isnan(val):
                results[m] = float(val)
        except UnknownMetricError:
            raise  # a misspelt name must not look like an indicator without a value
        except Exception:
            continue

    return results

