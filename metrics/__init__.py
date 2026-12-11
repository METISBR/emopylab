import numpy as np
if not hasattr(np, "Inf"):
    np.Inf = np.inf
if not hasattr(np, "NaN"):
    np.NaN = np.nan
# -*- coding: utf-8 -*-
"""EmoPyLab Metrics Package."""

from metrics.indicators import HV, IGD, IGDPlus, GD, GDPlus, Indicator, R2
from metrics.hv_fast_mc import HV_fast_MC, hv_mc_raw
from metrics.iqhv import iqhv, IQHV
from metrics.r2hv_norm import norm_r2_hv, norm_r2_hvc, NormR2HV
from metrics.ndtree_hv import ndtree_hv, NDTreeHV
from metrics.evaluator import (
    hypervolume,
    inverted_generational_distance,
    generational_distance,
    averaged_hausdorff_distance,
    spacing,
    MetricEvaluator,
    evaluate_front,
    r2_indicator,
)
try:
    from metrics.kkt_indicators import (
        compute_kkt_residuals,
        calc_h_old,
        calc_h_adap,
        analyze_quantile_sensitivity,
    )
except Exception:
    compute_kkt_residuals = None
    calc_h_old = None
    calc_h_adap = None
    analyze_quantile_sensitivity = None

# Aliases
igd = inverted_generational_distance
gd = generational_distance

__all__ = [
    "HV",
    "IGD",
    "IGDPlus",
    "GD",
    "GDPlus",
    "Indicator",
    "HV_fast_MC",
    "hv_mc_raw",
    "iqhv",
    "IQHV",
    "norm_r2_hv",
    "norm_r2_hvc",
    "NormR2HV",
    "ndtree_hv",
    "NDTreeHV",
    "hypervolume",
    "inverted_generational_distance",
    "generational_distance",
    "averaged_hausdorff_distance",
    "spacing",
    "MetricEvaluator",
    "evaluate_front",
    "igd",
    "gd",
    "r2_indicator",
    "compute_kkt_residuals",
    "calc_h_old",
    "calc_h_adap",
    "analyze_quantile_sensitivity",
]


# --- DeltaP/hausdorff in spawned workers -------------------------------------
# `cli benchmark --workers N` uses a spawn pool: each worker re-imports `metrics`
# and loses any monkey-patch done in the parent, so sidecars end up without
# `hausdorff`/`DeltaP` and `stats --metric hausdorff` (finalizer) has nothing to
# read. This package is imported by every worker, so patching here (gated by
# EMOPYLAB_FORCE_DELTAP=1) reaches them without touching core/.
import os as _os

if _os.environ.get("EMOPYLAB_FORCE_DELTAP") == "1":
    from metrics import evaluator as _evaluator

    _orig_evaluate_front = _evaluator.evaluate_front
    if not getattr(_orig_evaluate_front, "_deltap_patched", False):

        def _evaluate_front_with_deltap(F, pf_true=None, metrics=None, context=None):
            if metrics is None:
                metrics = ["hv_fast", "hausdorff"]  # so HV (Sobol 2^11) e Delta_p (p=1)
            context = dict(context or {})
            context["p"] = 1  # Delta_1 fixado pelo protocolo do artigo (nao depende de default)
            context["hv_mc_samples"] = 2 ** 11  # mesmo estimador do credito do bandit
            return _orig_evaluate_front(F, pf_true=pf_true, metrics=metrics, context=context)

        _evaluate_front_with_deltap._deltap_patched = True  # type: ignore[attr-defined]
        _evaluate_front_with_deltap.__wrapped__ = _orig_evaluate_front  # type: ignore[attr-defined]
        _evaluator.evaluate_front = _evaluate_front_with_deltap
        evaluate_front = _evaluate_front_with_deltap
