"""Classify the geometry of the non-dominated front for supervision.

A small spread ratio or a high duplicate fraction marks a degenerate
archive. The supervisor skips that episode.
"""

from __future__ import annotations

from dataclasses import dataclass, field as _field
from enum import Enum
from typing import Optional

import numpy as np

_SPREAD_TAU: float = 0.02
_DUP_TAU: float = 0.5
_NICHE_TAU: float = 1.0 / 3.0


class Regime(Enum):
    HEALTHY = "healthy"
    CONVERGED = "converged"
    COLLAPSED = "collapsed"
    DEGENERATE = "degenerate"


@dataclass(frozen=True)
class RegimeInfo:
    regime: Regime
    spread_ratio: float
    dup_fraction: float
    niche_occupancy: float

    @classmethod
    def degenerate_blank(cls) -> "RegimeInfo":
        return cls(Regime.DEGENERATE, 0.0, 1.0, 0.0)


def _clean(F: np.ndarray) -> np.ndarray:
    F = np.asarray(F, dtype=float)
    if F.ndim != 2 or F.size == 0:
        return F.reshape((0, 0))
    return F[np.all(np.isfinite(F), axis=1)]


def _spread_ratio(Fn: np.ndarray) -> float:
    """Ratio of the second to the first covariance eigenvalue (PCA spread)."""
    if Fn.shape[0] < 3 or Fn.shape[1] < 2:
        return 0.0
    X = Fn - Fn.mean(axis=0)
    try:
        singular = np.linalg.svd(X, compute_uv=False)
    except np.linalg.LinAlgError:
        return 0.0
    if singular.size < 2 or singular[0] <= 0.0:
        return 0.0
    lam2 = float(singular[1]) ** 2
    lam1 = float(singular[0]) ** 2
    return lam2 / lam1 if lam1 > 0.0 else 0.0


def _dup_fraction(Fn: np.ndarray, tol: float = 1e-9) -> float:
    n = Fn.shape[0]
    if n < 2:
        return 1.0
    diff = Fn[:, None, :] - Fn[None, :, :]
    dist = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))
    np.fill_diagonal(dist, np.inf)
    nearest = dist.min(axis=1)
    return float(np.mean(nearest < tol))


def _niche_occupancy(Fn: np.ndarray, ref_dirs: Optional[np.ndarray]) -> float:
    n = Fn.shape[0]
    if n == 0 or ref_dirs is None or ref_dirs.shape[0] == 0:
        return 0.0
    ref = ref_dirs / np.maximum(np.linalg.norm(ref_dirs, axis=1, keepdims=True), 1e-12)
    norms = np.linalg.norm(Fn, axis=1, keepdims=True)
    unit = np.where(norms < 1e-12, 0.0, Fn / np.where(norms < 1e-12, 1.0, norms))
    assigned = np.argmax(unit @ ref.T, axis=1)
    return float(np.unique(assigned).size) / float(ref.shape[0])


def detect_regime(F_nd: np.ndarray,
                  ref_dirs: Optional[np.ndarray] = None,
                  pop_size: int = 100) -> RegimeInfo:
    """Classify the front geometry. Never raises; non-finite rows are filtered.

    Order of precedence (all thresholds are universal constants, not fitted):
      1. DEGENERATE   — spread_ratio < 0.02 or dup_fraction > 0.5 or < 2 survivors;
      2. COLLAPSED    — fewer than max(2, N/4) survivors;
      3. CONVERGED    — fewer than 1/3 of reference niches occupied;
      4. HEALTHY      — otherwise.
    """
    F = _clean(F_nd)
    n = F.shape[0]
    if F.shape[1] == 0 or n < 2:
        return RegimeInfo.degenerate_blank()
    low = F.min(axis=0)
    span = np.maximum(F.max(axis=0) - low, 1e-12)
    Fn = (F - low) / span
    sr = _spread_ratio(Fn)
    df = _dup_fraction(Fn)
    no = _niche_occupancy(Fn, ref_dirs)
    if sr < _SPREAD_TAU or df > _DUP_TAU:
        return RegimeInfo(Regime.DEGENERATE, sr, df, no)
    if n < max(2, int(pop_size) // 4):
        return RegimeInfo(Regime.COLLAPSED, sr, df, no)
    if no < _NICHE_TAU:
        return RegimeInfo(Regime.CONVERGED, sr, df, no)
    return RegimeInfo(Regime.HEALTHY, sr, df, no)
