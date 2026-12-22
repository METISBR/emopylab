"""Pairwise minima for CPU indicators without a full population-by-front tensor."""

from __future__ import annotations

from math import isqrt

import numpy as np

try:
    from scipy.spatial.distance import cdist
except ImportError:
    cdist = None


def _positive_distance(a: np.ndarray, b: np.ndarray, p: float) -> np.ndarray:
    """Modified distance uses only the coordinates where a is worse than b."""
    diff = a[:, None, :] - b[None, :, :]
    np.maximum(diff, 0.0, out=diff)
    if abs(p - 2.0) <= 1e-12:
        np.square(diff, out=diff)
        return np.sqrt(diff.sum(axis=2))
    if abs(p - 1.0) <= 1e-12:
        return diff.sum(axis=2)
    np.power(diff, p, out=diff)
    return diff.sum(axis=2) ** (1.0 / p)


def distance_minima(
    a: np.ndarray, b: np.ndarray, *, positive_p: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return minima per row and column in a single traversal."""
    rows = np.full(len(a), np.inf)
    cols = np.full(len(b), np.inf)
    if not len(a) or not len(b):
        # The dense subtraction validates objective counts even for an empty front.
        np.broadcast_shapes(a.shape[1:], b.shape[1:])
        return rows, cols

    use_cdist = positive_p is None and cdist is not None and a.shape[1] == b.shape[1]
    # cdist only materializes the 2D output. NumPy also needs the objective axis.
    width = max(1, a.shape[1], b.shape[1])
    block = 512 if use_cdist else max(1, isqrt(512 ** 2 // width))
    for i in range(0, len(a), block):
        x = a[i:i + block]
        for j in range(0, len(b), block):
            y = b[j:j + block]
            if positive_p is not None:
                distances = _positive_distance(x, y, positive_p)
            elif use_cdist:
                distances = cdist(x, y, metric="euclidean")
            else:
                distances = np.linalg.norm(x[:, None, :] - y[None, :, :], axis=2)
            r = rows[i:i + len(x)]
            c = cols[j:j + len(y)]
            np.minimum(r, distances.min(axis=1), out=r)
            np.minimum(c, distances.min(axis=0), out=c)
    return rows, cols


def spacing_minima(front: np.ndarray) -> np.ndarray:
    """Nearest other row in L1. Each off-diagonal tile serves both directions."""
    nearest = np.full(len(front), np.inf)
    block = max(1, isqrt(512 ** 2 // max(1, front.shape[1])))
    for i in range(0, len(front), block):
        x = front[i:i + block]
        for j in range(i, len(front), block):
            y = front[j:j + block]
            # Keep NumPy's summation order. Rounding can erase small variations
            # between distances when objectives have very different scales.
            diff = x[:, None, :] - y[None, :, :]
            np.abs(diff, out=diff)
            distances = diff.sum(axis=2)
            if i == j:
                np.fill_diagonal(distances, np.inf)
            else:
                col = nearest[j:j + len(y)]
                np.minimum(col, distances.min(axis=0), out=col)
            row = nearest[i:i + len(x)]
            np.minimum(row, distances.min(axis=1), out=row)
    return nearest
