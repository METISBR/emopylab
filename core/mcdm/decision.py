"""Multi-Criteria Decision Making (MCDM) Decision Engine for EmoPyLab.

Provides formal a posteriori compromise solution selection over high-dimensional
Pareto fronts (M >= 2) with mathematical normalization, sensitivity bounds, and sidecar export.
Methods supported:
- TOPSIS (Technique for Order of Preference by Similarity to Ideal Solution)
- PROMETHEE II (Net outranking flow)
- Weighted Sum / Compromise Programming with user-specified or equal weights
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np


def compute_topsis(norm_matrix: np.ndarray, weights: np.ndarray) -> tuple[int, float, np.ndarray]:
    """Computes TOPSIS compromise point on normalized objective matrix (minimization)."""
    weighted = norm_matrix * weights
    # For minimization, ideal best is min, ideal worst is max
    ideal_best = np.min(weighted, axis=0)
    ideal_worst = np.max(weighted, axis=0)

    d_best = np.linalg.norm(weighted - ideal_best, axis=1)
    d_worst = np.linalg.norm(weighted - ideal_worst, axis=1)

    scores = d_worst / np.maximum(d_best + d_worst, 1e-12)
    best_idx = int(np.argmax(scores))
    return best_idx, float(scores[best_idx]), scores


def compute_promethee_ii(norm_matrix: np.ndarray, weights: np.ndarray) -> tuple[int, float, np.ndarray]:
    """Computes PROMETHEE II Net Outranking Flows for compromise selection (minimization)."""
    n_points, n_obj = norm_matrix.shape
    if n_points == 1:
        return 0, 1.0, np.array([1.0])

    # Preference function: P_j(a, b) = max(0, f_j(b) - f_j(a)) for minimization
    # Pairwise comparison tensor
    diff = norm_matrix[:, np.newaxis, :] - norm_matrix[np.newaxis, :, :]  # [i, j, m]
    # For minimization: solution i is preferred to j if f(j) > f(i), i.e., diff[j, i] > 0
    pref = np.maximum(0.0, -diff) * weights  # [i, j, m]
    global_pref = np.sum(pref, axis=-1)  # [i, j]

    # Leaving flow (positive flow) and Entering flow (negative flow)
    phi_plus = np.sum(global_pref, axis=1) / float(n_points - 1)
    phi_minus = np.sum(global_pref, axis=0) / float(n_points - 1)
    net_flows = phi_plus - phi_minus

    best_idx = int(np.argmax(net_flows))
    return best_idx, float(net_flows[best_idx]), net_flows
def compute_vikor(norm_matrix: np.ndarray, weights: np.ndarray, v: float = 0.5) -> tuple[int, float, np.ndarray]:
    """Computes VIKOR compromise solution (minimization).

    S_i: Group utility (Manhattan distance)
    R_i: Individual regret (Chebyshev distance)
    Q_i: Compromise index between group utility and individual regret
    """
    n_points, n_obj = norm_matrix.shape
    if n_points == 1:
        return 0, 0.0, np.array([0.0])

    f_best = np.min(norm_matrix, axis=0)
    f_worst = np.max(norm_matrix, axis=0)
    denom = np.where((f_worst - f_best) > 1e-12, f_worst - f_best, 1.0)

    diff_ratio = weights * (norm_matrix - f_best) / denom
    S = np.sum(diff_ratio, axis=1)
    R = np.max(diff_ratio, axis=1)

    S_star, S_minus = np.min(S), np.max(S)
    R_star, R_minus = np.min(R), np.max(R)

    s_denom = S_minus - S_star if (S_minus - S_star) > 1e-12 else 1.0
    r_denom = R_minus - R_star if (R_minus - R_star) > 1e-12 else 1.0

    Q = v * (S - S_star) / s_denom + (1.0 - v) * (R - R_star) / r_denom
    best_idx = int(np.argmin(Q))
    return best_idx, float(Q[best_idx]), Q


def compute_compromise_programming(
    norm_matrix: np.ndarray, weights: np.ndarray, p: float = 2.0
) -> tuple[int, float, np.ndarray]:
    """Computes Compromise Programming (L_p distance to the ideal point 0) on the normalized matrix (minimization).

    d_p(i) = (sum_m (w_m * f_im)^p)^(1/p) for finite p >= 1, and max_m (w_m * f_im) for p = inf (Chebyshev).
    p = 1 reproduces the weighted-sum ranking.
    """
    p = float(p)
    if not (p >= 1.0):
        raise ValueError("Compromise Programming requires p >= 1 (use float('inf') for the Chebyshev metric).")
    weighted = norm_matrix * weights
    if np.isinf(p):
        scores = np.max(weighted, axis=1)
    else:
        scores = np.sum(weighted ** p, axis=1) ** (1.0 / p)
    best_idx = int(np.argmin(scores))
    return best_idx, float(scores[best_idx]), scores


def entropy_weights(norm_matrix: np.ndarray) -> np.ndarray:
    """Objective weights from Shannon entropy (data-driven dispersion weighting).

    With p_ij = r_ij / sum_i r_ij on the normalized matrix, the entropy of objective j is
    e_j = -(1 / ln N) * sum_i p_ij ln p_ij and its weight is (1 - e_j) / sum_k (1 - e_k): an objective on which the
    alternatives differ more carries more information and gets a larger weight. Falls back to equal weights when no
    objective discriminates between the alternatives.
    """
    values = np.asarray(norm_matrix, dtype=float)
    if values.ndim != 2 or values.size == 0:
        raise ValueError("Entropy weighting needs a non-empty (N points x M objectives) matrix.")
    n_points, n_obj = values.shape
    equal = np.ones(n_obj, dtype=float) / float(n_obj)
    if n_points < 2:
        return equal
    shifted = values - np.min(values, axis=0)
    totals = np.sum(shifted, axis=0)
    safe_totals = np.where(totals > 0, totals, 1.0)
    prob = shifted / safe_totals
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(prob > 0, prob * np.log(prob), 0.0)
    entropy = -np.sum(terms, axis=0) / np.log(float(n_points))
    divergence = np.where(totals > 0, 1.0 - entropy, 0.0)
    divergence = np.clip(divergence, 0.0, None)
    total = float(np.sum(divergence))
    return divergence / total if total > 1e-15 else equal


def rank_order_centroid_weights(ranks: np.ndarray | list[int]) -> np.ndarray:
    """Rank-Order Centroid (ROC) weights from an ordinal ranking of the objectives.

    ``ranks[j]`` is the importance rank of objective j (1 = most important). The objective ranked k out of M gets
    w = (1 / M) * sum_{i=k}^{M} 1 / i, the centroid of the weight simplex region compatible with the ranking.
    """
    order = np.asarray(ranks, dtype=float).reshape(-1)
    n_obj = int(order.size)
    if n_obj == 0:
        raise ValueError("ROC weighting needs one rank per objective.")
    if not np.all(np.isfinite(order)) or sorted(int(r) for r in order) != list(range(1, n_obj + 1)) \
            or not np.allclose(order, np.round(order)):
        raise ValueError(f"ROC ranks must be a permutation of 1..{n_obj} (1 = most important objective).")
    harmonic_tail = np.cumsum((1.0 / np.arange(1, n_obj + 1))[::-1])[::-1]  # tail[k-1] = sum_{i=k}^{M} 1/i
    return harmonic_tail[order.astype(int) - 1] / float(n_obj)


def back_map_decision(
    selected: np.ndarray,
    F: np.ndarray,
    X: np.ndarray,
    G: np.ndarray | None = None,
    rtol: float = 1e-9,
    atol: float = 1e-12,
) -> dict[str, Any] | None:
    """Recover the decision vector (and constraint values) of an objective vector chosen on a front.

    ``F``/``X``/``G`` are the row-aligned matrices of the population the front was taken from. The row whose
    objectives are closest to ``selected`` is returned; ``exact`` tells whether it matches within tolerance. Returns
    ``None`` when the matrices are missing or not aligned.
    """
    if F is None or X is None:
        return None
    try:
        f_all = np.asarray(F, dtype=float)
        x_all = np.asarray(X, dtype=float)
        target = np.asarray(selected, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return None
    if f_all.ndim != 2 or x_all.ndim != 2 or f_all.shape[0] == 0 or f_all.shape[0] != x_all.shape[0] \
            or f_all.shape[1] != target.size:
        return None
    dist = np.linalg.norm(f_all - target, axis=1)
    row = int(np.argmin(dist))
    out: dict[str, Any] = {
        "population_index": row,
        "x": x_all[row, :],
        "distance": float(dist[row]),
        "exact": bool(np.allclose(f_all[row, :], target, rtol=rtol, atol=atol)),
    }
    if G is not None:
        try:
            g_all = np.asarray(G, dtype=float)
            if g_all.ndim == 1:
                g_all = g_all[:, None]
            if g_all.ndim == 2 and g_all.shape[0] == f_all.shape[0] and g_all.shape[1] > 0:
                out["g"] = g_all[row, :]
                out["feasible"] = bool(np.all(g_all[row, :] <= 0.0))
        except (TypeError, ValueError):
            pass
    return out


def _weights_from_text(weights_text: str, norm_matrix: np.ndarray) -> tuple[np.ndarray, str]:
    """Parse the weights field: numbers, ``entropy``, or ``roc: <rank of each objective>``."""
    text = str(weights_text).strip()
    lowered = text.lower()
    n_obj = norm_matrix.shape[1]
    if lowered in {"entropy", "shannon", "auto"}:
        return entropy_weights(norm_matrix), "entropy"
    if lowered.startswith("roc"):
        body = text[3:].lstrip(" :=")
        chunks = [c for c in re.split(r"[,;\s]+", body) if c]
        if len(chunks) != n_obj:
            raise ValueError(f"ROC needs the importance rank of each of the {n_obj} objectives, e.g. 'roc: 1,2,3'.")
        return rank_order_centroid_weights([float(c) for c in chunks]), "roc"
    chunks = [c for c in re.split(r"[,;\s]+", text) if c]
    try:
        weights = np.asarray([float(c) for c in chunks], dtype=float)
    except ValueError as exc:
        raise ValueError("Weights must be numbers, 'entropy', or 'roc: <ranks>'.") from exc
    if weights.size != n_obj:
        raise ValueError(f"Provide exactly {n_obj} weights.")
    return weights, "user"


def select_compromise_solution(
    front: np.ndarray,
    method: str = "topsis",
    weights_text: str = "",
    weights_array: np.ndarray | None = None,
    X: np.ndarray | None = None,
    p: float = 2.0,
    G: np.ndarray | None = None,
) -> dict[str, Any]:
    """Selects a single compromise point from a Pareto front using formal MCDM methods.

    Args:
        front: 2D array of objective vectors (N points x M objectives).
        method: 'topsis', 'promethee', 'vikor', 'compromise' (L_p metric, see ``p``), 'l2', or 'weighted_sum'.
        weights_text: Comma/space separated weights; ``entropy`` for Shannon-entropy weights computed from the
            front; or ``roc: r1,r2,...`` for Rank-Order Centroid weights from the importance rank of each objective.
        weights_array: Optional direct numpy array of weights.
        X: Optional decision matrix (N points x D variables) row-aligned with ``front``; enables back-mapping.
        p: Exponent of the L_p metric used by method 'compromise' (>= 1, float('inf') for Chebyshev).
        G: Optional constraint matrix (N points x K constraints, feasible when <= 0) row-aligned with ``front``.

    Returns:
        Dictionary containing chosen index, score, selected vector, weight distribution (and how it was obtained,
        ``weights_source``) and, when ``X``/``G`` are given, the decision vector ``x_selected`` and the constraint
        values ``g_selected`` of the chosen point.
    """
    values = np.asarray(front, dtype=float)
    if values.ndim != 2 or values.size == 0:
        raise ValueError("Pareto front is empty or invalid.")

    n_points, n_obj = values.shape
    if X is not None:
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[0] != n_points:
            raise ValueError(f"Decision matrix X must have {n_points} rows aligned with the front; got shape {X.shape}.")
    if G is not None:
        G = np.asarray(G, dtype=float)
        if G.ndim == 1:
            G = G[:, None]
        if G.ndim != 2 or G.shape[0] != n_points:
            raise ValueError(f"Constraint matrix G must have {n_points} rows aligned with the front; got shape {G.shape}.")

    # Min-max normalization per objective
    f_min = np.min(values, axis=0)
    f_max = np.max(values, axis=0)
    denom = np.where((f_max - f_min) > 0, (f_max - f_min), 1.0)
    norm_matrix = (values - f_min) / denom

    # Parse weights
    if weights_array is not None:
        weights = np.asarray(weights_array, dtype=float).reshape(-1)
        weights_source = "user"
        if weights.size != n_obj:
            raise ValueError(f"Weights dimension ({weights.size}) does not match objective count ({n_obj}).")
    elif str(weights_text or "").strip():
        weights, weights_source = _weights_from_text(str(weights_text), norm_matrix)
    else:
        weights = np.ones(n_obj, dtype=float) / float(n_obj)
        weights_source = "equal"

    if np.any(weights < 0) or not np.all(np.isfinite(weights)):
        raise ValueError("Weights must be finite and non-negative.")
    if np.sum(weights) <= 0:
        raise ValueError("Weights must sum to a positive value.")
    weights = weights / np.sum(weights)

    method_name = str(method or "topsis").strip().lower()

    if method_name in {"topsis", "topsis_min"}:
        best_idx, best_score, all_scores = compute_topsis(norm_matrix, weights)
    elif method_name in {"promethee", "promethee_ii", "promethee2"}:
        best_idx, best_score, all_scores = compute_promethee_ii(norm_matrix, weights)
    elif method_name in {"vikor", "vikor_min"}:
        best_idx, best_score, all_scores = compute_vikor(norm_matrix, weights)
    elif method_name in {"compromise", "compromise_programming", "l1", "l2", "linf", "chebyshev"}:
        p_eff = {"l1": 1.0, "l2": 2.0, "linf": float("inf"), "chebyshev": float("inf")}.get(method_name, p)
        best_idx, best_score, all_scores = compute_compromise_programming(norm_matrix, weights, p_eff)
    else:  # Weighted sum baseline
        scores = np.sum(norm_matrix * weights, axis=1)
        best_idx = int(np.argmin(scores))
        best_score = float(scores[best_idx])
        all_scores = scores

    result = {
        "index": best_idx,
        "score": best_score,
        "selected": values[best_idx, :],
        "all_scores": all_scores,
        "weights": weights,
        "weights_source": weights_source,
        "method": method_name,
        "n_points": n_points,
        "n_obj": n_obj,
    }
    if X is not None:
        result["x_selected"] = X[best_idx, :]
    if G is not None:
        result["g_selected"] = G[best_idx, :]
        result["feasible_selected"] = bool(np.all(G[best_idx, :] <= 0.0))
    return result
