"""Operator library for AOS-APD-MaOEA — four distinct variation operators
that can be chosen dynamically by the contextual bandit or the LLM.

Operators
---------
1. ``llm_sbx`` — Simulated Binary Crossover (SBX) with dynamic
   distribution index ``eta_c`` and per-variable crossover mask.
   Recombination preserves Pareto-aligned building blocks.
2. ``llm_de`` — Differential Evolution (DE/rand/1/bin) with dynamic
   scaling factor ``F`` and crossover probability ``CR``.
3. ``llm_perturb`` — Polynomial Mutation (PM) with dynamic index
   ``eta_m`` and mutation probability ``prob_m``.
4. ``acor_mixture`` — Continuous ACO Gaussian-mixture kernel sampling
   (the classical ACOR operator from Socha & Dorigo 2008), kept as a
   robust baseline exploration arm.

Every operator exposes a uniform interface:
``(archive_X, archive_F, problem, rng, params) -> np.ndarray (pop_size, n_var)``
so they can be called interchangeably.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from operators.crossover.sbx import cross_sbx


# ---------------------------------------------------------------------------
# Public operator registry
# ---------------------------------------------------------------------------

OPERATOR_NAMES = ("llm_sbx", "llm_de", "llm_perturb", "acor_mixture")


# ---------------------------------------------------------------------------
# Shared variation kernels
# ---------------------------------------------------------------------------

def _polynomial_mutation(offspring: np.ndarray,
                         xl: np.ndarray,
                         xu: np.ndarray,
                         eta_m: float,
                         prob_m: float,
                         rng: np.random.Generator) -> np.ndarray:
    """Vectorized polynomial mutation (Deb & Goyal 1996) of a whole offspring batch."""
    xl = np.asarray(xl, dtype=float)
    xu = np.asarray(xu, dtype=float)
    n, n_var = offspring.shape
    span = xu - xl
    active = (rng.random((n, n_var)) <= prob_m) & (np.abs(span) >= 1e-14)
    if not np.any(active):
        return np.clip(offspring, xl, xu)

    mutated = np.asarray(offspring, dtype=float).copy()
    y = mutated[active]
    yl = np.broadcast_to(xl, mutated.shape)[active]
    yu = np.broadcast_to(xu, mutated.shape)[active]
    delta1 = (y - yl) / (yu - yl)
    delta2 = (yu - y) / (yu - yl)
    rand = rng.random(y.shape)
    mut_pow = 1.0 / (eta_m + 1.0)
    lower = rand <= 0.5
    xy = 1.0 - delta1
    step_low = (2.0 * rand + (1.0 - 2.0 * rand) * (xy ** (eta_m + 1.0))) ** mut_pow - 1.0
    xy = 1.0 - delta2
    step_high = 1.0 - (2.0 * (1.0 - rand) + 2.0 * (rand - 0.5) * (xy ** (eta_m + 1.0))) ** mut_pow
    delta_q = np.where(lower, step_low, step_high)
    mutated[active] = y + delta_q * (yu - yl)
    return np.clip(mutated, xl, xu)


def sbx_pair(a: np.ndarray,
             b: np.ndarray,
             u: np.ndarray,
             eta_c: float) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric SBX children of parents ``a`` and ``b`` for interior draws ``u``.

    Implements Eq. ``eq:sbx`` before any box clipping, so the children conserve the parental
    midpoint exactly: ``0.5 * (c1 + c2) == 0.5 * (a + b)``.
    """
    u = np.maximum(np.asarray(u, dtype=float), np.nextafter(0.0, 1.0))
    exponent = 1.0 / (eta_c + 1.0)
    beta = np.where(u <= 0.5, (2.0 * u) ** exponent, (1.0 / (2.0 * (1.0 - u))) ** exponent)
    c1 = 0.5 * ((1.0 + beta) * a + (1.0 - beta) * b)
    c2 = 0.5 * ((1.0 - beta) * a + (1.0 + beta) * b)
    return c1, c2


# ---------------------------------------------------------------------------
# 1. Simulated Binary Crossover (SBX)
# ---------------------------------------------------------------------------

def llm_sbx(X_pop: np.ndarray,
            F_pop: np.ndarray,
            problem: Any,
            rng: np.random.Generator,
            pop_size: int,
            params: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """Simulated Binary Crossover (Deb & Agrawal 1995) + Polynomial Mutation.

    Parents come from binary tournaments on the already ranked archive; each pair crosses with
    probability ``prob_c`` and each coordinate with probability 0.5, unless the two parental
    values are identical.  A single symmetric spread factor per coordinate produces both children
    (Eq. ``eq:sbx``), which are then clipped and mutated as a batch.
    """
    params = params or {}
    eta_c = float(params.get("eta_c", 20.0))
    prob_c = float(params.get("prob_c", 1.0))
    eta_m = float(params.get("eta_m", 20.0))
    prob_m = float(params.get("prob_m", 1.0 / max(1, problem.n_var)))

    n_pop, n_var = X_pop.shape
    xl = np.broadcast_to(np.asarray(problem.xl, dtype=float), (n_var,))
    xu = np.broadcast_to(np.asarray(problem.xu, dtype=float), (n_var,))

    if n_pop < 2:
        return rng.uniform(xl, xu, size=(pop_size, n_var))

    X_pop = np.asarray(X_pop, dtype=float)
    n_pairs = (pop_size + 1) // 2
    # Binary tournament: the lower of two draws wins, matching the ranked archive order.
    first = np.minimum(rng.integers(0, n_pop, size=n_pairs), rng.integers(0, n_pop, size=n_pairs))
    second = np.minimum(rng.integers(0, n_pop, size=n_pairs), rng.integers(0, n_pop, size=n_pairs))
    repeated = second == first
    while np.any(repeated):
        redraw = int(np.count_nonzero(repeated))
        second[repeated] = np.minimum(
            rng.integers(0, n_pop, size=redraw), rng.integers(0, n_pop, size=redraw))
        repeated = second == first

    cross_pair = rng.random((n_pairs, 1)) <= prob_c
    prob_var = np.where(cross_pair, 0.5, 0.0)
    eta_arr = np.full((n_pairs, 1), eta_c, dtype=float)
    prob_bin_arr = np.full((n_pairs, 1), 0.5, dtype=float)
    parents = np.stack([X_pop[first], X_pop[second]], axis=0)
    Q = cross_sbx(parents, xl, xu, eta_arr, prob_var, prob_bin_arr, random_state=rng)
    children = np.empty((2 * n_pairs, n_var), dtype=float)
    children[0::2] = Q[0]
    children[1::2] = Q[1]
    return _polynomial_mutation(children[:pop_size], xl, xu, eta_m, prob_m, rng)


# ---------------------------------------------------------------------------
# 2. Differential Evolution (DE/rand/1/bin)
# ---------------------------------------------------------------------------

def _distinct_third_index(n_pop: int,
                          first: np.ndarray,
                          second: np.ndarray,
                          rng: np.random.Generator) -> np.ndarray:
    """Vectorized uniform draw from ``[0, n_pop) \\ {first, second}`` for distinct pairs."""
    lo = np.minimum(first, second)
    hi = np.maximum(first, second)
    draw = rng.integers(0, max(1, n_pop - 2), size=first.shape)
    draw = draw + (draw >= lo)
    return draw + (draw >= hi)


def llm_de(X_pop: np.ndarray,
           F_pop: np.ndarray,
           problem: Any,
           rng: np.random.Generator,
           pop_size: int,
           params: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """Differential Evolution (DE/rand/1/bin) + Polynomial Mutation."""
    params = params or {}
    F_scale = float(params.get("F", 0.5))
    CR = float(params.get("CR", 0.9))
    eta_m = float(params.get("eta_m", 20.0))
    prob_m = float(params.get("prob_m", 1.0 / max(1, problem.n_var)))

    n_pop, n_var = X_pop.shape
    xl = np.asarray(problem.xl, dtype=float)
    xu = np.asarray(problem.xu, dtype=float)

    if n_pop < 4:
        return rng.uniform(xl, xu, size=(pop_size, n_var))

    X_pop = np.asarray(X_pop, dtype=float)
    use_niche_de = bool(params.get("niche_de", False)) and F_pop is not None and len(F_pop) == n_pop
    use_far = bool(params.get("niche_de_far", True))

    neighbors: Optional[np.ndarray] = None
    if use_niche_de:
        try:
            F_arr = np.asarray(F_pop, dtype=float)
            fn_min = F_arr.min(axis=0)
            fn_denom = np.maximum(F_arr.max(axis=0) - fn_min, 1e-12)
            fn = (F_arr - fn_min) / fn_denom
            sq_dists = np.sum((fn[:, None, :] - fn[None, :, :]) ** 2, axis=2)
            k_nb = min(n_pop, max(4, n_pop // 4))
            neighbors = np.argsort(sq_dists, axis=1)[:, :k_nb]
        except Exception:
            use_niche_de = False

    targets = np.arange(pop_size, dtype=int) % n_pop
    r1 = np.empty(pop_size, dtype=int)
    r2 = np.empty(pop_size, dtype=int)
    r3 = np.empty(pop_size, dtype=int)

    local_mask = np.zeros(pop_size, dtype=bool)
    if use_niche_de and neighbors is not None and neighbors.shape[1] >= 4:
        local_mask = rng.random(pop_size) < 0.85

    n_local = int(np.count_nonzero(local_mask))
    if n_local > 0 and neighbors is not None:
        k_nb = int(neighbors.shape[1])
        loc_targets = targets[local_mask]
        if use_far:
            p1 = rng.integers(0, k_nb, size=n_local)
            far_start = k_nb - max(1, k_nb // 4)
            p2 = rng.integers(far_start, k_nb, size=n_local)
            # Keep r1 and r2 strictly distinct even when near_pool overlaps far_pool.
            same = p2 == p1
            if np.any(same):
                p2 = np.where(same, (p1 + 1) % k_nb, p2)
            loc_r1 = neighbors[loc_targets, p1]
            loc_r2 = neighbors[loc_targets, p2]
            loc_r3 = _distinct_third_index(n_pop, loc_r1, loc_r2, rng)
        else:
            p1 = rng.integers(0, k_nb, size=n_local)
            p2 = (p1 + rng.integers(1, k_nb, size=n_local)) % k_nb
            p3 = _distinct_third_index(k_nb, p1, p2, rng)
            loc_r1 = neighbors[loc_targets, p1]
            loc_r2 = neighbors[loc_targets, p2]
            loc_r3 = neighbors[loc_targets, p3]
        r1[local_mask], r2[local_mask], r3[local_mask] = loc_r1, loc_r2, loc_r3

    global_mask = ~local_mask
    n_global = int(np.count_nonzero(global_mask))
    if n_global > 0:
        g_r1 = rng.integers(0, n_pop, size=n_global)
        g_r2 = (g_r1 + rng.integers(1, n_pop, size=n_global)) % n_pop
        g_r3 = _distinct_third_index(n_pop, g_r1, g_r2, rng)
        r1[global_mask], r2[global_mask], r3[global_mask] = g_r1, g_r2, g_r3

    donor = X_pop[r1] + F_scale * (X_pop[r2] - X_pop[r3])
    cross_points = rng.random((pop_size, n_var)) < CR
    cross_points[np.arange(pop_size), rng.integers(0, n_var, size=pop_size)] = True
    offspring = np.clip(np.where(cross_points, donor, X_pop[targets]), xl, xu)
    return _polynomial_mutation(offspring, xl, xu, eta_m, prob_m, rng)


# ---------------------------------------------------------------------------
# 3. Polynomial Mutation (PM)
# ---------------------------------------------------------------------------

def llm_perturb(X_pop: np.ndarray,
                F_pop: np.ndarray,
                problem: Any,
                rng: np.random.Generator,
                pop_size: int,
                params: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """Polynomial Mutation (Deb & Goyal 1996)."""
    params = params or {}
    eta_m = float(params.get("eta_m", 20.0))
    prob_m = float(params.get("prob_m", 1.0 / max(1, problem.n_var)))

    n_pop = int(X_pop.shape[0])
    xl = np.asarray(problem.xl, dtype=float)
    xu = np.asarray(problem.xu, dtype=float)

    if n_pop == 0:
        return rng.uniform(xl, xu, size=(pop_size, int(X_pop.shape[1])))

    base = np.asarray(X_pop, dtype=float)[rng.integers(0, n_pop, size=pop_size)]
    return _polynomial_mutation(base, xl, xu, eta_m, prob_m, rng)


# ---------------------------------------------------------------------------
# 4. Continuous Ant Colony (ACOR) Gaussian Mixture
# ---------------------------------------------------------------------------

def acor_weights_and_sigma(X: np.ndarray,
                           xl: np.ndarray,
                           xu: np.ndarray,
                           q: float,
                           xi: float) -> tuple[np.ndarray, np.ndarray]:
    """Rank weights and per-dimension bandwidths of the ACOR Gaussian mixture.

    Weights follow the rank kernel of Socha & Dorigo (2008) normalized to sum one; the spread of
    kernel ``l`` in dimension ``i`` is ``xi * sum_e |x_e - x_l| / (k - 1)`` (Eq. ``eq:acor_sigma``)
    with a strictly positive floor.
    """
    values = np.asarray(X, dtype=float)
    xl = np.asarray(xl, dtype=float)
    xu = np.asarray(xu, dtype=float)
    k, n_var = values.shape
    if k == 0:
        raise ValueError("acor_weights_and_sigma requires at least one archive member")
    scale = float(q) * float(k)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("q must be a positive finite number")

    positions = np.arange(k, dtype=float)
    weights = np.exp(-0.5 * (positions / scale) ** 2)
    weights = weights / weights.sum()
    floor = np.maximum(1e-12, 1e-10 * (xu - xl))
    if k == 1:
        return weights, np.broadcast_to(floor, (1, n_var)).copy()

    ordered = np.sort(values, axis=0)
    totals = ordered.sum(axis=0)
    prefix = np.cumsum(ordered, axis=0)
    index = positions.reshape(-1, 1)
    spread = (ordered * index - (prefix - ordered)
              + ((totals - prefix) - ordered * (k - 1 - index)))
    sigma = xi * np.maximum(spread, 0.0) / float(k - 1)
    sigma = np.maximum(sigma, floor)
    restored = np.empty_like(sigma)
    np.put_along_axis(restored, np.argsort(values, axis=0, kind="stable"), sigma, axis=0)
    return weights, restored


def acor_mixture(X_pop: np.ndarray,
                 F_pop: np.ndarray,
                 problem: Any,
                 rng: np.random.Generator,
                 pop_size: int,
                 params: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """ACOR continuous ACO kernel sampling (Socha & Dorigo 2008)."""
    params = params or {}
    q = float(params.get("q", 1.0))
    xi = float(params.get("xi", 0.85))

    values = np.asarray(X_pop, dtype=float)
    n_pop, n_var = values.shape
    xl = np.asarray(problem.xl, dtype=float)
    xu = np.asarray(problem.xu, dtype=float)

    if n_pop == 0:
        return rng.uniform(xl, xu, size=(pop_size, n_var))

    weights, sigma = acor_weights_and_sigma(values, xl, xu, q, xi)
    chosen = rng.choice(n_pop, size=pop_size, p=weights, replace=True)
    noise = rng.normal(0.0, 1.0, size=(pop_size, n_var)) * sigma[chosen]
    return np.clip(values[chosen] + noise, xl, xu)

def llm_generate(X_pop: np.ndarray,
                 F_pop: np.ndarray,
                 problem: Any,
                 rng: np.random.Generator,
                 pop_size: int,
                 params: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """LLM4MOEA candidate generator (Liu et al. 2023, arXiv:2310.12541).

    The language model proposes new decision vectors from the current neighborhood's
    context. The reference implementation hard-codes two objectives; this version feeds
    all M objective values so it applies to many-objective fronts. When the LLM call
    fails or returns no parseable vector, falls back to SBX on the same parents, keeping
    the bandit reward defined even without a reachable backend.
    """
    params = params or {}
    xl = np.asarray(problem.xl, dtype=float)
    xu = np.asarray(problem.xu, dtype=float)
    span = np.maximum(xu - xl, 1e-12)
    out = _llm_offspring(X_pop, F_pop, problem, rng, params)
    if out is None or out.size == 0:
        return llm_sbx(X_pop, F_pop, problem, rng, pop_size, params)
    x_off = np.clip(out, 0.0, 1.0)
    return xl + x_off * span


def _llm_offspring(X_pop: np.ndarray,
                   F_pop: np.ndarray,
                   problem: Any,
                   rng: np.random.Generator,
                   params: Dict[str, Any]) -> Optional[np.ndarray]:
    """Ask the LLM client for candidate vectors; return None when it fails or is absent."""
    import json as _json
    import re as _re
    client = params.get("llm_client")
    if client is None:
        return None
    n_ctx = int(params.get("llm_ctx_points", 10))
    n_off = int(params.get("llm_n_offspring", 2))
    xl = np.asarray(problem.xl, dtype=float)
    xu = np.asarray(problem.xu, dtype=float)
    span = np.maximum(xu - xl, 1e-12)
    x_norm = (np.asarray(X_pop, dtype=float) - xl) / span
    F = np.asarray(F_pop, dtype=float)
    n_obj = int(F.shape[1])
    ctx_x = x_norm[:n_ctx]
    ctx_f = F[:n_ctx]

    lines = []
    for i in range(len(ctx_x)):
        pts = ",".join(f"{v:.4f}" for v in ctx_x[i])
        objs = " ".join(f"objective {j + 1}: {ctx_f[i, j]:.4f}" for j in range(n_obj))
        lines.append(f"point: <start>{pts}<end>\n{objs}")
    pop_block = "\n\n".join(lines)
    prompt = (
        f"Now you will help me minimize {n_obj} objectives with {len(x_norm[0])} variables. "
        f"I have some points with their objective values. The points start with <start> and "
        f"end with <end>.\n\n{pop_block}\n"
        f"Give me two new points that are different from all points above, and not dominated "
        f"by any of the above. Do not write code. Do not give any explanation. Each output "
        f"new point must start with <start> and end with <end>."
    )
    import time as _time
    response = None
    for attempt in range(3):
        response = client(prompt)
        if response:
            break
        _time.sleep(0.5 * (attempt + 1))
    if not response:
        return None
    found = _re.findall(r"<start>(.*?)<end>", response, flags=_re.DOTALL)
    parsed = []
    for raw in found[:n_off]:
        try:
            vals = np.fromstring(raw.replace("\n", " "), sep=",", dtype=float)
            if len(vals) == len(x_norm[0]):
                parsed.append(vals)
        except Exception:
            continue
    if not parsed:
        return None
    corpus = params.get("llm_corpus_path")
    if corpus:
        try:
            with open(str(corpus), "a", encoding="utf-8") as fh:
                fh.write(_json.dumps({
                    "context_x": ctx_x.tolist(),
                    "context_f": ctx_f.tolist(),
                    "offspring_x_norm": [v.tolist() for v in parsed],
                }) + "\n")
        except Exception:
            pass
    return np.asarray(parsed[:n_off], dtype=float)

# ---------------------------------------------------------------------------
# Unified dispatcher
# ---------------------------------------------------------------------------

OPERATOR_FUNCS = {
    "llm_sbx": llm_sbx,
    "llm_de": llm_de,
    "llm_perturb": llm_perturb,
    "acor_mixture": acor_mixture,
    "llm_gen": llm_generate,
}


def apply_operator(op_name: str,
                   X_pop: np.ndarray,
                   F_pop: np.ndarray,
                   problem: Any,
                   rng: np.random.Generator,
                   pop_size: int,
                   params: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """Dispatch to the chosen operator with bounds clipping guaranteed."""
    func = OPERATOR_FUNCS.get(op_name, llm_sbx)
    return func(X_pop, F_pop, problem, rng, pop_size, params=params)
