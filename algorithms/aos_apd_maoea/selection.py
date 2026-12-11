#!/usr/bin/env python3
"""Credit and survival helpers for AOS-APD-MaOEA.

This module holds the two discrete, side-effect-free pieces the solver needs
every generation:

- ``dominated_sample_count``: a fixed-sample hypervolume estimate used as the
  bandit credit signal.  Unlike ``metrics.hv_fast_mc``, it never regenerates
  its sample or recalibrates its box, so the same reference geometry is reused
  for the whole run and consecutive estimates are comparable.
- ``niching_indices``: angle-penalized survival, keeping one champion per
  active niche and filling the remaining slots by score or niche density.
"""

from __future__ import annotations

import numpy as np

#: Reference shift of the credit sample box; matches the classic ``1.1`` nadir
#: margin used elsewhere in the framework.
_CREDIT_BOX_MARGIN = 1.1


def unit_hypercube_samples(m: int, *, m_pow: int = 11, seed: int = 1) -> np.ndarray:
    """Return ``2 ** m_pow`` scrambled Sobol points in ``[0, 1) ** m``.

    The sample depends only on ``(m, m_pow, seed)``: it is generated once at the
    start of a run and never drawn from again, so the credit signal stays
    comparable between generations.
    """
    if m < 1:
        raise ValueError("m must be at least 1")
    if m_pow < 1:
        raise ValueError("m_pow must be at least 1")
    from scipy.stats import qmc

    engine = qmc.Sobol(d=int(m), scramble=True, seed=int(seed))
    return np.ascontiguousarray(engine.random_base2(m=int(m_pow)), dtype=np.float64)


def dominated_sample_count(normalized_F: np.ndarray, samples: np.ndarray) -> int:
    """Count the samples dominated by at least one point of ``normalized_F``.

    A sample is dominated when some row ``z`` of ``normalized_F`` satisfies
    ``z[d] <= sample[d]`` for every objective ``d`` (minimization).  The result
    divided by ``len(samples)`` is the Monte Carlo hypervolume of the union of
    boxes anchored at the sample box, so it is a proper union estimate instead
    of a sum of per-point volumes.
    """
    F = np.asarray(normalized_F, dtype=np.float64)
    if F.size == 0 or F.ndim != 2 or F.shape[0] == 0:
        return 0
    S = np.asarray(samples, dtype=np.float64)
    if S.size == 0 or S.ndim != 2 or S.shape[0] == 0:
        return 0
    if S.shape[1] != F.shape[1]:
        raise ValueError(
            f"samples have {S.shape[1]} objectives but the front has {F.shape[1]}"
        )
    n, m = F.shape
    total = int(S.shape[0])
    batch = max(1, min(total, (2 ** 20) // max(1, n * m)))
    dominated = np.zeros(total, dtype=bool)
    for start in range(0, total, batch):
        stop = min(total, start + batch)
        block = S[start:stop]
        # (batch, n, m) -> every objective satisfied -> any point dominates it.
        dominated[start:stop] = np.any(np.all(F[None, :, :] <= block[:, None, :], axis=-1), axis=1)
    return int(np.count_nonzero(dominated))


def credit_hypervolume(F: np.ndarray, low: np.ndarray, span: np.ndarray, samples: np.ndarray) -> float:
    """Estimated hypervolume of ``F`` inside the frozen credit box.

    ``low`` and ``span`` define the box fixed at initialization; points outside
    it are still considered (a sample below ``low`` can dominate more, a point
    above ``1`` on any objective cannot dominate anything).  The returned value
    lies in ``[0, 1]``.
    """
    F = np.asarray(F, dtype=np.float64)
    if F.size == 0 or F.ndim != 2 or F.shape[0] == 0:
        return 0.0
    total = int(samples.shape[0])
    if total == 0:
        return 0.0
    norm = (F - np.asarray(low, dtype=np.float64)) / np.asarray(span, dtype=np.float64)
    norm = norm / _CREDIT_BOX_MARGIN
    return dominated_sample_count(norm, samples) / float(total)


def niching_indices(capacity: int, assigned: np.ndarray, scores: np.ndarray,
                    fill: str = "apd") -> np.ndarray:
    """Angle-penalized survival: one champion per active niche, then fill.

    Parameters
    ----------
    capacity:
        Archive size ``N``.  At most ``capacity`` indices are returned.
    assigned:
        Non-negative niche index of every candidate of the pool, shaped
        ``(n,)``.
    scores:
        Finite angle-penalized distance of every candidate, shaped ``(n,)``.
        Lower is better.

    Returns
    -------
    np.ndarray
        Survivor indices in a deterministic order: the champions, ordered by
        their position in the ascending ``(score, id)`` order, followed by the
        best non-champions in the same order.  If the pool is not larger than
        ``capacity`` the identity permutation is returned.
    """
    niches = np.asarray(assigned)
    values = np.asarray(scores, dtype=np.float64)
    if niches.ndim != 1 or values.ndim != 1 or niches.shape[0] != values.shape[0]:
        raise ValueError("assigned and scores must be one-dimensional and equally sized")
    n = int(values.shape[0])
    if n == 0:
        return np.empty(0, dtype=int)
    if np.any(niches < 0):
        raise ValueError("niche indices must be non-negative")
    if not np.all(np.isfinite(values)):
        raise ValueError("angle-penalized scores must be finite")
    capacity = int(capacity)
    if capacity <= 0:
        return np.empty(0, dtype=int)
    if capacity >= n:
        return np.arange(n, dtype=int)

    # Stable sort by score keeps the original index order for ties.
    priority = np.argsort(values, kind="stable")
    niche_of = np.asarray(niches[priority], dtype=np.int64)
    _, first_positions = np.unique(niche_of, return_index=True)
    first_positions = np.sort(first_positions)
    champions = priority[first_positions[:capacity]]
    if champions.size < capacity:
        is_champion = np.zeros(n, dtype=bool)
        is_champion[first_positions] = True
        room = capacity - champions.size
        if str(fill).lower() == "density":
            filler = _density_fill(priority, niche_of, is_champion, room)
        else:
            filler = priority[~is_champion][:room]
        return np.concatenate([champions, filler]).astype(int)
    return champions.astype(int)


def _density_fill(priority: np.ndarray, niche_of: np.ndarray, is_champion: np.ndarray,
                  room: int) -> np.ndarray:
    """Fill the remaining slots from the least populated niches first.

    The angle-penalized fill takes the globally best scores, which stacks near-duplicates
    inside a direction that already holds a champion. Taking the emptiest niche first
    spreads the archive over the directions a champion alone would leave thin.
    ``priority`` is ordered by score, so ``niche_of[pos]`` describes ``priority[pos]``.
    """
    taken = np.array(is_champion, dtype=bool).copy()
    counts: dict[int, int] = {}
    for pos, _idx in enumerate(priority):
        if taken[pos]:
            niche = int(niche_of[pos])
            counts[niche] = counts.get(niche, 0) + 1
    chosen: list[int] = []
    for _ in range(int(room)):
        best: tuple[tuple[int, int], int, int, int] | None = None
        for pos, idx in enumerate(priority):
            if taken[pos]:
                continue
            niche = int(niche_of[pos])
            key = (counts.get(niche, 0), pos)
            if best is None or key < best[0]:
                best = (key, pos, int(idx), niche)
        if best is None:
            break
        _, pos, idx, niche = best
        taken[pos] = True
        counts[niche] = counts.get(niche, 0) + 1
        chosen.append(idx)
    return np.asarray(chosen, dtype=np.int64)
