"""EmoPyLab Efficient Non-Dominated Sort (ENS with binary search over the fronts).

Two implementations of the same algorithm are provided and return identical fronts, in the same order:

* ``efficient_non_dominated_sort_reference``: the interpreted NumPy version;
* ``efficient_non_dominated_sort``: the default entry point, which runs the compiled kernel when Numba is available
  and falls back to the reference otherwise.
"""

from __future__ import annotations

import numpy as np

try:  # Numba is a declared dependency; the fallback keeps the kernel usable where it cannot be imported.
    from numba import njit

    _HAVE_NUMBA = True
except Exception:  # pragma: no cover - exercised only without Numba
    _HAVE_NUMBA = False


def _dominated_by(buf: np.ndarray, p: np.ndarray) -> bool:
    """True when some row of ``buf`` dominates ``p`` (minimisation)."""
    return bool(np.any(np.all(buf <= p, axis=1) & np.any(buf < p, axis=1)))


def efficient_non_dominated_sort_reference(F_matrix: np.ndarray, first_only: bool = False) -> list[np.ndarray]:
    """ENS-BS: solutions are visited in lexicographic order, so a solution can only be dominated by earlier ones and
    the front it belongs to is found by binary search (dominance by a front is monotone in the front index).

    With ``first_only`` just the first front is built (every other solution is compared with it only)."""
    F = np.asarray(F_matrix, dtype=np.float64)
    N, M = F.shape
    if N == 0:
        return []
    order = np.lexsort([F[:, m] for m in reversed(range(M))])
    buf = [np.empty((N, M))]            # per-front row buffers (grown lazily; N is an upper bound on any size)
    cnt = [0]
    idx: list[list[int]] = [[]]
    for oi in order:
        p = F[oi]
        if first_only:
            if cnt[0] == 0 or not _dominated_by(buf[0][: cnt[0]], p):
                buf[0][cnt[0]] = p
                cnt[0] += 1
                idx[0].append(int(oi))
            continue
        lo, hi = 0, len(idx)            # smallest front index not dominating p (hi = new front)
        while lo < hi:
            mid = (lo + hi) // 2
            if cnt[mid] and _dominated_by(buf[mid][: cnt[mid]], p):
                lo = mid + 1
            else:
                hi = mid
        if lo == len(idx):
            buf.append(np.empty((N, M)))
            cnt.append(0)
            idx.append([])
        buf[lo][cnt[lo]] = p
        cnt[lo] += 1
        idx[lo].append(int(oi))
    return [np.array(f, dtype=np.int64) for f in idx if f]


if _HAVE_NUMBA:

    @njit(cache=True)
    def _front_dominates(F, head, nxt, p):  # pragma: no cover - compiled
        """True when some member of the front that starts at ``head`` dominates row ``p``."""
        M = F.shape[1]
        q = head
        while q >= 0:
            all_le = True
            any_lt = False
            for m in range(M):
                a = F[q, m]
                b = F[p, m]
                if not (a <= b):
                    all_le = False
                    break
                if a < b:
                    any_lt = True
            if all_le and any_lt:
                return True
            q = nxt[q]
        return False

    @njit(cache=True)
    def _ens_bs_kernel(F, order, first_only):  # pragma: no cover - compiled
        """Front index of every row (-1: not assigned, only with ``first_only``) and the number of fronts.

        The members of each front are kept as a linked list in insertion order, so no per-front buffer is allocated."""
        N = F.shape[0]
        front_of = np.full(N, -1, dtype=np.int64)
        head = np.full(N, -1, dtype=np.int64)
        tail = np.full(N, -1, dtype=np.int64)
        nxt = np.full(N, -1, dtype=np.int64)
        n_fronts = 0
        for t in range(N):
            p = order[t]
            if first_only:
                if n_fronts == 0 or not _front_dominates(F, head[0], nxt, p):
                    lo = 0
                else:
                    continue
            else:
                lo = 0
                hi = n_fronts
                while lo < hi:
                    mid = (lo + hi) // 2
                    if _front_dominates(F, head[mid], nxt, p):
                        lo = mid + 1
                    else:
                        hi = mid
            if lo == n_fronts:
                n_fronts += 1
                head[lo] = p
            else:
                nxt[tail[lo]] = p
            tail[lo] = p
            front_of[p] = lo
        return front_of, n_fronts

    @njit(cache=True)
    def _non_dominated_mask_kernel(F):  # pragma: no cover - compiled
        """Mask of the rows of ``F`` that no other row dominates."""
        N, M = F.shape
        mask = np.ones(N, dtype=np.bool_)
        for i in range(N):
            for j in range(N):
                if j == i:
                    continue
                all_le = True
                any_lt = False
                for m in range(M):
                    a = F[j, m]
                    b = F[i, m]
                    if not (a <= b):
                        all_le = False
                        break
                    if a < b:
                        any_lt = True
                if all_le and any_lt:
                    mask[i] = False
                    break
        return mask


def efficient_non_dominated_sort(F_matrix: np.ndarray, first_only: bool = False) -> list[np.ndarray]:
    """ENS-BS non-dominated sort; see ``efficient_non_dominated_sort_reference`` for the algorithm.

    Returns the fronts as index arrays, best front first, each in lexicographic visiting order."""
    if not _HAVE_NUMBA:
        return efficient_non_dominated_sort_reference(F_matrix, first_only=first_only)
    F = np.ascontiguousarray(F_matrix, dtype=np.float64)
    N, M = F.shape
    if N == 0:
        return []
    order = np.lexsort([F[:, m] for m in reversed(range(M))])
    front_of, n_fronts = _ens_bs_kernel(F, order, bool(first_only))
    ranked = front_of[order]
    return [order[ranked == k].astype(np.int64, copy=False) for k in range(int(n_fronts))]


def non_dominated_mask(F_matrix: np.ndarray) -> np.ndarray | None:
    """Boolean mask of the non-dominated rows, or ``None`` when the compiled kernel is unavailable."""
    if not _HAVE_NUMBA:
        return None
    return _non_dominated_mask_kernel(np.ascontiguousarray(F_matrix, dtype=np.float64))
