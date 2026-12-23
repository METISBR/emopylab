# emopylab 2026
"""A2-NSGA-III (efficiently adaptive NSGA-III).

Reference:
H. Jain and K. Deb. An improved adaptive approach for elitist nondominated sorting genetic algorithm for many-objective
optimization. Evolutionary Multi-Criterion Optimization (EMO), LNCS 7811, 2013, 307-321.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from algorithms.community_utils.nsga3_adaptive import LatticeNSGA3

ALGORITHM_FLAGS = {"A2NSGAIII": {"multi", "many", "real", "integer", "binary", "permutation", "label", "constrained"}}
_TOL = 1e-9


class AdaptivePoints:
    """Reference points that grow around the crowded niches (Algorithm 3)."""

    def __init__(self, Z: np.ndarray, spacing: float):
        self.Z = np.asarray(Z, dtype=float)
        self.n_supplied, self.spacing = len(self.Z), float(spacing)
        self.scale = 2.0                                     # the side of a simplex is spacing / scale
        self.config = np.zeros(len(self.Z), dtype=int)       # next corner to try at each point
        self._known = {self._key(z) for z in self.Z}

    @staticmethod
    def _key(z):
        return tuple(np.round(z * 1e7).astype(np.int64))

    def add(self, count: np.ndarray) -> None:
        """Add one simplex, with the point as a corner, to each point that has more than one member. A configuration
        that leaves the simplex of the objectives is refused. When no corner is left, the side is halved."""
        M = self.Z.shape[1]
        crowded = np.flatnonzero(count > 1)
        corners = np.eye(M) * self.spacing / self.scale
        added = []
        for j in crowded:
            while self.config[j] < M:
                c = self.config[j]
                self.config[j] += 1
                new = np.delete(self.Z[j] + corners - corners[c], c, axis=0)
                if (new < -_TOL).any():
                    continue
                fresh = [z for z in np.maximum(new, 0.0) if self._key(z) not in self._known]
                if fresh:
                    self._known.update(map(self._key, fresh))
                    added += fresh
                    break
        if added:
            self.Z = np.vstack((self.Z, added))
            self.config = np.r_[self.config, np.zeros(len(added), dtype=int)]
        elif len(crowded):
            self.scale *= 2.0
            self.config[:] = 0

    def remove(self, count: np.ndarray) -> None:
        """Delete the added points without members. The supplied ones stay, as in part II of the NSGA-III articles."""
        keep = (count > 0) | (np.arange(len(self.Z)) < self.n_supplied)
        self.Z, self.config = self.Z[keep], self.config[keep]
        self._known = {self._key(z) for z in self.Z}


class A2NSGAIII(LatticeNSGA3):
    """NSGA-III that adds reference points once the number of crowded niches is constant for ``tau`` generations, and
    removes the useless ones when no niche is crowded or when there are more than ``cap`` times the supplied points."""

    ALGO_FLAGS = ALGORITHM_FLAGS["A2NSGAIII"]

    def __init__(self, pop_size: int = 100, tau: int = 10, cap: int = 10, **kwargs):
        super().__init__(pop_size=pop_size, **kwargs)
        self.tau, self.cap = int(max(1, tau)), int(max(1, cap))

    def _setup(self, problem, **kwargs):
        super()._setup(problem, **kwargs)
        self.points = AdaptivePoints(self.ref_dirs, self.spacing)
        self._crowded = deque(maxlen=self.tau)

    def _count(self) -> np.ndarray:
        return np.bincount(self.niches()[0], minlength=len(self.ref_dirs))

    def _advance(self, infills=None, **kwargs):
        if infills is None or len(infills) == 0:
            return
        super()._advance(infills=infills, **kwargs)
        count = self._count()
        self._crowded.append(int((count > 1).sum()))
        if self._crowded[-1] and len(self._crowded) == self.tau and len(set(self._crowded)) == 1:
            self.points.add(count)
            self.ref_dirs = self.points.Z
            count = self._count()
        if count.max() <= 1 or len(self.ref_dirs) > self.cap * self.points.n_supplied:
            self.points.remove(count)
            self.ref_dirs = self.points.Z
