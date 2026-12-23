# emopylab 2026
"""theta-NSGA-III (NSGA-III with theta-dominance).

Reference:
Y. Yuan, H. Xu, and B. Wang. An improved NSGA-III procedure for evolutionary many-objective optimization. Proceedings of
the Genetic and Evolutionary Computation Conference, 2014, 661-668.

``t_dea`` is the later algorithm of the same authors: it filters by Pareto fronts first, uses the hyperplane
normalisation and a structured set of reference points.
"""

from __future__ import annotations

import numpy as np

from algorithms.community_utils.base import LoopAlgorithm, decs, ga, objs
from core.population import Population

ALGORITHM_FLAGS = {"ThetaNSGAIII": {"multi", "many", "real", "integer", "binary", "permutation", "label"}}


def random_simplex(n: int, m: int, rng) -> np.ndarray:
    """``n`` points uniformly distributed on the unit simplex (Algorithm 2)."""
    W, left = np.empty((n, m)), np.ones(n)
    for k in range(m - 1):
        W[:, k] = left * (1.0 - rng.random(n) ** (1.0 / (m - 1 - k)))
        left = left - W[:, k]
    W[:, -1] = np.maximum(left, 0.0)
    return W


def theta_levels(F: np.ndarray, W: np.ndarray, theta: float) -> np.ndarray:
    """Level of each row. Only members of the same cluster compete, by ``d1 + theta d2``; equal values share a level."""
    unit = W / np.linalg.norm(W, axis=1, keepdims=True)
    along = F @ unit.T
    across = np.sqrt(np.maximum((F * F).sum(axis=1)[:, None] - along ** 2, 0.0))
    cluster = np.argmin(across, axis=1)
    rows = np.arange(len(F))
    value = along[rows, cluster] + theta * across[rows, cluster]
    order = np.lexsort((value, cluster))
    c, v = cluster[order], value[order]
    first = np.r_[True, c[1:] != c[:-1]]
    step = np.cumsum(first | np.r_[True, v[1:] != v[:-1]])
    level = np.empty(len(F), dtype=int)
    level[order] = step - np.maximum.accumulate(np.where(first, step, 0)) + 1
    return level


class ThetaNSGAIII(LoopAlgorithm):
    """The population is ranked by theta-dominance inside the clusters of random reference points, without Pareto
    sorting; the last level is completed at random."""

    def __init__(self, pop_size: int = 100, theta: float = 5.0, sampling=None, **kwargs):
        super().__init__(pop_size=pop_size, sampling=sampling, **kwargs)
        self.theta = float(theta)

    def start(self):
        self.W = random_simplex(self.N, self.M, self.rng)
        self.ideal = objs(self.pop).min(axis=0)

    def step(self):
        n = min(self.N, self._remaining_evaluations() or self.N)
        parents = self.rng.integers(0, len(self.pop), size=n + n % 2)
        off = self.evaluate(ga(self.problem, decs(self.pop[parents]), (0.9, 30, 1, 20), rng=self.rng)[:n])
        merged = Population.merge(self.pop, off)
        F = objs(merged)
        self.ideal = np.minimum(self.ideal, F.min(axis=0))
        span = F.max(axis=0) - self.ideal
        level = theta_levels((F - self.ideal) / np.where(span > 0, span, 1.0), self.W, self.theta)
        self.pop = merged[np.lexsort((self.rng.random(len(F)), level))[:self.N]]
