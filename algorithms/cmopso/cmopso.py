"""Competitive MOPSO, Zhang et al. (Information Sciences 427, 2018, 63–76)."""

import numpy as np

from algorithms.community_utils.base import (
    LoopAlgorithm, adds, crowding, decs, nd_sort, objs, polynomial_mutation,
)
from algorithms.community_utils.spea import truncation
from core.population import Population

ALGORITHM_FLAGS = {"CMOPSO": {"multi", "real", "integer"}}


def leader_indices(f, rng):
    """Choose the closer angular neighbour in a duel of two distinct elite particles."""
    ranks, _ = nd_sort(f)
    elite = np.lexsort((-crowding(f, ranks), ranks))[:10]
    if len(elite) == 1:
        return np.zeros(len(f), dtype=int)
    duels = np.array([rng.choice(elite, 2, replace=False) for _ in range(len(f))])
    norms = np.linalg.norm(f, axis=1, keepdims=True)
    unit = np.divide(f, norms, where=norms != 0, out=np.zeros_like(f, dtype=float))
    cosines = np.einsum("ij,ikj->ik", unit, unit[duels])
    return duels[np.arange(len(f)), cosines.argmax(axis=1)]


class CMOPSO(LoopAlgorithm):
    """Compete for leaders, then prune the marginal front in normalized objective space."""

    def step(self):
        x, f = decs(self.pop), objs(self.pop)
        leaders = leader_indices(f, self.rng)
        velocity = self.rng.random(x.shape) * adds(self.pop, "V", np.zeros_like(x))
        velocity += self.rng.random(x.shape) * (x[leaders] - x)
        trial = polynomial_mutation(x + velocity, self.lower, self.upper, self.rng)
        limit = self._remaining_evaluations()
        pool = Population.merge(self.pop, self.evaluate(trial[:limit], V=velocity[:limit]))
        values = objs(pool)
        front, cutoff = nd_sort(values, n_sort=self.N)
        keep = front < cutoff
        last = np.flatnonzero(front == cutoff)
        excess = len(last) + keep.sum() - self.N
        if excess:
            best = values[front == 1]
            span = np.ptp(best, axis=0)
            norm = (values[last] - best.min(axis=0)) / np.where(span > 0, span, 1.0)
            last = last[~truncation(norm, excess)]
        keep[last] = True
        self.pop = pool[keep]
