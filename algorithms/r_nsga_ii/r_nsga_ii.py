"""r-dominance NSGA-II, Said, Bechikh & Ghedira (IEEE TEC 14, 2010, 801–818)."""

import numpy as np

from algorithms.community_utils.base import LoopAlgorithm, crowding, decs, ga, objs, tournament
from core.population import Population

ALGORITHM_FLAGS = {"RNSGAII": {"multi", "real", "integer", "binary", "label", "permutation"}}


def preference_ranks(f, points, weights, delta):
    """Peel Pareto fronts, retaining each preference's nearest distance band."""
    values, inverse = np.unique(f, axis=0, return_inverse=True)
    span = np.ptp(values, axis=0)
    scale = np.where(span > 0, span, 1.0)
    dominates = (values[:, None] <= values).all(axis=2) & (values[:, None] < values).any(axis=2)
    best = np.full(len(values), len(values) + 1)
    for goal, w in zip(points, weights):
        distance = np.sqrt(((values - goal) / scale) ** 2 @ (w / w.sum()))
        threshold = delta * np.ptp(distance)
        pending = np.ones(len(values), dtype=bool)
        rank = 0
        while pending.any():
            rank += 1
            pareto = pending & ~dominates[pending].any(axis=0)
            chosen = pareto & (distance - distance[pareto].min() <= threshold)
            best[chosen] = np.minimum(best[chosen], rank)
            pending[chosen] = False
    return best[inverse]


class RNSGAII(LoopAlgorithm):
    """Gradually narrow the preference threshold across the evaluation budget."""

    def __init__(self, pop_size=100, points=None, weights=None, delta=0.1, **kwargs):
        super().__init__(pop_size=pop_size, **kwargs)
        self.points, self.weights, self.delta = points, weights, float(delta)
        if not 0 <= self.delta <= 1:
            raise ValueError("delta must be between zero and one")

    def start(self):
        self.points = np.atleast_2d(np.asarray(self.points, dtype=float)) if self.points is not None else np.full((1, self.M), 0.5)
        self.weights = np.ones_like(self.points) if self.weights is None else np.atleast_2d(np.asarray(self.weights, dtype=float))
        if (not self.points.size or self.points.shape != self.weights.shape or self.points.shape[1] != self.M
                or not np.isfinite(self.points).all() or not np.isfinite(self.weights).all()
                or (self.weights < 0).any() or (self.weights.sum(axis=1) <= 0).any()):
            raise ValueError("Each preferred point requires one matching nonnegative, nonzero weight vector")
        self._select(self.pop)

    def _select(self, pool):
        budget = getattr(self.termination, "n_max_gen", None)
        progress = self.FE / (budget * self.N if budget else self.max_FE)
        tolerance = 1 - (1 - self.delta) * min(progress, 1.0)
        f = objs(pool)
        rank = preference_ranks(f, self.points, self.weights, tolerance)
        density = crowding(f, rank)
        keep = np.sort(np.lexsort((-density, rank))[:self.N])
        self.pop, self.front, self.crowd = pool[keep], rank[keep], density[keep]

    def step(self):
        selected = tournament(2, self.N, self.front, -self.crowd, rng=self.rng)
        trial = ga(self.problem, decs(self.pop[selected]), rng=self.rng)
        children = self.evaluate(trial[:self._remaining_evaluations()])
        self._select(Population.merge(self.pop, children))
