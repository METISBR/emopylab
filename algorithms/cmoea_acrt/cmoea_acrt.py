"""Comprehensive ranking for constrained MOEAs, Zeng et al. (JCDE 13, 2026, 114–134)."""

import numpy as np

from algorithms.community_utils.base import LoopAlgorithm, cons, crowding, cv, decs, nd_sort, objs
from core.population import Population

ALGORITHM_FLAGS = {"CMOEAACRT": {"multi", "real", "constrained"}}


def _order(f, ranks):
    return np.lexsort((-crowding(f, ranks), ranks))


def combined_rank(pop, a):
    """Combine ordinal positions in objective, violation and augmented Pareto orders."""
    f, violation = objs(pop), cv(pop)
    augmented = _order(f, nd_sort(np.column_stack((f, violation)))[0])
    objective = _order(f, nd_sort(f)[0])
    violation_order = np.argsort(violation, kind="stable")
    score = a ** 2 * np.argsort(objective) + (1 - a) ** 2 * np.argsort(violation_order)
    score += (1 - a) * np.argsort(augmented)
    return np.argsort(np.argsort(score, kind="stable"))


class CMOEAACRT(LoopAlgorithm):
    """Adaptive differential evolution with a rolling pool of crossover probabilities."""

    def start(self):
        if self.N < 4:
            raise ValueError("CMOEA-ACRT requires at least four individuals")
        self.pool = np.linspace(0.1, 0.9, 5)
        self.cursor = 0

    def step(self):
        rng = self.rng
        x, f = decs(self.pop), objs(self.pop)
        order = _order(f, nd_sort(f, cons(self.pop))[0])
        n = min(self.N, self._remaining_evaluations() or self.N)
        ranked = rng.random(n) <= rng.choice(self.pool, n)
        children = x[:n].copy()
        for i in range(n):
            if ranked[i]:
                p, q, r = x[order[np.sort(rng.choice(self.N, 3, replace=False))]]
                trial = p + rng.random() * (q - r)
                mask = rng.random(self.D) < rng.choice((0.1, 0.2, 1.0))
                mask[rng.integers(self.D)] = True
                children[i, mask] = trial[mask]
            else:
                chosen = rng.choice(self.N - 1, 3, replace=False)
                p, q, r = x[chosen + (chosen >= i)]
                children[i] += rng.choice((0.1, 0.8, 1.0)) * (p - x[i] + q - r)
        budget = getattr(self.termination, "n_max_gen", None)
        progress = self.FE / (budget * self.N if budget else self.max_FE)
        a = 0.5 * (1 + np.cos(np.pi * min(progress, 1.0)))
        merged = Population.merge(self.pop, self.evaluate(children))
        rank = combined_rank(merged, a)
        self.pop = merged[np.argsort(rank)[:self.N]]
        improved = rank[:n] > rank[self.N:]
        rates = [improved[mask].mean() if mask.any() else 0.0 for mask in (ranked, ~ranked)]
        self.pool[self.cursor] = 0.4 + 0.5 * rates[0] / sum(rates) if improved.any() else 0.5
        self.cursor = (self.cursor + 1) % len(self.pool)
