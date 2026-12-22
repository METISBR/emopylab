"""Komodo mlipir algorithm, Suyanto et al. (Applied Soft Computing 114, 2022, 108043)."""

import numpy as np

from algorithms.community_utils._single import SingleObjective, fitness
from algorithms.community_utils.base import decs, objs
from core.population import Population

ALGORITHM_FLAGS = {"KMA": {"single", "real", "integer", "large", "constrained"}}


class KMA(SingleObjective):
    def step(self):
        rng = self.rng
        self.pop = self.pop[np.argsort(fitness(self.pop), kind="stable")]
        k = self.N // 2
        large = self.pop[:k]
        x, values = decs(large), objs(large).ravel()
        moves = np.empty((self.available(k), self.D))
        for i in range(len(moves)):
            attract = (values < values[i]) | (rng.random(k) < 0.5)
            coefficients = np.where(attract, -1, 1) * rng.random(k)
            moves[i] = x[i] + coefficients @ (x[i] - x)
        candidates = Population.merge(large, self.evaluate(moves))
        self.pop[:k] = candidates[np.argsort(fitness(candidates), kind="stable")[:k]]
        if not self.available(1):
            return
        x = decs(self.pop)
        if rng.random() < 0.5:
            female = x[0] + rng.random(self.D) * (x[k] - x[0])
        else:
            female = x[k] + rng.uniform(-0.1, 0.1, self.D) * (self.upper - self.lower)
        child = self.evaluate(female[None, :])
        if child[0].f < self.pop[k].f:
            self.pop[k] = child[0]
        n = self.available(self.N - k - 1)
        if n:
            small = x[k + 1:k + 1 + n]
            for point in small:
                weights = rng.random((k, self.D)) * (rng.random((k, self.D)) < 0.5)
                point += np.sum(weights * (x[:k] - point), axis=0)
            self.pop[k + 1:k + 1 + n] = self.evaluate(small)
