"""Artificial bee colony, Karaboga (Erciyes University TR06, 2005)."""

import numpy as np

from algorithms.community_utils._single import SingleObjective, fitness
from algorithms.community_utils.base import decs, objs, roulette

ALGORITHM_FLAGS = {"ABC": {"single", "real", "integer", "large", "constrained"}}


class ABC(SingleObjective):
    def __init__(self, pop_size=100, limit=20, **kwargs):
        super().__init__(pop_size=pop_size, **kwargs)
        self.limit = int(limit)

    def start(self):
        self.failures = np.zeros(self.N, dtype=int)

    def _search(self, seeds):
        n = self.available(self.N)
        x = decs(self.pop)
        base = x[seeds[:n]]
        neighbours = x[self.rng.integers(self.N, size=n)]
        trial = self.evaluate(base + self.rng.uniform(-1, 1, base.shape) * (base - neighbours))
        replace = fitness(trial) < fitness(self.pop[:n])
        self.pop[:n][replace] = trial[replace]
        self.failures[:n] += ~replace

    def step(self):
        self._search(np.arange(self.N))
        if self.available(self.N):
            f = objs(self.pop).ravel()
            scale = max(np.mean(np.abs(f + 1e-6)), np.finfo(float).eps)
            self._search(roulette(self.N, np.exp(np.clip(f / scale, -700, 700)), rng=self.rng))
        scouts = np.flatnonzero(self.failures > self.limit)[:self.available(self.N)]
        if len(scouts):
            self.pop[scouts] = self.evaluate(self.random_decs(len(scouts)))
            self.failures[scouts] = 0
