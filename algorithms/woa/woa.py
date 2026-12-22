"""Whale optimization algorithm, Mirjalili & Lewis (Adv. Engineering Software 95, 2016, 51–67)."""

import numpy as np

from algorithms.community_utils._single import SingleObjective, fitness
from algorithms.community_utils.base import decs

ALGORITHM_FLAGS = {"WOA": {"single", "real", "integer", "large", "constrained"}}


class WOA(SingleObjective):
    def step(self):
        x, rng = decs(self.pop), self.rng
        best = np.argmin(fitness(self.pop))
        a = (2 * rng.random((self.N, 1)) - 1) * (2 - 2 * self.progress())
        c = 2 * rng.random((self.N, 1))
        spiral = rng.random(self.N) >= 0.5
        encircle = (~spiral) & (np.abs(a[:, 0]) < 1)
        explore = ~(spiral | encircle)
        phase = rng.uniform(-1, 1, (spiral.sum(), 1))
        x[spiral] = x[best] + np.abs(x[best] - x[spiral]) * np.exp(phase) * np.cos(2 * np.pi * phase)
        x[encircle] = x[best] - a[encircle] * np.abs(c[encircle] * x[best] - x[encircle])
        peers = x[rng.choice(self.N, explore.sum(), replace=False)]
        x[explore] = peers - a[explore] * np.abs(c[explore] * peers - x[explore])
        n = self.available(self.N)
        self.pop[:n] = self.evaluate(x[:n])
