"""Grey wolf optimizer, Mirjalili et al. (Adv. Engineering Software 69, 2014, 46–61)."""

import numpy as np

from algorithms.community_utils._single import SingleObjective, fitness
from algorithms.community_utils.base import decs

ALGORITHM_FLAGS = {"GWO": {"single", "real", "integer", "large", "constrained"}}


class GWO(SingleObjective):
    min_population = 3

    def step(self):
        n = self.available(self.N)
        x = decs(self.pop)
        leaders = x[np.argsort(fitness(self.pop), kind="stable")[:3]]
        radius = 2 * (1 - self.progress())
        trial = np.zeros_like(x[:n])
        for guide in leaders:
            distance = np.abs(2 * self.rng.random(trial.shape) * guide - x[:n])
            trial += guide - self.rng.uniform(-radius, radius, trial.shape) * distance
        self.pop[:n] = self.evaluate(trial / 3)
