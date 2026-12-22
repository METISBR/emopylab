"""Simulated annealing, Bertsimas & Tsitsiklis (Statistical Science 8, 1993, 10–15)."""

import numpy as np

from algorithms.community_utils._single import SingleObjective, fitness
from algorithms.community_utils.base import decs

ALGORITHM_FLAGS = {"SA": {"single", "real", "integer", "large", "constrained"}}


class SA(SingleObjective):
    min_population = 1

    def initial_size(self):
        return 1

    def start(self):
        self.temperature = 0.1
        self.sigma = 0.2 * (self.upper - self.lower)

    def step(self):
        for _ in range(self.available(self.N)):
            x = decs(self.pop)
            mask = self.rng.random(self.D) < 0.5
            x[0, mask] += self.sigma[mask] * self.rng.standard_normal(mask.sum())
            trial = self.evaluate(x)
            old = fitness(self.pop)[0]
            difference = fitness(trial)[0] - old
            # Compare in the log domain to avoid exponential overflow.
            if difference <= 0 or self.rng.exponential() * self.temperature * (abs(old) + 1e-6) > difference:
                self.pop = trial
            self.temperature *= 0.99
            self.sigma *= 0.99
