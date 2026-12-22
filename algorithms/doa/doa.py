"""Dandelion optimizer, Zhao et al. (Engineering Applications of AI 114, 2022, 105075)."""

from math import gamma, pi, sin

import numpy as np

from algorithms.community_utils._single import SingleObjective, fitness
from algorithms.community_utils.base import decs

ALGORITHM_FLAGS = {"DOA": {"single", "real", "integer", "large", "constrained"}}
_LEVY_SCALE = (gamma(2.5) * sin(0.75 * pi) / (gamma(1.25) * 1.5 * 2**0.25)) ** (2 / 3)


class DOA(SingleObjective):
    def step(self):
        rng, x = self.rng, decs(self.pop)
        t = self.progress()
        alpha = rng.random() * (1 - t) ** 2
        if rng.normal() < 1.5:
            theta = rng.uniform(-pi, pi, (self.N, 1))
            y = rng.normal(size=(self.N, 1))
            density = np.zeros_like(y)
            positive = y > 0
            density[positive] = np.exp(-0.5 * np.log(y[positive]) ** 2) / (y[positive] * np.sqrt(2 * pi))
            wind = np.sin(theta) * np.cos(theta) * np.exp(-2 * theta) * density
            risen = x + alpha * wind * (rng.uniform(self.lower, self.upper, x.shape) - x)
        else:
            maximum = getattr(self.termination, "n_max_gen", None)
            budget = maximum * self.N if maximum else self.max_FE
            risen = x * (1 - rng.random() * (1 + ((self.FE - 1) / (budget - 1)) ** 2))
        beta = alpha * rng.normal(size=x.shape)
        falling = risen - beta * (risen.mean(axis=0) - beta * risen)
        guide = x[np.argmin(fitness(self.pop))]
        levy = _LEVY_SCALE * rng.normal(size=x.shape) / np.maximum(np.abs(rng.normal(size=x.shape)), 1e-30) ** (2 / 3)
        landing = guide + alpha * levy * (guide - 2 * t * falling)
        n = self.available(self.N)
        self.pop[:n] = self.evaluate(landing[:n])
