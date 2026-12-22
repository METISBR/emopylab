"""Mountain gazelle optimizer, Abdollahzadeh et al. (Adv. Eng. Software 174, 2022, 103282)."""

import numpy as np

from algorithms.community_utils._single import SingleObjective, fitness
from algorithms.community_utils.base import decs
from core.population import Population

ALGORITHM_FLAGS = {"MGO": {"single", "real", "integer", "large", "constrained"}}


class MGO(SingleObjective):
    def step(self):
        rng, x, t = self.rng, decs(self.pop), self.progress()
        n, d = x.shape
        noise = rng.normal(size=d)
        factors = np.array([np.full(d, rng.random() - t), -(1 + t) * rng.normal(size=d),
                            rng.random(d), noise * rng.normal(size=d) ** 2 * np.cos(2 * rng.random() * noise)])

        def select():
            return factors[rng.integers(4, size=n)]

        def multiplier():
            return rng.integers(1, 3, (n, 1))

        centres = np.stack([x[rng.choice(n, (n + 2) // 3, replace=False)].mean(axis=0) for _ in range(n)])
        spread = (multiplier() * centres - multiplier() * x) * rng.normal(size=x.shape)
        solitary = x[0] - np.abs(spread) * np.exp(2 - 2 * t) * select()
        maternity = centres + select() + (multiplier() * x[0] - multiplier() * x[rng.integers(n, size=n)]) * select()
        bachelor = x - (np.abs(x) + np.abs(x[0])) * rng.uniform(-1, 1, (n, 1))
        bachelor += (multiplier() * x[0] - multiplier() * centres) * select()
        trial = np.vstack((solitary, maternity, bachelor, rng.uniform(self.lower, self.upper, x.shape)))
        pool = Population.merge(self.pop, self.evaluate(trial[:self.available(4 * n)]))
        self.pop = pool[np.argsort(fitness(pool), kind="stable")[:n]]
