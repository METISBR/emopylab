"""Fast evolutionary programming, Yao, Liu & Lin (IEEE TEC 3, 1999, 82–102)."""

import numpy as np

from algorithms.community_utils._single import SingleObjective, fitness
from core.population import Population

ALGORITHM_FLAGS = {"FEP": {"single", "real", "integer", "large", "constrained"}}


class FEP(SingleObjective):
    def step(self):
        trial = self.fep(self.pop[:self.available(self.N)])
        pool = Population.merge(self.pop, trial)
        scores = fitness(pool)
        wins = np.empty(len(pool), dtype=int)
        for i, score in enumerate(scores):
            opponents = self.rng.choice(len(pool), min(10, len(pool)), replace=False)
            wins[i] = np.count_nonzero(score <= scores[opponents])
        self.pop = pool[np.argsort(-wins, kind="stable")[:self.N]]
