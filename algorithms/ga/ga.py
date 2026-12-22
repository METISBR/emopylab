"""Elitist genetic algorithm, Holland (MIT Press, 1992)."""

import numpy as np

from algorithms.community_utils._single import SingleObjective, fitness
from algorithms.community_utils.base import decs, ga, tournament
from core.population import Population

ALGORITHM_FLAGS = {"GA": {"single", "real", "integer", "label", "binary", "permutation", "large", "constrained"}}


class GA(SingleObjective):
    def __init__(self, pop_size=100, proC=1, disC=20, proM=1, disM=20, **kwargs):
        super().__init__(pop_size=pop_size, **kwargs)
        self.params = (proC, disC, proM, disM)

    def step(self):
        mating = tournament(2, self.N, fitness(self.pop), rng=self.rng)
        trial = ga(self.problem, decs(self.pop[mating]), self.params, rng=self.rng)
        pool = Population.merge(self.pop, self.evaluate(trial[:self.available(len(trial))]))
        self.pop = pool[np.argsort(fitness(pool), kind="stable")[:self.N]]
