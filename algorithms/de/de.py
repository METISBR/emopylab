"""Differential evolution, Storn & Price (J. Global Optimization 11, 1997, 341–359)."""

from algorithms.community_utils._single import SingleObjective, fitness
from algorithms.community_utils.base import de_rand_1_bin, decs

ALGORITHM_FLAGS = {"DE": {"single", "real", "integer", "large", "constrained"}}


class DE(SingleObjective):
    """DE/rand/1/bin with target-wise greedy replacement."""

    def __init__(self, pop_size=100, CR=0.9, F=0.5, **kwargs):
        super().__init__(pop_size=pop_size, **kwargs)
        self.CR, self.F = float(CR), float(F)

    def step(self):
        n = self.available(self.N)
        x, scores = decs(self.pop), fitness(self.pop)
        offspring = self.evaluate(de_rand_1_bin(self.problem, x, self.CR, self.F, rng=self.rng)[:n])
        better = fitness(offspring) <= scores[:n]
        self.pop[:n][better] = offspring[better]
