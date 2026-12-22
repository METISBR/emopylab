"""Differential evolution, Storn & Price (J. Global Optimization 11, 1997, 341–359)."""

from algorithms.community_utils._single import SingleObjective, fitness
from algorithms.community_utils.base import de, decs, tournament

ALGORITHM_FLAGS = {"DE": {"single", "real", "integer", "large", "constrained"}}


class DE(SingleObjective):
    """Tournament-selected difference vectors with target-wise greedy replacement."""

    def __init__(self, pop_size=100, CR=0.9, F=0.5, **kwargs):
        super().__init__(pop_size=pop_size, **kwargs)
        self.params = (CR, F, 0.0, 0.0)

    def step(self):
        n = self.available(self.N)
        x, scores = decs(self.pop), fitness(self.pop)
        a, b = tournament(2, 2 * n, scores, rng=self.rng).reshape(2, n)
        offspring = self.evaluate(de(self.problem, x[:n], x[a], x[b], self.params, rng=self.rng))
        better = fitness(offspring) < scores[:n]
        self.pop[:n][better] = offspring[better]
