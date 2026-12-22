"""SPEA2, Zitzler, Laumanns & Thiele (EUROGEN 2001, pp. 95–100)."""

from algorithms.community_utils import spea
from algorithms.community_utils.base import LoopAlgorithm, decs, ga, objs, tournament
from core.population import Population

ALGORITHM_FLAGS = {"SPEA2": {"multi", "real", "integer", "binary", "label", "permutation"}}


class SPEA2(LoopAlgorithm):
    """Strength selection with Euclidean neighbour density and archive truncation."""

    def start(self):
        self.fitness = spea.cal_fitness(objs(self.pop))

    def step(self):
        selected = tournament(2, self.N, self.fitness, rng=self.rng)
        trial = ga(self.problem, decs(self.pop[selected]), rng=self.rng)
        children = self.evaluate(trial[:self._remaining_evaluations()])
        self.pop, self.fitness = spea.select(Population.merge(self.pop, children), self.N, use_cons=False)
