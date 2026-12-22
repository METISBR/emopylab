"""Dynamic NSGA-II, Deb, Rao & Karthik (EMO 2007, pp. 803–817)."""

import numpy as np

from algorithms.community_utils.base import LoopAlgorithm, cons, decs, ga, objs, tournament
from algorithms.fdv.fdv import _nsga2_selection
from core.population import Population

ALGORITHM_FLAGS = {"DNSGAII": {"dynamic", "multi", "real", "binary", "integer", "label", "permutation", "constrained"}}


class DNSGAII(LoopAlgorithm):
    """Detect changes by resampling and archive each environment's final population."""

    def __init__(self, pop_size=100, type=1, zeta=0.2, **kwargs):
        super().__init__(pop_size=pop_size, **kwargs)
        if type not in (1, 2) or not 0 <= zeta <= 1:
            raise ValueError("type must be 1 (mutation) or 2 (random) and zeta in [0,1]")
        self.response, self.zeta = type, zeta

    def start(self):
        self.snapshots = []
        self._select(self.pop)

    def _select(self, pool):
        self.pop, self.front, self.crowd = _nsga2_selection(pool, self.N)

    def _changed(self):
        n = len(self.pop)
        indices = self.rng.choice(n, int(np.ceil(n / 10)), replace=False)[:self._remaining_evaluations()]
        sample = self.pop[indices]
        fresh = self.evaluate(decs(sample))
        return not (np.array_equal(objs(fresh), objs(sample)) and np.array_equal(cons(fresh), cons(sample)))

    def _restart(self):
        x = decs(self.pop)
        count = int(len(x) * self.zeta / 2) * 2
        chosen = self.rng.choice(len(x), count, replace=False)
        if count:
            if self.response == 1:
                x[chosen] = ga(self.problem, x[chosen], params=(0, 0, np.inf, 10), rng=self.rng)
            else:
                x[chosen] = self.random_decs(count)
        order = np.r_[chosen, np.setdiff1d(np.arange(len(x)), chosen)]
        order = order[:self._remaining_evaluations()]
        fresh = self.evaluate(x[order])
        self._select(fresh[np.argsort(order)])

    def step(self):
        changed = self._changed()
        if changed:
            self.snapshots.append(self.pop)
            if self._remaining_evaluations() == 0:
                self.pop = Population.empty()
                return
            self._restart()
        if self._remaining_evaluations() == 0:
            return
        selected = tournament(2, self.N, self.front, -self.crowd, rng=self.rng)
        trial = ga(self.problem, decs(self.pop[selected]), rng=self.rng)
        children = self.evaluate(trial[:self._remaining_evaluations()])
        self._select(Population.merge(self.pop, children))

    def _finalize(self):
        if self.snapshots:
            self.pop = Population.merge(*self.snapshots, self.pop)
        super()._finalize()
