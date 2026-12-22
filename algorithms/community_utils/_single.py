"""Single-objective domain and budget shared by community solvers."""

import numpy as np

from algorithms.community_utils.base import LoopAlgorithm, cv, objs


def fitness(pop):
    """Deb-style constraint handling with the catalog's fixed infeasible offset."""
    violation = cv(pop)
    return np.where(violation > 0, violation + 1e10, objs(pop).reshape(len(pop)))


class SingleObjective(LoopAlgorithm):
    OBJECTIVE_SCOPE = "single"
    min_population = 2

    def _setup(self, problem, **kwargs):
        if problem.n_obj != 1:
            raise ValueError(f"{type(self).__name__} requires a single objective")
        if self.N < self.min_population:
            raise ValueError(f"{type(self).__name__} requires pop_size >= {self.min_population}")

    def available(self, requested):
        remaining = self._remaining_evaluations()
        return requested if remaining is None else min(requested, max(0, remaining))

    def progress(self):
        generations = getattr(self.termination, "n_max_gen", None)
        if generations:
            return min(1.0, self.n_gen / generations)
        return min(1.0, self.FE / max(1, self.max_FE))
