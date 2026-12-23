# emopylab 2026
"""U-NSGA-III (unified NSGA-III for one, several and many objectives).

References:
H. Seada and K. Deb. A unified evolutionary optimization procedure for single, multiple, and many objectives. IEEE
Transactions on Evolutionary Computation, 2016, 20(3): 358-369.
H. Seada and K. Deb. Effect of selection operator on NSGA-III in single, multi, and many-objective optimization. IEEE
Congress on Evolutionary Computation, 2015.
"""

from __future__ import annotations

import numpy as np

from algorithms.community_utils.nsga3_adaptive import LatticeNSGA3
from algorithms.nsga3.nsga3 import _constraint_violation, _fronts, _population_objectives, rng_from_algo
from operators.utility_functions.OperatorGA import OperatorGA

ALGORITHM_FLAGS = {"UNSGAIII": {"single", "multi", "many", "real", "integer", "binary", "permutation", "label", "constrained"}}


def niching_tournament(a, b, niche, rank, distance, violation, rng):
    """Winner of each pair: smaller violation if any is infeasible; in the same niche, lower rank and then the closest
    to the reference line; otherwise one of the two at random."""
    pick_b = rng.random(len(a)) < 0.5
    same = niche[a] == niche[b]
    by_rank, by_distance = same & (rank[a] != rank[b]), same & (rank[a] == rank[b]) & (distance[a] != distance[b])
    pick_b = np.where(by_rank, rank[b] < rank[a], np.where(by_distance, distance[b] < distance[a], pick_b))
    pick_b = np.where(violation[a] != violation[b], violation[b] < violation[a], pick_b)
    return np.where(pick_b, b, a)


class UNSGAIII(LatticeNSGA3):
    """NSGA-III with a tournament between members of the same niche. The pressure appears when the population is larger
    than the number of reference points ``n_ref``; with both equal it behaves as NSGA-III."""

    ALGO_FLAGS = ALGORITHM_FLAGS["UNSGAIII"]

    def _infill(self):
        if self.pop is None or len(self.pop) == 0:
            return self._initialize_infill()
        rng = rng_from_algo(self)
        violation = _constraint_violation(self.pop)
        rank = np.empty(len(self.pop), dtype=int)
        for k, front in enumerate(_fronts(_population_objectives(self.pop), self.array_backend_effective, violation), start=1):
            rank[front] = k
        niche, distance = self.niches()
        a, b = rng.integers(0, len(self.pop), size=(2, self.pop_size))
        parents = niching_tournament(a, b, niche, rank, distance, violation, rng)
        return OperatorGA(self.problem, self.pop[parents], Parameter=list(self.variation_parameters), rng=rng)
