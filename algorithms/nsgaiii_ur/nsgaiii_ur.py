# emopylab 2026
"""NSGA-III-UR (NSGA-III with update when required).

References:
L. R. C. Farias, A. J. F. Santos, and M. R. B. Nobre. A non-dominated sorting evolutionary algorithm updating when
required. arXiv:2507.03864, 2025.
L. R. C. de Farias and A. F. R. Araujo. A decomposition-based many-objective evolutionary algorithm updating weights when
required. Swarm and Evolutionary Computation, 2022, 68: 100980.

The trigger follows the 2022 method. As printed in 2025, Eq. 1 is a Frobenius norm, which is constant for normalised
columns, and the last coefficient of Eq. 2 is negative, which would call every front irregular. With three to five
objectives the threshold is close to the index of regular fronts (0.340 against 0.354 for the sphere, M = 3), so a regular
front may be adapted.
"""

from __future__ import annotations

import numpy as np

from algorithms.a_nsga_iii.a_nsga_iii import adaptive_reference
from algorithms.community_utils.base import first_front
from algorithms.community_utils.nsga3_adaptive import LatticeNSGA3
from algorithms.nsga3.nsga3 import _constraint_violation, _population_objectives

ALGORITHM_FLAGS = {"NSGAIIIUR": {"multi", "many", "real", "integer", "binary", "permutation", "label", "constrained"}}


def is_irregular(F: np.ndarray) -> bool:
    """Compare the spreading index of the first front, the spectral norm of the matrix with unit columns divided by 4,
    with a cubic threshold on the number of objectives."""
    F = np.unique(np.asarray(F, dtype=float), axis=0)
    F = F[first_front(F)]
    length = np.linalg.norm(F, axis=0)
    index = np.linalg.norm(F / np.where(length > 0, length, 1.0), ord=2) / 4.0
    return bool(index > np.polyval([-1.989e-5, 2.034e-4, 3.376e-2, 0.2373], F.shape[1]))


class NSGAIIIUR(LatticeNSGA3):
    """The shape of the front is examined once, after a fraction ``start`` of the budget. The reference points are moved
    as in A-NSGA-III from there on, and only when the front is irregular."""

    ALGO_FLAGS = ALGORITHM_FLAGS["NSGAIIIUR"]

    def __init__(self, pop_size: int = 100, start: float = 0.2, **kwargs):
        super().__init__(pop_size=pop_size, **kwargs)
        self.start = float(start)

    def _setup(self, problem, **kwargs):
        super()._setup(problem, **kwargs)
        self.n_supplied = len(self.ref_dirs)
        self.examined = self.adapting = False

    def _advance(self, infills=None, **kwargs):
        if infills is None or len(infills) == 0:
            return
        super()._advance(infills=infills, **kwargs)
        if not self.examined and self.progress() >= self.start:
            feasible = _constraint_violation(self.pop) <= 0
            if feasible.any():
                self.examined = True
                self.adapting = is_irregular(_population_objectives(self.pop)[feasible])
        if self.adapting:
            self.ref_dirs = adaptive_reference(self.normalized(), self.ref_dirs, self.n_supplied, self.spacing)
