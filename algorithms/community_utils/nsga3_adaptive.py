"""Parts shared by the variants of NSGA-III built on ``algorithms.nsga3.NSGA3``."""

from __future__ import annotations

import numpy as np

from algorithms.nsga3.nsga3 import NSGA3, _perpendicular_distance, _population_objectives
from operators.utility_functions.UniformPoint import UniformPoint

__all__ = ["LatticeNSGA3", "lattice"]


def lattice(n_points: int, n_obj: int) -> tuple[np.ndarray, float]:
    """Simplex-lattice reference points, largest first coordinate first, and the distance between neighbours."""
    if n_obj == 1:                                  # one objective has a single direction
        return np.ones((1, 1)), 1.0
    Z = np.asarray(UniformPoint(int(n_points), int(n_obj))[0], dtype=float)
    Z = np.where(Z < 1e-5, 0.0, Z)
    Z = Z / Z.sum(axis=1, keepdims=True)
    Z = Z[np.lexsort(-Z.T[::-1])]
    # With many objectives there is a second, inner layer: only the outer one touches the border.
    outer = (Z == 0).any(axis=1) | (n_obj == 2)
    border = np.unique(np.round(Z[outer, 0], 9))
    return Z, float(border[-1] - border[-2]) if len(border) > 1 else 1.0


class LatticeNSGA3(NSGA3):
    """NSGA-III on the simplex lattice, with access to the niche of each member."""

    def __init__(self, pop_size: int = 100, n_ref: int | None = None, ref_dirs=None, **kwargs):
        super().__init__(pop_size=pop_size, ref_dirs=ref_dirs, **kwargs)
        self.n_ref = None if n_ref is None else int(n_ref)
        self.spacing = 1.0

    def _setup(self, problem, **kwargs):
        Z, self.spacing = lattice(self.n_ref or self.pop_size, int(problem.n_obj))
        if self.ref_dirs is None:
            self.ref_dirs = Z
        super()._setup(problem, **kwargs)

    def normalized(self) -> np.ndarray:
        """Objectives of the population in the coordinates of the reference points."""
        F = _population_objectives(self.pop)
        ideal = np.where(np.isfinite(self.norm.ideal_point), self.norm.ideal_point, F.min(axis=0))
        nadir = F.max(axis=0) if self.norm.nadir_point is None else self.norm.nadir_point
        span = nadir - ideal
        return (F - ideal) / np.where(span > 1e-12, span, 1.0)

    def niches(self) -> tuple[np.ndarray, np.ndarray]:
        """Reference point of each member and the distance to its line."""
        D = _perpendicular_distance(self.normalized(), self.ref_dirs, self.array_backend_effective)
        niche = np.argmin(D, axis=1)
        return niche, D[np.arange(len(D)), niche]

    def progress(self) -> float:
        """Fraction of the budget already used, in evaluations or in generations."""
        for used, name in ((self.evaluator.n_eval, "n_max_evals"), ((self.n_iter or 0) + 1, "n_max_gen")):
            limit = getattr(self.termination, name, None)
            if limit and np.isfinite(limit):
                return min(1.0, float(used) / float(limit))
        return 1.0
