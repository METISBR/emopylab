# -*- coding: utf-8 -*-
# emopylab 2026
"""RVEA-a (RVEA with reference vector regeneration, called RVEA* in the paper).

Reference:
R. Cheng, Y. Jin, M. Olhofer, and B. Sendhoff. A reference vector guided
evolutionary algorithm for many-objective optimization. IEEE Transactions
on Evolutionary Computation, 2016, 20(5): 773-791.
"""

from __future__ import annotations

from typing import Any
import numpy as np

from algorithms.rvea.rvea import RVEA, RVEASurvival, _cosine_similarity_matrix
from algorithms.community_utils.base import nd_sort
from core.population import Population


ALGORITHM_FLAGS = {
    "RVEAa": {"binary", "constrained", "integer", "label", "many", "multi", "permutation", "real"},
    "RVEA-a": {"binary", "constrained", "integer", "label", "many", "multi", "permutation", "real"},
}


def regenerate(F: np.ndarray, V: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Replace the vectors without any associated solution by random ones in the range of the objectives."""
    F = np.asarray(F, dtype=float)
    F = F - F.min(axis=0)
    used = np.unique(np.argmax(_cosine_similarity_matrix(F, V), axis=1))
    unused = np.setdiff1d(np.arange(len(V)), used)
    V = np.array(V, dtype=float)
    V[unused] = rng.random((len(unused), V.shape[1])) * np.maximum(F.max(axis=0), 1e-12)
    return V


def truncate_by_angle(F: np.ndarray, n: int) -> np.ndarray:
    """Indices left after repeatedly removing the solution with the smallest angle to the others."""
    cosine = _cosine_similarity_matrix(F, F)
    np.fill_diagonal(cosine, -1.0)
    keep = np.arange(len(F))
    while len(keep) > n:
        similar = -np.sort(-cosine[np.ix_(keep, keep)], axis=1)
        keep = np.delete(keep, np.lexsort(-similar.T[::-1])[0])
    return keep


class RVEAa(RVEA):
    """RVEA with a second set of vectors, regenerated in each generation, for irregular fronts."""

    def _setup(self, problem: Any, **kwargs: Any) -> None:
        super()._setup(problem, **kwargs)
        self.extra_dirs = self.random_state.random(self.V0.shape)
        self._update_survival()

    def _update_survival(self) -> None:
        if isinstance(self.survival, RVEASurvival):
            self.survival = RVEASurvival(np.vstack((self.ref_dirs, self.extra_dirs)), alpha=self.alpha)

    def _select(self, merged: Population, t: float) -> Population:
        # Dominated members would stretch the range used to regenerate the vectors.
        return super()._select(merged[nd_sort(merged.get("F"), n_sort=1)[0] == 1], t)

    def _adapt(self, t: float) -> None:
        super()._adapt(t)
        F = np.asarray(self.pop.get("F"), dtype=float)
        self.extra_dirs = regenerate(F, self.extra_dirs, self.random_state)
        self._update_survival()
        if t >= 1.0:
            self._truncate()

    def _truncate(self) -> None:
        if self.pop is not None and self.pop_size and len(self.pop) > self.pop_size:
            self.pop = self.pop[truncate_by_angle(np.asarray(self.pop.get("F"), dtype=float), self.pop_size)]
            self._set_optimum()

    def _finalize(self) -> Any:
        self._truncate()                          # runs stopped by time or stagnation end here
        return super()._finalize()


RVEA_a = RVEAa

__all__ = ["RVEAa", "RVEA_a", "ALGORITHM_FLAGS"]
