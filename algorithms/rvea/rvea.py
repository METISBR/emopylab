"""EmoPyLab Native RVEA (Reference Vector Guided Evolutionary Algorithm).

Reference
---------
R. Cheng, Y. Jin, M. Olhofer and B. Sendhoff. A reference vector guided evolutionary algorithm for many-objective
optimization. IEEE Transactions on Evolutionary Computation, 2016, 20(5): 773-791.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple, Union
import numpy as np

from core.algorithm import Algorithm
from core.duplicate import DefaultDuplicateElimination
from core.mating import Mating
from core.population import Population
from core.survival import Survival
from operators.crossover.sbx import SBX
from operators.mutation.pm import PolynomialMutation
from operators.sampling.lhs import LatinHypercubeSampling

__all__ = [
    "RVEA",
]


def _cosine_similarity_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Computes cosine similarity between sets of vectors A (N, M) and B (K, M)."""
    norm_A = np.linalg.norm(A, axis=1, keepdims=True)
    norm_B = np.linalg.norm(B, axis=1, keepdims=True)
    norm_A = np.maximum(norm_A, 1e-12)
    norm_B = np.maximum(norm_B, 1e-12)
    return np.clip((A @ B.T) / (norm_A @ norm_B.T), -1.0, 1.0)


class RVEASurvival(Survival):
    """Angle-penalized distance (APD) selection: at most one survivor per reference vector.

    A subpopulation with feasible members keeps the one with the smallest APD; otherwise it keeps the member with the
    smallest constraint violation."""

    def __init__(self, ref_dirs: np.ndarray, alpha: float = 2.0) -> None:
        super().__init__(filter_infeasible=False)
        self.ref_dirs = np.asarray(ref_dirs, dtype=float)
        self.alpha = float(alpha)

        # Smallest angle between each reference vector and the others
        cos_vv = _cosine_similarity_matrix(self.ref_dirs, self.ref_dirs)
        np.fill_diagonal(cos_vv, -1.0)
        self.gamma = np.maximum(np.min(np.arccos(cos_vv), axis=1), 1e-12)

    def _do(
        self,
        problem: Any,
        pop: Population,
        *args: Any,
        n_survive: int | None = None,
        theta: float = 0.0,
        z_min: np.ndarray | None = None,
        **kwargs: Any,
    ) -> Population:
        F = np.asarray(pop.get("F"), dtype=float)
        M = F.shape[1]
        G = pop.get("G") if problem is not None and problem.has_constraints() else None
        if G is None:
            violation = np.zeros(len(F))
        else:
            violation = np.maximum(np.asarray(G, dtype=float).reshape(len(F), -1), 0.0).sum(axis=1)

        F_trans = F - (np.min(F, axis=0) if z_min is None else z_min)
        angles = np.arccos(_cosine_similarity_matrix(F_trans, self.ref_dirs))
        associations = np.argmin(angles, axis=1)
        own_angle = angles[np.arange(len(F)), associations]
        # APD: (1 + M (t / t_max)^alpha angle / gamma) ||F||
        apd = (1.0 + M * theta ** self.alpha * own_angle / self.gamma[associations]) * np.linalg.norm(F_trans, axis=1)

        # Feasible members first, by APD; infeasible ones after them, by violation; the first of each vector survives.
        order = np.lexsort((np.where(violation > 0, violation, apd), violation > 0))
        _, first = np.unique(associations[order], return_index=True)
        return pop[order[first]]


class RVEA(Algorithm):
    """Reference Vector Guided Evolutionary Algorithm (RVEA) in pure EmoPyLab."""

    ALGO_FLAGS = {"multi", "many", "real", "integer", "constrained"}
    OBJECTIVE_SCOPE = "many"

    def __init__(
        self,
        ref_dirs: Optional[np.ndarray] = None,
        pop_size: int | None = None,
        alpha: float = 2.0,
        fr: float = 0.1,
        sampling=None,
        selection=None,
        crossover=None,
        mutation=None,
        survival=None,
        eliminate_duplicates: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.ref_dirs = ref_dirs
        self.pop_size = pop_size
        self.alpha = float(alpha)
        self.fr = float(fr)
        if sampling is None:
            self.sampling = LatinHypercubeSampling()
        elif isinstance(sampling, (np.ndarray, Population, list)):
            from core.sampling import Sampling
            class _StaticSampling(Sampling):
                def __init__(self, init_data):
                    super().__init__()
                    self.init_data = init_data
                def _do(self, problem, n_samples, **kwargs):
                    if isinstance(self.init_data, Population):
                        return self.init_data[:n_samples]
                    arr = np.asarray(self.init_data)
                    return Population.new("X", arr[:n_samples])
            self.sampling = _StaticSampling(sampling)
        else:
            self.sampling = sampling
        from operators.selection.tournament import TournamentSelection
        from algorithms.sms import cv_and_dom_tournament
        self.selection = selection if selection is not None else TournamentSelection(func_comp=cv_and_dom_tournament)
        self.crossover = crossover or SBX(prob=0.9, eta=15)
        self.mutation = mutation or PolynomialMutation(eta=20)
        self.survival = survival
        self.eliminate_duplicates = eliminate_duplicates
        self.dup_elim = DefaultDuplicateElimination() if eliminate_duplicates else None
        self.mating = Mating(
            selection=self.selection,
            crossover=self.crossover,
            mutation=self.mutation,
            eliminate_duplicates=self.dup_elim,
        )
        self.V0: Optional[np.ndarray] = None
        self._adaptations: int = 0
        self._max_iter_estimate: int = 250

    def _setup(self, problem: Any, **kwargs: Any) -> None:
        if self.ref_dirs is None:
            n_obj = int(getattr(problem, "n_obj", 3))
            target_pop = int(self.pop_size if self.pop_size is not None else 100)
            # Simplex-lattice design of the paper: it contains the extreme vectors and sets the population size.
            from operators.utility_functions.UniformPoint import UniformPoint
            self.ref_dirs = np.asarray(UniformPoint(target_pop, n_obj)[0], dtype=float)
            self.pop_size = len(self.ref_dirs)
        else:
            self.ref_dirs = np.asarray(self.ref_dirs, dtype=float)

        if self.pop_size is None:
            self.pop_size = len(self.ref_dirs)
        self.pop_size = int(max(2, self.pop_size))
        self.V0 = np.copy(self.ref_dirs)
        self._adaptations = 0

        if self.selection is None:
            from operators.selection.tournament import TournamentSelection
            from algorithms.sms import cv_and_dom_tournament
            self.selection = TournamentSelection(func_comp=cv_and_dom_tournament)

        if self.survival is None:
            self.survival = RVEASurvival(self.ref_dirs, alpha=self.alpha)

        self.mating = Mating(
            selection=self.selection,
            crossover=self.crossover,
            mutation=self.mutation,
            eliminate_duplicates=self.dup_elim,
        )

    def _initialize_infill(self) -> Population:
        return self.sampling.do(self.problem, self.pop_size, random_state=self.random_state)

    def _initialize_advance(self, infills: Population = None, **kwargs: Any) -> None:
        self.pop = infills if infills is not None else Population.empty()
        self._set_optimum()

    def _infill(self) -> Population:
        if self.pop is None or len(self.pop) == 0:
            return self.sampling.do(self.problem, self.pop_size, random_state=self.random_state)
        return self.mating.do(
            self.problem,
            self.pop,
            self.pop_size,
            random_state=self.random_state,
        )

    def progress(self) -> float:
        """Fraction ``t / t_max`` of the budget already used, in evaluations or in generations."""
        max_evals = getattr(self.termination, "n_max_evals", None)
        if max_evals and np.isfinite(max_evals):
            return min(1.0, float(self.evaluator.n_eval) / float(max_evals))
        max_gen = getattr(self.termination, "n_max_gen", None)
        if not max_gen or not np.isfinite(max_gen):
            max_gen = self._max_iter_estimate
        # ``n_iter`` counts the generations already finished; the one in progress is the next.
        return min(1.0, (float(self.n_iter or 0) + 1.0) / float(max_gen))

    def _select(self, merged: Population, t: float) -> Population:
        survivors = self.survival.do(self.problem, merged, n_survive=len(merged), theta=t)
        if len(survivors) < 2:                    # mating needs two parents
            survivors = Population.merge(survivors, survivors)
        return survivors

    def _adapt(self, t: float) -> None:
        """Rescale the initial vectors to the range of the objectives, once every ``fr`` of the run (Algorithm 3)."""
        due = int(t / self.fr + 1e-9)
        if due <= self._adaptations:
            return
        self._adaptations = due
        F = np.asarray(self.pop.get("F"), dtype=float)
        V = self.V0 * np.maximum(np.ptp(F, axis=0), 1e-6)
        self.ref_dirs = V / np.linalg.norm(V, axis=1, keepdims=True)
        self._update_survival()

    def _update_survival(self) -> None:
        if isinstance(self.survival, RVEASurvival):
            self.survival = RVEASurvival(self.ref_dirs, alpha=self.alpha)

    def _advance(self, infills: Optional[Population] = None, **kwargs: Any) -> None:
        if infills is None or len(infills) == 0:
            return
        t = self.progress()
        self.pop = self._select(Population.merge(self.pop, infills), t)
        self._adapt(t)
        self._set_optimum()
