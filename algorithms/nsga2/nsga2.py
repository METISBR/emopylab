"""EmoPyLab Native NSGA-II Solver and binary tournament operator.

Reference
---------
K. Deb, A. Pratap, S. Agarwal and T. Meyarivan. A fast and elitist multiobjective genetic algorithm: NSGA-II.
IEEE Transactions on Evolutionary Computation, 2002, 6(2): 182-197.
"""

from __future__ import annotations

from typing import Any, Optional, Union
import numpy as np

from core.algorithm import Algorithm
from core.duplicate import DefaultDuplicateElimination
from core.mating import Mating
from core.population import Population
from core.survival import Survival
from operators.crossover.sbx import SBX
from operators.mutation.pm import PolynomialMutation
from operators.sampling.lhs import LatinHypercubeSampling
from operators.selection.tournament import TournamentSelection, compare
from operators.survival.rank_and_crowding.classes import RankAndCrowding
from algorithms.community_utils.base import cons, crowding, nd_sort

__all__ = [
    "NSGA2",
    "binary_tournament",
]


def binary_tournament(pop: Population, P: np.ndarray, **kwargs: Any) -> np.ndarray:
    """Binary tournament comparison function based on dominance rank and crowding distance.

    Vectorized fast path only when every tournament is decided by CV, rank,
    or strict crowding difference. Exact ties fall through to the scalar loop
    so random_state tie-breaks stay bit-identical.
    """
    n_tournaments, n_parents = P.shape
    if n_parents != 2:
        raise ValueError("Only implemented for binary tournament!")

    S = np.full(n_tournaments, np.nan)
    random_state = kwargs.get("random_state", None)

    try:
        _a = np.asarray(P[:, 0], dtype=int)
        _b = np.asarray(P[:, 1], dtype=int)
        _members = np.asarray(pop).tolist()
        _idx = np.concatenate([_a, _b])
        _cv = np.array([float(getattr(ind, "cv", 0.0) or 0.0) for ind in _members])[_idx].reshape(2, -1)
        _rk, _cr = ([ind.get(key) for ind in _members] for key in ("rank", "crowding"))
        _rk = np.array([_rk[i] for i in _idx.tolist()], dtype=object).reshape(2, -1)
        _cr = np.array([_cr[i] for i in _idx.tolist()], dtype=object).reshape(2, -1)
        _cv_all_split = bool(np.all(_cv[0] != _cv[1]))
        _meta_present = all(v is not None for v in _rk.ravel()) and all(v is not None for v in _cr.ravel())
        _cv_all_equal = bool(np.all(_cv[0] == _cv[1]))
        if _cv_all_split or (
            _meta_present
            and _cv_all_equal
            and (bool(np.all(_rk[0] != _rk[1])) or bool(np.all(_cr[0] != _cr[1])))
        ):
            _cva, _cvb = _cv[0].astype(float), _cv[1].astype(float)
            _rka, _rkb = _rk[0].astype(float), _rk[1].astype(float)
            _cra, _crb = _cr[0].astype(float), _cr[1].astype(float)
            _win_a = (_cva < _cvb) | ((_cva == _cvb) & ((_rka < _rkb) | ((_rka == _rkb) & (_cra > _crb))))
            S = np.where(_win_a, _a, _b).astype(float)
            return S[:, None].astype(int, copy=False)
    except Exception:
        pass

    for i in range(n_tournaments):
        a, b = P[i, 0], P[i, 1]
        ind_a, ind_b = pop[a], pop[b]

        cv_a = float(getattr(ind_a, "cv", 0.0) or 0.0)
        cv_b = float(getattr(ind_b, "cv", 0.0) or 0.0)

        if cv_a != cv_b:
            S[i] = a if cv_a < cv_b else b
        else:
            rank_a = ind_a.get("rank")
            rank_b = ind_b.get("rank")
            crowd_a = ind_a.get("crowding")
            crowd_b = ind_b.get("crowding")

            if rank_a is not None and rank_b is not None and rank_a != rank_b:
                S[i] = a if rank_a < rank_b else b
            elif crowd_a is not None and crowd_b is not None and crowd_a != crowd_b:
                S[i] = a if crowd_a > crowd_b else b
            else:
                f_a = getattr(ind_a, "F", None)
                f_b = getattr(ind_b, "F", None)
                if f_a is not None and f_b is not None:
                    f_a = np.asarray(f_a, dtype=float).reshape(-1)
                    f_b = np.asarray(f_b, dtype=float).reshape(-1)
                    a_dom_b = np.all(f_a <= f_b) and np.any(f_a < f_b)
                    b_dom_a = np.all(f_b <= f_a) and np.any(f_b < f_a)
                    if a_dom_b and not b_dom_a:
                        S[i] = a
                    elif b_dom_a and not a_dom_b:
                        S[i] = b
                    else:
                        if random_state is not None:
                            S[i] = random_state.choice([a, b])
                        else:
                            S[i] = np.random.choice([a, b])
                else:
                    if random_state is not None:
                        S[i] = random_state.choice([a, b])
                    else:
                        S[i] = np.random.choice([a, b])

    return S[:, None].astype(int, copy=False)


class NSGA2(Algorithm):
    """Non-dominated Sorting Genetic Algorithm II (NSGA-II) in pure EmoPyLab."""

    ALGO_FLAGS = {"multi", "real", "integer", "binary", "permutation", "label", "constrained"}
    OBJECTIVE_SCOPE = "multi"

    def __init__(
        self,
        pop_size: int = 100,
        sampling=None,
        selection=None,
        crossover=None,
        mutation=None,
        survival=None,
        eliminate_duplicates: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.pop_size = int(max(2, pop_size))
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
        self.selection = selection if selection is not None else TournamentSelection(func_comp=binary_tournament)
        self.crossover = crossover or SBX(prob=0.9, eta=15)
        self.mutation = mutation or PolynomialMutation(eta=20)
        self.survival = survival or RankAndCrowding()
        self.eliminate_duplicates = eliminate_duplicates
        self.dup_elim = DefaultDuplicateElimination() if eliminate_duplicates else None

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
        self._update_ranks_and_crowding(self.pop)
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

    def _advance(self, infills: Optional[Population] = None, **kwargs: Any) -> None:
        if infills is None or len(infills) == 0:
            return
        merged = Population.merge(self.pop, infills)
        self.pop = self.survival.do(
            self.problem,
            merged,
            n_survive=self.pop_size,
            algorithm=self,
            random_state=self.random_state,
            **kwargs,
        )
        if hasattr(self.survival, "diagnostics"):
            self.diagnostics = getattr(self.survival, "diagnostics", {})
        # Keep the crowding computed before truncation on the merged front.
        # Constraint-filtered individuals may have no rank from survival.
        if self.problem.has_constraints() or any(
            ind.get("rank") is None or ind.get("crowding") is None for ind in self.pop
        ):
            self._update_ranks_and_crowding(self.pop)
        self._set_optimum()

    def _update_ranks_and_crowding(self, pop: Population) -> None:
        if pop is None or len(pop) == 0:
            return
        F = np.asarray(pop.get("F"), dtype=float)
        ranks, _ = nd_sort(F, cons(pop))
        pop.set("rank", ranks.astype(int) - 1)
        pop.set("crowding", crowding(F, ranks))


NSGAII = NSGA2

ALGORITHMS = {
    "NSGA-II": NSGA2,
}

ALGORITHM_FLAGS = {
    "NSGA-II": {"multi", "real", "integer", "binary", "permutation", "label", "constrained"},
}
