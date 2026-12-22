"""
Standalone implementation of Evaluator and VoidEvaluator (EmoPyLab 2026).
"""

from __future__ import annotations

from typing import Any, Callable, List, Optional, Union, cast, overload
from typing_extensions import Literal
import numpy as np

from core.individual import Individual
from core.population import Population
from core.problem import Problem

__all__ = [
    "Evaluator",
    "VoidEvaluator",
]


class Evaluator:
    """Evaluates populations or individuals on given optimization problems."""

    def __init__(
        self,
        skip_already_evaluated: bool = True,
        evaluate_values_of: Optional[List[str]] = None,
        callback: Optional[Callable] = None,
    ) -> None:
        if evaluate_values_of is None:
            evaluate_values_of = ["F", "G", "H"]
        self.evaluate_values_of = evaluate_values_of
        self.skip_already_evaluated = skip_already_evaluated
        self.callback = callback
        self._n_eval_manual = 0
        self._problem: Any = None
        self._fe0 = 0

    @property
    def n_eval(self) -> int:
        """Function evaluations consumed on the bound problem (all callers, not only this evaluator)."""
        if self._problem is None:
            return self._n_eval_manual
        return int(self._problem.n_fe) - self._fe0

    @n_eval.setter
    def n_eval(self, value: int) -> None:
        if self._problem is None:
            self._n_eval_manual = int(value)
        else:
            self._fe0 = int(self._problem.n_fe) - int(value)

    def _bind(self, problem: Problem) -> None:
        if not hasattr(problem, "n_fe"):
            problem.n_fe = 0
        if self._problem is not problem:
            carry = self.n_eval
            self._problem = problem
            self._fe0 = int(problem.n_fe) - carry

    def eval(
        self,
        problem: Problem,
        pop: Union[Population, Individual],
        skip_already_evaluated: Optional[bool] = None,
        evaluate_values_of: Optional[List[str]] = None,
        count_evals: bool = True,
        **kwargs: Any,
    ) -> Union[Population, Individual]:
        if evaluate_values_of is None:
            evaluate_values_of = self.evaluate_values_of
        if skip_already_evaluated is None:
            skip_already_evaluated = self.skip_already_evaluated

        is_individual = isinstance(pop, Individual)

        if is_individual:
            population = Population.create(pop)
        else:
            population = pop

        if skip_already_evaluated:
            I = [
                i
                for i, ind in enumerate(population)
                if not all([e in ind.evaluated for e in evaluate_values_of])
            ]
        else:
            I = list(range(len(population)))

        self._bind(problem)
        fe_before = int(problem.n_fe)
        if len(I) > 0:
            self._eval(problem, cast(Population, population[np.asarray(I)]), evaluate_values_of, **kwargs)

        if not count_evals:
            # Evaluations requested as "free" (e.g. re-evaluation for reporting) are excluded from the budget.
            self._fe0 += int(problem.n_fe) - fe_before

        if self.callback:
            self.callback(population)

        if is_individual:
            return population[0]
        else:
            return population

    def _eval(
        self,
        problem: Problem,
        pop: Population,
        evaluate_values_of: List[str],
        **kwargs: Any,
    ) -> None:
        X = pop.get("X")
        out = problem.evaluate(
            X, return_values_of=evaluate_values_of, return_as_dictionary=True, **kwargs
        )

        for key, val in out.items():
            if val is not None:
                pop.set(key, val)

        pop.apply(lambda ind: ind.evaluated.update(out.keys()) if ind.evaluated is not None else None)


class VoidEvaluator(Evaluator):
    """Evaluator that assigns placeholder values without calling problem evaluation."""

    def __init__(self, value: float = np.inf, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.value = value

    @overload
    def eval(
        self,
        problem: Problem,
        pop: Population,
        skip_already_evaluated: Optional[bool] = None,
        evaluate_values_of: Optional[List[str]] = None,
        count_evals: bool = True,
        **kwargs: Any,
    ) -> Population: ...

    @overload
    def eval(
        self,
        problem: Problem,
        pop: Individual,
        skip_already_evaluated: Optional[bool] = None,
        evaluate_values_of: Optional[List[str]] = None,
        count_evals: bool = True,
        **kwargs: Any,
    ) -> Individual: ...

    def eval(
        self,
        problem: Problem,
        pop: Union[Population, Individual],
        skip_already_evaluated: Optional[bool] = None,
        evaluate_values_of: Optional[List[str]] = None,
        count_evals: bool = True,
        **kwargs: Any,
    ) -> Union[Population, Individual]:
        val = self.value
        if val is not None:
            population = Population.create(pop)
            for individual in population:
                if len(individual.evaluated) == 0:
                    individual.F = np.full(problem.n_obj, val)
                    individual.G = (
                        np.full(problem.n_ieq_constr, val)
                        if problem.n_ieq_constr > 0
                        else None
                    )
                    individual.H = (
                        np.full(problem.n_eq_constr, val)
                        if problem.n_eq_constr > 0
                        else None
                    )
                    individual.CV = np.array([-np.inf])
                    individual.FEAS = np.array([False])
        return pop
