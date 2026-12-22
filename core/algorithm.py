"""
Standalone implementation of Algorithm, LoopwiseAlgorithm, and MetaAlgorithm (EmoPyLab 2026).
"""

from __future__ import annotations

import copy
import time
from typing import Any, Optional, Protocol, Union, cast
import numpy as np

from core.callback import Callback
from core.evaluator import Evaluator
from core.problem import EvaluationBudgetExhausted, Problem
from core.population import Population
from core.result import Result, Meta
from core.termination import Termination

__all__ = [
    "Algorithm",
    "LoopwiseAlgorithm",
    "MetaAlgorithm",
    "default_termination",
]


class _TerminationLike(Protocol):
    force_termination: bool

    def has_terminated(self, algorithm: Any = None) -> bool: ...
    def update(self, algorithm: Any = None) -> float: ...
    def terminate(self) -> None: ...


class _SimpleDisplay:
    """Fallback display implementation."""

    def __init__(self, output=None, verbose: bool = False, progress: bool = False) -> None:
        self.output = output
        self.verbose = verbose
        self.progress = progress

    def __call__(self, algorithm: Any) -> None:
        pass

    def finalize(self) -> None:
        pass


def _default_filter_optimum(
    pop: Population, least_infeasible: bool = False
) -> Optional[Population]:
    """Local fallback filter_optimum without circular dependencies."""
    try:
        from util.optimum import filter_optimum
        return filter_optimum(pop, least_infeasible=least_infeasible)
    except Exception:
        if pop is None or len(pop) == 0:
            return None

        # Filter feasible
        feas = [ind for ind in pop if ind.feas]
        if len(feas) > 0:
            F: np.ndarray = np.asarray([ind.F for ind in feas])
            if F.shape[1] == 1:
                best_idx = int(np.argmin(F[:, 0]))
                return Population.create(feas[best_idx])
            else:
                # Pareto non-dominated
                try:
                    from util.nds.non_dominated_sorting import NonDominatedSorting
                    indices = np.asarray(
                        NonDominatedSorting().do(F, only_non_dominated_front=True)
                    ).reshape(-1)
                    return Population.create([feas[int(i)] for i in indices])
                except Exception:
                    return Population.create(feas)
        else:
            if least_infeasible:
                cvs = np.asarray([ind.cv if ind.cv is not None else 0.0 for ind in pop])
                best_idx = int(np.argmin(cvs))
                return Population.create(pop[best_idx])
            return None


def default_termination(problem: Problem) -> _TerminationLike:
    """Default termination criteria."""
    try:
        from core.termination import (
            DefaultMultiObjectiveTermination,
            DefaultSingleObjectiveTermination,
        )
        if problem.n_obj > 1:
            return DefaultMultiObjectiveTermination()
        else:
            return DefaultSingleObjectiveTermination()
    except Exception:
            class _FallbackTermination:
                def __init__(self, n_max_gen: int = 100) -> None:
                    self.n_max_gen = n_max_gen
                    self.perc = 0.0
                    self.force_termination = False

                def update(self, algorithm: Any = None) -> float:
                    if self.force_termination:
                        self.perc = 1.0
                    else:
                        n_gen = getattr(algorithm, "n_gen", 1) or 1
                        self.perc = min(1.0, float(n_gen) / float(self.n_max_gen))
                    return self.perc

                def has_terminated(self, algorithm: Any = None) -> bool:
                    return self.perc >= 1.0

                def terminate(self) -> None:
                    self.force_termination = True

            return _FallbackTermination()


def _resolve_termination(
    term: object | None, problem: Problem
) -> _TerminationLike | None:
    if term is None:
        return default_termination(problem)
    if isinstance(term, tuple) or isinstance(term, str) or isinstance(term, (int, np.integer)):
        try:
            from core.termination import get_termination
            return get_termination(term)
        except Exception:
            pass
    return cast(_TerminationLike, term)


class Algorithm:
    """Base class for population-based optimization algorithms in EmoPyLab."""

    def __init__(
        self,
        *args: Any,
        termination: Optional[Any] = None,
        output: Optional[Any] = None,
        display: Optional[Any] = None,
        callback: Optional[Any] = None,
        archive: Optional[Any] = None,
        return_least_infeasible: bool = False,
        save_history: bool = False,
        verbose: bool = False,
        seed: Optional[int] = None,
        evaluator: Optional[Any] = None,
        use_gpu: bool = False,
        array_backend: str = "auto",
        gpu_dtype: str = "float32",
        **kwargs: Any,
    ) -> None:
        super().__init__()

        # Hardware-backend configuration mirrors core/tensor/backend.py order.
        self.use_gpu_requested = bool(use_gpu)
        self.array_backend_requested = str(array_backend).strip().lower() or "auto"
        self.gpu_dtype = str(gpu_dtype).strip().lower() or "float32"
        try:
            from core.execution.backend_runtime import detect_mlx_runtime, detect_torch_runtime
            req = self.array_backend_requested
            if req == "auto":
                if detect_mlx_runtime().get("mlx_ok"):
                    req = "mlx"
                else:
                    info = detect_torch_runtime()
                    if info.get("cuda_ok") or info.get("mps_ok") or info.get("rocm_ok"):
                        req = "torch"
                    elif self.use_gpu_requested:
                        req = "cupy"
                    else:
                        req = "numpy"
            self.array_backend_effective = req
            if req == "mlx" and not detect_mlx_runtime().get("mlx_ok"):
                self.array_backend_effective = "numpy"
            elif req == "torch":
                info = detect_torch_runtime()
                if not (info.get("cuda_ok") or info.get("mps_ok") or info.get("rocm_ok")):
                    self.array_backend_effective = "cupy" if self.use_gpu_requested else "numpy"
        except Exception:
            self.array_backend_effective = "cupy" if self.use_gpu_requested else "numpy"
        if self.array_backend_effective == "cpu":
            self.array_backend_effective = "numpy"
        self.array_backend = self.array_backend_effective
        self.use_gpu = self.array_backend_effective in {"mlx", "torch", "cupy"}
        self.backend_state = {
            "requested_backend": self.array_backend_requested,
            "effective_backend": self.array_backend_effective,
            "use_gpu": self.use_gpu,
            "gpu_dtype": self.gpu_dtype,
        }

        # Evolutionary state
        self.problem: Problem | None = None
        self.termination: _TerminationLike | None = None
        self._termination_request = termination
        self.output = output
        self.display = display
        self.callback = callback if callback is not None else Callback()
        self.archive = archive
        self.return_least_infeasible = return_least_infeasible
        self.save_history = save_history
        self.verbose = verbose
        self.seed = seed
        self.random_state = None
        self.evaluator = evaluator if evaluator is not None else Evaluator()
        self.history: list[Algorithm] | None = []
        self.pop: Optional[Population] = None
        self.off: Optional[Population] = None
        self.opt: Optional[Population] = None
        self.n_iter: Optional[int] = None
        self.data: dict = {}
        self.is_initialized: bool = False
        self.start_time: Optional[float] = None

        for k, v in kwargs.items():
            setattr(self, k, v)

    def get_array_module(self) -> Any:
        if self.array_backend_effective == "mlx":
            try:
                import mlx.core as mx
                return mx
            except ImportError:
                pass
        try:
            from util import array_backend as _array_backend
            return _array_backend.xp
        except Exception:
            return np

    def setup(self, problem: Problem, verbose: bool = False, progress: bool = False, **kwargs: Any) -> Algorithm:
        self.problem = problem

        if self.output is not None:
            self.output = copy.deepcopy(self.output)

        for key, value in kwargs.items():
            if key == "termination":
                # ``setup(..., termination=...)`` overrides the constructor request and is resolved below.
                self._termination_request = value
                continue
            setattr(self, key, value)

        self.random_state = np.random.default_rng(self.seed)
        self.termination = _resolve_termination(self._termination_request, problem)

        if self.display is None:
            try:
                from util.display.multi import MultiObjectiveDisplay
                self.display = MultiObjectiveDisplay()
            except Exception:
                self.display = _SimpleDisplay(self.output, verbose=verbose, progress=progress)

        self._setup(problem, **kwargs)
        return self

    def run(self) -> Result:
        try:
            while self.has_next():
                self.next()
        except EvaluationBudgetExhausted:
            self._stop_at_budget()
        if getattr(self.problem, "fe_cap_hit", False) and (self.pop is None or len(self.pop) == 0):
            limit = getattr(self.termination, "n_max_evals", getattr(self.termination, "n_max_eval", None))
            self.result()  # disarms the budget of the problem
            raise ValueError(
                f"{type(self).__name__}: the budget of {limit} evaluations does not cover the initial sample of this "
                "algorithm on this problem. Use more evaluations or fewer decision variables."
            )
        return self.result()

    def has_next(self) -> bool:
        if self.termination is None:
            return False
        try:
            return not self.termination.has_terminated(self)
        except TypeError:
            return not self.termination.has_terminated()

    def finalize(self) -> Any:
        finalize = getattr(self.display, "finalize", None)
        if callable(finalize):
            finalize()
        return self._finalize()

    def next(self) -> None:
        infills = self.infill()
        if self._budget_exhausted_mid_generation:
            # The evaluation budget ran out inside this generation and the solver could not use the partial
            # offspring: stop here with the last complete population.
            self._stop_at_budget()
            return
        try:
            if infills is not None:
                problem = self.problem
                if problem is None:
                    raise ValueError("Please call `setup(problem)` before calling next().")
                self.evaluator.eval(problem, infills, algorithm=self)
                self.advance(infills=infills)
            else:
                self.advance()
        except EvaluationBudgetExhausted:
            self._stop_at_budget()
        except Exception:
            if not getattr(self.problem, "fe_cap_hit", False):
                raise
            self._stop_at_budget()

    # -- function-evaluation budget ------------------------------------------------------------------------------

    _budget_exhausted_mid_generation = False

    def _remaining_evaluations(self) -> Optional[int]:
        """Evaluations left under an evaluation-count termination, or ``None`` for any other criterion."""
        termination = getattr(self, "termination", None)
        if termination is None:
            return None
        max_evals = getattr(termination, "n_max_evals", getattr(termination, "n_max_eval", None))
        if max_evals is None:
            return None
        spent = getattr(self.evaluator, "n_eval", 0) if self.evaluator is not None else getattr(self, "n_evals", 0)
        return int(max_evals) - int(spent)

    def _arm_evaluation_cap(self) -> None:
        """Publish the budget on the problem (``problem.fe_cap``, in units of ``problem.n_fe``).

        Variation operators that evaluate their own offspring (``operators.utility_functions``) read it and never
        evaluate past it, so the budget is exact for them too, not only for solvers evaluated by the ``Evaluator``.
        """
        problem = self.problem
        if problem is None:
            return
        remaining = self._remaining_evaluations()
        try:
            setattr(problem, "fe_cap", None if remaining is None else int(getattr(problem, "n_fe", 0)) + max(0, remaining))
            problem.fe_cap_hit = False
        except Exception:  # noqa: BLE001  (problems with __slots__ simply keep the uncapped behaviour)
            pass

    def _stop_at_budget(self) -> None:
        self._budget_exhausted_mid_generation = True
        try:
            if self.problem is not None:
                setattr(self.problem, "fe_cap", None)  # disarm: reference fronts and reporting evaluations are not budgeted
        except Exception:  # noqa: BLE001
            pass
        if self.termination is not None:
            try:
                self.termination.terminate()
            except Exception:  # noqa: BLE001
                    setattr(self.termination, "force_termination", True)
        if self.opt is None:
            try:
                self._set_optimum()
            except Exception:  # noqa: BLE001
                pass
        try:
            self.finalize()
        except Exception:  # noqa: BLE001
            pass

    def _initialize(self) -> None:
        self.start_time = time.time()
        self.n_iter = 1
        self.pop = Population.empty()
        self.opt = None

    def infill(self) -> Optional[Population]:
        if self.problem is None:
            raise ValueError("Please call `setup(problem)` before calling next().")

        self._arm_evaluation_cap()
        try:
            if not self.is_initialized:
                self._initialize()
                infills = self._initialize_infill()
            else:
                infills = self._infill()
        except EvaluationBudgetExhausted:
            self._budget_exhausted_mid_generation = True
            return None
        except Exception:
            # A solver that cannot continue with the partial offspring left by the budget stops cleanly;
            # any other failure is a real error.
            if not getattr(self.problem, "fe_cap_hit", False):
                raise
            self._budget_exhausted_mid_generation = True
            return None

        if infills is not None and len(infills) > 0:
            # Offspring still to be evaluated by the Evaluator: keep only what the budget allows.
            remaining = self._remaining_evaluations()
            if remaining is not None:
                pending = sum(1 for ind in infills if "F" not in (getattr(ind, "evaluated", None) or ()))
                if 0 < remaining < pending:
                    infills = cast(Population, infills[:remaining])
        return infills

    def advance(self, infills: Optional[Population] = None, **kwargs: Any) -> Any:
        self.off = infills
        self._opt_source = None

        if not self.is_initialized:
            self.n_iter = 1
            self.pop = infills
            self._initialize_advance(infills=infills, **kwargs)
            self.is_initialized = True
            self._post_advance()
        else:
            val = self._advance(infills=infills, **kwargs)
            if val is None or val:
                self._post_advance()

        is_term = False
        if self.termination is not None:
            try:
                is_term = self.termination.has_terminated(self)
            except TypeError:
                is_term = self.termination.has_terminated()
        if is_term:
            self.finalize()
            ret = self.result()
        else:
            ret = self.opt

        if self.archive is not None and infills is not None:
            if hasattr(self.archive, "add"):
                self.archive = self.archive.add(infills)

        return ret

    def result(self) -> Result:
        try:
            if self.problem is not None and getattr(self.problem, "fe_cap", None) is not None:
                setattr(self.problem, "fe_cap", None)  # the run is over: later evaluations of the problem are not budgeted
        except Exception:  # noqa: BLE001
            pass
        res = Result()
        res.start_time = self.start_time
        res.end_time = time.time()
        res.exec_time = (
            (res.end_time - res.start_time)
            if (res.start_time is not None and res.end_time is not None)
            else None
        )

        res.pop = self.pop
        res.archive = self.archive
        res.data = self.data
        res.algorithm = self

        opt: Population | np.ndarray | None = self.opt
        if opt is None or len(opt) == 0:
            if self.pop is not None and len(self.pop) > 0:
                opt = _default_filter_optimum(self.pop, least_infeasible=True)
            else:
                opt = None
        elif isinstance(opt, Population):
            feas = opt.get("FEAS")
            if any(x is not None for x in feas):
                has_feasible = any(bool(x) for x in feas if x is not None)
                if not has_feasible:
                    if self.return_least_infeasible:
                        opt = _default_filter_optimum(opt, least_infeasible=True)
                    else:
                        opt = None
        res.opt = opt

        if opt is None:
            X, F, CV, G, H = None, None, None, None, None
        elif isinstance(opt, Population):
            X, F, CV, G, H = cast(
                tuple[
                    np.ndarray | None,
                    np.ndarray | None,
                    np.ndarray | None,
                    np.ndarray | None,
                    np.ndarray | None,
                ],
                opt.get("X", "F", "CV", "G", "H"),
            )
            if self.problem is not None and getattr(self.problem, "n_obj", 1) == 1 and X is not None and F is not None and len(X) == 1 and len(F) == 1:
                X, F, CV, G, H = X[0], F[0], (CV[0] if CV is not None else None), (G[0] if G is not None else None), (H[0] if H is not None else None)
        elif isinstance(opt, np.ndarray):
            F = opt
            X, CV, G, H = None, None, None, None

        res.X, res.F, res.CV, res.G, res.H = X, F, CV, G, H
        res.problem = self.problem
        res.history = cast(list[object], self.history) if self.history is not None else []
        return res

    def ask(self) -> Optional[Population]:
        return self.infill()

    def tell(self, *args: Any, **kwargs: Any) -> Any:
        return self.advance(*args, **kwargs)

    # Population the optimum was last filtered from during the current ``advance`` (None: not filtered yet).
    _opt_source: Any = None

    def _set_optimum(self) -> None:
        if self.pop is not None:
            self.opt = _default_filter_optimum(self.pop, least_infeasible=True)
        else:
            self.opt = None
        self._opt_source = self.pop

    def _post_advance(self) -> None:
        # Most solvers refresh the optimum as the last step of ``_advance``. Filtering the same population a second
        # time here costs a full non-dominated pass per generation, so it is done only when that has not happened.
        if self._opt_source is None or self._opt_source is not self.pop:
            self._set_optimum()
        self._opt_source = None

        if self.termination is not None:
            self.termination.update(self)

        if self.display is not None and callable(self.display):
            self.display(self)

        if self.save_history:
            history = self.history
            _callback, _display = self.callback, self.display
            self.history, self.callback, self.display = None, None, None
            obj = copy.deepcopy(self)
            self.history, self.callback, self.display = history, _callback, _display
            if history is not None:
                history.append(obj)

        if self.callback is not None:
            self.callback(self)

        if self.n_iter is not None:
            self.n_iter += 1

    # =========================================================================
    # Methods to be overwritten by subclasses
    # =========================================================================

    def _setup(self, problem: Any, **kwargs: Any) -> None:
        pass

    def _initialize_infill(self) -> Optional[Population]:
        pass

    def _initialize_advance(self, infills: Optional[Population] = None, **kwargs: Any) -> None:
        pass

    def _infill(self) -> Optional[Population]:
        pass

    def _advance(self, infills: Optional[Population] = None, **kwargs: Any) -> Any:
        pass

    def _finalize(self) -> Any:
        pass

    # =========================================================================
    # Properties
    # =========================================================================

    @property
    def n_gen(self) -> int:
        return self.n_iter if self.n_iter is not None else 0

    @n_gen.setter
    def n_gen(self, value: Optional[int]) -> None:
        self.n_iter = value

    @property
    def n_evals(self) -> int:
        return getattr(self.evaluator, "n_eval", 0) if self.evaluator is not None else 0


class LoopwiseAlgorithm(Algorithm):
    """Algorithm executing generation generator pattern."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.generator = None
        self.state = None

    def _next(self) -> Any:
        pass

    def _infill(self) -> Any:
        if self.state is None:
            self._advance()
        return self.state

    def _advance(self, infills: Optional[Population] = None, **kwargs: Any) -> bool:
        if self.generator is None:
            self.generator = self._next()
        try:
            self.state = self.generator.send(infills)
        except StopIteration:
            self.generator = None
            self.state = None
            return True

        return False


class MetaAlgorithm(Meta):
    """Transparent proxy algorithm wrapper."""

    def __init__(self, algorithm: Any, copy_obj: bool = True, **kwargs: Any) -> None:
        if isinstance(algorithm, Meta):
            copy_obj = False
        super().__init__(algorithm, copy_obj=copy_obj)
        for key, value in kwargs.items():
            setattr(self, key, value)
