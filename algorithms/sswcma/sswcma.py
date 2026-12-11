# emopylab 2026
"""SSWCMA: Stochastic Steepest Weights trajectory with a CMA mutation operator (CEC 2012 port).

Reference
---------
T. Santos, R. H. C. Takahashi and G. J. P. Moreira. A CMA Stochastic Differential Equation Approach
for Many-Objective Optimization (CEC 2012 submission; venue and year from the paper's folder, not its text).
SSW: Schaffler, Schultz and Weinzierl, JOTA 114(1), 2002.  CMA: Hansen 2006 (tutorial); MO-CMA: Igel,
Hansen and Roth, Evol. Comput. 15(1), 2007.

Mapping paper -> code
---------------------
* SDE step (Algorithm 2, inner loop): ``SSW._adaptive_infill`` -- one full step against two half steps,
  accepted when ``||x1 - x2|| < delta``, otherwise ``sigma <- sigma / 2``.  Inherited, not re-implemented.
* ``opmut`` (Algorithm 1): ``SSWCMA._opmut`` -- ``lambda`` children ``N(x, sigma2^2 C)``, order
  ``<_{c,A}`` = Pareto rank then crowding distance, improving children go to the archive ``P``.
* ``x_mean`` (eq. 5) and ``x_step`` (eq. 6) are formed from the non-dominated set of ``A`` using the CMA
  step size ``sigma2`` *before* its update, so ``x_mean = sum_i w_i x_i`` exactly as the paper's eq. (5).
  The SDE then continues from ``x_mean`` when ``continue_from="mean"``.
* ``x_mean`` (eq. 5), ``x_step`` (eq. 6), ``p_c`` (eq. 7), ``C`` (eq. 8), ``p_sigma`` (eq. 9) and
  ``sigma2`` (eq. 10): ``cma_update``.  Equation numbers are those of the paper's own labels (``.aux``).
* Trigger: ``opmut`` runs on SDE points with ``||q(x)||^2 < 1e-2`` (Sec. IV, definition of ``x_ssw``).

Every point where the paper is silent or inconsistent is an explicit parameter, documented in
``docs/adr/ADR-0001-sswcma-paper-port.md``.  The defaults reproduce the paper.

Evaluation budget
-----------------
Every evaluation goes through the framework ``Evaluator`` / problem counter: Jacobian (finite
differences, ``n + 1`` per point), the accepted SDE point and the ``lambda`` children of ``opmut``.

Unconstrained, box-bounded, real-coded problems only (the SDE needs gradients of the objectives).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np

from algorithms.ssw.ssw import SSW
from core.population import Population
from operators.survival.rank_and_crowding.metrics import calc_crowding_distance
from util.nds.non_dominated_sorting import NonDominatedSorting
from util.optimum import filter_optimum

ALGORITHM_FLAGS = {"SSWCMA": {"multi", "many", "real"}}
OBJECTIVE_SCOPE = "many"

_CMA_PARAMS = ("paper", "tutorial")
_CMU_SCALING = ("sigma_sq", "sigma")
_CONTINUE_FROM = ("mean", "sde")
_MIN_SIGMA2 = 1e-12
_MAX_SIGMA2 = 1e6


# ---------------------------------------------------------------------------------------------------------
# Pure building blocks (unit-testable without a problem)
# ---------------------------------------------------------------------------------------------------------

def rank_order(F: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Total order ``<_{c,A}``: Pareto front first, crowding distance (larger is better) second.

    Returns ``(order, fitness, front_no)``: ``order`` lists indices best first, ``fitness[i]`` is the
    position of ``i`` in that order (smaller is better) and ``front_no[i]`` its front (0 = non-dominated).
    Ties are broken by index (stable), so the order is deterministic.
    """
    F = np.asarray(F, dtype=float)
    n = len(F)
    front_no = np.zeros(n, dtype=int)
    crowd = np.zeros(n, dtype=float)
    for r, front in enumerate(NonDominatedSorting().do(F)):
        front = np.asarray(front, dtype=int)
        front_no[front] = r
        if len(front) > 1:
            with np.errstate(invalid="ignore", divide="ignore"):
                crowd[front] = calc_crowding_distance(F[front])
    order = np.lexsort((-crowd, front_no))
    fitness = np.empty(n, dtype=int)
    fitness[order] = np.arange(n)
    return order, fitness, front_no


def recombination_weights(mu: int) -> np.ndarray:
    """``w_1 >= ... >= w_mu > 0``, ``sum w = 1`` (log weights of Hansen's tutorial; the paper fixes only the shape)."""
    mu = int(mu)
    if mu < 1:
        raise ValueError("mu must be positive")
    w = math.log(mu + 0.5) - np.log(np.arange(1, mu + 1, dtype=float))
    return w / w.sum()


def expected_norm(n: int) -> float:
    """``E||N(0, I_n)|| = sqrt(2) Gamma((n+1)/2) / Gamma(n/2)`` (stable through log-gamma)."""
    return math.sqrt(2.0) * math.exp(math.lgamma((n + 1) / 2.0) - math.lgamma(n / 2.0))


def cma_constants(n: int, mu_eff: float, mode: str = "paper") -> dict[str, float]:
    """Learning rates.

    ``paper``: ``c1 = 2/n^2``, ``c_mu = min(mu_eff/n^2, 1 - c1)``, ``d_sigma = 1`` (Sec. IV-C/D); the paper does
    not give ``c_c`` and ``c_sigma``, which come from Hansen's tutorial.  ``tutorial``: all from the tutorial.
    """
    if mode not in _CMA_PARAMS:
        raise ValueError(f"cma_params must be one of {_CMA_PARAMS}")
    n = float(n)
    cc = (4.0 + mu_eff / n) / (n + 4.0 + 2.0 * mu_eff / n)
    cs = (mu_eff + 2.0) / (n + mu_eff + 5.0)
    if mode == "paper":
        c1 = min(2.0 / n ** 2, 1.0)
        cmu = max(0.0, min(mu_eff / n ** 2, 1.0 - c1))
        ds = 1.0
    else:
        c1 = 2.0 / ((n + 1.3) ** 2 + mu_eff)
        cmu = max(0.0, min(1.0 - c1, 2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((n + 2.0) ** 2 + mu_eff)))
        ds = 1.0 + 2.0 * max(0.0, math.sqrt((mu_eff - 1.0) / (n + 1.0)) - 1.0) + cs
    return {"cc": cc, "cs": cs, "c1": c1, "cmu": cmu, "ds": ds}


@dataclass
class CMAState:
    """Strategy state ``E = (x, sigma2, p_sigma2, p_c)`` plus the covariance ``C`` of one trajectory."""

    n: int
    sigma2: float
    p_sigma: np.ndarray = field(default=None)  # type: ignore[assignment]
    p_c: np.ndarray = field(default=None)  # type: ignore[assignment]
    C: np.ndarray = field(default=None)  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.p_sigma is None:
            self.p_sigma = np.zeros(self.n)
        if self.p_c is None:
            self.p_c = np.zeros(self.n)
        if self.C is None:
            self.C = np.eye(self.n)

    def eig(self) -> tuple[np.ndarray, np.ndarray]:
        """``C = B diag(D^2) B^T`` with eigenvalues floored for numerical safety; returns ``(B, D)``."""
        vals, B = np.linalg.eigh(0.5 * (self.C + self.C.T))
        return B, np.sqrt(np.maximum(vals, 1e-16))


def cma_update(
    state: CMAState,
    Y: np.ndarray,
    w: np.ndarray,
    *,
    cma_params: str = "paper",
    cmu_scaling: str = "sigma_sq",
) -> np.ndarray:
    """Update ``p_sigma``, ``p_c``, ``C`` and ``sigma2`` in place; return ``x_step``.

    ``Y`` holds ``(x_i - x) / sigma2`` for the ``mu`` non-dominated points, ``w`` their weights, so that
    ``x_step = (x_mean - x) / sigma2 = w @ Y``.  The order follows the paper: ``p_sigma`` uses the *old* ``C``,
    ``C`` the *new* ``p_c``, ``sigma2`` the *new* ``p_sigma``.
    """
    if cmu_scaling not in _CMU_SCALING:
        raise ValueError(f"cmu_scaling must be one of {_CMU_SCALING}")
    Y = np.atleast_2d(np.asarray(Y, dtype=float))
    w = np.asarray(w, dtype=float)
    n = state.n
    mu_eff = 1.0 / float(np.sum(w ** 2))
    k = cma_constants(n, mu_eff, cma_params)

    x_step = w @ Y
    B, D = state.eig()
    c_inv_sqrt_step = B @ ((B.T @ x_step) / D)                      # C^{-1/2} x_step = B D^{-1} B^T x_step

    state.p_c = (1.0 - k["cc"]) * state.p_c + math.sqrt(k["cc"] * (2.0 - k["cc"]) * mu_eff) * x_step
    state.p_sigma = ((1.0 - k["cs"]) * state.p_sigma
                     + math.sqrt(k["cs"] * (2.0 - k["cs"]) * mu_eff) * c_inv_sqrt_step)

    cmu_matrix = (Y.T * w) @ Y                                      # sum_i w_i y_i y_i^T
    if cmu_scaling == "sigma":
        # Literal eq. (8): (c_mu / sigma) * sum_i w_i (x_i - x)(x_i - x)^T = c_mu * sigma * sum_i w_i y_i y_i^T.
        cmu_matrix = state.sigma2 * cmu_matrix
    C = (1.0 - k["c1"] - k["cmu"]) * state.C + k["c1"] * np.outer(state.p_c, state.p_c) + k["cmu"] * cmu_matrix
    C = 0.5 * (C + C.T)
    state.C = C if np.all(np.isfinite(C)) else np.eye(n)

    ratio = float(np.linalg.norm(state.p_sigma)) / expected_norm(n)
    sigma2 = state.sigma2 * math.exp((k["cs"] / k["ds"]) * (ratio - 1.0))
    state.sigma2 = float(min(max(sigma2, _MIN_SIGMA2), _MAX_SIGMA2))
    return x_step


# ---------------------------------------------------------------------------------------------------------
# Algorithm
# ---------------------------------------------------------------------------------------------------------

class SSWCMA(SSW):
    """SSW trajectories whose points near the Pareto set are refined and re-centred by a CMA mutation.

    Parameters
    ----------
    n_points
        Independent trajectories; each has its own ``C``, ``sigma2``, ``p_c`` and ``p_sigma``.  The paper
        follows a single trajectory.
    pop_size
        Size of the external non-dominated archive ``P`` (crowding truncation).
    step_size, epsilon, delta
        ``sigma``, ``epsilon`` and ``delta`` of Algorithm 2 (the paper uses ``sigma = epsilon = 0.1``;
        ``delta`` is not stated).
    sigma2
        Initial CMA step size (the paper does not state it).
    lam
        Offspring per ``opmut`` call; ``None`` -> ``4 + floor(3 ln n)`` (Hansen's default).
    opmut_q2_tol
        ``opmut`` runs when ``||q(x)||^2 < opmut_q2_tol`` (paper: ``1e-2``); ``0`` disables it, which
        reduces the algorithm to SSW with ungated diffusion; ``inf`` runs it at every SDE point.
    continue_from
        ``"mean"``: the SDE continues from ``x_mean`` (text of Sec. IV); ``"sde"``: from the accepted SDE
        point, as the literal pseudocode line ``x_j <- x_{j+1}^2`` does.
    cma_params, cmu_scaling
        See ``cma_constants`` and ``cma_update``.
    """

    ALGO_FLAGS: ClassVar[set[str]] = {"multi", "many", "real"}
    OBJECTIVE_SCOPE = "many"

    def __init__(
        self,
        n_points: int = 1,
        pop_size: int | None = None,
        step_size: float = 0.1,
        epsilon: float = 0.1,
        delta: float = 0.01,
        sigma2: float = 0.1,
        lam: int | None = None,
        opmut_q2_tol: float = 1e-2,
        continue_from: str = "mean",
        cma_params: str = "paper",
        cmu_scaling: str = "sigma_sq",
        **kwargs: Any,
    ) -> None:
        for key in ("adaptive_step", "gated_diffusion"):
            kwargs.pop(key, None)       # the paper's SDE is adaptive and its noise is not gated
        super().__init__(
            n_points=n_points,
            pop_size=pop_size,
            step_size=step_size,
            epsilon=epsilon,
            delta=delta,
            adaptive_step=True,
            gated_diffusion=False,
            **kwargs,
        )
        if float(sigma2) <= 0.0:
            raise ValueError("sigma2 must be positive")
        if lam is not None and int(lam) < 2:
            raise ValueError("lam must be at least 2")
        if float(opmut_q2_tol) < 0.0:
            raise ValueError("opmut_q2_tol must be non-negative")
        if continue_from not in _CONTINUE_FROM:
            raise ValueError(f"continue_from must be one of {_CONTINUE_FROM}")
        if cma_params not in _CMA_PARAMS:
            raise ValueError(f"cma_params must be one of {_CMA_PARAMS}")
        if cmu_scaling not in _CMU_SCALING:
            raise ValueError(f"cmu_scaling must be one of {_CMU_SCALING}")
        self.sigma2_init = float(sigma2)
        self.lam = None if lam is None else int(lam)
        self.opmut_q2_tol = float(opmut_q2_tol)
        self.continue_from = continue_from
        self.cma_params = cma_params
        self.cmu_scaling = cmu_scaling
        self._cma: list[CMAState] = []
        self._jac_hint: tuple[np.ndarray, np.ndarray] | None = None
        self.sswcma_stats = {"sde_steps": 0, "opmut_calls": 0, "children": 0, "improving": 0}

    # -- setup ------------------------------------------------------------------------------------------
    def _setup(self, problem, **kwargs):
        super()._setup(problem, **kwargs)
        if self.lam is None:
            self.lam = 4 + int(3 * math.log(max(int(problem.n_var), 2)))

    def _initialize_advance(self, infills=None, **kwargs):
        super()._initialize_advance(infills=infills, **kwargs)
        n = int(self.problem.n_var)
        self._cma = [CMAState(n=n, sigma2=self.sigma2_init) for _ in range(len(infills))]

    # -- Jacobian reuse: the one computed at the accepted point for the trigger serves the next SDE step ----
    def _compute_jacobian(self, X: np.ndarray) -> np.ndarray:
        hint, self._jac_hint = self._jac_hint, None
        if hint is not None and hint[0].shape == X.shape and np.array_equal(hint[0], X):
            return hint[1]
        return super()._compute_jacobian(X)

    # -- budget -----------------------------------------------------------------------------------------
    def _generation_fits_budget(self, population_size: int) -> bool:
        """Worst case of one iteration: SDE trials, trigger Jacobian and ``lambda`` children per point."""
        remaining = self._remaining_evaluations()
        if remaining is None:
            return True
        N = int(population_size)
        n = int(self.problem.n_var)
        jac = (n + 1) if self._resolve_jacobian_mode() == "finite_difference" else 0
        sde = N * (1 + jac * (2 + self.max_halvings))
        opmut = N * (jac + int(self.lam)) if self.opmut_q2_tol > 0.0 else 0
        return sde + opmut <= int(remaining)

    # -- opmut ------------------------------------------------------------------------------------------
    def _repair(self, X: np.ndarray) -> np.ndarray:
        if self.problem.has_bounds():
            return np.clip(X, self.problem.xl, self.problem.xu)
        return X

    def _opmut(self, t: int, x: np.ndarray, fx: np.ndarray) -> tuple[np.ndarray, Population | None]:
        """Algorithm 1 for trajectory ``t``: returns ``x_mean`` and the improving children (set ``P``)."""
        state = self._cma[t]
        n = int(self.problem.n_var)
        B, D = state.eig()
        z = self.random_state.standard_normal((self.lam, n))
        children = self._repair(x + state.sigma2 * ((z * D) @ B.T))          # x_i ~ N(x, sigma2^2 C)

        child_pop = Population.new("X", children)
        self.evaluator.eval(self.problem, child_pop)
        Fc = np.asarray(child_pop.get("F"), dtype=float)

        A_X = np.vstack([x[None, :], children])                               # A <- {x} U children
        A_F = np.vstack([np.asarray(fx, dtype=float)[None, :], Fc])
        _, fitness, front_no = rank_order(A_F)

        better = np.flatnonzero(fitness[1:] < fitness[0]) + 1                 # x_i <_{c,A} x  ->  P
        improving = child_pop[better - 1] if len(better) else None

        nd = np.flatnonzero(front_no == 0)                                    # A-hat
        nd = nd[np.argsort(fitness[nd], kind="mergesort")]
        w = recombination_weights(len(nd))
        Y = (A_X[nd] - x[None, :]) / state.sigma2
        sigma2_pre = state.sigma2                                          # eq. (6) uses the pre-update step size
        x_step = cma_update(state, Y, w, cma_params=self.cma_params, cmu_scaling=self.cmu_scaling)
        x_mean = self._repair((x + sigma2_pre * x_step)[None, :])[0]       # eq. (5): x_mean = sum_i w_i x_i

        self.sswcma_stats["opmut_calls"] += 1
        self.sswcma_stats["children"] += len(children)
        self.sswcma_stats["improving"] += len(better)
        return x_mean, improving

    # -- iteration --------------------------------------------------------------------------------------
    def _advance(self, infills=None, **kwargs):
        """Accepted SDE points are now evaluated: trigger ``opmut``, update the archive, choose the next start."""
        if infills is None:
            return
        X = np.asarray(infills.get("X"), dtype=float)
        F = np.asarray(infills.get("F"), dtype=float)
        n_t = len(X)
        self.sswcma_stats["sde_steps"] += int(n_t)

        next_x = X.copy()
        additions: list[Population] = [infills]
        if self.opmut_q2_tol > 0.0:
            J = SSW._compute_jacobian(self, X)
            self._jac_hint = (X.copy(), J)
            q2 = np.sum(self._descent_batch(J) ** 2, axis=1)
            for t in np.flatnonzero(q2 < self.opmut_q2_tol):
                x_mean, improving = self._opmut(int(t), X[t], F[t])
                if improving is not None and len(improving) > 0:
                    additions.append(improving)
                if self.continue_from == "mean":
                    next_x[t] = x_mean

        current = np.asarray(self.current_x, dtype=float).copy()
        current[:n_t] = next_x
        self.current_x = current

        candidates = self.ssw_archive
        for part in additions:
            candidates = part if candidates is None else Population.merge(candidates, part)
        self.ssw_archive = self._truncate_archive(filter_optimum(candidates, least_infeasible=True))
        self.opt = self.ssw_archive
        self.pop = self.ssw_archive


ALGORITHMS = {"SSWCMA": SSWCMA}
