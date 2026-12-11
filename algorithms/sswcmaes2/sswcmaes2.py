"""SSWCMAES2: reference-vector gradient-assisted active CMA-ES prototype.

Per-reference CMA sampling is learned from each niche's own evaluated offspring (including losers), while
RVEA/APD separately controls global environmental survival. A bounded finite-difference common-descent
refinement is applied to selected survivors.
"""
from __future__ import annotations

import math
from typing import Any, ClassVar

import numpy as np

from algorithms.rvea.rvea import RVEASurvival, _cosine_similarity_matrix
from algorithms.ssw.ssw import _compute_q_batch
from core.algorithm import Algorithm
from core.population import Population
from util.optimum import filter_optimum
from util.ref_dirs import get_reference_directions

ALGORITHM_FLAGS = {"SSWCMAES2": {"multi", "many", "real"}}
OBJECTIVE_SCOPE = "many"
_EPS = 1e-30
_MIN_SIGMA = 1e-12
_MAX_SIGMA = 1e6


def _expected_norm(n: int) -> float:
    return math.sqrt(2.0) * math.exp(math.lgamma((n + 1) / 2.0) - math.lgamma(n / 2.0))


class _Niche:
    """One active CMA-ES state associated with one reference direction."""

    def __init__(self, n: int, mean: np.ndarray, sigma: float) -> None:
        self.n = int(n)
        self.mean = np.asarray(mean, dtype=float).copy()
        self.sigma0 = float(sigma)
        self.sigma = float(sigma)
        self.C = np.eye(self.n)
        self.p_c = np.zeros(self.n)
        self.p_sigma = np.zeros(self.n)
        self.B = np.eye(self.n)
        self.D = np.ones(self.n)
        self.updates = 0

    def _cache_eig(self) -> tuple[np.ndarray, np.ndarray]:
        vals, vecs = np.linalg.eigh(0.5 * (self.C + self.C.T))
        if not np.all(np.isfinite(vals)) or not np.all(np.isfinite(vecs)) or np.any(vals <= 0.0):
            raise np.linalg.LinAlgError("covariance eigendecomposition is not positive definite")
        self.B = vecs
        self.D = np.sqrt(vals)
        return self.B, self.D

    def sample(self, lam: int, rng: np.random.Generator) -> np.ndarray:
        z = rng.standard_normal((int(lam), self.n))
        return self.mean[None, :] + self.sigma * ((z * self.D) @ self.B.T)

    def _reset(self, new_mean: np.ndarray) -> None:
        self.mean = np.asarray(new_mean, dtype=float).copy()
        self.C = np.eye(self.n)
        self.B = np.eye(self.n)
        self.D = np.ones(self.n)
        self.p_c.fill(0.0)
        self.p_sigma.fill(0.0)
        self.sigma = self.sigma0
        self.updates = 0

    def update(self, candidates: np.ndarray, fitness: np.ndarray) -> bool:
        """Active rank-mu CMA update; inputs are one complete, origin-tagged niche batch."""
        X = np.asarray(candidates, dtype=float)
        fit = np.asarray(fitness, dtype=float).reshape(-1)
        lam = len(X)
        if X.shape != (lam, self.n) or fit.size != lam or lam < 4:
            raise ValueError("CMA update requires at least four aligned candidates and fitness values")
        if not np.all(np.isfinite(X)) or not np.all(np.isfinite(fit)):
            raise ValueError("CMA update received non-finite candidates or fitness")

        order = np.argsort(fit, kind="stable")
        Xs = X[order]
        raw = math.log((lam + 1.0) / 2.0) - np.log(np.arange(1, lam + 1, dtype=float))
        mu = lam // 2
        raw_pos = np.maximum(raw[:mu], 0.0)
        if not np.any(raw_pos > 0.0):
            raw_pos = np.ones(mu, dtype=float)
        w_pos = raw_pos / raw_pos.sum()
        mu_eff = 1.0 / float(np.sum(w_pos ** 2))
        n = float(self.n)
        cc = (4.0 + mu_eff / n) / (n + 4.0 + 2.0 * mu_eff / n)
        cs = (mu_eff + 2.0) / (n + mu_eff + 5.0)
        c1 = 2.0 / ((n + 1.3) ** 2 + mu_eff)
        cmu = max(0.0, min(1.0 - c1, 2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((n + 2.0) ** 2 + mu_eff)))
        ds = 1.0 + 2.0 * max(0.0, math.sqrt(max(0.0, (mu_eff - 1.0) / (n + 1.0))) - 1.0) + cs

        old_mean = self.mean.copy()
        old_sigma = max(float(self.sigma), _MIN_SIGMA)
        old_C = self.C.copy()
        old_B, old_D = self.B.copy(), self.D.copy()
        Y = (Xs - old_mean[None, :]) / old_sigma
        y_w = w_pos @ Y[:mu]
        new_mean = old_mean + old_sigma * y_w
        c_inv_sqrt_y = old_B @ ((old_B.T @ y_w) / np.maximum(old_D, 1e-15))
        self.p_sigma = (1.0 - cs) * self.p_sigma + math.sqrt(cs * (2.0 - cs) * mu_eff) * c_inv_sqrt_y
        en = _expected_norm(self.n)
        ps_norm = float(np.linalg.norm(self.p_sigma))
        denom = math.sqrt(max(1.0 - (1.0 - cs) ** (2 * (self.updates + 1)), 1e-16))
        h_sig = float(ps_norm / denom < (1.4 + 2.0 / (n + 1.0)) * en)
        self.p_c = (1.0 - cc) * self.p_c + h_sig * math.sqrt(cc * (2.0 - cc) * mu_eff) * y_w
        delta_h = (1.0 - h_sig) * cc * (2.0 - cc)

        # Active negative weights are assigned only to the worst half of this niche's own lambda sample.
        w = np.zeros(lam, dtype=float)
        w[:mu] = w_pos
        neg_raw = np.maximum(-raw[mu:], 0.0)
        neg_sum = float(neg_raw.sum())
        if neg_sum > 0.0 and cmu > 0.0:
            mu_eff_neg = neg_sum ** 2 / max(float(np.sum(neg_raw ** 2)), _EPS)
            neg_mass = min(1.0 + c1 / cmu,
                           1.0 + 2.0 * mu_eff_neg / (mu_eff + 2.0),
                           max(0.0, (1.0 - c1 - cmu) / max(n * cmu, _EPS)))
            w[mu:] = -neg_mass * neg_raw / neg_sum
        retained = float(np.sum(w))
        # Rescale negative rank-mu terms using the old Mahalanobis geometry for positive-definiteness control.
        w_adjusted = w.copy()
        for i in range(mu, lam):
            if w[i] < 0.0:
                z = (old_B.T @ Y[i]) / np.maximum(old_D, 1e-15)
                mahal2 = float(z @ z)
                w_adjusted[i] *= n / max(mahal2, _EPS)
        rank_mu = (Y.T * w_adjusted) @ Y
        C_new = ((1.0 + c1 * delta_h - c1 - cmu * retained) * old_C
                 + c1 * np.outer(self.p_c, self.p_c) + cmu * rank_mu)
        C_new = 0.5 * (C_new + C_new.T)
        sigma_new = math.exp(float(np.clip(math.log(old_sigma) + (cs / ds) * (ps_norm / en - 1.0),
                                           math.log(_MIN_SIGMA), math.log(_MAX_SIGMA))))
        self.mean = new_mean
        self.sigma = sigma_new
        self.C = C_new

        # Recompute the spectral cache only after a full niche update; reject ill-conditioned covariances.
        try:
            self._cache_eig()
            condition = float((self.D[-1] / self.D[0]) ** 2)
            if not np.all(np.isfinite(C_new)) or not math.isfinite(condition) or condition > 1e14:
                raise np.linalg.LinAlgError("invalid or ill-conditioned covariance")
        except np.linalg.LinAlgError:
            self._reset(new_mean)
            return True
        self.updates += 1
        return False


class SSWCMAES2(Algorithm):
    """Reference-vector gradient-assisted active CMA-ES prototype."""

    ALGO_FLAGS: ClassVar[set[str]] = {"multi", "many", "real"}
    OBJECTIVE_SCOPE = "many"

    def __init__(self, ref_dirs: np.ndarray | None = None, pop_size: int | None = None,
                 n_obj: int | None = None, sigma0: float = 0.1, alpha: float = 2.0,
                 lam_per_niche: int | None = None, eta0: float = 1.0, grad_batch: int = 8,
                 max_backtracks: int = 3, fr: float = 0.1, fd_step: float = 1e-6, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.ref_dirs = None if ref_dirs is None else np.asarray(ref_dirs, dtype=float)
        self.pop_size = pop_size
        self._n_obj_hint = n_obj
        if float(sigma0) <= 0.0:
            raise ValueError("sigma0 must be positive")
        if isinstance(lam_per_niche, (bool, np.bool_)) or (lam_per_niche is not None and
                (not isinstance(lam_per_niche, (int, np.integer)) or int(lam_per_niche) < 4)):
            raise ValueError("lam_per_niche must be an integer >= 4")
        if int(max_backtracks) < 0:
            raise ValueError("max_backtracks must be non-negative")
        if not (0.0 < float(fr) <= 1.0):
            raise ValueError("fr must be in (0, 1]")
        self.sigma0 = float(sigma0)
        self.alpha = float(alpha)
        self.lam_per_niche = 4 if lam_per_niche is None else int(lam_per_niche)
        self.eta0 = float(eta0)
        self.grad_batch = max(0, int(grad_batch))
        self.max_backtracks = int(max_backtracks)
        self.fr = float(fr)
        self.fd_step = float(fd_step)
        self.niches: list[_Niche] = []
        self.z_min: np.ndarray | None = None
        self.z_max: np.ndarray | None = None
        self._ref0: np.ndarray | None = None
        self._max_iter_estimate = 250
        self._last_ref_bucket = 0
        self._infill_cursor = 0
        self.stats = {"generations": 0, "grad_steps": 0, "backtracks": 0,
                      "cma_updates": 0, "cma_resets": 0, "cma_offspring_evals": 0,
                      "clipped_offspring": 0, "gradient_evals": 0}

    def _setup(self, problem, **kwargs):
        super()._setup(problem, **kwargs)
        n_obj = int(getattr(problem, "n_obj", self._n_obj_hint or 3))
        if self.ref_dirs is None:
            target = int(self.pop_size if self.pop_size is not None else 100)
            self.ref_dirs = get_reference_directions("das-dennis" if n_obj == 2 else "mud",
                                                     n_obj=n_obj, n_points=target)
        self.ref_dirs = np.asarray(self.ref_dirs, dtype=float)
        self.pop_size = int(len(self.ref_dirs))
        self._ref0 = self.ref_dirs.copy()
        self.survival = RVEASurvival(self.ref_dirs, alpha=self.alpha)

    def _bounds(self):
        if self.problem.has_bounds():
            return np.asarray(self.problem.xl, dtype=float), np.asarray(self.problem.xu, dtype=float)
        return None, None

    def _repair(self, X: np.ndarray) -> np.ndarray:
        xl, xu = self._bounds()
        return np.clip(X, xl, xu) if xl is not None else X

    def _eval_F(self, X: np.ndarray) -> np.ndarray:
        pop = Population.new("X", np.atleast_2d(X))
        self.evaluator.eval(self.problem, pop, algorithm=self)
        F = np.asarray(pop.get("F"), dtype=float)
        if self.z_min is not None:
            finite = np.all(np.isfinite(F), axis=1)
            if np.any(finite):
                self.z_min = np.minimum(self.z_min, np.min(F[finite], axis=0))
        return F

    def _fd_jacobian(self, X: np.ndarray, F0: np.ndarray) -> np.ndarray:
        """Forward/backward box-aware Jacobian; F0 is the already evaluated value at X."""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        F0 = np.atleast_2d(np.asarray(F0, dtype=float))
        n_pts, n_var = X.shape
        xl, xu = self._bounds()
        J = np.zeros((n_pts, F0.shape[1], n_var), dtype=float)
        for k in range(n_var):
            hp = np.full(n_pts, self.fd_step) if xu is None else np.minimum(self.fd_step, np.maximum(0.0, xu[k] - X[:, k]))
            hm = np.full(n_pts, self.fd_step) if xl is None else np.minimum(self.fd_step, np.maximum(0.0, X[:, k] - xl[k]))
            use_forward = hp >= hm
            h = np.where(use_forward, hp, hm)
            active = h > 0.0
            if not np.any(active):
                continue
            Xp = X[active].copy()
            Xp[:, k] += np.where(use_forward[active], h[active], -h[active])
            Fp = self._eval_F(Xp)
            denom = Xp[:, k] - X[active, k]
            J[active, :, k] = (Fp - F0[active]) / denom[:, None]
        return J

    def _refine(self, X: np.ndarray, F0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X = self._repair(np.atleast_2d(np.asarray(X, dtype=float)))
        F0 = np.atleast_2d(np.asarray(F0, dtype=float))
        J = self._fd_jacobian(X, F0)
        q = _compute_q_batch(J)
        ideal = None if self.z_min is None else self.z_min.copy()
        scale = None if self.z_min is None or self.z_max is None else np.maximum(
            self.z_max - self.z_min, 1e-12
        )
        s0 = self._normalized_sum(F0, ideal=ideal, scale=scale)
        best_X, best_F = X.copy(), F0.copy()
        pending = np.ones(len(X), dtype=bool)
        eta = self.eta0
        for attempt in range(self.max_backtracks + 1):
            idx = np.flatnonzero(pending)
            if idx.size == 0:
                break
            if attempt:
                self.stats["backtracks"] += int(idx.size)
            cand = self._repair(X[idx] - eta * q[idx])
            changed = np.any(cand != X[idx], axis=1)
            idx = idx[changed]
            cand = cand[changed]
            if idx.size == 0:
                eta *= 0.5
                continue
            Fc = self._eval_F(cand)
            score = self._normalized_sum(Fc, ideal=ideal, scale=scale)
            good = np.all(np.isfinite(Fc), axis=1) & (score < s0[idx])
            take = idx[good]
            best_X[take] = cand[good]
            best_F[take] = Fc[good]
            pending[take] = False
            eta *= 0.5
        self.stats["grad_steps"] += len(X)
        return best_X, best_F

    def _refine_budget_points(self) -> int:
        remaining = self._remaining_evaluations()
        per_point = int(self.problem.n_var) + self.max_backtracks + 1
        cap = self.grad_batch if remaining is None else min(self.grad_batch, max(0, int(remaining) // max(per_point, 1)))
        return min(max(0, int(cap)), len(self.pop) if self.pop is not None else 0)

    def _initialize_infill(self):
        xl, xu = self._bounds()
        if xl is None:
            raise ValueError("SSWCMAES2 requires finite box bounds")
        X = xl[None, :] + self.random_state.random((self.pop_size, self.problem.n_var)) * (xu - xl)[None, :]
        return Population.new("X", X)

    def _initialize_advance(self, infills=None, **kwargs):
        self.pop = infills
        X = np.asarray(infills.get("X"), dtype=float)
        F = np.asarray(infills.get("F"), dtype=float)
        self.z_min = np.min(F, axis=0)
        self.z_max = np.max(F, axis=0)
        self.niches = [_Niche(self.problem.n_var, X[i % len(X)], self.sigma0) for i in range(self.pop_size)]
        self._associate_means(X, F)
        self._set_optimum()

    def _associate_means(self, X: np.ndarray, F: np.ndarray) -> None:
        ang = np.arccos(np.clip(_cosine_similarity_matrix(F - self.z_min[None, :], self.ref_dirs), -1.0, 1.0))
        assoc = np.argmin(ang, axis=1)
        for k in range(self.pop_size):
            idx = np.where(assoc == k)[0]
            if len(idx):
                self.niches[k].mean = X[idx[np.argmin(np.linalg.norm((F - self.z_min)[idx], axis=1))]].copy()

    def _infill(self):
        remaining = self._remaining_evaluations()
        if remaining is not None and remaining <= 0:
            return None
        lam = int(self.lam_per_niche)
        total = self.pop_size * lam
        count = total if remaining is None else min(total, int(remaining))
        if count <= 0:
            return None
        origins = (self._infill_cursor + np.arange(count, dtype=int)) % self.pop_size
        self._infill_cursor = int((self._infill_cursor + count) % self.pop_size)
        per_origin = np.bincount(origins, minlength=self.pop_size)
        samples = np.empty((count, self.problem.n_var), dtype=float)
        for k, nk in enumerate(per_origin):
            nk = int(nk)
            if nk:
                positions = np.flatnonzero(origins == k)
                samples[positions] = self.niches[k].sample(nk, self.random_state)
        return Population.new("X", self._repair(samples), "origin_niche", origins,
                              "cma_sample", samples)

    def _apd_scores(self, F: np.ndarray, origin: int, theta: float, z_min: np.ndarray) -> np.ndarray:
        d = np.asarray(F, dtype=float) - z_min[None, :]
        angles = np.arccos(np.clip(_cosine_similarity_matrix(d, self.ref_dirs[[origin]]), -1.0, 1.0))[:, 0]
        gamma = max(float(self.survival.gamma[origin]), 1e-12)
        return np.linalg.norm(d, axis=1) * (1.0 + self.problem.n_obj * (theta ** self.alpha) * angles / gamma)

    def _normalized_sum(self, F: np.ndarray, *, ideal: np.ndarray | None = None,
                        scale: np.ndarray | None = None) -> np.ndarray:
        values = np.asarray(F, dtype=float)
        if ideal is None:
            ideal = self.z_min
        if scale is None and self.z_min is not None and self.z_max is not None:
            scale = np.maximum(self.z_max - self.z_min, 1e-12)
        if ideal is None or scale is None:
            return values.sum(axis=1)
        return ((values - ideal[None, :]) / scale[None, :]).sum(axis=1)

    def _refinement_targets(self, F: np.ndarray, count: int) -> np.ndarray:
        scores = self._normalized_sum(F)
        return np.argsort(-scores, kind="stable")[:count]

    def _advance(self, infills=None, **kwargs):
        if infills is None or len(infills) == 0:
            return
        origins = np.asarray(infills.get("origin_niche"), dtype=float).reshape(-1)
        if (origins.size != len(infills) or not np.all(np.isfinite(origins)) or
                np.any(origins != np.floor(origins)) or np.any(origins < 0) or np.any(origins >= len(self.niches))):
            raise ValueError("invalid offspring origin_niche")
        origins = origins.astype(int)
        Xoff = np.asarray(infills.get("X"), dtype=float)
        Foff = np.asarray(infills.get("F"), dtype=float)
        if not np.all(np.isfinite(Xoff)) or not np.all(np.isfinite(Foff)):
            raise ValueError("offspring contain non-finite decision or objective values")
        Xcma = np.asarray(infills.get("cma_sample"), dtype=float) if infills.has("cma_sample") else Xoff
        if Xcma.shape != Xoff.shape or not np.all(np.isfinite(Xcma)):
            raise ValueError("offspring contain invalid cma_sample values")
        self.stats["cma_offspring_evals"] += len(infills)
        # Fitness is evaluated at the repaired point. Box repair is a projection, so the raw sample differs
        # from it only in the clipped coordinates: the CMA update must consume the evaluated point, and the
        # raw-vs-repaired gap is recorded as an explicit repair-pressure statistic instead of used as geometry.
        self.stats["clipped_offspring"] += int(np.count_nonzero(np.any(Xcma != Xoff, axis=1)))
        self.z_min = np.minimum(self.z_min, np.min(Foff, axis=0))
        # z_max tracks accepted population data, not rejected offspring.

        n_iter = self.n_iter or 1
        remaining = self._remaining_evaluations()
        max_eval = None if remaining is None else int(self.evaluator.n_eval) + int(remaining)
        theta = (min(1.0, float(self.evaluator.n_eval) / max_eval) if max_eval else
                 min(1.0, float(n_iter) / max(1, self._max_iter_estimate)))
        # CMA learns from every complete, origin-tagged lambda batch before global survival.
        lam = int(self.lam_per_niche)
        for k in range(self.pop_size):
            idx = np.flatnonzero(origins == k)
            if len(idx) == lam:
                fit = self._apd_scores(Foff[idx], k, theta, self.z_min)
                reset = self.niches[k].update(Xoff[idx], fit)
                self.niches[k].mean = self._repair(self.niches[k].mean)
                self.stats["cma_updates"] += 1
                self.stats["cma_resets"] += int(reset)

        merged = Population.merge(self.pop, infills)
        self.pop = self.survival.do(self.problem, merged, n_survive=self.pop_size, theta=theta, z_min=self.z_min)
        Xs = np.asarray(self.pop.get("X"), dtype=float)
        Fs = np.asarray(self.pop.get("F"), dtype=float)

        n_ref = self._refine_budget_points()
        if n_ref > 0:
            worst = self._refinement_targets(Fs, n_ref)
            before = int(self.evaluator.n_eval)
            Xr, Fr = self._refine(Xs[worst], Fs[worst])
            self.stats["gradient_evals"] += int(self.evaluator.n_eval) - before
            Xs[worst], Fs[worst] = Xr, Fr
            self.pop.set("X", Xs)
            self.pop.set("F", Fs)

        accepted_F = np.asarray(self.pop.get("F"), dtype=float)
        finite = np.all(np.isfinite(accepted_F), axis=1)
        if np.any(finite):
            self.z_max = np.max(accepted_F[finite], axis=0)

        # Refresh canonical RVEA directions only after this generation's CMA update and refinement.
        if max_eval is None:
            period = max(1, int(self.fr * self._max_iter_estimate))
            bucket = int(n_iter // period)
        else:
            theta_final = min(1.0, float(self.evaluator.n_eval) / max_eval)
            bucket = int(math.floor(theta_final / self.fr))
        if bucket > self._last_ref_bucket:
            scale = np.maximum(self.z_max - self.z_min, 1e-12)
            dirs = self._ref0 * scale[None, :]
            self.ref_dirs = dirs / np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12)
            self.survival = RVEASurvival(self.ref_dirs, alpha=self.alpha)
            self._last_ref_bucket = bucket

        self.stats["generations"] += 1
        self._set_optimum()

    def _finalize(self):
        if self.opt is None and self.pop is not None:
            self.opt = filter_optimum(self.pop, least_infeasible=True)
        return super()._finalize()


ALGORITHMS = {"SSWCMAES2": SSWCMAES2}
