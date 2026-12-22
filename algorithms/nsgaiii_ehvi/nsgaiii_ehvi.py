# emopylab 2026
"""NSGAIII-EHVI (NSGA-III with expected hypervolume improvement).

Reference:
Y. Pang, Y. Wang, S. Zhang, X. Lai, W. Sun, and X. Song. An expensive many-objective optimization
algorithm based on efficient expected hypervolume improvement. IEEE Transactions on Evolutionary
Computation, 2023, 27(6): 1822-1836.
"""

from __future__ import annotations

import numpy as np

from algorithms.community_utils.base import LoopAlgorithm, decs, ga, nd_sort, objs, uniform_point
from algorithms.community_utils.dace import DaceModel
from algorithms.community_utils.nsga3_ref import last_selection, select
from algorithms.community_utils.sparse_mask import lhs_design
from core.population import Population

ALGORITHM_FLAGS = {'NSGAIIIEHVI': {'expensive', 'integer', 'many', 'multi', 'real'}}


def _dominated_by(F, S):
    """Rows of ``S`` that are weakly dominated by at least one row of ``F``."""
    return np.array([np.any(np.all(F <= s, axis=1)) for s in S]) if len(S) else np.zeros(0, bool)


def selection_mse(F, mse, front, N, Z, zmin, rng):
    """Indices of ``N`` predicted solutions. Those not dominated by the evaluated front are sorted by objectives and
    small uncertainty, the others by objectives and large uncertainty; the two rankings fill the set in turns."""
    unc = np.prod(np.maximum(mse, 0), axis=1) ** (1.0 / F.shape[1])
    bad = _dominated_by(front, F)
    groups = []
    for idx, sign in ((np.where(~bad)[0], 1.0), (np.where(bad)[0], -1.0)):
        rank = nd_sort(np.column_stack([F[idx], sign * unc[idx]]), None, N)[0] if len(idx) else np.zeros(0)
        groups.append((idx, rank))
    chosen = np.zeros(len(F), bool)
    level = 0
    while chosen.sum() < min(N, len(F)):
        level += 1
        for idx, rank in groups:
            cur, room = idx[rank == level], N - int(chosen.sum())
            if len(cur) > room:
                cur = cur[last_selection(F[chosen], F[cur], room, Z, zmin, rng)] if room else cur[:0]
            chosen[cur] = True
    return np.where(chosen)[0]


class NSGAIIIEHVI(LoopAlgorithm):
    """Every cycle fits one Kriging model per objective to all the evaluated solutions, evolves the population on the models
    for ``wmax`` generations and evaluates a single solution: among those with the largest expected hypervolume
    improvement, estimated by importance sampling, the one farthest from the evaluated front."""

    def __init__(self, pop_size: int = 100, sampling=None, wmax: int = 15, lower_sample: float = -0.5,
                 upper_sample: float = 1.2, n_samples: int = 10000, randp: float = 0.3, **kwargs):
        super().__init__(pop_size=pop_size, sampling=sampling, **kwargs)
        self.wmax, self.n_samples, self.randp = int(wmax), int(n_samples), float(randp)
        self.lower_sample, self.upper_sample = float(lower_sample), float(upper_sample)

    def _initialize_infill(self):
        self.NI = self.N
        return self.evaluate(self.lower + lhs_design(self.rng, self.NI, self.D) * (self.upper - self.lower))

    def _initialize_advance(self, infills=None, **kwargs):
        M, D = self.M, self.D
        self.Z, self.size = uniform_point(self.NI, M)
        self.current, self.pop = infills, infills
        self.zmin = objs(infills).min(axis=0)
        self.theta = np.full((M, D), 10.0)
        self.S = self.lower_sample + lhs_design(self.rng, self.n_samples, M) * (self.upper_sample - self.lower_sample)
        # covers[i, j]: sample i weakly dominates sample j
        self.covers = np.ones((self.n_samples, self.n_samples), bool)
        for m in range(M):
            self.covers &= self.S[:, m][:, None] <= self.S[:, m][None, :]
        self._set_optimum()

    def _fit(self):
        X, F, D = decs(self.pop), objs(self.pop), self.D
        keep = np.unique(np.round(X * 1e6) / 1e6, axis=0, return_index=True)[1]
        models = []
        for m in range(self.M):
            model = DaceModel(X[keep], F[keep, m], "regpoly0", self.theta[m], 1e-5 * np.ones(D), 100 * np.ones(D))
            self.theta[m] = model.theta
            models.append(model)
        return models, F[keep]

    @staticmethod
    def _predict(models, X):
        out = [model.predict(X, mse=True) for model in models]
        return (np.column_stack([np.reshape(y, len(X)) for y, _ in out]),
                np.column_stack([np.reshape(s, len(X)) for _, s in out]))

    def _ehvi(self, front, F, mse):
        """Importance-sampling estimate: each sample not dominated by the front weighs as much as the share of the
        non-dominated samples it dominates."""
        merged = np.vstack([front, F])
        lo, span = merged.min(axis=0), np.ptp(merged, axis=0)
        span = np.where(span == 0, 1.0, span)
        front, F, sigma = (front - lo) / span, (F - lo) / span, np.sqrt(np.maximum(mse, 0)) / span
        free = np.ones(self.n_samples, bool)
        for f in front:
            free &= ~np.all(f <= self.S, axis=1)
        S = self.S[free]
        weight = np.count_nonzero(self.covers[free] & free, axis=1)
        value = np.zeros(len(F))
        for i in np.where(np.all(sigma > 0, axis=1))[0]:
            z = (S - F[i]) / sigma[i]
            value[i] = np.sum(weight * np.exp(-0.5 * np.sum(z ** 2, axis=1))) / np.prod(np.sqrt(2 * np.pi) * sigma[i])
        return value

    def step(self):
        rng, NI = self.rng, self.NI
        models, F_known = self._fit()
        front = F_known[nd_sort(F_known, None, 1)[0] == 1]
        X, F = decs(self.current), objs(self.current)
        mse = np.zeros_like(F)
        for _ in range(self.wmax):
            off = self.cal_dec(ga(self.problem, X[rng.integers(0, len(X), NI)], rng=rng))
            f, s = self._predict(models, off)
            self.zmin = np.minimum(self.zmin, f.min(axis=0))
            X, F, mse = np.vstack([X, off]), np.vstack([F, f]), np.vstack([mse, s])
            keep = selection_mse(F, mse, front, NI, self.Z, self.zmin, rng)
            X, F, mse = X[keep], F[keep], mse[keep]
        order = np.argsort(-self._ehvi(front, F, mse), kind="stable")
        best = order[: max(int(np.round(len(order) * rng.uniform(0, self.randp))), 1)]
        gap = np.linalg.norm(F[best][:, None, :] - front[None, :, :], axis=2).min(axis=1)
        new = self.evaluate(X[[best[int(np.argmax(gap))]]])
        self.pop = Population.merge(self.pop, new)
        merged = Population.merge(self.current, new)
        self.zmin = objs(merged).min(axis=0)
        self.current = select(merged, self.size, self.Z, self.zmin, rng)


NSGA3_EHVI = NSGAIIIEHVI          # second catalog entry, kept for saved configurations

__all__ = ["NSGAIIIEHVI", "NSGA3_EHVI"]
