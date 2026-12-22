"""Two-archive constrained evolutionary algorithm, Li et al. (IEEE TEC 23, 303–315)."""

import numpy as np
from scipy.spatial.distance import cdist

from algorithms.community_utils.base import (
    LoopAlgorithm, cv, decs, ga_half, nd_sort, objs, uniform_point,
)
from core.population import Population

ALGORITHM_FLAGS = {"CTAEA": {"multi", "many", "real", "integer", "binary", "label", "permutation", "constrained"}}


def _regions(f, w):
    """Subregion of each row, from the angle of its normalised objectives (Eq. 7 and 8 of the paper)."""
    ideal, span = f.min(axis=0), np.ptp(f, axis=0)
    f = (f - ideal) / np.where(span > 0, span, 1.0)
    return np.argmax(f @ (w / np.linalg.norm(w, axis=1, keepdims=True)).T, axis=1)


def _distance(f, w, regions, ideal):
    """Tchebycheff value of each row for the weight of its subregion (Eq. 11)."""
    return np.max((f - ideal) / np.maximum(w[regions], 1e-12), axis=1)


def convergence_archive(pool, w):
    """Prefer feasible fronts, removing crowded neighbours or filling by CV and distance."""
    n = len(w)
    violation = cv(pool)
    feasible = pool[violation == 0]
    if len(feasible) == n:
        return feasible
    if len(feasible) < n:
        infeasible = pool[violation > 0]
        v = violation[violation > 0]
        f = objs(infeasible)
        rank = nd_sort(np.column_stack((v, _distance(f, w, _regions(f, w), f.min(axis=0)))))[0]
        take = np.lexsort((v, rank))[:n - len(feasible)]
        return Population.merge(feasible, infeasible[take])

    rank, last = nd_sort(objs(feasible), n_sort=n)
    archive = feasible[np.argsort(rank, kind="stable")[:np.count_nonzero(rank <= last)]]
    f = objs(archive)
    regions = _regions(f, w)
    value = _distance(f, w, regions, f.min(axis=0))
    dist = cdist(f, f)
    np.fill_diagonal(dist, np.inf)
    alive = np.ones(len(f), dtype=bool)
    while alive.sum() > n:
        crowded = np.flatnonzero(alive & (regions == np.bincount(regions[alive]).argmax()))
        nearest = dist[np.ix_(crowded, crowded)].min(axis=1)
        closest = crowded[nearest == nearest.min()]
        alive[closest[value[closest].argmax()]] = False
    return archive[alive]


def diversity_archive(ca, pool, w):
    """Fill underrepresented regions in ascending quota rounds."""
    counts = np.bincount(_regions(objs(ca), w), minlength=len(w))
    f = objs(pool)
    regions = _regions(f, w)
    value = _distance(f, w, regions, f.min(axis=0))
    target = min(len(w), len(pool))
    selected = []
    quota = 0
    while len(selected) < target:
        quota += 1
        for region in np.flatnonzero(counts < quota):
            for _ in range(quota - counts[region]):
                local = np.flatnonzero(regions == region)
                if not len(local):
                    break
                best = local[nd_sort(f[local], n_sort=1)[0] == 1]
                item = best[value[best].argmin()]
                selected.append(item)
                regions[item] = -1
                if len(selected) == target:
                    return pool[selected]
    return pool[selected]


def _parents(pop, size, rng):
    f, violation = objs(pop), cv(pop)
    i, j = rng.integers(len(f), size=(2, size))
    both_bad = (violation[i] > 0) & (violation[j] > 0)
    j_wins = (violation[i] > 0) | ((violation[j] == 0) & (f[j] <= f[i]).all(axis=1)
                                   & (f[j] < f[i]).any(axis=1))
    selected = np.where(j_wins, j, i)
    selected[both_bad] = rng.integers(len(f), size=both_bad.sum())
    return decs(pop[selected])


class CTAEA(LoopAlgorithm):
    """Convergence and diversity archives with restricted mating."""

    def initial_size(self):
        self.weights, self.pop_size = uniform_point(self.N, self.M)
        return self.N

    def start(self):
        self.diversity = diversity_archive(self.pop, self.pop, self.weights)

    def step(self):
        ca, da = self.pop, self.diversity
        first = nd_sort(np.vstack((objs(ca), objs(da))), n_sort=1)[0] == 1
        prefer_ca = first[:len(ca)].sum() > first[len(ca):].sum()
        fraction = np.mean(nd_sort(objs(ca), n_sort=1)[0] == 1)
        n = min(self.N, self._remaining_evaluations() or self.N)
        left = _parents(ca if prefer_ca else da, n, self.rng)
        right = np.empty_like(left)
        choose = self.rng.random(n) < fraction
        for pop, mask in ((ca, choose), (da, ~choose)):
            if mask.any():
                right[mask] = _parents(pop, int(mask.sum()), self.rng)
        offspring = self.evaluate(ga_half(self.problem, np.vstack((left, right)), rng=self.rng))
        self.pop = convergence_archive(Population.merge(ca, offspring), self.weights)
        self.diversity = diversity_archive(self.pop, Population.merge(da, offspring), self.weights)
