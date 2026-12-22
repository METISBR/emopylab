"""Multimodal benchmarks of Ishibuchi, Peng and Pang, IEEE CEC (2022).

These objectives admit infinitely many equivalent Pareto sets. The third
coordinate of HYL3 and HYL4 changes the solution but not its objective values.
"""

from __future__ import annotations

import numpy as np

from core.problem import Problem


def _grid(x, y):
    return np.column_stack((np.tile(x, len(y)), np.repeat(y, len(x))))


class _HYL(Problem):
    dimension = 2
    objectives = 2
    bound = 10.0

    def __init__(self, n_var=None, n_obj=None, **kwargs):
        super().__init__(n_var=self.dimension, n_obj=self.objectives,
                         xl=-self.bound, xu=self.bound, vtype=float, **kwargs)


class HYL1(_HYL):
    def __init__(self, n_var=None, n_obj=None, A=10.0, **kwargs):
        if not np.isfinite(A) or A < 2:
            raise ValueError("HYL1 requires A >= 2 to reach the entire reference front")
        self.bound = float(A) / 2
        super().__init__(n_var, n_obj, **kwargs)

    def _evaluate(self, x, out, *args, **kwargs):
        s = np.sum(x, axis=1)
        out["F"] = np.column_stack((s**2, (s - 2)**2))

    def _calc_pareto_front(self, n_pareto_points=200):
        f = np.linspace(0, 4, n_pareto_points)
        return np.column_stack((f, (np.sqrt(f) - 2)**2))

    def _calc_pareto_set(self, n_pareto_points=200):
        y, offset = _grid(np.linspace(-self.bound, self.bound, max(2, n_pareto_points // 20)),
                          np.linspace(0, 2, 20)).T
        points = np.column_stack((offset - y, y))
        return points[np.abs(points[:, 0]) <= self.bound]


class HYL2(_HYL):
    def _evaluate(self, x, out, *args, **kwargs):
        d = np.asarray(x)[:, :1]
        out["F"] = np.minimum(np.abs(d + [8, 4]), np.abs(d - [4, 8]))

    def _calc_pareto_front(self, n_pareto_points=200):
        f = np.linspace(0, 4, max(2, n_pareto_points // 2))
        return np.column_stack((f, 4 - f))

    def _calc_pareto_set(self, n_pareto_points=200):
        x = np.r_[np.linspace(-8, -4, 20), np.linspace(4, 8, 20)]
        return _grid(x, np.linspace(-10, 10, max(2, n_pareto_points // 40)))


class _Polygon(_HYL):
    dimension = 3

    def _distances(self, xy):
        centers = np.asarray(self.centers)
        vertices = centers[:, None] + np.asarray(self.offsets)
        return np.linalg.norm(xy[:, None, None] - vertices, axis=-1).min(axis=1)

    def _evaluate(self, x, out, *args, **kwargs):
        out["F"] = self._distances(np.asarray(x)[:, :2])

    def _calc_pareto_front(self, n_pareto_points=200):
        return self._distances(self._section(self.front_resolution) + self.centers[0])

    def _calc_pareto_set(self, n_pareto_points=200):
        xy = self._section(self.set_resolution)
        z = np.linspace(-10, 10, self.z_resolution)
        return np.vstack([np.column_stack((np.tile(xy + center, (len(z), 1)), np.repeat(z, len(xy))))
                          for center in self.centers])


class HYL3(_Polygon):
    objectives = 3
    centers = ((-6, 6), (6, -6))
    offsets = ((0, 2), (np.sqrt(3), -1), (-np.sqrt(3), -1))
    front_resolution = set_resolution = z_resolution = 100

    @staticmethod
    def _section(n):
        t = np.linspace(-2, 2, n)
        p = _grid(2*t/np.sqrt(3), t)
        return p[(p[:, 1] >= -1) & (np.sqrt(3)*np.abs(p[:, 0]) <= 2 - p[:, 1])]


class HYL4(_Polygon):
    objectives = 4
    centers = ((-7, 7), (7, 7), (7, -7), (-7, -7))
    offsets = np.sqrt(2)*np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]])
    front_resolution = z_resolution = 50
    set_resolution = 20

    @staticmethod
    def _section(n):
        t = np.linspace(-2, 2, n)
        t = t[np.abs(t) <= np.sqrt(2)]
        return _grid(t, t)


class HYL5(_HYL):
    def _evaluate(self, x, out, *args, **kwargs):
        vertices = np.array([[[-6, -2], [-2, -6]], [[2, 6], [6, 2]]])
        out["F"] = np.abs(np.asarray(x)[:, None, None] - vertices).sum(axis=-1).min(axis=1)

    def _calc_pareto_front(self, n_pareto_points=200):
        f = np.linspace(0, 8, n_pareto_points)
        return np.column_stack((f, 8 - f))

    def _calc_pareto_set(self, n_pareto_points=200):
        t = np.linspace(-6, -2, max(2, int(np.sqrt(n_pareto_points / 2))))
        xy = _grid(t, t)
        return np.vstack((xy, xy + 8))
