"""Sparse constrained benchmarks of Shao, Tian, Zhang and Zhang (IEEE TSMC, 2026)."""

from __future__ import annotations

import numpy as np

from core.problem import Problem
from operators.utility_functions.UniformPoint import UniformPoint
from problems.many._reference import inverse_angles


def _penalty(index, delta):
    square = delta**2
    if index == 1:
        return square
    if index == 2:
        return 2*square + np.sin(2*np.pi*delta)**2
    if index == 3:
        return 4 - delta - 4*np.exp(-100*square)
    if index == 4:
        return np.abs(delta) + np.sin(2*np.pi*delta)**2
    return np.exp2(square)*np.sin(6*np.pi*delta)**2 + square


def _shape(kind, u):
    if kind == "linear":
        a, b = u, 1 - u
    elif kind == "convex":
        a, b = 1 - np.cos(u*np.pi/2), 1 - np.sin(u*np.pi/2)
    else:
        a, b = np.cos(u*np.pi/2), np.sin(u*np.pi/2)
    ones = np.ones(len(u))
    return np.c_[ones, a.cumprod(axis=1)][:, ::-1] * np.c_[ones, b[:, ::-1]]


class _SCMOP(Problem):
    def __init__(self, n_var=100, n_obj=2, theta=0.1, C1=0.2, C2=0.3, **kwargs):
        d, m = int(n_var), int(n_obj)
        self.k = int(np.ceil(theta*(d-m+1)))
        if not (m >= 2 and 0 < self.k < d-m+1):
            raise ValueError("SCMOP needs two non-empty constraint groups and at least two objectives")
        self.limits = np.array([C1, C2], dtype=float)
        lower = np.r_[np.zeros(m-1), -np.ones(d-m+1)]
        super().__init__(n_var=d, n_obj=m, n_ieq_constr=2, xl=lower, xu=1-lower, vtype=float, **kwargs)

    def _evaluate(self, x, out, *args, **kwargs):
        x = np.asarray(x, dtype=float)
        position, tail = x[:, :self.n_obj-1], x[:, self.n_obj-1:]
        bins = np.floor(np.abs(tail)*10)/10
        objective, dense, sparse = self.penalties
        cost = _penalty(objective, tail - np.minimum(bins, 0.5))
        out["F"] = _shape(self.shape, position) * (1 + cost.mean(axis=1, keepdims=True))
        near = _penalty(dense, tail[:, :self.k] - np.maximum(bins[:, :self.k], 0.5))
        far = _penalty(sparse, tail[:, self.k:])
        out["G"] = np.column_stack((near.mean(axis=1), far.mean(axis=1))) - self.limits

    def _calc_pareto_front(self, n_pareto_points=200):
        r, _ = UniformPoint(n_pareto_points, self.n_obj)
        if self.shape == "linear":
            return r
        if self.shape == "spherical":
            return r / np.linalg.norm(r, axis=1, keepdims=True)
        return _shape("convex", inverse_angles(r, "convex"))


class SCMOP1(_SCMOP):
    shape, penalties = "linear", (1, 3, 5)


class SCMOP2(_SCMOP):
    shape, penalties = "linear", (2, 4, 1)


class SCMOP3(_SCMOP):
    shape, penalties = "convex", (1, 3, 5)


class SCMOP4(_SCMOP):
    shape, penalties = "convex", (2, 4, 4)


class SCMOP5(_SCMOP):
    shape, penalties = "convex", (3, 4, 1)


class SCMOP6(_SCMOP):
    shape, penalties = "spherical", (1, 2, 5)


class SCMOP7(_SCMOP):
    shape, penalties = "spherical", (2, 3, 1)


class SCMOP8(_SCMOP):
    shape, penalties = "spherical", (3, 4, 1)
