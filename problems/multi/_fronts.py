"""Reference fronts of the benchmark families, from the definitions of their authors.

Constrained fronts follow the usual construction: sample the unconstrained front, then move each infeasible point away
from the origin until the constraints hold, and keep the non-dominated points when the moved curve folds back.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from operators.utility_functions.UniformPoint import UniformPoint
from util.nds.non_dominated_sorting import NonDominatedSorting

#: Fewer points than this leave gaps that show up in IGD when there are three or more objectives.
MIN_POINTS = 1000


def uniform_simplex(n: int, m: int, seed: int | None = None) -> np.ndarray:
    """Evenly spread points of the unit simplex, its corners included (``seed`` is accepted and not used).

    The corners matter: they give the range of the front, which normalises the hypervolume.
    """
    n, m = max(2, int(n)), int(m)
    if m <= 1:
        return np.ones((n, 1))
    if m == 2:
        x = np.linspace(0.0, 1.0, n)
        return np.column_stack([x, 1.0 - x])
    return np.asarray(UniformPoint(max(n, MIN_POINTS), m)[0], dtype=float)


def uniform_sphere(n: int, m: int) -> np.ndarray:
    points = uniform_simplex(n, m)
    return points / np.linalg.norm(points, axis=1, keepdims=True)


def uniform_box(n: int, d: int) -> np.ndarray:
    """Points of the unit box that include its corners: a grid up to two dimensions, corners and random points above."""
    if d <= 2:
        side = max(2, int(np.ceil(max(n, 2) ** (1 / d))))
        return np.stack(np.meshgrid(*[np.linspace(0.0, 1.0, side)] * d), axis=-1).reshape(-1, d)
    if d <= 10:
        corners = np.stack(np.meshgrid(*[[0.0, 1.0]] * d), axis=-1).reshape(-1, d)
    else:                                        # too many corners: the ones that differ in at most one coordinate
        corners = np.vstack([np.zeros(d), np.ones(d), np.eye(d), 1.0 - np.eye(d)])
    return np.vstack([corners, np.random.default_rng(1).random((max(n, MIN_POINTS), d))])


def disconnected_front(n: int, m: int) -> np.ndarray:
    """Front with 2^(m-1) separate regions, shared by DTLZ7, MaF7, LSMOP9 and GLSMOP9."""
    first, start, end = 0.251412, 0.631627, 0.859401
    x = uniform_box(n, m - 1) * (first + end - start)
    x = np.where(x <= first, x, x + start - first)
    return np.column_stack([x, 2.0 * m - np.sum(x * (1.0 + np.sin(3.0 * np.pi * x)), axis=1)])


def non_dominated(points: np.ndarray) -> np.ndarray:
    return points[np.sort(NonDominatedSorting().do(points, only_non_dominated_front=True))]


def push_out(points: np.ndarray, infeasible: Callable[[np.ndarray], np.ndarray], origin: float = 0.0,
             limit: float = np.inf) -> np.ndarray:
    """Move the infeasible points away from ``origin`` to the edge of the region; drop those that pass ``limit``.

    Steps of 0.1 % find the edge and bisection places the point on it, at the feasible side.
    """
    start = np.asarray(points, dtype=float) - origin
    scale = np.ones(len(start))
    with np.errstate(divide="ignore", invalid="ignore"):
        bad = infeasible(start + origin)
        moved = bad.copy()
        kept = np.ones(len(start), dtype=bool)
        while bad.any():
            scale[bad] *= 1.001
            now = start * scale[:, None] + origin
            kept &= ~np.any(now > limit, axis=1)
            bad = infeasible(now) & kept
        inside, outside = scale / 1.001, scale.copy()
        for _ in range(45):
            middle = np.where(moved, (inside + outside) / 2, 1.0)
            wrong = infeasible(start * middle[:, None] + origin)
            inside, outside = np.where(wrong, middle, inside), np.where(wrong, outside, middle)
    return (start * np.where(moved, outside, 1.0)[:, None] + origin)[kept]


def _curve(n: int, f: Callable[[np.ndarray], np.ndarray], stop: float = 1.0) -> np.ndarray:
    x = np.linspace(0.0, stop, n)
    return np.column_stack([x, f(x)])


# --------------------------------------------------------------------------- UF (Zhang et al., 2008)
def uf(index: int, n: int) -> np.ndarray:
    if index in (1, 2, 3):
        return _curve(n, lambda x: 1.0 - np.sqrt(x))
    if index == 4:
        return _curve(n, lambda x: 1.0 - x**2)
    if index == 5:
        return _curve(21, lambda x: 1.0 - x)
    line = _curve(n, lambda x: 1.0 - x)
    if index == 6:
        x = line[:, 0]
        return line[~((x > 0) & (x < 0.25) | (x > 0.5) & (x < 0.75))]
    return line


# --------------------------------------------------------------------------- CF (Zhang et al., 2008)
def cf(index: int, n: int) -> np.ndarray:
    if index == 1:
        return _curve(21, lambda x: 1.0 - x)
    if index == 2:
        r = _curve(n, lambda x: 1.0 - np.sqrt(x))
        x = r[:, 0]
        return r[~((x > 0) & (x < 1 / 16) | (x > 0.25) & (x < 9 / 16))]
    if index == 3:
        r = _curve(n, lambda x: 1.0 - x**2)
        x = r[:, 0]
        return r[~((x > 0) & (x < 0.5) | (x > np.sqrt(0.5)) & (x < np.sqrt(0.75)))]
    if index in (4, 5):
        return _curve(n, lambda x: np.where(x <= 0.5, 1.0 - x, np.where(x <= 0.75, 0.75 - 0.5 * x, 1.125 - x)))
    if index in (6, 7):
        def f(x: np.ndarray) -> np.ndarray:
            return np.where(x <= 0.5, (1.0 - x) ** 2,
                            np.where(x <= 0.75, 0.5 * (1.0 - x), 0.25 * np.sqrt(np.maximum(1.0 - x, 0.0))))
        return _curve(n, f)
    if index == 8:
        n = int(np.ceil(max(n, MIN_POINTS) / 5))
        f3 = np.sin(np.linspace(0.0, 1.0, n) * np.pi / 2)
        arcs = []
        for i in range(5):
            f1 = np.sqrt(i / 4 * (1.0 - f3**2))
            arcs.append(np.column_stack([f1, np.sqrt(np.maximum(1.0 - f1**2 - f3**2, 0.0)), f3]))
        return np.vstack(arcs)
    r = uniform_sphere(n, 3)
    rest = 1.0 - r[:, 2] ** 2
    x = r[:, 0]
    return r[~((x > 1e-5) & (x < np.sqrt(rest / 4)) | (x > np.sqrt(rest / 2)) & (x < np.sqrt(3 * rest / 4)))]


# --------------------------------------------------------------------------- MW (Ma and Wang, 2019)
def mw(index: int, n: int, m: int = 2) -> np.ndarray:
    if index == 5:
        r = np.array([[0, 1], [.3922, .9199], [.4862, .8739], [.5490, .8358], [.5970, .8023], [.6359, .7719],
                      [.6686, .7436], [.6969, .7174]])
        return np.vstack([r, r[:, ::-1]])
    if index == 7:
        def bad(r: np.ndarray) -> np.ndarray:
            limit = 1.15 - 0.2 * np.sin(4 * np.arctan(r[:, 1] / r[:, 0])) ** 8
            return limit**2 > np.sum(r**2, axis=1)
        return non_dominated(push_out(uniform_sphere(n, 2), bad))
    if index == 9:
        def bad(r: np.ndarray) -> np.ndarray:
            x, y = r.T
            t1 = (1 - 0.64 * x**2 - y) * (1 - 0.36 * x**2 - y)
            t2, t3 = 1.35**2 - (x + 0.35) ** 2 - y, 1.15**2 - (x + 0.15) ** 2 - y
            return np.minimum(t1, t2 * t3) > 0
        return non_dominated(push_out(_curve(n, lambda x: 1.0 - x**0.6), bad))
    if index == 10:
        def bad(r: np.ndarray) -> np.ndarray:
            x, y = r.T
            return ((2 - 4 * x**2 - y) * (2 - 8 * x**2 - y) < 0) | ((2 - 2 * x**2 - y) * (2 - 16 * x**2 - y) > 0) | (
                (1 - x**2 - y) * (1.2 - 1.2 * x**2 - y) > 0)
        return non_dominated(push_out(_curve(n, lambda x: 1.0 - x**2), bad, limit=1.3))
    if index == 11:
        def bad(r: np.ndarray) -> np.ndarray:
            x, y = r.T
            return ((3 - x**2 - y) * (3 - 2 * x**2 - y) < 0) | ((3 - 0.625 * x**2 - y) * (3 - 7 * x**2 - y) > 0) | (
                (1.62 - 0.18 * x**2 - y) * (1.125 - 0.125 * x**2 - y) < 0) | (
                (2.07 - 0.23 * x**2 - y) * (0.63 - 0.07 * x**2 - y) > 0)
        r = push_out(uniform_sphere(n, 2) * np.sqrt(2), bad, limit=2.2)
        return non_dominated(np.vstack([r, [1.0, 1.0]]))
    if index == 13:
        def bad(r: np.ndarray) -> np.ndarray:
            x, y = r.T
            wave = 0.5 * np.sin(3 * np.pi * x)
            return (5 - np.exp(x) - wave - y) * (5 - (1 + 0.4 * x) - wave - y) > 0
        start = _curve(n, lambda x: 5 - np.exp(x) - 0.5 * np.abs(np.sin(3 * np.pi * x)), stop=1.5)
        return non_dominated(push_out(start, bad))
    a, b, c, d = 0.0, 0.731, 1.331, 1.5          # MW14: two intervals per position variable
    cut = (b - a) / (d - c + b - a)
    grid = np.linspace(0, 1, max(2, int(np.ceil((max(n, MIN_POINTS) if m > 2 else n) ** (1 / (m - 1))))))
    x = np.column_stack([g.ravel() for g in np.meshgrid(*[grid] * (m - 1), indexing="ij")])
    x = np.where(x <= cut, x * (b - a) / cut + a, (x - cut) * (d - c) / (1 - cut) + c)
    return np.column_stack([x, np.mean(6 - np.exp(x) - 1.5 * np.sin(1.1 * np.pi * x**2), axis=1)])


# --------------------------------------------------------------------------- DAS-CMOP (Fan et al., 2020)
def dascmop(index: int, n: int, problem) -> np.ndarray:
    """The distance function cannot go below 0.5, so every front is shifted by 0.5 in all the objectives."""
    if index in (3, 6):
        return np.array([
            [0.5000, 1.5000], [0.5010, 1.4762], [0.5020, 1.4710], [0.5030, 1.4688], [0.5040, 1.4681],
            [0.6502, 1.4652], [0.7002, 1.0541], [0.9044, 0.8986], [1.1066, 0.7729], [1.3008, 0.6114],
            [1.5000, 0.5000], [0.9069, 0.8951], [1.1126, 0.7727], [0.9129, 0.8950], [1.1151, 0.7690],
            [0.9153, 0.8914], [1.1175, 0.7653], [1.1200, 0.7616], [0.9213, 0.8913], [1.1260, 0.7613],
            [1.1285, 0.7576]])
    if index in (1, 4):
        r = _curve(n, lambda x: 1.0 - x**2) + 0.5
        x1 = (np.sqrt(np.maximum(1 - 4 * (r[:, 1] - r[:, 0] - 1), 0)) - 1) / 2
        g = (r[:, 0] - x1)[:, None]
        c = problem.constraints(x1[:, None], r[:, :1], r[:, 1:], g)
        # The first constraint is a comb on x1: the tolerance keeps the points on its edges.
        return np.vstack([r[np.all(c <= 1e-9, axis=1)], [1.5, 0.5]])
    if index in (2, 5):
        r = _curve(n, lambda x: 1.0 - np.sqrt(x)) + 0.5
        if index == 5:
            r = r[np.sin(20 * np.pi * r[:, 0]) >= -1e-10]
        cos, sin = np.cos(-0.25 * np.pi), np.sin(-0.25 * np.pi)

        def bad(p: np.ndarray) -> np.ndarray:
            u, v = p[:, 0] - 1, p[:, 1] - 0.5
            return 0.25 - (u * cos - v * sin) ** 2 / 0.3 - (u * sin + v * cos) ** 2 / 1.2 > 0
        return push_out(r, bad, origin=0.5)
    n = max(n, 10 * MIN_POINTS)                    # the comb constraints keep about a quarter of the points
    with np.errstate(divide="ignore", invalid="ignore"):
        if index == 7:
            r = uniform_simplex(n, 3)
            x1 = 1 / (1 + r[:, 1] / r[:, 0])
            x2 = r[:, 0] / x1
        else:
            r = uniform_sphere(n, 3)
            x2 = np.arctan(r[:, 1] / r[:, 0]) / 0.5 / np.pi
            x1 = np.arccos(np.clip(r[:, 0] / np.cos(0.5 * np.pi * x2), -1, 1)) / 0.5 / np.pi
        keep = (-np.sin(20 * np.pi * x1) <= 1e-2) & (-np.cos(20 * np.pi * x2) <= 1e-2)
    return r[keep] + 0.5

