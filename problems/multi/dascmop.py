from __future__ import annotations

"""
DAS-CMOP benchmark family converted for local EmoPyLab use.

Reference
---------
Z. Fan, W. Li, X. Cai, H. Li, C. Wei, Q. Zhang, K. Deb, and E. Goodman.
Difficulty adjustable and scalable constrained multi-objective test
problem toolkit. Evolutionary Computation, 2020, 28(3): 339-378.
"""

import numpy as np
from core.problem import Problem
from problems.multi import _fronts


def _dascmop_index_from_name(name: str) -> int | None:
    text = str(name).replace("_JAX", "")
    if not text.startswith("DASCMOP"):
        return None
    try:
        return int(text[len("DASCMOP") :])
    except Exception:  # noqa: BLE001
        return None


class DASCMOP(Problem):
    def __init__(self, n_obj, n_ieq_constr, difficulty_factors, n_var=30, **kwargs):
        super().__init__(
            n_var=int(n_var),
            n_obj=int(n_obj),
            n_ieq_constr=int(n_ieq_constr),
            vtype=float,
            xl=0.0,
            xu=1.0,
            **kwargs,
        )
        self.eta, self.zeta, self.gamma = [float(v) for v in difficulty_factors]

    def g1(self, X):
        # DASCMOP1-3 sum the squared shift over every decision variable (X(:,1:end) in the reference).
        contrib = (X - np.sin(0.5 * np.pi * X[:, 0:1])) ** 2
        return contrib.sum(axis=1)[:, None]

    def g2(self, X):
        z = X[:, self.n_obj - 1 :] - 0.5
        contrib = z**2 - np.cos(20 * np.pi * z)
        return (self.n_var - self.n_obj + 1) + contrib.sum(axis=1)[:, None]

    def g3(self, X):
        # Each trailing variable has its own shift, which depends on its (1-based) index j (Table 2 of the paper).
        j = np.arange(self.n_obj, self.n_var + 1)
        shift = np.cos(0.25 * np.pi * j * (X[:, 0:1] + X[:, 1:2]) / self.n_var)
        contrib = (X[:, self.n_obj - 1 :] - shift) ** 2
        return contrib.sum(axis=1)[:, None]

    def _calc_pareto_front(self, n_pareto_points: int = 1000):
        idx = _dascmop_index_from_name(self.__class__.__name__)
        # The reference fronts were derived for these difficulties; another triplet moves the front.
        expected = (0.0, 0.5, 0.5) if idx in (1, 2) else (0.5, 0.5, 0.5)
        if idx is None or (self.eta, self.zeta, self.gamma) != expected:
            return None
        return _fronts.dascmop(idx, max(300, int(n_pareto_points)), self)


class DASCMOP1(DASCMOP):
    def __init__(self, n_var=30, difficulty_factors=(0.0, 0.5, 0.5), **kwargs):
        super().__init__(2, 11, difficulty_factors, n_var=n_var, **kwargs)

    def constraints(self, X, f0, f1, g):
        a = 20.0
        b = 2.0 * self.eta - 1.0
        d = 0.5 if self.zeta != 0 else 0.0
        e = d - np.log(self.zeta) if self.zeta > 0 else 1e30
        r = 0.5 * self.gamma

        p_k = np.array([[0.0, 1.0, 0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 3.0]])
        q_k = np.array([[1.5, 0.5, 2.5, 1.5, 0.5, 3.5, 2.5, 1.5, 0.5]])
        a_k2 = 0.3
        b_k2 = 1.2
        theta_k = -0.25 * np.pi

        c = np.zeros((X.shape[0], 2 + p_k.shape[1]))
        c[:, 0] = np.sin(a * np.pi * X[:, 0]) - b
        if self.zeta == 1.0:
            c[:, 1:2] = 1e-4 - np.abs(e - g)
        else:
            c[:, 1:2] = (e - g) * (g - d)

        c[:, 2:] = (
            ((f0 - p_k) * np.cos(theta_k) - (f1 - q_k) * np.sin(theta_k)) ** 2 / a_k2
            + ((f0 - p_k) * np.sin(theta_k) + (f1 - q_k) * np.cos(theta_k)) ** 2 / b_k2
            - r
        )
        return -1.0 * c

    def _evaluate(self, X, out, *args, **kwargs):
        X = np.clip(np.asarray(X, dtype=float), 0.0, 1.0)
        g = self.g1(X)
        f0 = X[:, 0:1] + g
        f1 = 1.0 - X[:, 0:1] ** 2 + g
        out["F"] = np.column_stack([f0, f1])
        out["G"] = self.constraints(X, f0, f1, g)


class DASCMOP2(DASCMOP1):
    def __init__(self, n_var=30, difficulty_factors=(0.0, 0.5, 0.5), **kwargs):
        super().__init__(n_var=n_var, difficulty_factors=difficulty_factors, **kwargs)

    def _evaluate(self, X, out, *args, **kwargs):
        X = np.clip(np.asarray(X, dtype=float), 0.0, 1.0)
        g = self.g1(X)
        f0 = X[:, 0:1] + g
        f1 = 1.0 - np.sqrt(X[:, 0:1]) + g
        out["F"] = np.column_stack([f0, f1])
        out["G"] = self.constraints(X, f0, f1, g)


class DASCMOP3(DASCMOP1):
    def __init__(self, n_var=30, difficulty_factors=(0.5, 0.5, 0.5), **kwargs):
        super().__init__(n_var=n_var, difficulty_factors=difficulty_factors, **kwargs)

    def _evaluate(self, X, out, *args, **kwargs):
        X = np.clip(np.asarray(X, dtype=float), 0.0, 1.0)
        g = self.g1(X)
        f0 = X[:, 0:1] + g
        f1 = 1.0 - np.sqrt(X[:, 0:1]) + 0.5 * np.abs(np.sin(5 * np.pi * X[:, 0:1])) + g
        out["F"] = np.column_stack([f0, f1])
        out["G"] = self.constraints(X, f0, f1, g)


class DASCMOP4(DASCMOP1):
    def __init__(self, n_var=30, difficulty_factors=(0.5, 0.5, 0.5), **kwargs):
        super().__init__(n_var=n_var, difficulty_factors=difficulty_factors, **kwargs)

    def _evaluate(self, X, out, *args, **kwargs):
        X = np.clip(np.asarray(X, dtype=float), 0.0, 1.0)
        g = self.g2(X)
        f0 = X[:, 0:1] + g
        f1 = 1.0 - X[:, 0:1] ** 2 + g
        out["F"] = np.column_stack([f0, f1])
        out["G"] = self.constraints(X, f0, f1, g)


class DASCMOP5(DASCMOP1):
    def __init__(self, n_var=30, difficulty_factors=(0.5, 0.5, 0.5), **kwargs):
        super().__init__(n_var=n_var, difficulty_factors=difficulty_factors, **kwargs)

    def _evaluate(self, X, out, *args, **kwargs):
        X = np.clip(np.asarray(X, dtype=float), 0.0, 1.0)
        g = self.g2(X)
        f0 = X[:, 0:1] + g
        f1 = 1.0 - np.sqrt(X[:, 0:1]) + g
        out["F"] = np.column_stack([f0, f1])
        out["G"] = self.constraints(X, f0, f1, g)


class DASCMOP6(DASCMOP1):
    def __init__(self, n_var=30, difficulty_factors=(0.5, 0.5, 0.5), **kwargs):
        super().__init__(n_var=n_var, difficulty_factors=difficulty_factors, **kwargs)

    def _evaluate(self, X, out, *args, **kwargs):
        X = np.clip(np.asarray(X, dtype=float), 0.0, 1.0)
        g = self.g2(X)
        f0 = X[:, 0:1] + g
        f1 = 1.0 - np.sqrt(X[:, 0:1]) + 0.5 * np.abs(np.sin(5 * np.pi * X[:, 0:1])) + g
        out["F"] = np.column_stack([f0, f1])
        out["G"] = self.constraints(X, f0, f1, g)


class DASCMOP7(DASCMOP):
    def __init__(self, n_var=30, difficulty_factors=(0.5, 0.5, 0.5), **kwargs):
        super().__init__(3, 7, difficulty_factors, n_var=n_var, **kwargs)

    def constraints(self, X, f0, f1, f2, g):
        a = 20.0
        b = 2.0 * self.eta - 1.0
        d = 0.5 if self.zeta != 0 else 0.0
        e = d - np.log(self.zeta) if self.zeta > 0 else 1e30
        r = 0.5 * self.gamma

        x_k = np.array([[1.0, 0.0, 0.0, 1.0 / np.sqrt(3.0)]])
        y_k = np.array([[0.0, 1.0, 0.0, 1.0 / np.sqrt(3.0)]])
        z_k = np.array([[0.0, 0.0, 1.0, 1.0 / np.sqrt(3.0)]])

        c = np.zeros((X.shape[0], 3 + x_k.shape[1]))
        c[:, 0] = np.sin(a * np.pi * X[:, 0]) - b
        c[:, 1] = np.cos(a * np.pi * X[:, 1]) - b
        if self.zeta == 1.0:
            c[:, 2:3] = 1e-4 - np.abs(e - g)
        else:
            c[:, 2:3] = (e - g) * (g - d)

        c[:, 3:] = (f0 - x_k) ** 2 + (f1 - y_k) ** 2 + (f2 - z_k) ** 2 - r**2
        return -1.0 * c

    def _evaluate(self, X, out, *args, **kwargs):
        X = np.clip(np.asarray(X, dtype=float), 0.0, 1.0)
        g = self.g2(X)
        f0 = X[:, 0:1] * X[:, 1:2] + g
        f1 = X[:, 1:2] * (1.0 - X[:, 0:1]) + g
        f2 = 1.0 - X[:, 1:2] + g
        out["F"] = np.column_stack([f0, f1, f2])
        out["G"] = self.constraints(X, f0, f1, f2, g)


class DASCMOP8(DASCMOP7):
    def __init__(self, n_var=30, difficulty_factors=(0.5, 0.5, 0.5), **kwargs):
        super().__init__(n_var=n_var, difficulty_factors=difficulty_factors, **kwargs)

    @staticmethod
    def objectives(X, g):
        f0 = np.cos(0.5 * np.pi * X[:, 0:1]) * np.cos(0.5 * np.pi * X[:, 1:2]) + g
        f1 = np.cos(0.5 * np.pi * X[:, 0:1]) * np.sin(0.5 * np.pi * X[:, 1:2]) + g
        f2 = np.sin(0.5 * np.pi * X[:, 0:1]) + g
        return np.column_stack([f0, f1, f2])

    def _evaluate(self, X, out, *args, **kwargs):
        X = np.clip(np.asarray(X, dtype=float), 0.0, 1.0)
        g = self.g2(X)
        F = self.objectives(X, g)
        out["F"] = F
        out["G"] = self.constraints(X, F[:, 0:1], F[:, 1:2], F[:, 2:3], g)


class DASCMOP9(DASCMOP8):
    def __init__(self, n_var=30, difficulty_factors=(0.5, 0.5, 0.5), **kwargs):
        super().__init__(n_var=n_var, difficulty_factors=difficulty_factors, **kwargs)

    def _evaluate(self, X, out, *args, **kwargs):
        X = np.clip(np.asarray(X, dtype=float), 0.0, 1.0)
        g = self.g3(X)
        F = self.objectives(X, g)
        out["F"] = F
        out["G"] = self.constraints(X, F[:, 0:1], F[:, 1:2], F[:, 2:3], g)


_CPU = [f"DASCMOP{i}" for i in range(1, 10)]
for _name in _CPU:
    _base = globals()[_name]
    globals()[f"{_name}_JAX"] = type(f"{_name}_JAX", (_base,), {})


__all__ = _CPU + [f"{n}_JAX" for n in _CPU]
