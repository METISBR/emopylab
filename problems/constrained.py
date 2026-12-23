"""EmoPyLab Native Constrained and Real-World Benchmark Problems.

Includes C-DTLZ, Welded Beam Design, and Pressure Vessel Design.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from core.tensor.backend import get_array_module, hstack, to_device, to_numpy
from core.tensor.problem import TensorProblem


class CDTLZ2(TensorProblem):
    """Constrained DTLZ2 benchmark with non-linear spherical boundary constraint."""

    def __init__(self, n_var: int = 12, n_obj: int = 3, r: float = 0.5) -> None:
        super().__init__(n_var=n_var, n_obj=n_obj, n_ieq_constr=1, xl=0.0, xu=1.0)
        self.r = float(r)

    def _evaluate(self, X: Any) -> tuple[Any, Optional[Any]]:
        xp = get_array_module()
        X_M = X[:, self.n_obj - 1 :]
        g = xp.sum((X_M - 0.5) ** 2, axis=1, keepdims=True)

        f = []
        for i in range(self.n_obj):
            val = 1.0 + g
            for j in range(self.n_obj - i - 1):
                val = val * xp.cos(X[:, j : j + 1] * np.pi * 0.5)
            if i > 0:
                val = val * xp.sin(X[:, self.n_obj - i - 1 : self.n_obj - i] * np.pi * 0.5)
            f.append(val)

        F = hstack(f)

        # Constraint: (sum(f_m^2) - r^2) <= 0
        f_norm_sq = xp.sum(F ** 2, axis=1, keepdims=True)
        G = -(f_norm_sq - (self.r ** 2))

        return F, G


class WeldedBeam(TensorProblem):
    """Welded Beam Design Problem (2 Objectives, 4 Variables, 4 Constraints)."""

    def __init__(self) -> None:
        xl = np.array([0.125, 0.1, 0.1, 0.125], dtype=np.float32)
        xu = np.array([5.0, 10.0, 10.0, 5.0], dtype=np.float32)
        super().__init__(n_var=4, n_obj=2, n_ieq_constr=4, xl=xl, xu=xu)

    def _evaluate(self, X: Any) -> tuple[Any, Optional[Any]]:
        xp = get_array_module()
        x1 = X[:, 0:1]  # h
        x2 = X[:, 1:2]  # l
        x3 = X[:, 2:3]  # t
        x4 = X[:, 3:4]  # b
        f1 = 1.10471 * (x1 ** 2) * x2 + 0.04811 * x3 * x4 * (14.0 + x2)
        f2 = 2.1952 / ((x3 ** 3) * x4)

        F = hstack([f1, f2])

        # Constraints (shear stress, bending stress, geometry, buckling)
        r2 = x2 ** 2 / 4.0 + ((x1 + x3) / 2.0) ** 2
        t1 = 6000.0 / (np.sqrt(2.0) * x1 * x2)
        t2 = 6000.0 * (14.0 + x2 / 2.0) * xp.sqrt(r2) / (np.sqrt(2.0) * x1 * x2 * (x2 ** 2 / 12.0 + ((x1 + x3) / 2.0) ** 2))
        g1 = 13600.0 - xp.sqrt(t1 ** 2 + t2 ** 2 + t1 * t2 * x2 / xp.sqrt(r2))
        g2 = 30000.0 - (504000.0 / (x4 * (x3 ** 2)))
        g3 = x4 - x1
        g4 = 64746.022 * (1.0 - 0.0282346 * x3) * x3 * (x4 ** 3) - 6000.0

        G = hstack([-g1, -g2, -g3, -g4])
        return F, G


class WeldedBeam4Obj(TensorProblem):
    """Canonical Welded Beam Design (Ray & Liew 2002): 4 objectives, 4 variables, 7 inequality constraints.

    Variables x = [h, l, t, b] (weld thickness, weld length, beam height, beam width), in inches.
    Objectives (all minimised): f1 fabrication cost, f2 weld shear stress tau, f3 beam bending stress sigma,
    f4 end deflection delta. Constraints are returned as g <= 0 (feasible).
    """

    P = 6000.0       # applied load (lb)
    L = 14.0         # beam overhang (in)
    E = 30.0e6       # Young modulus (psi)
    G_MOD = 12.0e6   # shear modulus (psi)
    TAU_MAX = 13600.0
    SIGMA_MAX = 30000.0
    DELTA_MAX = 0.25

    def __init__(self) -> None:
        xl = np.array([0.125, 0.1, 0.1, 0.125], dtype=np.float32)
        xu = np.array([5.0, 10.0, 10.0, 5.0], dtype=np.float32)
        super().__init__(n_var=4, n_obj=4, n_ieq_constr=7, xl=xl, xu=xu)

    def _evaluate(self, X: Any) -> tuple[Any, Optional[Any]]:
        xp = get_array_module()
        h = X[:, 0:1]
        l = X[:, 1:2]
        t = X[:, 2:3]
        b = X[:, 3:4]
        P, L = self.P, self.L

        # Shear stress in the weld (primary + secondary torsional component).
        M = P * (L + l / 2.0)
        R = xp.sqrt(l ** 2 / 4.0 + ((h + t) / 2.0) ** 2)
        J = 2.0 * (np.sqrt(2.0) * h * l * (l ** 2 / 12.0 + ((h + t) / 2.0) ** 2))
        tau_p = P / (np.sqrt(2.0) * h * l)
        tau_s = M * R / J
        tau = xp.sqrt(tau_p ** 2 + 2.0 * tau_p * tau_s * l / (2.0 * R) + tau_s ** 2)

        f1 = 1.10471 * (h ** 2) * l + 0.04811 * t * b * (L + l)
        f2 = tau
        f3 = 6.0 * P * L / (b * t ** 2)
        f4 = 4.0 * P * L ** 3 / (self.E * t ** 3 * b)
        F = hstack([f1, f2, f3, f4])

        P_c = (4.013 * self.E * xp.sqrt(t ** 2 * b ** 6 / 36.0) / (L ** 2)) * (
            1.0 - (t / (2.0 * L)) * np.sqrt(self.E / (4.0 * self.G_MOD))
        )
        g1 = tau - self.TAU_MAX
        g2 = f3 - self.SIGMA_MAX
        g3 = h - b
        g4 = 0.10471 * (h ** 2) + 0.04811 * t * b * (L + l) - 5.0
        g5 = 0.125 - h
        g6 = f4 - self.DELTA_MAX
        g7 = P - P_c
        G = hstack([g1, g2, g3, g4, g5, g6, g7])
        return F, G
