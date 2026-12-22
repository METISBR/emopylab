"""Inverted and minus benchmarks of Ishibuchi et al. (2017) and Horaguchi et al. (2026).

Negative objectives are minimized. Their reference fronts occur at maximal
distance and are not simply the negated fronts of the original problems.
"""

from __future__ import annotations

import numpy as np

from problems.many import dtlz, wfg
from problems.many._reference import inverse_angles, unit_grid


class _Inverted:
    def _evaluate(self, x, out, *args, **kwargs):
        super()._evaluate(x, out, *args, **kwargs)
        # The radius is 1+g for both spherical problems.
        f = out["F"]
        out["F"] = np.linalg.norm(f, axis=1, keepdims=True) - f

    def _calc_pareto_front(self, ref_dirs=None, n_pareto_points=200, **kwargs):
        dirs = dtlz._ensure_ref_dirs(ref_dirs, self.n_obj, n_pareto_points)
        return 1 - dtlz._pf_positive_sphere(dirs, self.n_obj)


class IDTLZ3(_Inverted, dtlz.DTLZ3):
    """Inverted spherical surface with multimodal distance."""


class IDTLZ4(_Inverted, dtlz.DTLZ4):
    """Inverted spherical surface with a power bias."""


class _Minus:
    def _evaluate(self, x, out, *args, **kwargs):
        super()._evaluate(x, out, *args, **kwargs)
        out["F"] = -out["F"]

    def _calc_pareto_set(self, *args, **kwargs):
        # The positive problem's optimal decisions would yield the wrong distance.
        return None


class _MinusDTLZ(_Minus):
    def _calc_pareto_front(self, ref_dirs=None, n_pareto_points=200, **kwargs):
        m = self.n_obj
        r = dtlz._ensure_ref_dirs(ref_dirs, m, n_pareto_points)
        g = self.max_component * (self.n_var - m + 1)
        if isinstance(self, (dtlz.DTLZ1, dtlz.IDTLZ1)):
            shape = (1-r)/2 if isinstance(self, dtlz.IDTLZ1) else r/2
        else:
            shape = dtlz._pf_positive_sphere(r, m)
            if isinstance(self, (dtlz.IDTLZ2, IDTLZ3, IDTLZ4)):
                shape = 1 - shape
            if isinstance(self, (dtlz.DTLZ5, dtlz.DTLZ6)):
                angle = np.pi / (4*(1+g))
                lo, hi = np.sin(angle), np.cos(angle)
                x = inverse_angles(shape, "spherical")
                c = np.cos(x[:, 1:]*np.pi/2)
                if m > 5:
                    x[:, 1:] = np.arccos(lo + (hi-lo)*c)*2/np.pi
                else:
                    x = x[((lo <= c) & (c <= hi)).all(axis=1)]
                shape = dtlz._obj_dtlz2_like(x, m, np.zeros(len(x)), np)
        return -(1+g)*shape


class MinusDTLZ1(_MinusDTLZ, dtlz.DTLZ1):
    max_component = 220.2602


class MinusDTLZ2(_MinusDTLZ, dtlz.DTLZ2):
    max_component = .25


class MinusDTLZ3(_MinusDTLZ, dtlz.DTLZ3):
    max_component = 220.2602


class MinusDTLZ4(_MinusDTLZ, dtlz.DTLZ4):
    max_component = .25


class MinusDTLZ5(_MinusDTLZ, dtlz.DTLZ5):
    max_component = .25


class MinusDTLZ6(_MinusDTLZ, dtlz.DTLZ6):
    max_component = 1.


class MinusDTLZ7(dtlz.DTLZ7):
    def _evaluate(self, x, out, *args, **kwargs):
        x = np.clip(x, self.xl, self.xu)
        radius = 2 + 9*x[:, self.n_obj-1:].mean(axis=1)
        out["F"] = self._objectives(x[:, :self.n_obj-1], radius)

    def _objectives(self, x, radius):
        # The sine term acts on the already negated coordinates.
        last = -self.n_obj*radius - (x*(1-np.sin(3*np.pi*x))).sum(axis=1)
        return np.column_stack((-x, last))

    def _calc_pareto_front(self, ref_dirs=None, n_pareto_points=200, **kwargs):
        d = self.n_obj-1
        n = max(2, n_pareto_points)
        intervals = max(1, int(np.ceil(n**(1/d))) - 1)
        t = unit_grid(n, d)
        x = np.where(t == 1, 1, .541091 + t*(.581368-.541091)*intervals/max(1, intervals-1))
        return self._objectives(x, 11.)


class MinusIDTLZ1(_MinusDTLZ, dtlz.IDTLZ1):
    max_component = 220.2602


class MinusIDTLZ2(_MinusDTLZ, dtlz.IDTLZ2):
    max_component = .25


class MinusIDTLZ3(_MinusDTLZ, IDTLZ3):
    max_component = 220.2602


class MinusIDTLZ4(_MinusDTLZ, IDTLZ4):
    max_component = .25


class _MinusWFG(_Minus):
    def __init__(self, n_var=None, n_obj=3, k=None, **kwargs):
        m = max(2, int(n_obj))
        k = m-1 if k is None else int(k)
        d = int(n_var) if n_var is not None else k+10
        if isinstance(self, (wfg.WFG2, wfg.WFG3)):
            d += (d-k) % 2
        super().__init__(n_var=d, n_obj=m, k=k, **kwargs)

    def _calc_pareto_front(self, ref_dirs=None, n_pareto_points=200, **kwargs):
        r = dtlz._ensure_ref_dirs(ref_dirs, self.n_obj, n_pareto_points)
        return -(1 + self.S*self._reference_shape(r, n_pareto_points))

    def _reference_shape(self, r, n):
        return dtlz._pf_positive_sphere(r, self.n_obj)


class MinusWFG1(_MinusWFG, wfg.WFG1):
    def _reference_shape(self, r, n):
        angles = inverse_angles(r, "convex")
        weight = r[:, -1]/np.maximum(r[:, -2], 1e-15)
        if self.n_obj > 2:
            weight *= 1 - np.sin(angles[:, 1]*np.pi/2)
        grid = np.linspace(0, 1, 10001)
        convex = 1 - np.cos(grid*np.pi/2)
        mixed = wfg._shape_mixed(grid)
        # Resolve one direction at a time to avoid a large residual matrix.
        for i, ratio in enumerate(weight):
            residual = np.abs(ratio*convex - mixed)
            angles[i, 0] = grid[np.argpartition(residual, 9)[:10].min()]
        cols = [wfg._shape_convex(angles, j) for j in range(1, self.n_obj)]
        return np.column_stack([*cols, wfg._shape_mixed(angles[:, 0])])


class MinusWFG2(_MinusWFG, wfg.WFG2):
    def _reference_shape(self, r, n):
        x = unit_grid(n, self.n_obj-1)
        x[:, 0] = .9 + .1*x[:, 0]
        cols = [wfg._shape_convex(x, j) for j in range(1, self.n_obj)]
        return np.column_stack([*cols, wfg._shape_disconnected(x[:, 0])])


class MinusWFG3(_MinusWFG, wfg.WFG3):
    def _reference_shape(self, r, n):
        return r


class MinusWFG4(_MinusWFG, wfg.WFG4):
    """Multimodal shape transformation."""


class MinusWFG5(_MinusWFG, wfg.WFG5):
    """Deceptive shape transformation."""


class MinusWFG6(_MinusWFG, wfg.WFG6):
    """Nonseparable reduction."""


class MinusWFG7(_MinusWFG, wfg.WFG7):
    """Parameter-dependent position variables."""


class MinusWFG8(_MinusWFG, wfg.WFG8):
    """Parameter-dependent distance variables."""


class MinusWFG9(_MinusWFG, wfg.WFG9):
    """Nonseparable reduction with deceptive and multimodal shifts."""
