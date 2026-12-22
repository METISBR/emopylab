"""Constrained real-parameter optimization competition benchmarks.

R. Mallipeddi and P. N. Suganthan, CEC 2010 competition definitions (2010).
G. Wu, R. Mallipeddi and P. N. Suganthan, CEC 2017 competition definitions (2016).
Shift and rotation tables are separate data inputs. Equality residuals use
the competition tolerance and the G <= 0 convention of the local evaluator.
"""

from __future__ import annotations

import numpy as np
from scipy.io import loadmat

from core.problem import Problem
from problems.single._data import benchmark_path


def _sum(z):
    return z.sum(axis=1)


def _equal(residual):
    return np.abs(residual) - 1.e-4


def _rastrigin(z):
    return _sum(z**2 + 10*(1-np.cos(2*np.pi*z)))


def _griewank(z):
    idx = np.sqrt(np.arange(1, z.shape[1]+1))
    return _sum(z**2)/4000 - np.prod(np.cos(z/idx), axis=1) + 1


def _chain(z):
    return _sum((z[:, :-1]**2 - z[:, 1:])**2)


def _rosenbrock(z):
    return 100*_chain(z) + _sum((z[:, :-1]-1)**2)


def _difference(z):
    return _sum(np.diff(z, axis=1)**2)


def _competition_2010(i, z, rotation):
    d = z.shape[1]
    if i == 1:
        c = np.cos(z)**2
        denom = np.sqrt(_sum(np.arange(1, d+1)*z**2))
        return -np.abs(_sum(c**2)-2*c.prod(axis=1))/denom, (.75-z.prod(axis=1), _sum(z)-7.5*d)
    if i == 2:
        value = _rastrigin(z)/d
        return z.max(axis=1), (10-value, value-15, _equal(_rastrigin(z-.5)/d - 20))
    if i == 3:
        gap = _difference(z)
        return 100*gap + _sum((z[:, :-1]-1)**2), (_equal(gap),)
    if i == 4:
        cosine = _sum(z*np.cos(np.sqrt(np.abs(z))))/d
        return z.max(axis=1), (_equal(cosine), _equal(_difference(z[:, :d//2])),
                               _equal(_chain(z[:, d//2:])), _equal(_sum(z)))
    if i in (5, 6):
        y = z if i == 5 else (z+483.6106) @ rotation - 483.6106
        root = np.sqrt(np.abs(y))
        return z.max(axis=1), (_equal(_sum(y*np.sin(root))/d), _equal(_sum(y*np.cos(root/2))/d))
    if i in (7, 8):
        y = z if i == 7 else z @ rotation
        residual = .5 - np.exp(-.1*np.sqrt(_sum(y**2)/d)) - 3*np.exp(_sum(np.cos(.1*y))/d) + np.e
        constraints = (residual,) if i == 7 else (_equal(_sum(y*np.sin(np.sqrt(np.abs(y))))/d), residual)
        return _rosenbrock(z+1), constraints
    if i in (9, 10):
        y = z if i == 9 else z @ rotation
        return _rosenbrock(z+1), (_equal(_sum(y*np.sin(np.sqrt(np.abs(y))))),)
    if i == 11:
        y = z @ rotation
        return -_sum(y*np.cos(2*np.sqrt(np.abs(y))))/d, (_equal(_rosenbrock(z+1)),)
    if i == 12:
        return _sum(z*np.sin(np.sqrt(np.abs(z)))), (_equal(_chain(z)), _sum(z-100*np.cos(.1*z)+10))
    if i == 13:
        return -_sum(z*np.sin(np.sqrt(np.abs(z))))/d, (
            _sum(z**2)/(100*d)-50, 50*_sum(np.sin(np.pi*z/50))/d, 75-50*_griewank(z))
    if i in (14, 15):
        y = z if i == 14 else z @ rotation
        root = np.sqrt(np.abs(y))
        cosine = _sum(y*np.cos(root))
        return _rosenbrock(z+1), (-cosine-d, cosine-d, _sum(y*np.sin(root))-10*d)
    if i == 16:
        return _griewank(z), (_sum(z**2-100*np.cos(np.pi*z)+10), z.prod(axis=1),
                               _equal(_sum(z*np.sin(np.sqrt(np.abs(z))))))
    if i == 17:
        return _difference(z), (z.prod(axis=1), _sum(z), _equal(_sum(z*np.sin(4*np.sqrt(np.abs(z))))))
    if i == 18:
        # The reference fills columns 1 and 3. Keep the zero middle column.
        residual = -_sum(z*np.sin(np.sqrt(np.abs(z))))/d
        return _difference(z), (residual, np.zeros(len(z)), _equal(residual))
    raise ValueError(f"Invalid 2010 instance {i}")


def _competition_2017(i, z, rotation):
    if i > 20:
        # The final eight problems are rotated versions of problems 12–19.
        z = z @ rotation.T
        i -= 9
    d = z.shape[1]
    if i <= 3:
        y = z @ rotation.T if i == 2 else z
        g = _sum(y**2 - 5000*np.cos(.1*np.pi*y) - 4000)
        constraints = (g,) if i < 3 else (g, _equal(_sum(z*np.sin(.1*np.pi*z))))
        return _sum(z.cumsum(axis=1)**2), constraints
    if i == 4:
        return _rastrigin(z), (-_sum(z*np.sin(2*z)), _sum(z*np.sin(z)))
    if i == 5:
        rotated = [z @ mat.T for mat in rotation]
        return _rosenbrock(z), tuple(_sum(y**2-50*np.cos(2*np.pi*y)-40) for y in rotated)
    if i == 6:
        terms = (np.sin(z), np.sin(np.pi*z), np.cos(z), np.cos(np.pi*z), np.sin(2*np.sqrt(np.abs(z))))
        return _rastrigin(z), tuple(_equal(_sum(z*t)) for t in terms)
    if i == 7:
        return _sum(z*np.sin(z)), (_equal(_sum(z-100*np.cos(z/2)+100)),)
    if i == 8:
        return z.max(axis=1), tuple(_equal(_sum(z[:, offset::2].cumsum(axis=1)**2)) for offset in (0, 1))
    if i == 9:
        return z.max(axis=1), (z[:, 1::2].prod(axis=1), _equal(_chain(z[:, ::2])))
    if i == 10:
        return z.max(axis=1), (_equal(_sum(z.cumsum(axis=1)**2)), _equal(_difference(z)))
    if i == 11:
        return _sum(z), (z.prod(axis=1), _equal(_difference(z)))
    if i == 12:
        return _rastrigin(z), (4-_sum(np.abs(z)), _sum(z**2)-4)
    if i == 13:
        return _rosenbrock(z), (_rastrigin(z)-100, _sum(z)-2*d, 5-_sum(z))
    if i == 14:
        f = 20*(1-np.exp(-.2*np.sqrt(_sum(z**2)/d))) - np.exp(_sum(np.cos(2*np.pi*z))/d) + np.e
        return f, (_sum(z[:, 1:]**2)+1-np.abs(z[:, 0]), _equal(_sum(z**2)-4))
    if i in (15, 16):
        f = np.max(np.abs(z), axis=1) if i == 15 else _sum(np.abs(z))
        t = np.cos(f)+np.sin(f)
        residual = t if i == 15 else t**2 - np.exp(t) - 1 + np.e
        return f, (_sum(z**2) - 100*d, _equal(residual))
    if i == 17:
        norm = _sum(z**2)
        signs = np.sign(np.abs(z)-norm[:, None]+z**2-1)
        return _griewank(z), (1-_sum(signs), _equal(norm-4*d))
    if i == 18:
        # Halfway ties round away from zero.
        rounded = np.sign(z)*np.floor(2*np.abs(z)+.5)/2
        f = _rastrigin(np.where(np.abs(z) < .5, z, rounded))
        residual = 100*_chain(z) + np.prod(np.sin(np.pi*(z-1))**2, axis=1)
        return f, (1-_sum(np.abs(z)), _sum(z**2)-100*d, _equal(residual))
    if i == 19:
        f = _sum(np.sqrt(np.abs(z))+2*np.sin(z**3))
        radii = np.hypot(z[:, :-1], z[:, 1:])
        return f, (10*((d-1)*np.exp(5)-_sum(np.exp(-.2*radii))), _sum(np.sin(2*z)**2)-.5*d)
    if i == 20:
        r = np.hypot(z, np.roll(z, -1, axis=1))
        f = _sum(.5+(np.sin(r)**2-.5)/(1+.001*r)**2)
        c = np.cos(_sum(z))
        return f, (c**2-.25*c-.125, np.exp(c)-np.exp(.25))
    raise ValueError(f"Invalid 2017 instance {i}")


class _ConstrainedCEC(Problem):
    """Competition-specific shift and optional coordinate rotation."""

    def __init__(self, n_var=10, n_obj=1, **kwargs):
        if n_obj not in (None, 1):
            raise ValueError("Constrained CEC problems have a single objective")
        year, i = self.year, self.index
        d = 10 if n_var is None else int(n_var)
        if d < 2:
            raise ValueError("Expected at least two decision variables")
        entry = i if year == 2010 else min(i, 12)
        file = benchmark_path(f"CEC {year}/CEC{year}.mat")
        data = loadmat(file, squeeze_me=True, struct_as_record=False)["Data"][entry-1]
        self.rotation = None
        if year == 2010:
            shift = getattr(data, "O", data)
            if hasattr(data, "M_10"):
                d = 30 if d >= 30 else 10
                self.rotation = getattr(data, f"M_{d}")
            if i == 4 and min(d, len(shift)) % 2:
                raise ValueError("CEC2010_F4 requires two equal-sized blocks")
        else:
            shift = getattr(data, "o", data)
            if i in (2, 5) or i > 20:
                d = max(k for k in (10, 30, 50, 100) if k <= max(10, d))
                if i == 5:
                    self.rotation = (getattr(data, f"M1_{d}"), getattr(data, f"M2_{d}"))
                else:
                    self.rotation = getattr(data, f"M_{d}")
        d = min(d, len(shift))
        self.shift = shift[:d]
        lower = 0 if year == 2010 and i == 1 else -self.limit
        super().__init__(n_var=d, n_obj=1, n_ieq_constr=self.count, xl=lower,
                         xu=self.limit, vtype=float, **kwargs)

    def _evaluate(self, x, out, *args, **kwargs):
        z = np.asarray(x, dtype=float)-self.shift
        fn = _competition_2010 if self.year == 2010 else _competition_2017
        f, constraints = fn(self.index, z, self.rotation)
        out["F"] = f[:, None]
        out["G"] = np.column_stack(constraints)


class CEC2010_F1(_ConstrainedCEC):
    year, index, limit, count = 2010, 1, 10, 2


class CEC2010_F2(_ConstrainedCEC):
    year, index, limit, count = 2010, 2, 5.12, 3


class CEC2010_F3(_ConstrainedCEC):
    year, index, limit, count = 2010, 3, 1000, 1


class CEC2010_F4(_ConstrainedCEC):
    year, index, limit, count = 2010, 4, 50, 4


class CEC2010_F5(_ConstrainedCEC):
    year, index, limit, count = 2010, 5, 600, 2


class CEC2010_F6(_ConstrainedCEC):
    year, index, limit, count = 2010, 6, 600, 2


class CEC2010_F7(_ConstrainedCEC):
    year, index, limit, count = 2010, 7, 140, 1


class CEC2010_F8(_ConstrainedCEC):
    year, index, limit, count = 2010, 8, 140, 2


class CEC2010_F9(_ConstrainedCEC):
    year, index, limit, count = 2010, 9, 500, 1


class CEC2010_F10(_ConstrainedCEC):
    year, index, limit, count = 2010, 10, 500, 1


class CEC2010_F11(_ConstrainedCEC):
    year, index, limit, count = 2010, 11, 100, 1


class CEC2010_F12(_ConstrainedCEC):
    year, index, limit, count = 2010, 12, 1000, 2


class CEC2010_F13(_ConstrainedCEC):
    year, index, limit, count = 2010, 13, 500, 3


class CEC2010_F14(_ConstrainedCEC):
    year, index, limit, count = 2010, 14, 1000, 3


class CEC2010_F15(_ConstrainedCEC):
    year, index, limit, count = 2010, 15, 1000, 3


class CEC2010_F16(_ConstrainedCEC):
    year, index, limit, count = 2010, 16, 10, 3


class CEC2010_F17(_ConstrainedCEC):
    year, index, limit, count = 2010, 17, 10, 3


class CEC2010_F18(_ConstrainedCEC):
    year, index, limit, count = 2010, 18, 50, 3


class CEC2017_F1(_ConstrainedCEC):
    year, index, limit, count = 2017, 1, 100, 1


class CEC2017_F2(_ConstrainedCEC):
    year, index, limit, count = 2017, 2, 100, 1


class CEC2017_F3(_ConstrainedCEC):
    year, index, limit, count = 2017, 3, 100, 2


class CEC2017_F4(_ConstrainedCEC):
    year, index, limit, count = 2017, 4, 10, 2


class CEC2017_F5(_ConstrainedCEC):
    year, index, limit, count = 2017, 5, 10, 2


class CEC2017_F6(_ConstrainedCEC):
    year, index, limit, count = 2017, 6, 20, 5


class CEC2017_F7(_ConstrainedCEC):
    year, index, limit, count = 2017, 7, 50, 1


class CEC2017_F8(_ConstrainedCEC):
    year, index, limit, count = 2017, 8, 100, 2


class CEC2017_F9(_ConstrainedCEC):
    year, index, limit, count = 2017, 9, 10, 2


class CEC2017_F10(_ConstrainedCEC):
    year, index, limit, count = 2017, 10, 100, 2


class CEC2017_F11(_ConstrainedCEC):
    year, index, limit, count = 2017, 11, 100, 2


class CEC2017_F12(_ConstrainedCEC):
    year, index, limit, count = 2017, 12, 100, 2


class CEC2017_F13(_ConstrainedCEC):
    year, index, limit, count = 2017, 13, 100, 3


class CEC2017_F14(_ConstrainedCEC):
    year, index, limit, count = 2017, 14, 100, 2


class CEC2017_F15(_ConstrainedCEC):
    year, index, limit, count = 2017, 15, 100, 2


class CEC2017_F16(_ConstrainedCEC):
    year, index, limit, count = 2017, 16, 100, 2


class CEC2017_F17(_ConstrainedCEC):
    year, index, limit, count = 2017, 17, 100, 2


class CEC2017_F18(_ConstrainedCEC):
    year, index, limit, count = 2017, 18, 100, 3


class CEC2017_F19(_ConstrainedCEC):
    year, index, limit, count = 2017, 19, 50, 2


class CEC2017_F20(_ConstrainedCEC):
    year, index, limit, count = 2017, 20, 100, 2


class CEC2017_F21(_ConstrainedCEC):
    year, index, limit, count = 2017, 21, 100, 2


class CEC2017_F22(_ConstrainedCEC):
    year, index, limit, count = 2017, 22, 100, 3


class CEC2017_F23(_ConstrainedCEC):
    year, index, limit, count = 2017, 23, 100, 2


class CEC2017_F24(_ConstrainedCEC):
    year, index, limit, count = 2017, 24, 100, 2


class CEC2017_F25(_ConstrainedCEC):
    year, index, limit, count = 2017, 25, 100, 2


class CEC2017_F26(_ConstrainedCEC):
    year, index, limit, count = 2017, 26, 100, 2


class CEC2017_F27(_ConstrainedCEC):
    year, index, limit, count = 2017, 27, 100, 3


class CEC2017_F28(_ConstrainedCEC):
    year, index, limit, count = 2017, 28, 50, 2
