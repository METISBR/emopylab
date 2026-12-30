"""
Standalone implementation of Individual and constraint violation utilities (EmoPyLab 2026).
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any, Optional, Tuple, Union, TypedDict
from warnings import warn
import numpy as np

__all__ = [
    "default_config",
    "Individual",
    "calc_cv",
    "constr_to_cv",
]

class ConstraintConfig(TypedDict, total=False):
    scale: Optional[float]
    eps: float
    pow: Optional[float]
    func: Callable[[np.ndarray], object]

_MISSING = object()


class IndividualConfig(TypedDict, total=False):
    cache: bool
    cv_eps: float
    cv_ieq: ConstraintConfig
    cv_eq: ConstraintConfig


def default_config() -> IndividualConfig:
    """Get default constraint violation configuration settings."""
    cv_ieq: ConstraintConfig = {"scale": None, "eps": 0.0, "pow": None, "func": np.sum}
    cv_eq: ConstraintConfig = {"scale": None, "eps": 1e-4, "pow": None, "func": np.sum}
    return {"cache": True, "cv_eps": 0.0, "cv_ieq": cv_ieq, "cv_eq": cv_eq}


class Individual:
    """Base class representing an individual in population-based optimization."""

    default_config = staticmethod(default_config)

    config: IndividualConfig
    data: dict[str, object]
    _X: Optional[np.ndarray]
    _F: Optional[np.ndarray]
    _G: Optional[np.ndarray]
    _H: Optional[np.ndarray]
    _dF: Optional[np.ndarray]
    _dG: Optional[np.ndarray]
    _dH: Optional[np.ndarray]
    _ddF: Optional[np.ndarray]
    _ddG: Optional[np.ndarray]
    _ddH: Optional[np.ndarray]
    _CV: Optional[np.ndarray]
    _FEAS: Optional[np.ndarray]
    evaluated: Optional[set[object]]

    def __init__(
        self,
        config: Optional[IndividualConfig] = None,
        **kwargs: object,
    ) -> None:
        empty = np.array([])
        self._X = empty
        self._F = empty
        self._G = empty
        self._H = empty
        self._dF = empty
        self._dG = empty
        self._dH = empty
        self._ddF = empty
        self._ddG = empty
        self._ddH = empty
        self._CV = None
        self._FEAS = None
        self.evaluated = set()

        self.reset()
        self.data = {}

        if config is None:
            config = Individual.default_config()
        self.config = config

        for k, v in kwargs.items():
            if k in self.__dict__:
                self.__dict__[k] = v
            elif "_" + k in self.__dict__:
                self.__dict__["_" + k] = v
            else:
                self.data[k] = v

    def reset(self, data: bool = True) -> None:
        empty = np.array([])
        self._X = empty
        self._F = empty
        self._G = empty
        self._H = empty
        self._dF = empty
        self._dG = empty
        self._dH = empty
        self._ddF = empty
        self._ddG = empty
        self._ddH = empty
        self._CV = None
        self._FEAS = None
        if data:
            self.data = {}
        self.evaluated = set()

    def has(self, key: str) -> bool:
        return hasattr(self.__class__, key) or key in self.data or hasattr(self, key)

    # -------------------------------------------------------
    # Values
    # -------------------------------------------------------

    @property
    def X(self) -> Optional[np.ndarray]:
        if isinstance(self._X, np.ndarray) and self._X.ndim > 1:
            return self._X.squeeze()
        return self._X

    @X.setter
    def X(self, value: Optional[np.ndarray]) -> None:
        if isinstance(value, np.ndarray):
            if value.ndim > 1:
                value = np.squeeze(value)
            if value.ndim == 0:
                value = np.array([value])
        self._X = value

    @property
    def F(self) -> Optional[np.ndarray]:
        if isinstance(self._F, np.ndarray) and self._F.ndim > 1:
            return self._F.squeeze()
        return self._F

    @F.setter
    def F(self, value: Optional[np.ndarray]) -> None:
        if isinstance(value, np.ndarray):
            if value.ndim > 1:
                value = np.squeeze(value)
            if value.ndim == 0:
                value = np.array([value])
        self._F = value

    @property
    def G(self) -> Optional[np.ndarray]:
        if isinstance(self._G, np.ndarray) and self._G.ndim > 1:
            return self._G.squeeze()
        return self._G

    @G.setter
    def G(self, value: Optional[np.ndarray]) -> None:
        if isinstance(value, np.ndarray):
            if value.ndim > 1:
                value = np.squeeze(value)
            if value.ndim == 0:
                value = np.array([value])
        self._G = value

    @property
    def H(self) -> Optional[np.ndarray]:
        if isinstance(self._H, np.ndarray) and self._H.ndim > 1:
            return self._H.squeeze()
        return self._H

    @H.setter
    def H(self, value: Optional[np.ndarray]) -> None:
        if isinstance(value, np.ndarray):
            if value.ndim > 1:
                value = np.squeeze(value)
            if value.ndim == 0:
                value = np.array([value])
        self._H = value
    @property
    def CV(self) -> Optional[np.ndarray]:
        config = self.config
        cache = config.get("cache", True)

        if cache and self._CV is not None:
            return self._CV
        else:
            # Aggregate CV of one individual is a length-1 vector (scalar per individual).
            self._CV = np.asarray(calc_cv(G=self.G, H=self.H, config=config), dtype=float).reshape(-1)[:1]
            return self._CV

    @CV.setter
    def CV(self, value: Optional[np.ndarray]) -> None:
        self._CV = value

    @property
    def FEAS(self) -> Union[np.ndarray, bool, None]:
        if self._FEAS is not None:
            return self._FEAS
        eps = self.config.get("cv_eps", 0.0)
        cv = self.CV
        return cv is not None and bool(np.all(cv <= eps))

    @FEAS.setter
    def FEAS(self, value: Optional[np.ndarray]) -> None:
        self._FEAS = np.asarray(value, dtype=bool)

    # -------------------------------------------------------
    # Gradients & Hessians
    # -------------------------------------------------------

    @property
    def dF(self) -> Optional[np.ndarray]:
        return self._dF

    @dF.setter
    def dF(self, value: Optional[np.ndarray]) -> None:
        self._dF = value

    @property
    def dG(self) -> Optional[np.ndarray]:
        return self._dG

    @dG.setter
    def dG(self, value: Optional[np.ndarray]) -> None:
        self._dG = value

    @property
    def dH(self) -> Optional[np.ndarray]:
        return self._dH

    @dH.setter
    def dH(self, value: Optional[np.ndarray]) -> None:
        self._dH = value

    @property
    def ddF(self) -> Optional[np.ndarray]:
        return self._ddF

    @ddF.setter
    def ddF(self, value: Optional[np.ndarray]) -> None:
        self._ddF = value

    @property
    def ddG(self) -> Optional[np.ndarray]:
        return self._ddG

    @ddG.setter
    def ddG(self, value: Optional[np.ndarray]) -> None:
        self._ddG = value

    @property
    def ddH(self) -> Optional[np.ndarray]:
        return self._ddH

    @ddH.setter
    def ddH(self, value: Optional[np.ndarray]) -> None:
        self._ddH = value

    # -------------------------------------------------------
    # Convenience
    # -------------------------------------------------------

    @property
    def x(self) -> Optional[np.ndarray]:
        return self.X

    @property
    def f(self) -> Optional[float]:
        return self.F[0] if self.F is not None and len(self.F) > 0 else None

    @property
    def cv(self) -> Union[float, None]:
        if self.CV is None:
            return None
        return float(np.asarray(self.CV, dtype=float).reshape(-1)[0])

    @property
    def feas(self) -> bool:
        feas = self.FEAS
        if isinstance(feas, np.ndarray) and feas.size > 0:
            return bool(feas[0])
        return True

    @property
    def feasible(self) -> Union[np.ndarray, bool, None]:
        warn(
            "The ``feasible`` property for ``Individual`` is deprecated, use ``FEAS`` instead",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.FEAS

    # -------------------------------------------------------
    # Methods
    # -------------------------------------------------------

    def set_by_dict(self, **kwargs: Any) -> None:
        for k, v in kwargs.items():
            self.set(k, v)

    def set(self, key: str, value: object) -> Individual:
        if hasattr(type(self), key) or hasattr(self, key):  # the class first: reading a property may compute it
            setattr(self, key, value)
        else:
            self.data[key] = value
        return self

    def get(self, *keys: str) -> Union[tuple[object, ...], object, None]:
        ret = []
        for key in keys:
            if key in ("feasible", "FEAS"):
                v = self.FEAS
            else:
                v = getattr(self, key, _MISSING)
                if v is _MISSING:
                    v = getattr(self, "_" + key, _MISSING)
                if v is _MISSING:
                    v = self.data.get(key)
            ret.append(v)

        if len(ret) == 1:
            return ret[0]
        else:
            return tuple(ret)

    def duplicate(self, key: str, new_key: str) -> None:
        self.set(new_key, self.get(key))

    def new(self) -> Individual:
        return self.__class__()

    def copy(self, other: Optional[Individual] = None, deep: bool = True) -> Individual:
        obj = self.new()
        src = self if other is None else other
        if deep:
            obj.__dict__ = copy.deepcopy(src.__dict__)
        else:
            obj.__dict__ = copy.copy(src.__dict__)
        return obj


def calc_cv(
    G: Optional[np.ndarray] = None,
    H: Optional[np.ndarray] = None,
    config: Optional[IndividualConfig] = None,
) -> np.ndarray:
    """Calculate constraint violation."""
    if G is None:
        G = np.array([])
    if H is None:
        H = np.array([])
    if len(G) == 0 and len(H) == 0:
        return np.array([0.0])
    if config is None:
        config = Individual.default_config()

    if G is None or len(G) == 0:
        ieq_cv = [0.0]
    elif G.ndim == 1:
        ieq_cv = [constr_to_cv(G, **config.get("cv_ieq", {}))]
    else:
        ieq_cv = [constr_to_cv(g, **config.get("cv_ieq", {})) for g in G]

    if H is None or len(H) == 0:
        eq_cv = [0.0]
    elif H.ndim == 1:
        eq_cv = [constr_to_cv(np.abs(H), **config.get("cv_eq", {}))]
    else:
        eq_cv = [constr_to_cv(np.abs(h), **config.get("cv_eq", {})) for h in H]

    return np.array(ieq_cv) + np.array(eq_cv)


def constr_to_cv(
    c: Optional[np.ndarray],
    eps: float = 0.0,
    scale: Optional[float] = None,
    pow: Optional[float] = None,
    func: Callable[[np.ndarray], object] = np.mean,
) -> float:
    """Convert raw constraint vector to aggregated violation float."""
    if c is None or len(c) == 0:
        return 0.0

    c = np.maximum(0.0, c - eps)
    if scale is not None:
        c = c / scale
    if pow is not None:
        c = c ** pow

    return float(np.asarray(func(c)).item())
