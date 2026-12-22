"""
Standalone Result and Meta representations (EmoPyLab 2026).
"""

from __future__ import annotations

import copy
from typing import Any, Optional

import numpy as np


class Result:
    """The resulting object of an optimization run."""

    def __init__(self) -> None:
        super().__init__()
        self.opt: Optional[np.ndarray] = None
        self.success: Optional[bool] = None
        self.message: Optional[str] = None
        self.problem: Optional[object] = None
        self.archive: Optional[object] = None
        self.pf: Optional[np.ndarray] = None
        self.algorithm: Optional[object] = None
        self.pop: Optional[np.ndarray] = None
        self.X: Optional[np.ndarray] = None
        self.F: Optional[np.ndarray] = None
        self.CV: Optional[np.ndarray] = None
        self.G: Optional[np.ndarray] = None
        self.H: Optional[np.ndarray] = None
        self.feasible: Optional[np.ndarray] = None
        self.start_time: Optional[float] = None
        self.end_time: Optional[float] = None
        self.exec_time: Optional[float] = None
        self.history: list[object] = []
        self.data: Optional[object] = None

    @property
    def cv(self) -> Optional[object]:
        return self.CV[0] if self.CV is not None and len(self.CV) > 0 else None

    @property
    def f(self) -> Optional[object]:
        return self.F[0] if self.F is not None and len(self.F) > 0 else None

    @property
    def feas(self) -> bool:
        cv_val = self.cv
        if cv_val is None:
            return True
        return bool(np.all(np.asarray(cv_val) <= 0))


class Meta:
    """Delegation proxy base class."""

    def __init__(
        self, obj: object, copy_obj: bool = True, clazz: Optional[type] = None
    ) -> None:
        if clazz is None:
            clazz = self.__class__

        wrapped = obj
        if copy_obj:
            wrapped = copy.deepcopy(wrapped)

        dynamic_class = type(
            clazz.__name__,
            tuple([clazz] + wrapped.__class__.mro()),
            {},
        )
        setattr(self, "__class__", dynamic_class)
        self.__dict__ = wrapped.__dict__
        self.__object__ = obj
        self.__super__ = wrapped
