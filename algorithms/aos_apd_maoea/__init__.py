"""AOS-APD-MaOEA — adaptive operator selection and angle-penalized distance
for many-objective evolutionary optimization.

Exports
-------
- ``AOSAPDMaOEA`` — main algorithm class (EmoPyLab-compatible).
- ``llm_sbx``, ``llm_de``, ``llm_perturb``, ``acor_mixture`` — variation operators.
- ``UCB1OperatorBandit`` — contextual bandit for dynamic operator selection.
"""

from .bandit import UCB1OperatorBandit
from .aos_apd_maoea import ALGORITHM_FLAGS, AOSAPDMaOEA
from .operators import (
    OPERATOR_NAMES,
    acor_mixture,
    apply_operator,
    llm_de,
    llm_perturb,
    llm_sbx,
)

__all__ = [
    "ALGORITHM_FLAGS",
    "AOSAPDMaOEA",
    "OPERATOR_NAMES",
    "UCB1OperatorBandit",
    "acor_mixture",
    "apply_operator",
    "llm_de",
    "llm_perturb",
    "llm_sbx",
]
