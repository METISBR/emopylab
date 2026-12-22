# -*- coding: utf-8 -*-
"""AOS-APD-MaOEA — Many-objective evolutionary optimization with adaptive
operator selection (AOS) and angle-penalized distance (APD).

Authors
-------
Thiago Santos, Sebastiao Xavier (UFOP / METISBr).

Plugin
------
This file is consumed by the EmoPyLab plugin system.  The class
``AOSAPDMaOEA`` exposes the standard EmoPyLab ``Algorithm`` interface and is
swappable with ``NSGA3`` / ``RVEA`` / ``MOEAD`` in any benchmark
script.

Architecture (v2)
-----------------
AOS-APD-MaOEA combines four components:

1. **Operator Library** (``algorithms.aos_apd_maoea.operators``):
   - ``llm_sbx`` (Simulated Binary Crossover with dynamic ``eta_c``)
   - ``llm_de`` (Differential Evolution with dynamic ``F, CR``)
   - ``llm_perturb`` (Polynomial Mutation with dynamic ``eta_m``)
   - ``acor_mixture`` (Classical ACOR Gaussian-mixture kernel sampling)
2. **Contextual Multi-Armed Bandit** (``algorithms.aos_apd_maoea.bandit.UCB1OperatorBandit``):
   Dynamically selects the operator at each generation based on UCB1
   scores over recent hypervolume improvements.
3. **LLM Meta-Controller** (``core.llm.LocalLLMClient``):
   Queries the local model discovered in ``models/`` on search distress,
   with at least ``llm_period`` generations between episodes. The model proposes an operator
   preference and bounded changes to at most one operator-parameter or APD family per episode.
   The operator bandit keeps per-generation authority; a separate credit window tracks APD profiles.
4. **Angle-Penalized Environmental Selection (APD)**:
   RVEA-style selection with dimension-safe reference vectors that
   preserves both convergence and diversity across irregular fronts.
"""

from __future__ import annotations

import importlib
import json
import logging
import math
from collections import deque
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from core.algorithm import Algorithm
from core.population import Population
from operators.sampling.lhs import LatinHypercubeSampling
from operators.survival.rank_and_crowding.metrics import calc_crowding_distance
from util.nds.non_dominated_sorting import NonDominatedSorting
from util.ref_dirs import get_reference_directions
from operators.utility_functions.UniformPoint import UniformPoint

from .bandit import UCB1OperatorBandit
from .contract import CONTRACTS
from .operators import OPERATOR_NAMES, apply_operator
from .selection import credit_hypervolume, niching_indices, unit_hypercube_samples
from .regime import Regime, RegimeInfo, _niche_occupancy, _spread_ratio, detect_regime


logger = logging.getLogger(__name__)


class _PromptTemplate(str):
    """Prompt template with safe defaults for H1 geometric observables."""

    def format(self, *args: Any, **kwargs: Any) -> str:
        kwargs.setdefault("scale_anisotropy", 1.0)
        kwargs.setdefault("niche_occupancy", 0.0)
        kwargs.setdefault("spread_ratio", 0.0)
        return super().format(*args, **kwargs)


def _scale_anisotropy(F_nd: np.ndarray) -> float:
    """Dimensionless ratio max(span) / max(min(span), 1e-6) on a non-dominated front."""
    F = np.asarray(F_nd, dtype=float)
    if F.ndim != 2 or F.shape[0] < 2 or F.shape[1] == 0:
        return 1.0
    finite = F[np.all(np.isfinite(F), axis=1)]
    if finite.shape[0] < 2:
        return 1.0
    spans = np.max(finite, axis=0) - np.min(finite, axis=0)
    return float(max(float(np.max(spans)), 1e-6) / max(float(np.min(spans)), 1e-6))


# ---------------------------------------------------------------------------
# LLM Prompt Template (extended for operator selection + bandit feedback)
# ---------------------------------------------------------------------------
_LLM_PROMPT_TEMPLATE = _PromptTemplate("""Given multi-objective optimization state:
- Generation: {generation}, budget used: {progress:.3f}, Objectives: {n_obj}, Archive: {archive_size}/{pop_size}
- Reference directions: {ref_count}
- Stagnation count: {stagnation}
- Recent hypervolume trajectory (last {hv_window}): {hv_history}
- Operator reward history (window means): {bandit_means}
- Operator pulls inside the window: {bandit_counts} (total pulls: {bandit_total_pulls})
- Regime guidance: {guidance}
- Trigger reason: {trigger}
- APD status: {apd_status}
- Front geometry: scale_anisotropy={scale_anisotropy:.3g}, niche_occupancy={niche_occupancy:.3f}, spread_ratio={spread_ratio:.3f}
Propose support for the reported trigger. Output ONLY JSON in this format; omit fields you do not want to change:
{{"operator_choice": "llm_de", "operator_params": {{"F": 0.8, "CR": 0.9, "eta_c": 20.0, "eta_m": 20.0, "q": 1.0, "xi": 0.85}}, "apd_alpha": 2.0, "apd_profile": "convex_barrier", "topology_estimate": "multimodal"}}

Choices:
- "operator_choice": ["llm_sbx", "llm_de", "llm_perturb", "acor_mixture"]
- "apd_profile": ["convex_barrier", "sigmoidal_barrier", "exponential_barrier", "diversity_boost"]
- "topology_estimate": ["regular", "degenerate", "disconnected", "multimodal"]
""")

#: APD profile identifiers accepted from the supervisor.
APD_PROFILE_NAMES = ("convex_barrier", "sigmoidal_barrier", "exponential_barrier", "diversity_boost")
#: Topology estimates accepted from the supervisor.
TOPOLOGY_NAMES = ("regular", "degenerate", "disconnected", "multimodal")
#: Denominator floor of the relative-credit signal.
_CREDIT_EPS = 1e-6
#: Spread of the stagnation window that counts as no progress.
_STAGNATION_TOL = 1e-4

#: Operator parameter family governed by each variation arm; one family per supervised episode.
_OPERATOR_PARAM_FAMILIES: Dict[str, tuple[str, ...]] = {
    "llm_sbx": ("eta_c", "eta_m"),
    "llm_de": ("F", "CR"),
    "llm_perturb": ("eta_m",),
    "acor_mixture": ("q", "xi"),
}
#: Largest move of one scalar per episode, as a fraction of its admissible box.
_MAX_PARAM_STEP_FRACTION = 0.25


def _param_ranges(m_obj: int) -> Dict[str, tuple[float, float]]:
    """Admissible box of every supervised scalar, mirroring ``Fallback.Admissible``."""
    return {
        "eta_c": (2.0, 100.0 if m_obj <= 2 else 50.0),
        "F": (0.1, 1.2),
        "CR": (0.05, 1.0),
        "eta_m": (5.0, 100.0 if m_obj <= 2 else 60.0),
        "q": (0.05, 2.0),
        "xi": (0.1, 1.0),
        "apd_alpha": (0.5, 5.0),
    }


def _step_clamp(current: float, target: float, lower: float, upper: float) -> float:
    """Clamp ``target`` into ``[lower, upper]`` and bound the move from ``current`` to a quarter of the box."""
    cap = _MAX_PARAM_STEP_FRACTION * (upper - lower)
    delta = max(-cap, min(cap, float(target) - float(current)))
    return min(upper, max(lower, float(current) + delta))


# ---------------------------------------------------------------------------
# LLM client wrapper
# ---------------------------------------------------------------------------

#: The episodic prompt carries the whole state descriptor of Eq. ``eq:state`` (about 450 tokens
#: with five hypervolume values and four operator histograms), so the in-process context is raised
#: above the client default and the answer is capped to the size of the JSON schema.  Without this
#: margin the response can be truncated mid-object and recorded as an invalid-JSON fallback.
_LLM_CONTEXT = 1536
_LLM_MAX_TOKENS = 384

#: Regime-adaptive coordinate frame (``apd_norm_basis="adaptive"``).
#: ``kappa`` is the ratio between the largest and the smallest objective span of the
#: non-dominated set, an adimensional and problem-independent observable.  A front whose
#: spans differ by more than a factor of two is no longer commensurate in the raw frame,
#: so the hyperplane projection is needed; below it the raw translation keeps resolution.
#: The switch uses hysteresis plus an exponential average because the *instantaneous*
#: kappa of a partially converged front is noisy (measured: it spikes above 17 mid-run on
#: regular fronts that settle near 1.2).
_ADAPTIVE_ANISOTROPY_TAU_HI = 2.0
_ADAPTIVE_ANISOTROPY_TAU_LO = 1.5
_ADAPTIVE_ANISOTROPY_EMA = 0.9

#: Canonical supervisor fields and the spellings a model may use for them.
_PROPOSAL_ALIASES: Dict[str, tuple[str, ...]] = {
    "operator_choice": (
        "operator_choice", "operatorchoice", "operator", "op", "choice",
        "selected_operator", "operator_name", "arm",
    ),
    "operator_params": (
        "operator_params", "operatorparams", "params", "parameters", "operator_parameters",
    ),
    "apd_alpha": ("apd_alpha", "apdalpha", "alpha", "apd_weight"),
    "apd_profile": ("apd_profile", "apdprofile", "profile", "barrier"),
    "topology_estimate": ("topology_estimate", "topologyestimate", "topology", "landscape"),
    # H2 mechanism decision: one structural action per episode.
    "mechanism": ("mechanism", "action", "repair", "structural_action"),
    "rationale_code": ("rationale_code", "rationalecode", "rationale", "reason"),
}

#: Operator spellings a model may return, mapped to the registered arm names.
_OPERATOR_VALUE_ALIASES: Dict[str, str] = {
    "llmsbx": "llm_sbx", "sbx": "llm_sbx", "crossover": "llm_sbx", "crossoversbx": "llm_sbx",
    "llmde": "llm_de", "de": "llm_de", "differentialevolution": "llm_de",
    "llmperturb": "llm_perturb", "perturb": "llm_perturb", "perturbation": "llm_perturb",
    "mutation": "llm_perturb",
    "acormixture": "acor_mixture", "acor": "acor_mixture", "aco": "acor_mixture",
}


def _alias_key(text: Any) -> str:
    """Lowercase alphanumeric fingerprint of a JSON key or value."""
    return "".join(ch for ch in str(text).lower() if ch.isalnum())


def _canonical_proposal(raw: Any) -> Dict[str, Any]:
    """Map a supervisor reply onto the documented schema, tolerating spelling variants.

    Models often answer with ``{"operator": "DE"}`` or wrap the policy in a single nested
    object.  Canonicalising before validation keeps those replies usable instead of counting
    them as schema rejections; unknown fields are still dropped by the validator.
    """
    if not isinstance(raw, Mapping):
        return {}
    lookup = {_alias_key(key): value for key, value in raw.items()}
    known = {_alias_key(alias) for aliases in _PROPOSAL_ALIASES.values() for alias in aliases}
    if not (known & set(lookup)):
        nested = [value for value in raw.values() if isinstance(value, Mapping)]
        if len(nested) == 1:
            return _canonical_proposal(nested[0])
    canonical: Dict[str, Any] = {}
    for field, aliases in _PROPOSAL_ALIASES.items():
        for alias in aliases:
            key = _alias_key(alias)
            if key in lookup:
                canonical[field] = lookup[key]
                break
    choice = canonical.get("operator_choice")
    if isinstance(choice, str):
        canonical["operator_choice"] = _OPERATOR_VALUE_ALIASES.get(_alias_key(choice), choice)
    return canonical


#: Second attempt issued when the supervisor answers with prose instead of a JSON object.
#: H2 prompt: the supervisor picks one structural mechanism from the certified set.
_LLM_MECHANISM_TEMPLATE = """Given multi-objective optimization state:
- Generation: {generation}, budget used: {progress:.3f}, Objectives: {n_obj}, Archive: {archive_size}/{pop_size}
- Reference directions: {ref_count}, active niches fraction: {niche_occupancy}
- Stagnation count: {stagnation}, regime: {regime}
- Objective span anisotropy (max span / min span): {scale_anisotropy}
- Front spectral ratio (lambda2/lambda1): {spread_ratio}
- Recent hypervolume trajectory (last {hv_window}): {hv_history}
- Operator reward history (window means): {bandit_means}
- Trigger reason: {trigger}
Choose exactly ONE structural mechanism to apply for this episode, picking the one whose
effect matches the reported trigger and state. Output ONLY JSON in this shape:
{{"mechanism": "<action>", "rationale_code": "<code>"}}

mechanism options:
- "relocate_dirs": re-place unused reference directions toward uncovered front regions
- "apd_fill": use the angle-penalized fill for the next selection instead of the density fill
- "disable_acor": remove the ACOR-mixture arm from the operator portfolio
- "identity": leave the policy unchanged for this episode
rationale_code options: "niche_collapse", "low_occupancy", "acor_stagnant", "no_action"
"""

_LLM_RETRY_TEMPLATE = """Reply with ONE JSON object and nothing else.
Fields: "operator_choice", "operator_params", "apd_alpha", "apd_profile", "topology_estimate".
State: generation {generation}, objectives {n_obj}, stagnation {stagnation},
trigger {trigger}, operator means {bandit_means}.
JSON:"""


def _create_llm_client(
    model_id: Optional[str] = None,
    base_url: Optional[str] = None,
    contract: str = "aliases",
    temperature: Optional[float] = None,
) -> Optional[Any]:
    """Create a LocalLLMClient, preferring in-process GGUF with HTTP fallback.

    ``contract`` selects the output contract (see ``contract.py``): ``free``
    leaves the answer unconstrained, ``aliases`` uses tolerant parsing with a
    retry, ``grammar`` samples under the GBNF policy grammar. ``temperature``
    overrides the client default when given.
    """
    ccontract = str(contract).strip().lower()
    cmod = importlib.import_module(".contract", package=__package__)
    max_tokens = cmod.max_tokens_for(ccontract, _LLM_MAX_TOKENS)
    constraints = cmod.extra_body_for(ccontract, temperature or 0.0)
    client_kwargs: Dict[str, Any] = {"max_tokens": max_tokens, "extra_body": dict(constraints)}
    if temperature is not None:
        client_kwargs["temperature"] = float(max(0.0, min(temperature, 1.0)))
    inprocess_kwargs = {**client_kwargs, "gguf_n_ctx": _LLM_CONTEXT}
    llm_mod = importlib.import_module("core.llm")
    local_llm_mod = importlib.import_module("core.llm.local_llm")
    choice = local_llm_mod.select_local_model(model_id)
    if choice is None:
        logger.warning("No model discovered in models/ for %r; LLM supervisor uses the heuristic policy.", model_id)
        return None
    resolved_path = choice["path"]
    model_name = str(choice["filename"])
    try:
        return llm_mod.LocalLLMClient(
            base_url=base_url,
            model=model_name,
            force_inprocess=True,
            model_path=resolved_path,
            timeout=120.0,
            **inprocess_kwargs,
        )
    except Exception as exc:
        logger.warning("In-process LLM client unavailable (%s); trying fallback client.", exc)
    try:
        return llm_mod.LocalLLMClient(
            base_url=base_url,
            model=model_name,
            model_path=resolved_path,
            timeout=120.0,
            **client_kwargs,
        )
    except Exception as exc:
        logger.warning("Fallback LLM client initialization failed (%s); using heuristic policy.", exc)
        return None


def _validated_ref_dirs(ref_dirs: Any) -> np.ndarray:
    """Return L1-normalized reference directions, or raise on invalid input."""
    dirs = np.asarray(ref_dirs, dtype=float)
    if dirs.ndim != 2 or dirs.shape[0] < 1 or dirs.shape[1] < 2:
        raise ValueError("ref_dirs must be a (K, M) array with K >= 1 and M >= 2")
    if not np.all(np.isfinite(dirs)):
        raise ValueError("ref_dirs must be finite")
    if np.any(dirs < 0.0):
        raise ValueError("ref_dirs must be non-negative")
    totals = dirs.sum(axis=1, keepdims=True)
    if not np.all(np.isfinite(totals)) or np.any(totals <= 0.0):
        raise ValueError("every reference direction must have a positive sum")
    return dirs / totals


def _call_llm_with_source(
    stats: Dict[str, Any],
    client: Optional[Any] = None,
    allow_client_init: bool = True,
) -> tuple[Dict[str, Any], bool]:
    """Dispatch the state to the supervisor and return ``(proposal, used_fallback)``."""
    try:
        if client is None and allow_client_init:
            model_id = str(stats.get("llm_model") or "")
            client = _create_llm_client(model_id=model_id)
        if client is not None:
            template = (_LLM_MECHANISM_TEMPLATE if stats.get("mechanism_mode")
                        else _LLM_PROMPT_TEMPLATE)
            # Format from the whole state so a template can read any observable it needs;
            # a missing key used to be swallowed by the except below and silently became a
            # fallback episode (that bug cost the whole first H2 run).
            fields: Dict[str, Any] = {
                "generation": stats.get("generation", 0),
                "progress": float(stats.get("progress", 0.0)),
                "n_obj": stats.get("n_obj", 2),
                "pop_size": stats.get("pop_size", 100),
                "archive_size": stats.get("archive_size", 0),
                "ref_count": stats.get("ref_count", 0),
                "stagnation": stats.get("stagnation", 0),
                "hv_window": len(stats.get("hv_history", ()) or ()),
                "hv_history": json.dumps(stats.get("hv_history", [])),
                "bandit_means": json.dumps(stats.get("bandit_means", {})),
                "bandit_counts": json.dumps(stats.get("bandit_counts", {})),
                "bandit_total_pulls": stats.get("bandit_total_pulls", 0),
                "guidance": stats.get("guidance", "Balance convergence and diversity."),
                "trigger": stats.get("trigger", "manual"),
                "apd_status": stats.get("apd_status", "n/a"),
                "regime": stats.get("regime", "healthy"),
                "scale_anisotropy": stats.get("scale_anisotropy", 1.0),
                "niche_occupancy": stats.get("niche_occupancy", 0.0),
                "spread_ratio": stats.get("spread_ratio", 0.0),
            }
            prompt = template.format(**fields)
            proposal = client.json_call(
                prompt,
                system="You are an adaptive operator selection policy. Output ONLY JSON.",
            )
            if isinstance(proposal, dict):
                return proposal, False
    except Exception:
        pass

    # Deterministic heuristic fallback policy.
    stag = int(stats.get("stagnation", 0) or 0)
    archive_size = int(stats.get("archive_size", 0) or 0)
    ref_count = max(1, int(stats.get("ref_count", 100) or 100))
    if stag > 2:
        return {"operator_choice": "llm_de", "operator_params": {"F": 0.8, "CR": 0.9, "eta_c": 15.0, "eta_m": 25.0, "q": 1.0, "xi": 0.9}, "apd_alpha": 2.0, "apd_profile": "diversity_boost", "topology_estimate": "multimodal"}, True
    elif archive_size < ref_count // 2:
        return {"operator_choice": "acor_mixture", "operator_params": {"F": 0.5, "CR": 0.7, "eta_c": 20.0, "eta_m": 20.0, "q": 1.2, "xi": 0.85}, "apd_alpha": 2.5, "apd_profile": "sigmoidal_barrier", "topology_estimate": "disconnected"}, True
    else:
        return {"operator_choice": "llm_sbx", "operator_params": {"F": 0.5, "CR": 0.7, "eta_c": 20.0, "eta_m": 20.0, "q": 1.0, "xi": 0.85}, "apd_alpha": 2.0, "apd_profile": "convex_barrier", "topology_estimate": "regular"}, True


# ---------------------------------------------------------------------------
# ALGORITHM_FLAGS for EmoPyLab plugin discovery
# ---------------------------------------------------------------------------

ALGORITHM_FLAGS = {
    "AOSAPDMaOEA": {"multi", "many"},
}


# ---------------------------------------------------------------------------
# Public algorithm class
# ---------------------------------------------------------------------------

class AOSAPDMaOEA(Algorithm):
    """Many-objective evolutionary algorithm with AOS and APD selection.

    Parameters
    ----------
    pop_size : int, default=100
        Archive size ``N``.  Fixed: reference directions never change it.
    ref_dirs : np.ndarray, optional
        Reference directions (K, M).  Validated and L1-normalized; it takes precedence over
        ``ref_partitions``.
    ref_partitions : int, optional
        Das-Dennis partition count.  When omitted, M == 2 uses a dense Das-Dennis line and
        M > 2 a uniform (MUD) design of ``pop_size`` points.
    llm_base_url : str
        OpenAI-compatible endpoint.  Defaults to ``http://localhost:8080/v1``.
    llm_model : str, optional
        Model filename discovered in ``models/``; when omitted, the first file found is used.
    use_llm : bool, default=True
        Enables the trigger-based language-model policy supervisor. Set False for
        the AOS-APD-MaOEA-NoLLM causal ablation; the UCB1 operator selector and APD
        survival remain active.
    llm_period : int, default=25
        Minimum generation interval between supervisor episodes (also the initial cooldown).
    adapt_period : int, default=50
        Generation interval between reference vector adaptations.
    bandit_c : float, default=0.5
        UCB1 exploration constant for operator selection.
    seed : int, optional
        Random seed.
    apd_norm_basis : str, default="trans"
        Objective transformation used before angle-penalized distance: ``"trans"`` subtracts the
        monotonically tracked ideal point ``z_min`` (preserving radial scale while reference
        adaptation handles objective-axis scaling), ``"pool"`` normalizes against the merged
        candidate pool, and ``"nd"`` normalizes against the non-dominated front only.
    credit_box : str, default="frozen"
        Box used by the hypervolume credit signal: ``"track"`` compares the previous and surviving
        non-dominated fronts inside their instantaneous union box so credit never saturates at
        ``1.0``, while ``"frozen"`` keeps the historical initialization box fixed.
    selection_mode : str, default="apd"
        ``"apd"`` keeps the angle-penalized survival over the merged pool; ``"rank"``
        truncates by non-dominated rank first and breaks the boundary front by crowding,
        which guarantees that every survivor is at least as good as any dropped solution.
    credit_signal : str, default="auto"
        ``"auto"`` selects ``"hybrid"`` when ``n_obj >= 8`` (blending instantaneous HV gain
        with non-dominated offspring survival) and ``"hv"`` otherwise; explicit values are
        ``"hv"``, ``"survival"``, ``"hybrid"``, and ``"auto"``.
    llm_operator : bool, default=False
        When True the LLM4MOEA candidate-generator is added as a fifth bandit arm
        (``llm_gen``): the language model proposes new decision vectors for the current
        neighborhood, following Liu et al. 2023 (arXiv:2310.12541). Without a reachable
        LLM backend the arm silently falls back to SBX on the same parents, so the bandit
        reward stays defined.
    operator_subset : str, default="all"
        ``"all"`` lets the UCB1 bandit choose among the four operators; ``"sbx"`` and
        ``"sbx_pm"`` restrict the portfolio to the classic SBX(+PM) pair, for ablation.
    bandit_arms : str, default="all"
        ``"all"`` keeps the four classical arms; ``"no_acor"`` drops the
        ``acor_mixture`` arm, for the No-ACOR ablation.
    operator_policy : str, default="ucb1"
        ``"ucb1"`` lets the sliding-window bandit pick the operator; ``"uniform"``
        draws it uniformly over the same arms while still crediting the received
        reward, for the No-Bandit ablation.
    relocate : bool, default=True
        When False the reference directions stay at their initialization
        (No-Relocation ablation); APD survival is unchanged.
    fill_rule : str, default="apd"
        Slot-filling rule after the champions: ``"apd"`` takes the globally best
        angle-penalized scores, ``"density"`` takes the least populated niche first.
        ``"apd"`` is the historical default.
    apd_nd_only : bool, default=True
        Restricts angle-penalized survival to the non-dominated pool, so a dominated
        candidate can never be kept as a niche champion. Set False for the historical
        behaviour, which allowed dominated champions.
    stag_window : int, default=10
        Number of consecutive hypervolume observations whose spread must stay below
        the stagnation tolerance before the stagnation counter advances.
    """

    def __init__(self,
                 pop_size: int = 100,
                 ref_dirs: Optional[np.ndarray] = None,
                 ref_partitions: Optional[int] = None,
                 use_llm: bool = True,
                 llm_base_url: str = "",
                 llm_model: Optional[str] = None,
                 llm_client: Optional[Any] = None,
                 llm_event_path: Optional[str | Path] = None,
                 llm_period: int = 25,
                 adapt_period: int = 50,
                 bandit_c: float = 0.5,
                 seed: Optional[int] = None,
                 apd_norm_basis: str = "asf",
                 credit_box: str = "frozen",
                 apd_nd_only: bool = True,
                 fill_rule: str = "density",
                 selection_mode: str = "apd",
                 operator_subset: str = "all",
                 bandit_arms: str = "all",
                 operator_policy: str = "ucb1",
                 relocate: bool = True,
                 llm_operator: bool = False,
                 llm_contract: str = "grammar",
                 llm_temperature: float = 0.0,
                 credit_signal: str = "hv",
                 stag_window: int = 10,
                 gate_ratio: float = 0.8,
                 trigger_policy: str = "regime",
                 skip_degenerate: bool = True,
                 fallback_policy: str = "identity",
                 **kwargs: Any) -> None:
        super().__init__(**kwargs)

        pop_size = int(pop_size)
        if pop_size < 2:
            raise ValueError("pop_size must be at least 2")
        self.pop_size = pop_size

        if ref_partitions is not None:
            ref_partitions = int(ref_partitions)
            if ref_partitions < 1:
                raise ValueError("ref_partitions must be at least 1")
        self._ref_partitions: Optional[int] = ref_partitions
        self.ref_dirs = None if ref_dirs is None else _validated_ref_dirs(ref_dirs)

        bandit_c = float(bandit_c)
        if not math.isfinite(bandit_c) or bandit_c <= 0.0:
            raise ValueError("bandit_c must be a finite positive number")

        # Episodic supervisor. The AOS-APD-MaOEA-NoLLM ablation disables only this policy
        # supervisor; all evolutionary operators and the UCB1 bandit remain.
        self.use_llm = bool(use_llm)
        self._custom_llm_base_url: Optional[str] = llm_base_url or None
        if self.use_llm and not llm_base_url:
            llm_mod = importlib.import_module("core.llm")
            llm_base_url = llm_mod.DEFAULT_BASE_URL
        self.llm_base_url = str(llm_base_url)
        self.llm_model = str(llm_model) if llm_model else ""
        contract_mode = str(llm_contract).strip().lower()
        if contract_mode not in CONTRACTS:
            raise ValueError(f"llm_contract must be one of {CONTRACTS}")
        self.llm_contract = contract_mode
        temp = float(llm_temperature)
        if not math.isfinite(temp):
            raise ValueError("llm_temperature must be finite")
        self.llm_temperature = float(max(0.0, min(temp, 1.0)))
        self._last_observables: Dict[str, float] = {
            "scale_anisotropy": 1.0,
            "niche_occupancy": 0.0,
            "spread_ratio": 0.0,
        }
        self.llm_period = max(1, int(llm_period))
        self._adapt_period_base = max(1, int(adapt_period))
        self.adapt_period = int(self._adapt_period_base)
        self._llm_client: Optional[Any] = llm_client
        self._llm_client_init_attempted: bool = llm_client is not None
        self._llm_applied_count = 0
        self._llm_failed_count = 0
        self._llm_no_response_count = 0
        self._llm_invalid_response_count = 0
        self._llm_schema_rejected_count = 0
        self._llm_noop_count = 0
        self._llm_events: List[Dict[str, Any]] = []
        self._llm_last_status = "disabled" if not self.use_llm else "not_called"
        self._llm_latency_ms: List[float] = []
        self._llm_event_path = Path(llm_event_path) if llm_event_path else None
        self._llm_event_sink: Optional[Callable[[Dict[str, Any]], None]] = None
        self._llm_preference: Optional[str] = None
        if self._llm_event_path is not None:
            self._llm_event_path.parent.mkdir(parents=True, exist_ok=True)
            def _jsonl_sink(event: Dict[str, Any]) -> None:
                with self._llm_event_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(event, sort_keys=True, default=str) + "\n")
            self._llm_event_sink = _jsonl_sink
        self._operator_params: Dict[str, Any] = {
            "eta_c": 15.0,
            "prob_c": 0.9,
            "F": 0.5,
            "CR": 0.9,
            "eta_m": 20.0,
            "q": 1.0,
            "xi": 0.85,
            "niche_de": bool(kwargs.get("niche_de", True)),
            "niche_de_far": bool(kwargs.get("niche_de_far", True)),
            "llm_client": self._llm_client if llm_operator else None,
            "llm_corpus_path": str(kwargs.get("llm_corpus_path", "")) or None,
            "llm_ctx_points": int(kwargs.get("llm_ctx_points", 10)),
            "llm_n_offspring": int(kwargs.get("llm_n_offspring", 2)),
        }

        # Multi-armed bandit for dynamic operator selection. When the LLM4MOEA arm is on,
        # the portfolio gains the fifth candidate-generator arm; otherwise it stays the
        # classical four-armed portfolio. ``bandit_arms="no_acor"`` drops the ACOR arm.
        arms_mode = str(bandit_arms).strip().lower()
        if arms_mode not in ("all", "no_acor"):
            raise ValueError("bandit_arms must be 'all' or 'no_acor'")
        self.bandit_arms = arms_mode
        policy = str(operator_policy).strip().lower()
        if policy not in ("ucb1", "uniform"):
            raise ValueError("operator_policy must be 'ucb1' or 'uniform'")
        self.operator_policy = policy
        self.relocate = bool(relocate)
        self.gate_ratio = float(gate_ratio)
        if not (0.0 < self.gate_ratio <= 1.0):
            raise ValueError("gate_ratio must be in (0, 1]")
        self.trigger_policy = str(trigger_policy).lower()
        self.skip_degenerate = bool(skip_degenerate)
        policy = str(fallback_policy).strip().lower()
        if policy not in ("identity", "heuristic"):
            raise ValueError("fallback_policy must be 'identity' or 'heuristic'")
        self.fallback_policy = policy
        self._regime_info: RegimeInfo = RegimeInfo(Regime.HEALTHY, 0.0, 0.0, 0.0)
        # H2 mechanism state: the supervisor may choose one structural repair per episode.
        self.mechanism_action: str = "identity"
        self.mechanism_history: List[str] = []
        self.mechanism_disabled: List[str] = []
        self._force_relocate_next: bool = False
        self._fill_rule_before_boost: Optional[str] = None
        arm_names = [a for a in OPERATOR_NAMES
                     if not (arms_mode == "no_acor" and a == "acor_mixture")]
        self._llm_operator = bool(llm_operator)
        if self._llm_operator and "llm_gen" not in arm_names:
            arm_names.append("llm_gen")
        self.bandit = UCB1OperatorBandit(
            arm_names=arm_names,
            c=bandit_c,
            window_size=20,
            gate_ratio=self.gate_ratio,
        )

        # Second bandit over the APD profiles: the supervisor credits a profile only where the
        # angle-penalized environmental selection actually used it (M > 2).
        self.profile_bandit = UCB1OperatorBandit(
            arm_names=APD_PROFILE_NAMES,
            c=bandit_c,
            window_size=20,
            gate_ratio=self.gate_ratio,
        )
        self._last_llm_t: int = 0
        self._last_trigger: Optional[str] = None

        # Angle-penalized environmental selection.
        self.apd_alpha = 2.0
        self.apd_profile = "convex_barrier"
        self.apd_norm_gamma = bool(kwargs.get("apd_norm_gamma", True))
        basis = str(apd_norm_basis).strip().lower()
        if basis not in ("trans", "pool", "nd", "asf", "adaptive"):
            raise ValueError("apd_norm_basis must be 'trans', 'pool', 'nd', 'asf' or 'adaptive'")
        self.apd_norm_basis = basis
        box = str(credit_box).strip().lower()
        if box not in ("track", "frozen"):
            raise ValueError("credit_box must be 'track' or 'frozen'")
        self.credit_box_mode = box
        self.apd_nd_only = bool(apd_nd_only)
        fill = str(fill_rule).strip().lower()
        if fill not in ("apd", "density"):
            raise ValueError("fill_rule must be 'apd' or 'density'")
        self.fill_rule = fill
        mode = str(selection_mode).strip().lower()
        if mode not in ("apd", "rank"):
            raise ValueError("selection_mode must be 'apd' or 'rank'")
        self.selection_mode = mode
        subset = str(operator_subset).strip().lower()
        if subset not in ("all", "sbx", "sbx_pm"):
            raise ValueError("operator_subset must be 'all', 'sbx' or 'sbx_pm'")
        self.operator_subset = subset
        signal = str(credit_signal).strip().lower()
        if signal not in ("hv", "survival", "hybrid", "auto"):
            raise ValueError("credit_signal must be 'hv', 'survival', 'hybrid' or 'auto'")
        self.credit_signal = signal
        self._credit_signal_auto = signal == "auto"
        self.stag_window = max(2, int(stag_window))
        self.topology_estimate = "regular"

        # Credit signal, ideal estimate and sliding progress windows.
        self._credit_low: Optional[np.ndarray] = None
        self._credit_span: Optional[np.ndarray] = None
        self._credit_samples: Optional[np.ndarray] = None
        self._z_min: Optional[np.ndarray] = None
        self._base_ref_dirs: Optional[np.ndarray] = None if self.ref_dirs is None else self.ref_dirs.copy()
        self._last_hv: float = 0.0
        self._hv_window: deque = deque(maxlen=max(5, int(self.stag_window)))
        self._hv_gain_window: deque = deque(maxlen=max(5, int(self.stag_window)))
        self._stagnation = 0
        self._last_primary_count: int = self.pop_size

        self._own_seed = seed
        self._rng = np.random.default_rng(seed)
        self._t = 0
        self._last_operator_used: str = str(OPERATOR_NAMES[0])

    # ------------------------------------------------------------------
    # EmoPyLab.Algorithm interface
    # ------------------------------------------------------------------

    def _setup(self, problem, **kwargs):
        # Without a seed of its own the solver follows the seed of the run, so that a seeded run is reproducible.
        if self._own_seed is None and getattr(self, "seed", None) is not None:
            self._rng = np.random.default_rng(self.seed)
        n_obj = int(problem.n_obj)
        if n_obj < 2:
            raise ValueError("the solver requires at least two objectives")
        if self.ref_dirs is None or self.ref_dirs.shape[1] != n_obj:
            self.ref_dirs = self._default_ref_dirs(n_obj)
        self._base_ref_dirs = self.ref_dirs.copy()
        self._z_min = None

    def _initialize_infill(self) -> Population:
        return LatinHypercubeSampling().do(self.problem, self.pop_size, random_state=self.random_state)

    def _initialize_advance(self, infills=None, **kwargs):
        self.pop = infills
        self._t = 0
        self._last_llm_t = 0
        self._last_trigger = None
        self.profile_bandit = UCB1OperatorBandit(
            arm_names=APD_PROFILE_NAMES,
            c=self.bandit.c,
            window_size=self.bandit.window_size,
            decay=self.bandit.decay,
        )
        F = np.asarray(self.pop.get("F"), dtype=float)
        if F.size == 0 or F.ndim != 2 or not np.all(np.isfinite(F)):
            raise ValueError("the initial population must have finite objective values")
        self._z_min = F.min(axis=0).copy()
        if self.ref_dirs is not None:
            self._base_ref_dirs = self.ref_dirs.copy()
        self._credit_low = F.min(axis=0).copy()
        self._credit_span = np.maximum(
            F.max(axis=0) - self._credit_low,
            max(1e-6, 0.01 * float(np.abs(self._credit_low).max())))
        self._credit_samples = unit_hypercube_samples(int(F.shape[1]))
        self._hv_window.clear()
        self._hv_gain_window.clear()
        self._stagnation = 0
        self._last_primary_count = self.pop_size
        self._last_hv = credit_hypervolume(
            F, self._credit_low, self._credit_span, self._credit_samples)

    def _generate_partitioned_offspring(self,
                                      chosen_op: str,
                                      X_sorted: np.ndarray,
                                      F_sorted: np.ndarray) -> tuple[np.ndarray, int]:
        """Partition offspring generation across primary and complementary arms."""
        if (self.operator_subset in ("sbx", "sbx_pm")
                or self.bandit.total_pulls < self.bandit.n_arms
                or self.pop_size < 8):
            X_off = apply_operator(
                chosen_op, X_sorted, F_sorted, self.problem, self._rng,
                self.pop_size, params=self._operator_params,
            )
            return X_off, self.pop_size

        if chosen_op in ("llm_sbx", "llm_de"):
            n_primary = max(4, int(round(0.65 * self.pop_size)))
            comp_op = "llm_de" if chosen_op == "llm_sbx" else "llm_sbx"
            batches = [(chosen_op, n_primary), (comp_op, self.pop_size - n_primary)]
        else:
            # Never spend an entire generation solely on mutation or univariate sampling.
            n_primary = max(2, int(round(0.30 * self.pop_size)))
            rem = self.pop_size - n_primary
            n_sbx = rem - (rem // 2)
            n_de = rem // 2
            batches = [(chosen_op, n_primary), ("llm_sbx", n_sbx), ("llm_de", n_de)]

        parts = [
            apply_operator(op, X_sorted, F_sorted, self.problem, self._rng, count,
                           params=self._operator_params)
            for op, count in batches if count > 0
        ]
        return np.vstack(parts), n_primary

    def _infill(self) -> Population:
        """Generate offspring using the bandit-selected operator and complementary mix."""
        X_pop = np.asarray(self.pop.get("X"), dtype=float)
        F_pop = np.asarray(self.pop.get("F"), dtype=float)
        n_pop, n_var = X_pop.shape
        xl = np.asarray(self.problem.xl, dtype=float)
        xu = np.asarray(self.problem.xu, dtype=float)

        if n_pop == 0:
            self._last_primary_count = self.pop_size
            return Population.new(
                "X", self._rng.uniform(xl, xu, size=(self.pop_size, n_var))
            )

        # 1. Operator selection: sliding-window UCB1 (default) or uniform (No-Bandit ablation).
        if self.operator_policy == "uniform":
            chosen_op = str(self._rng.choice(self.bandit.arm_names))
        else:
            chosen_op = self.bandit.select(
                self._rng,
                llm_preference=self._llm_preference,
            )
        if self.operator_subset == "sbx":
            chosen_op = "llm_sbx"
        elif self.operator_subset == "sbx_pm":
            chosen_op = "llm_sbx" if (self._t % 2 == 0) else "llm_perturb"
        self._last_operator_used = chosen_op

        # 2. Rank-first ordering with random tie-break (avoids crowding=inf outlier chasing in high M)
        fronts = NonDominatedSorting().do(F_pop)
        ranks = np.empty(n_pop, dtype=int)
        for rank_idx, front in enumerate(fronts):
            ranks[front] = rank_idx
        order = np.lexsort((self._rng.random(n_pop), ranks))
        X_sorted = X_pop[order]
        F_sorted = F_pop[order]

        # 3. Apply partitioned offspring generation and record primary slice size for credit
        X_off, n_primary = self._generate_partitioned_offspring(chosen_op, X_sorted, F_sorted)
        self._last_primary_count = n_primary

        return Population.new("X", X_off)

    def _advance(self, infills=None, **kwargs: Any) -> None:
        """Environmental selection, non-saturating credit, episodic supervision and relocation."""
        n_before_merge = len(self.pop)
        F_before = np.asarray(self.pop.get("F"), dtype=float) if n_before_merge > 0 else np.empty((0, 0))
        if infills is not None:
            self.pop = Population.merge(self.pop, infills)

        F = np.asarray(self.pop.get("F"), dtype=float)
        if F.size == 0:
            return
        if not np.all(np.isfinite(F)):
            raise ValueError("objective values must be finite before environmental selection")
        n_obj = int(self.problem.n_obj)
        self._z_min = F.min(axis=0).copy() if self._z_min is None else np.minimum(self._z_min, F.min(axis=0))
        if getattr(self, "_credit_signal_auto", False):
            self.credit_signal = "hybrid" if n_obj >= 5 else "hv"

        # 1. Environmental selection: APD above two objectives, non-dominated rank below.
        if n_obj <= 2:
            survivors = []
            for front in NonDominatedSorting().do(F):
                if len(survivors) + len(front) <= self.pop_size:
                    survivors.extend(front)
                else:
                    remaining = self.pop_size - len(survivors)
                    crowding = calc_crowding_distance(F[front])
                    best = np.argsort(-crowding)[:remaining]
                    survivors.extend(int(front[i]) for i in best)
                    break
        elif self.selection_mode == "rank":
            survivors = self._rank_selection(F)
        else:
            survivors = self._apd_selection(F)
        self.pop = self.pop[survivors]
        F_surv = np.asarray(self.pop.get("F"), dtype=float)
        nd_surv = NonDominatedSorting().do(F_surv, only_non_dominated_front=True) if len(F_surv) > 0 else np.empty(0, dtype=int)

        # 2. Bounded non-saturating hypervolume credit inside instantaneous union box (M3).
        if str(getattr(self, "credit_box_mode", "track")) == "track" and len(F_surv) > 0:
            F_curr_nd = F_surv[nd_surv] if len(nd_surv) > 0 else F_surv
            if F_before.size > 0 and F_before.ndim == 2 and F_before.shape[1] == n_obj:
                nd_prev = NonDominatedSorting().do(F_before, only_non_dominated_front=True)
                F_prev_nd = F_before[nd_prev] if len(nd_prev) > 0 else F_before
                union_nd = np.vstack([F_prev_nd, F_curr_nd])
            else:
                F_prev_nd = F_curr_nd
                union_nd = F_curr_nd
            box_low = union_nd.min(axis=0)
            box_span = np.maximum(
                union_nd.max(axis=0) - box_low,
                max(1e-6, 0.01 * float(np.abs(box_low).max())),
            )
            self._credit_low = box_low
            self._credit_span = box_span
            prev_box_hv = credit_hypervolume(F_prev_nd, box_low, box_span, self._credit_samples)
            current_hv = credit_hypervolume(F_curr_nd, box_low, box_span, self._credit_samples)
            hv_delta = max(0.0, current_hv - prev_box_hv)
            hv_reward = min(1.0, hv_delta / (prev_box_hv + _CREDIT_EPS))
        else:
            current_hv = credit_hypervolume(
                F_surv, self._credit_low, self._credit_span, self._credit_samples)
            previous_hv = max(0.0, float(self._last_hv))
            hv_delta = max(0.0, current_hv - previous_hv)
            hv_reward = min(1.0, hv_delta / (previous_hv + _CREDIT_EPS))

        # Certified regime of this generation (Prop. 4): computed once, before any
        # credit update, and reused by the episodic trigger. Universal thresholds.
        self._regime_info = detect_regime(F_surv, self.ref_dirs, self.pop_size)

        surv_arr = np.asarray(survivors, dtype=int)
        n_offspring = max(1, len(F) - n_before_merge)
        n_primary = min(n_offspring, max(1, int(getattr(self, "_last_primary_count", n_offspring))))
        off_mask = surv_arr >= n_before_merge
        primary_mask = off_mask & (surv_arr < n_before_merge + n_primary)
        # Attribute HV gain proportionally when offspring were split across complementary arms.
        if n_primary < n_offspring:
            off_nd_count = int(np.count_nonzero(off_mask))
            prim_count = int(np.count_nonzero(primary_mask))
            hv_attr = (prim_count / off_nd_count) if off_nd_count > 0 else 0.0
            hv_reward_attr = hv_reward * hv_attr
        else:
            hv_reward_attr = hv_reward
        if self.credit_signal == "survival":
            reward = min(1.0, float(np.count_nonzero(primary_mask)) / float(n_primary))
        elif self.credit_signal == "hybrid":
            nd_mask = np.zeros(len(surv_arr), dtype=bool)
            if len(nd_surv) > 0:
                nd_mask[nd_surv] = True
            nd_primary_rate = float(np.count_nonzero(primary_mask & nd_mask)) / float(n_primary)
            reward = min(1.0, 0.5 * hv_reward_attr + 0.5 * nd_primary_rate)
        else:
            reward = hv_reward_attr
        certified_skip = (self.skip_degenerate and self.trigger_policy == "regime"
                          and self._regime_info.regime is Regime.DEGENERATE)
        if not certified_skip:
            # A certified-zero-information generation is not evidence: the
            # posterior is left unchanged (Prop. 4, skip_preserves_posterior).
            self.bandit.update(self._last_operator_used, reward)
            if n_obj > 2:
                # The bi-objective branch selects by rank/crowding and never applies the APD profile.
                self.profile_bandit.update(self.apd_profile, reward)
        self._last_hv = current_hv

        # 3. Stagnation over the last ``stag_window`` completed observations.
        self._hv_window.append(current_hv)
        self._hv_gain_window.append(hv_delta)
        window = int(getattr(self, "stag_window", 10))
        if str(getattr(self, "credit_box_mode", "track")) == "track":
            recent_gains = list(self._hv_gain_window)
            if len(recent_gains) >= window and max(recent_gains[-(window - 1):]) < _STAGNATION_TOL:
                self._stagnation += 1
            else:
                self._stagnation = 0
        else:
            recent = list(self._hv_window)[-window:]
            if len(recent) >= window and (max(recent) - min(recent)) < _STAGNATION_TOL:
                self._stagnation += 1
            else:
                self._stagnation = 0

        self._t += 1

        # 4. Relocation schedule from the computed stagnation counter, independent
        #    of the supervisor (D5): the no-LLM ablation keeps the same schedule.
        self._update_adapt_period()

        # 5. Episodic supervisor: only on a detected trigger, and never faster than llm_period
        #    generations.
        trigger_reason = self._detect_llm_trigger(F_surv)
        if trigger_reason is not None:
            self._last_llm_t = self._t
            self._last_trigger = trigger_reason
            self._maybe_llm_call(trigger_reason=trigger_reason)

        # 6. Reference relocation at the period in force after this generation.
        if self.relocate and n_obj > 2 and (self._t % int(self.adapt_period)) == 0:
            self.ref_dirs = self._adapt_reference_directions(F_surv, self.ref_dirs)
            self._force_relocate_next = False

    # ------------------------------------------------------------------
    # LLM Interaction
    # ------------------------------------------------------------------

    def _detect_llm_trigger(self, F_surv: np.ndarray) -> Optional[str]:
        """Return the trigger that summons the supervisor this generation, or ``None``.

        The supervisor is a *support* layer over the UCB1 bandit, not a per-generation authority: it
        is consulted only when the search signals distress (sustained stagnation, a collapsed
        non-dominated front, or collapsed occupancy of the reference directions).  ``llm_period``
        is therefore a cooldown between two episodes and, since the counter starts at zero, it also
        delays the first episode until the bandit warm-up has handed every arm one pull.
        """
        if not self.use_llm:
            return None
        if (self._t - self._last_llm_t) < self.llm_period:
            return None
        if self.bandit.ucb_scores(require_all_pulled=True) is None:
            return None
        if self.trigger_policy == "regime" and self.skip_degenerate \
                and self._regime_info.regime is Regime.DEGENERATE:
            # Zero-information certificate (Prop. 4): no proposal can add hypervolume.
            return None
        if self._stagnation >= 2:
            return "stagnation"
        nd_idx = NonDominatedSorting().do(F_surv, only_non_dominated_front=True)
        if len(nd_idx) < max(2, self.pop_size // 4):
            return "front_collapse"
        # The reference-direction width is the objective count (``_setup`` enforces ref_dirs.shape[1] == n_obj).
        if self.ref_dirs is not None and self.ref_dirs.shape[1] > 2 and self.ref_dirs.shape[0] >= 2:
            F_nd = F_surv[nd_idx]
            Fn = self._normalize_objectives(F_surv, F_nd=F_nd)
            ref_unit = self.ref_dirs / np.maximum(
                np.linalg.norm(self.ref_dirs, axis=1, keepdims=True), 1e-12)
            norms = np.linalg.norm(Fn, axis=1, keepdims=True)
            unit = np.where(norms < 1e-12, 0.0, Fn / np.where(norms < 1e-12, 1.0, norms))
            assigned = np.argmax(np.clip(unit @ ref_unit.T, -1.0, 1.0), axis=1)
            if int(np.unique(assigned).size) < max(1, int(self.ref_dirs.shape[0]) // 3):
                return "niche_collapse"
        return None

    def _record_llm_event(self, event: Dict[str, Any]) -> None:
        """Store one compact immutable policy event and notify an optional sink."""
        payload = dict(event)
        self._llm_events.append(payload)
        if self._llm_event_sink is not None:
            self._llm_event_sink(payload)

    @staticmethod
    def _finite_value(value: Any, name: str) -> float:
        """Accept a finite JSON number (never a boolean or a string), or raise."""
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a JSON number")
        try:
            result = float(value)
        except OverflowError as exc:
            raise ValueError(f"{name} must be finite") from exc
        if not math.isfinite(result):
            raise ValueError(f"{name} must be finite")
        return result

    def _validate_llm_proposal(self, raw: Any) -> Dict[str, Any]:
        """Normalize recognized policy fields, rejecting invalid values before any mutation."""
        if not isinstance(raw, Mapping):
            raise ValueError("proposal is not a JSON object")
        raw = _canonical_proposal(raw)

        normalized: Dict[str, Any] = {}
        n_obj = int(self.problem.n_obj) if self.problem is not None else 3
        ranges = _param_ranges(n_obj)

        if "mechanism" in raw:
            mech_mod = importlib.import_module(".contract", package=__package__)
            raw_mech = raw["mechanism"]
            if not isinstance(raw_mech, str):
                raise ValueError("mechanism must be a string")
            mechanism = raw_mech.strip().lower()
            if mechanism not in mech_mod.MECHANISM_ACTIONS:
                raise ValueError(f"mechanism={raw_mech!r} not recognized")
            normalized["mechanism"] = mechanism
            rationale = raw.get("rationale_code")
            if isinstance(rationale, str) and rationale.strip():
                normalized["rationale_code"] = rationale.strip().lower()

        if "operator_choice" in raw:
            raw_choice = raw["operator_choice"]
            if not isinstance(raw_choice, str):
                raise ValueError("operator_choice must be a string")
            choice = raw_choice.strip().lower()
            if choice not in OPERATOR_NAMES:
                raise ValueError(f"operator_choice={raw_choice!r} not recognized")
            normalized["operator_choice"] = choice

        if "operator_params" in raw:
            params = raw["operator_params"]
            if not isinstance(params, Mapping):
                raise ValueError("operator_params is not a mapping")
            normalized_params: Dict[str, float] = {}
            for name, (lower, upper) in ranges.items():
                if name == "apd_alpha" or name not in params:
                    continue
                value = self._finite_value(params[name], name)
                if value < lower or value > upper:
                    raise ValueError(f"{name}={value} outside [{lower}, {upper}]")
                normalized_params[name] = value
            if normalized_params:
                normalized["operator_params"] = normalized_params

        if "apd_alpha" in raw:
            alpha = self._finite_value(raw["apd_alpha"], "apd_alpha")
            lower, upper = ranges["apd_alpha"]
            if not lower <= alpha <= upper:
                raise ValueError(f"apd_alpha={alpha} outside [{lower}, {upper}]")
            normalized["apd_alpha"] = alpha

        if "apd_profile" in raw:
            raw_profile = raw["apd_profile"]
            if not isinstance(raw_profile, str):
                raise ValueError("apd_profile must be a string")
            profile = raw_profile.strip().lower()
            if profile not in APD_PROFILE_NAMES:
                raise ValueError(f"apd_profile={raw_profile!r} not recognized")
            normalized["apd_profile"] = profile

        if "topology_estimate" in raw:
            raw_topology = raw["topology_estimate"]
            if not isinstance(raw_topology, str):
                raise ValueError("topology_estimate must be a string")
            topology = raw_topology.strip().lower()
            if topology not in TOPOLOGY_NAMES:
                raise ValueError(f"topology_estimate={raw_topology!r} not recognized")
            normalized["topology_estimate"] = topology

        if not normalized:
            raise ValueError("proposal has no recognized policy fields")
        return normalized

    def _maybe_llm_call(self, *, trigger_reason: str = "manual") -> None:
        """Query the episodic supervisor and record exactly one policy event.

        Exactly one of ``applied``, ``noop``, ``fallback`` or ``schema_rejected`` is recorded per
        episode.  A supervisor failure never aborts the run.  ``applied`` counts only the changes
        that survived the competitiveness gate, the one-family-per-episode rule and the M <= 2
        profile suppression; every proposal dropped that way is reported under ``gated``.
        """
        if getattr(self, "problem", None) is None:
            return

        if self._llm_client is None and not self._llm_client_init_attempted:
            self._llm_client_init_attempted = True
            self._llm_client = _create_llm_client(
                model_id=self.llm_model,
                base_url=self._custom_llm_base_url,
                contract=self.llm_contract,
                temperature=self.llm_temperature,
            )

        alloc_state = self.bandit.get_state()
        n_obj_int = int(self.problem.n_obj)
        profile_means: Dict[str, Any] = {}
        profile_counts: Dict[str, Any] = {}
        if n_obj_int <= 2:
            apd_status = ("APD disabled (M<=2 uses rank/crowding); "
                          "apd_profile and apd_alpha are ignored.")
        else:
            profile_state = self.profile_bandit.get_state()
            profile_means = dict(profile_state.get("recent_mean_rewards", {}))
            profile_counts = dict(profile_state.get("counts", {}))
            apd_status = (f"active={self.apd_profile}, alpha={self.apd_alpha:.2f}, "
                          f"means={json.dumps(profile_means)}, counts={json.dumps(profile_counts)}")
        scale_anisotropy = 1.0
        niche_occupancy = float(self._regime_info.niche_occupancy)
        spread_ratio = float(self._regime_info.spread_ratio)
        if getattr(self, "pop", None) is not None and len(self.pop) > 0:
            F_pop = np.asarray(self.pop.get("F"), dtype=float)
            if F_pop.ndim == 2 and F_pop.shape[0] >= 2 and F_pop.shape[1] >= 1:
                finite_mask = np.all(np.isfinite(F_pop), axis=1)
                F_clean = F_pop[finite_mask]
                if F_clean.shape[0] >= 2:
                    nd_idx = NonDominatedSorting().do(F_clean, only_non_dominated_front=True)
                    F_nd = F_clean[nd_idx] if len(nd_idx) > 0 else F_clean
                    if F_nd.shape[0] >= 2:
                        scale_anisotropy = _scale_anisotropy(F_nd)
                        Fn = self._normalize_objectives(F_nd, F_nd=F_nd)
                        niche_occupancy = _niche_occupancy(Fn, self.ref_dirs)
                        spread_ratio = _spread_ratio(Fn)
        self._last_observables = {
            "scale_anisotropy": float(scale_anisotropy),
            "niche_occupancy": float(niche_occupancy),
            "spread_ratio": float(spread_ratio),
        }

        guidance = "Many-Objective (M>=4): balance convergence and diversity across non-convex manifolds."
        if n_obj_int <= 2:
            guidance = "Bi-objective: prioritize boundary exploration, with eta_c of 30–60 for SBX."
        stats = {
            "generation": int(self._t),
            "progress": min(1.0, max(0.0, float(self._progress()))),
            "n_obj": n_obj_int,
            "pop_size": int(self.pop_size),
            "archive_size": int(len(self.pop)),
            "ref_count": int(self.ref_dirs.shape[0]) if self.ref_dirs is not None else 0,
            "hv_history": [round(float(value), 6) for value in self._hv_window],
            "stagnation": int(self._stagnation),
            "last_operator": self._last_operator_used,
            "bandit_means": alloc_state.get("recent_mean_rewards", {}),
            "bandit_counts": alloc_state.get("counts", {}),
            "bandit_total_pulls": int(alloc_state.get("total_pulls", 0)),
            "profile_means": profile_means,
            "profile_counts": profile_counts,
            "trigger": trigger_reason,
            "apd_status": apd_status,
            "guidance": guidance,
            "llm_model": self.llm_model,
            "scale_anisotropy": round(float(scale_anisotropy), 6),
            "niche_occupancy": round(float(niche_occupancy), 6),
            "spread_ratio": round(float(spread_ratio), 6),
            "regime": self._regime_info.regime.value,
            "mechanism_mode": self.llm_contract == "grammar_mechanism",
        }
        before = {
            "operator": self._llm_preference,
            "params": dict(self._operator_params),
            "apd_alpha": self.apd_alpha,
            "apd_profile": self.apd_profile,
            "topology": self.topology_estimate,
            "adapt_period": self.adapt_period,
        }

        try:
            raw, used_fallback = _call_llm_with_source(
                stats,
                client=self._llm_client,
                allow_client_init=False,
            )
        except Exception as exc:  # noqa: BLE001 - the supervisor never aborts the run
            self._llm_failed_count += 1
            self._llm_last_status = "fallback"
            self._record_llm_event(self._llm_event_payload(
                before, "fallback",
                {"status": "exception", "detail": str(exc)},
                [], fallback=True, trigger=trigger_reason,
            ))
            return

        if raw is None and self._llm_client is not None:
            # Prose instead of JSON: ask once more for the bare object before falling back.
            try:
                raw = self._llm_client.json_call(
                    _LLM_RETRY_TEMPLATE.format(
                        generation=stats.get("generation", 0),
                        n_obj=stats.get("n_obj", 3),
                        stagnation=stats.get("stagnation", 0),
                        trigger=stats.get("trigger", "manual"),
                        bandit_means=json.dumps(stats.get("bandit_means", {})),
                    ),
                    system="Output only the JSON object. No explanation.",
                )
                if not isinstance(raw, Mapping):
                    raw = None
            except Exception:  # noqa: BLE001 - the retry is best effort
                raw = None

        status_info = dict(getattr(self._llm_client, "last_call_status", {}))
        if raw is None:
            self._llm_no_response_count += 1
            self._llm_failed_count += 1
            self._llm_last_status = "fallback"
            self._record_llm_event(self._llm_event_payload(
                before, "fallback", status_info, [], fallback=True, trigger=trigger_reason,
            ))
            return

        try:
            proposal = self._validate_llm_proposal(raw)
        except ValueError as exc:
            self._llm_schema_rejected_count += 1
            self._llm_last_status = "schema_rejected"
            rejected_keys = sorted(str(key) for key in raw) if isinstance(raw, Mapping) else []
            self._record_llm_event(self._llm_event_payload(
                before, "schema_rejected", status_info, [], fallback=False,
                detail=f"{exc} | keys={rejected_keys}",
                trigger=trigger_reason,
            ))
            return

        if used_fallback and self.fallback_policy == "identity":
            # No evidence => no state change (the same principle as the degeneracy
            # certificate). The heuristic branch remains available but is not the
            # default: an unparseable or absent answer must not steer the search.
            self._llm_failed_count += 1
            client_status = str(status_info.get("status", ""))
            if client_status == "invalid_json":
                self._llm_invalid_response_count += 1
            else:
                self._llm_no_response_count += 1
            self._llm_last_status = "fallback"
            self._record_llm_event(self._llm_event_payload(
                before, "fallback", status_info, [], fallback=True,
                detail="fallback_policy=identity: no state change",
                trigger=trigger_reason,
            ))
            return

        changed, gated = self._apply_llm_proposal(proposal, trigger_reason=trigger_reason)
        proposal_status = "applied" if changed else "noop"
        if used_fallback:
            self._llm_failed_count += 1
            event_status = "fallback"
            client_status = str(status_info.get("status", ""))
            if client_status == "invalid_json":
                self._llm_invalid_response_count += 1
            elif client_status in ("no_response", "not_called", ""):
                self._llm_no_response_count += 1
        else:
            event_status = proposal_status
            if proposal_status == "applied":
                self._llm_applied_count += 1
            else:
                self._llm_noop_count += 1
        self._llm_last_status = event_status
        self._record_llm_event(self._llm_event_payload(
            before, event_status, status_info, changed, fallback=used_fallback,
            trigger=trigger_reason, gated=gated,
        ))

    def _llm_event_payload(self,
                           before: Dict[str, Any],
                           status: str,
                           status_info: Mapping[str, Any],
                           changed: List[str],
                           *,
                           fallback: bool,
                           detail: str = "",
                           trigger: str = "manual",
                           gated: Optional[List[str]] = None) -> Dict[str, Any]:
        """Build the record of one supervisor episode."""
        latency = float(status_info.get("latency_ms", 0.0) or 0.0)
        self._llm_latency_ms.append(latency)
        return {
            "status": status,
            "fallback": bool(fallback),
            "generation": int(self._t),
            "client_status": str(status_info.get("status", "")),
            "detail": str(detail or status_info.get("detail", "")),
            "origin": "heuristic" if fallback else ("schema_rejected" if status == "schema_rejected" else "model"),
            "trigger": str(trigger),
            "hv_before": float(self._last_hv),
            "front_size": int(len(self.pop)) if self.pop is not None else 0,
            "ref_count": int(self.ref_dirs.shape[0]) if self.ref_dirs is not None else 0,
            "stagnation": int(self._stagnation),
            "regime": self._regime_info.regime.value,
            "scale_anisotropy": round(float(self._last_observables.get("scale_anisotropy", 1.0)), 6),
            "niche_occupancy": round(float(self._last_observables.get("niche_occupancy", self._regime_info.niche_occupancy)), 6),
            "spread_ratio": round(float(self._last_observables.get("spread_ratio", self._regime_info.spread_ratio)), 6),
            "dup_fraction": round(float(self._regime_info.dup_fraction), 6),
            "mechanism_action": str(self.mechanism_action),
            "bandit": self.bandit.get_state(),
            "changed": list(changed),
            "gated": list(gated or []),
            "operator_before": before["operator"],
            "operator_after": self._llm_preference,
            "params_before": before["params"],
            "params_after": dict(self._operator_params),
            "apd_alpha_before": before["apd_alpha"],
            "apd_alpha_after": self.apd_alpha,
            "apd_profile_before": before["apd_profile"],
            "apd_profile_after": self.apd_profile,
            "topology_before": before["topology"],
            "topology_after": self.topology_estimate,
            "adapt_period_before": before["adapt_period"],
            "adapt_period_after": self.adapt_period,
            "latency_ms": latency,
            "backend": str(status_info.get("backend", "")),
            "model": str(status_info.get("model", self.llm_model)),
        }

    def _apply_llm_proposal(self,
                            proposal: Mapping[str, Any],
                            *,
                            trigger_reason: str = "manual") -> tuple[List[str], List[str]]:
        """Apply a prevalidated LLM proposal to the policy under the support rules.

        Returns ``(actually_changed, gated_out)``.  A proposal never moves a scalar by more than a
        quarter of its box, never touches more than one parameter family per episode, never
        rewrites the APD profile or exponent below three objectives, and only reaches an operator
        family whose arm is competitive inside the sliding UCB1 window.  Everything rejected that
        way is reported in ``gated_out`` instead of being applied or dropped silently.
        """
        changed: List[str] = []
        gated: List[str] = []

        # H2: a mechanism episode replaces the parametric nudge entirely.
        if "mechanism" in proposal:
            return self._apply_mechanism(str(proposal["mechanism"]), trigger_reason=trigger_reason)

        m_obj = int(self.problem.n_obj) if getattr(self, "problem", None) is not None else 3
        ranges = _param_ranges(m_obj)

        if "operator_choice" in proposal:
            choice = str(proposal["operator_choice"])
            # The preference is a *recommendation*: it becomes active only if the
            # arm clears the same gate that guards parameter changes (Prop. 6).
            # Otherwise a supervisor preference could steer the search with no
            # UCB evidence at all, which is exactly what the gate forbids.
            if choice != self._llm_preference and self.bandit.is_competitive(
                    choice, self.gate_ratio, allow_unpulled=False):
                self._llm_preference = choice
                changed.append("operator_choice")
            elif choice != self._llm_preference:
                gated.append("operator_choice")

        target_op = str(proposal.get("operator_choice") or self._llm_preference
                        or self._last_operator_used)
        eligible = _OPERATOR_PARAM_FAMILIES.get(target_op, ())
        op_updates: Dict[str, float] = {}
        for name, value in proposal.get("operator_params", {}).items():
            current = float(self._operator_params[name])
            lower, upper = ranges[name]
            if name not in eligible:
                if not math.isclose(float(value), current, rel_tol=0.0, abs_tol=1e-12):
                    gated.append(name)
                continue
            stepped = _step_clamp(current, float(value), lower, upper)
            if not math.isclose(stepped, current, rel_tol=0.0, abs_tol=1e-12):
                op_updates[name] = stepped
        if op_updates and not self.bandit.is_competitive(target_op, self.gate_ratio, allow_unpulled=False):
            gated.extend(sorted(op_updates))
            op_updates = {}

        apd_updates: Dict[str, Any] = {}
        if m_obj <= 2:
            if "apd_profile" in proposal and str(proposal["apd_profile"]) != self.apd_profile:
                gated.append("apd_profile")
            if "apd_alpha" in proposal and not math.isclose(
                    float(proposal["apd_alpha"]), float(self.apd_alpha), rel_tol=0.0, abs_tol=1e-12):
                gated.append("apd_alpha")
        else:
            target_prof = str(proposal.get("apd_profile", self.apd_profile))
            competitive = self.profile_bandit.is_competitive(
                target_prof, self.gate_ratio, allow_unpulled=True)
            if "apd_profile" in proposal and target_prof != self.apd_profile:
                if competitive:
                    apd_updates["apd_profile"] = target_prof
                else:
                    gated.append("apd_profile")
            if "apd_alpha" in proposal:
                lower, upper = ranges["apd_alpha"]
                current_alpha = float(self.apd_alpha)
                stepped = _step_clamp(current_alpha, float(proposal["apd_alpha"]), lower, upper)
                if not math.isclose(stepped, current_alpha, rel_tol=0.0, abs_tol=1e-12):
                    if competitive:
                        apd_updates["apd_alpha"] = stepped
                    else:
                        gated.append("apd_alpha")

        if op_updates and apd_updates:
            # Under critical triggers (niche_collapse / stagnation), allow joint operator + APD
            # updates in the same episode; other triggers stay single-family.
            if trigger_reason not in ("niche_collapse", "stagnation"):
                gated.extend(sorted(apd_updates))
                apd_updates = {}

        for name, value in op_updates.items():
            self._operator_params[name] = float(value)
            changed.append(name)
        for name, value in apd_updates.items():
            if name == "apd_profile":
                self.apd_profile = str(value)
            else:
                self.apd_alpha = float(value)
            changed.append(name)
        if "topology_estimate" in proposal:
            topology = str(proposal["topology_estimate"])
            if topology != self.topology_estimate:
                self.topology_estimate = topology
                changed.append("topology_estimate")
        return changed, gated

    #: Mechanisms gated to the regimes where they have leverage (spec-h2.md).
    _MECHANISM_REGIMES = ("niche_collapse", "stagnation")

    def _apply_mechanism(self, mechanism: str, *, trigger_reason: str = "manual") -> tuple[List[str], List[str]]:
        """Apply one structural mechanism from the certified set (H2).

        Relocation keeps directions L1-normalised. Density filling respects
        capacity, disabling ACOR shrinks the portfolio, and identity leaves it
        unchanged. An action outside its regime is a no-op.
        """
        mech_mod = importlib.import_module(".contract", package=__package__)
        action = str(mechanism).strip().lower()
        if action not in mech_mod.MECHANISM_ACTIONS:
            return [], [f"mechanism:{mechanism}"]

        regime_ok = (self.trigger_policy != "regime"
                     or self._regime_info.regime.value in self._MECHANISM_REGIMES
                     or str(trigger_reason) in self._MECHANISM_REGIMES)
        if not regime_ok:
            self.mechanism_action = "identity"
            return [], [action]

        applied: List[str] = []
        if action == "relocate_dirs":
            self._force_relocate_next = True
            applied.append("relocate_dirs")
        elif action == "apd_fill":
            if self.fill_rule != "apd":
                self._fill_rule_before_boost = self.fill_rule
                self.fill_rule = "apd"
            applied.append("apd_fill")
        elif action == "disable_acor":
            if self.bandit.disable("acor_mixture"):
                self.mechanism_disabled.append("acor_mixture")
                applied.append("disable_acor")
        self.mechanism_action = applied[0] if applied else "identity"
        self.mechanism_history.append(self.mechanism_action)
        return applied, []

    def _update_adapt_period(self) -> Optional[str]:
        """Apply Alg. 1's relocation schedule from the stagnation counter.

        Returns the changed parameter name, or ``None``. Decoupled from the
        supervisor so that the ``no_llm`` ablation follows the same schedule.
        """
        new_period = (max(10, self.adapt_period // 2) if self._stagnation > 2
                      else int(self._adapt_period_base))
        if new_period != self.adapt_period:
            self.adapt_period = new_period
            return "adapt_period"
        return None

    def llm_telemetry(self) -> Dict[str, Any]:
        """Return serializable telemetry for a completed AOS-APD-MaOEA run.

        ``llm_calls`` is the number of supervisor episodes and equals
        ``llm_applied + llm_noop + llm_fallbacks + llm_schema_rejected``.  ``llm_no_response``
        and ``llm_invalid_response`` are sub-counters of ``llm_fallbacks``.
        """
        latency = (sum(self._llm_latency_ms) / len(self._llm_latency_ms)
                   if self._llm_latency_ms else 0.0)
        regime_counts: Dict[str, int] = {}
        for event in self._llm_events:
            key = str(event.get("regime", ""))
            if key:
                regime_counts[key] = regime_counts.get(key, 0) + 1
        return {
            "regime_counts": regime_counts,
            "policy_mode": "episodic_local_llm" if self.use_llm else "disabled",
            "operator_policy": self.operator_policy,
            "bandit_arms": self.bandit_arms,
            "llm_enabled": int(self.use_llm),
            "llm_calls": len(self._llm_events),
            "llm_applied": int(self._llm_applied_count),
            "llm_noop": int(self._llm_noop_count),
            "llm_valid_responses": int(self._llm_applied_count) + int(self._llm_noop_count),
            "llm_fallbacks": int(self._llm_failed_count),
            "llm_failures": int(self._llm_failed_count),
            "llm_schema_rejected": int(self._llm_schema_rejected_count),
            "llm_no_response": int(self._llm_no_response_count),
            "llm_invalid_response": int(self._llm_invalid_response_count),
            "llm_mean_latency_ms": float(latency),
            "llm_last_status": str(self._llm_last_status),
            "llm_events": list(self._llm_events),
        }

    # ------------------------------------------------------------------
    # APD Environmental Selection (RVEA-style)
    # ------------------------------------------------------------------

    def _default_ref_dirs(self, m: int) -> np.ndarray:
        """Reference directions for the requested archive size.

        Das-Dennis is used only when ``ref_partitions`` is given explicitly; otherwise M == 2
        uses a dense Das-Dennis line and M > 2 a uniform (MUD) design of ``pop_size`` points.
        """
        if m <= 1:
            raise ValueError("the solver requires at least two objectives")
        if self._ref_partitions is not None:
            return np.asarray(
                get_reference_directions("das-dennis", n_obj=m, n_partitions=int(self._ref_partitions)),
                dtype=float,
            )
        if m == 2:
            return np.asarray(
                get_reference_directions("das-dennis", n_obj=2, n_partitions=max(1, self.pop_size - 1)),
                dtype=float,
            )
        W, _ = UniformPoint(self.pop_size, m, method="mud")
        return np.asarray(W, dtype=float)

    def _progress(self) -> float:
        """Fraction of the run completed (budget consumed), as required by the angle-penalised distance t / t_max.

        ``n_gen`` is the *current* generation counter, so the former ``self._t / n_gen`` was ~1 from the start and the
        angle penalty acted at full strength from the first generation."""
        term = getattr(self, "termination", None)
        if term is not None:
            try:
                term.update(self)
            except Exception:  # noqa: BLE001
                pass
            perc = getattr(term, "perc", None)
            if perc is not None and np.isfinite(perc):
                return float(perc)
        return self._t / 1000.0

    def _rank_selection(self, F: np.ndarray) -> np.ndarray:
        """Elitist truncation: non-dominated rank first, crowding on the boundary front.

        Angle-penalized survival keeps one champion per active niche and then fills by APD,
        which can retain a dominated point and drop a non-dominated one. Rank truncation
        cannot: every survivor is at least as good as any discarded candidate.
        """
        survivors: list[int] = []
        for front in NonDominatedSorting().do(F):
            if len(survivors) + len(front) <= self.pop_size:
                survivors.extend(int(i) for i in front)
            else:
                remaining = self.pop_size - len(survivors)
                crowding = calc_crowding_distance(F[front])
                best = np.argsort(-crowding)[:remaining]
                survivors.extend(int(front[i]) for i in best)
                break
        return np.asarray(survivors, dtype=int)

    def _normalize_objectives(self,
                              F: np.ndarray,
                              *,
                              F_nd: Optional[np.ndarray] = None,
                              basis: Optional[str] = None) -> np.ndarray:
        """Transform objectives consistently across APD selection, triggers and relocation.

        ``basis="adaptive"`` resolves the coordinate frame from a problem-independent
        observable instead of pinning it: the objective spans of the non-dominated set give
        the scale anisotropy ``kappa = max(span_j) / max(min(span_j), eps)``.  Below the
        threshold ``_ADAPTIVE_ANISOTROPY_TAU`` the front is already commensurate, so the
        raw translation keeps full resolution; above it, projecting through the hyperplane
        intercepts is what removes the axis domination.  Measured motivation: on regular
        fronts the simplex projection costs resolution (Delta_p 0.27 -> 0.44) while on
        scale-asymmetric fronts the translation collapses (Delta_p 4.9x worse), and no single
        fixed basis wins both.
        """
        mode = str(basis or getattr(self, "apd_norm_basis", "trans")).strip().lower()
        if mode == "adaptive":
            ref = F_nd if (F_nd is not None and len(F_nd) > 0) else F
            span = ref.max(axis=0) - ref.min(axis=0)
            hi = float(np.max(span))
            lo = max(float(np.min(span)), 1e-12)
            kappa = hi / lo if hi > 0.0 else 1.0
            previous = float(getattr(self, "_anisotropy_ema", kappa))
            ema = _ADAPTIVE_ANISOTROPY_EMA * previous + (1.0 - _ADAPTIVE_ANISOTROPY_EMA) * kappa
            self._anisotropy_ema = float(ema)
            last = str(getattr(self, "_last_norm_mode", "trans"))
            if ema > _ADAPTIVE_ANISOTROPY_TAU_HI:
                mode = "asf"
            elif ema < _ADAPTIVE_ANISOTROPY_TAU_LO:
                mode = "trans"
            else:
                mode = last if last in ("asf", "trans") else "trans"
            self._last_norm_mode = mode
            self._last_anisotropy = float(kappa)
        if mode == "trans":
            f_min = F.min(axis=0)
            z_min = f_min if self._z_min is None else np.minimum(self._z_min, f_min)
            return np.maximum(F - z_min, 0.0)
        if mode == "asf":
            # NSGA-III style: shift by the ideal, find one extreme point per objective
            # by the achievement scalarizing function, and normalize by the hyperplane
            # intercepts. Scale-free: the front lands on the simplex whatever the
            # problem's objective scales are, which `trans` cannot do.
            ref = F_nd if (F_nd is not None and len(F_nd) > 0) else F
            z_min = ref.min(axis=0)
            shifted = np.maximum(ref - z_min, 0.0)
            mm = shifted.shape[1]
            extremes = np.empty((mm, mm))
            for i in range(mm):
                w = np.ones(mm)
                w[i] = 1e-6
                asf = np.max(shifted / w, axis=1)
                extremes[i] = shifted[int(np.argmin(asf))]
            intercepts = None
            try:
                b = np.linalg.solve(extremes, np.ones(mm))
                cand = 1.0 / b
                if np.all(np.isfinite(cand)) and np.all(cand > 1e-9):
                    intercepts = cand
            except np.linalg.LinAlgError:
                intercepts = None
            if intercepts is None:
                span = ref.max(axis=0) - z_min
                intercepts = np.maximum(span, 1e-6)
            return np.maximum(F - z_min, 0.0) / np.maximum(intercepts, 1e-12)
        if mode == "pool":
            ref = F
        else:
            ref = F_nd if (F_nd is not None and len(F_nd) > 0) else F
        f_min = ref.min(axis=0)
        span = ref.max(axis=0) - f_min
        floor = max(1e-6, 0.01 * float(np.abs(f_min).max()))
        return (F - f_min) / np.maximum(span, floor)

    def _apd_selection(self, F: np.ndarray) -> np.ndarray:
        """Survival restricted to non-dominated fronts first while preserving ``N`` survivors.

        Keeps every non-dominated candidate when ``len(nd) < N`` and fills remaining slots from
        subsequent fronts ordered by Pareto rank and APD so the archive never shrinks below ``N``.
        """
        F = np.asarray(F, dtype=float)
        n = F.shape[0]
        target = int(self.pop_size)
        if n <= target:
            return np.arange(n, dtype=int)
        if not bool(getattr(self, "apd_nd_only", True)):
            return self._apd_selection_pool(F, target=target)
        fronts = NonDominatedSorting().do(F)
        nd = np.asarray(fronts[0], dtype=int)
        if len(nd) >= target:
            return nd[self._apd_selection_pool(F[nd], target=target)]
        survivors: list[int] = nd.tolist()
        for front in fronts[1:]:
            front_arr = np.asarray(front, dtype=int)
            if len(survivors) + len(front_arr) <= target:
                survivors.extend(front_arr.tolist())
            else:
                remaining = target - len(survivors)
                picked = front_arr[self._apd_selection_pool(F[front_arr], target=remaining)]
                survivors.extend(picked.tolist())
                break
        return np.asarray(survivors, dtype=int)

    def _apd_selection_pool(self, F: np.ndarray, *, target: Optional[int] = None) -> np.ndarray:
        """Angle-penalized survival over a candidate pool, returning ``target`` survivors."""
        F = np.asarray(F, dtype=float)
        if not np.all(np.isfinite(F)):
            raise ValueError("objective values must be finite before APD selection")
        n, m = F.shape
        if self.ref_dirs is None or self.ref_dirs.shape[1] != m:
            raise ValueError("reference directions were not initialized for this dimension")
        cap = int(self.pop_size if target is None else target)
        if cap <= 0:
            return np.empty(0, dtype=int)
        if n <= cap:
            return np.arange(n, dtype=int)

        nd_idx = NonDominatedSorting().do(F, only_non_dominated_front=True)
        F_nd = F[nd_idx] if len(nd_idx) > 0 else F
        Fn = self._normalize_objectives(F, F_nd=F_nd)

        ref_dirs = self.ref_dirs / np.maximum(
            np.linalg.norm(self.ref_dirs, axis=1, keepdims=True), 1e-12)
        fn_norms = np.linalg.norm(Fn, axis=1, keepdims=True)
        safe_norms = np.where(fn_norms < 1e-12, 1.0, fn_norms)
        v = Fn / safe_norms
        v = np.where(fn_norms < 1e-12, 0.0, v)

        cos = np.clip(v @ ref_dirs.T, -1.0, 1.0)
        assigned = np.argmax(cos, axis=1)
        theta = np.arccos(cos[np.arange(n), assigned])
        norm = np.linalg.norm(Fn, axis=1)

        K = int(ref_dirs.shape[0])
        if bool(getattr(self, "apd_norm_gamma", True)) and K > 1:
            cos_ref = np.clip(ref_dirs @ ref_dirs.T, -1.0, 1.0)
            np.fill_diagonal(cos_ref, -1.0)
            gamma = np.arccos(np.clip(np.max(cos_ref, axis=1), -1.0, 1.0))
            # Continuous angular floor avoids division instability or jumps near 1e-6.
            gamma = np.maximum(gamma, 1e-3)
            angle_ratio = theta / gamma[assigned]
        else:
            angle_ratio = theta

        t_hat = min(1.0, max(0.05, self._progress()))
        if self.apd_profile == "sigmoidal_barrier":
            penalty = 1.0 + float(m) * (1.0 / (1.0 + np.exp(-10.0 * (t_hat - 0.5)))) * angle_ratio
        elif self.apd_profile == "exponential_barrier":
            penalty = 1.0 + float(m) * (np.exp(self.apd_alpha * t_hat) - 1.0) * angle_ratio
        elif self.apd_profile == "diversity_boost":
            penalty = 1.0 + 2.0 * float(m) * angle_ratio
        else:
            penalty = 1.0 + float(m) * (t_hat ** self.apd_alpha) * angle_ratio
        apd = penalty * norm
        return niching_indices(cap, assigned, apd, fill=self.fill_rule)

    # ------------------------------------------------------------------
    # Reference Vector Adaptation
    # ------------------------------------------------------------------

    def _adapt_reference_directions(self,
                                    F: np.ndarray,
                                    ref_dirs: np.ndarray) -> np.ndarray:
        """Scale base directions to the active range and relocate inactive slots non-collinearly.

        First rescales the stored base simplex ``_base_ref_dirs`` by the objective spread so
        scaled fronts keep balanced angular coverage without distorting radial ``APD`` norms.
        Once search progress clears ``0.30`` (or when invoked standalone), inactive vectors are
        relocated toward uncovered normalized Pareto points via farthest-angle selection while
        enforcing a minimum pairwise angular separation ``theta_min`` so ``gamma`` never collapses.
        """
        ref_dirs = np.asarray(ref_dirs, dtype=float)
        F = np.asarray(F, dtype=float)
        if F.ndim != 2 or F.shape[0] < 2 or F.shape[1] <= 2 or ref_dirs.size == 0:
            return ref_dirs

        base = (self._base_ref_dirs.copy()
                if (self._base_ref_dirs is not None and self._base_ref_dirs.shape == ref_dirs.shape)
                else ref_dirs.copy())
        nd_idx = NonDominatedSorting().do(F, only_non_dominated_front=True)
        F_nd = F[nd_idx] if len(nd_idx) > 0 else F
        if F_nd.shape[0] < 2:
            return ref_dirs

        simplex_mode = self.apd_norm_basis in ("asf", "nd", "pool") or (
            self.apd_norm_basis == "adaptive"
            and str(getattr(self, "_last_norm_mode", "asf")) in ("asf", "nd", "pool")
        )
        if simplex_mode:
            scaled_base = base
        else:
            raw_span = np.max(F_nd, axis=0) - np.min(F_nd, axis=0)
            scale_floor = max(1e-6, 0.05 * float(raw_span.max()))
            scale = np.maximum(raw_span, scale_floor)
            scaled_base = base * scale[None, :]
        base_totals = np.maximum(scaled_base.sum(axis=1, keepdims=True), 1e-12)
        scaled_base = scaled_base / base_totals

        if getattr(self, "termination", None) is not None and self._progress() < 0.30:
            return scaled_base

        Fn = self._normalize_objectives(F_nd, F_nd=F_nd)
        norms = np.linalg.norm(Fn, axis=1, keepdims=True)
        nonzero = (norms >= 1e-12).reshape(-1)
        if not np.any(nonzero):
            return scaled_base
        unit = Fn[nonzero] / norms[nonzero]

        ref_unit = scaled_base / np.maximum(
            np.linalg.norm(scaled_base, axis=1, keepdims=True), 1e-12)
        assigned = np.argmax(np.clip(unit @ ref_unit.T, -1.0, 1.0), axis=1)

        K = int(scaled_base.shape[0])
        active = np.unique(assigned)
        inactive = np.setdiff1d(np.arange(K), active, assume_unique=False)
        if inactive.size == 0 or active.size == 0 or K < 2:
            return scaled_base

        cos_base = np.clip(ref_unit @ ref_unit.T, -1.0, 1.0)
        np.fill_diagonal(cos_base, -1.0)
        theta_min = max(
            math.radians(5.0),
            0.5 * float(np.median(np.arccos(np.clip(cos_base.max(axis=1), -1.0, 1.0)))),
        )
        min_sep_cos = math.cos(theta_min)

        cand_max_cos = np.max(unit @ ref_unit[active].T, axis=1)
        new_dirs = scaled_base.copy()
        for slot in inactive.tolist():
            idx = int(np.argmin(cand_max_cos))
            if cand_max_cos[idx] >= min_sep_cos:
                break
            vec = np.maximum(unit[idx], 0.0)
            total = float(vec.sum())
            if not np.isfinite(total) or total <= 0.0:
                continue
            new_dirs[slot] = vec / total
            vec_unit = vec / max(1e-12, float(np.linalg.norm(vec)))
            cand_max_cos = np.maximum(cand_max_cos, unit @ vec_unit)
        return new_dirs


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _nsga2_ranks(F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """NSGA-II non-dominated ranking with crowding distance tiebreak."""
    n = F.shape[0]
    if n == 0:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=float)
    nds = NonDominatedSorting()
    fronts = nds.do(F)
    ranks = np.empty(n, dtype=int)
    crowding = np.zeros(n, dtype=float)
    for rank_idx, front in enumerate(fronts):
        ranks[front] = rank_idx
        if len(front) > 1:
            crowding[front] = calc_crowding_distance(F[front])
        else:
            crowding[front[0]] = np.inf
    return ranks, crowding


ALGORITHMS = {"AOS-APD-MaOEA": AOSAPDMaOEA}
