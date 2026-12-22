"""Catalog Taxonomy and Tier Classification Subsystem for EmoPyLab.

Formalizes the architectural maturity and algorithmic provenance of the solver catalog and holds the single
counting rule behind every catalog figure the project reports (``catalog_counts``):
- Tier 1: Native Full Implementations (Authorial / complex architectures with custom operators).
- Tier 2: Canonical Parametric Adapters (Standard literature algorithms with validated operators).
- Tier 3: Experimental / Community Contributed solvers.
"""

from __future__ import annotations

import re
from enum import Enum
from pathlib import Path
from typing import Any, NamedTuple

from .community_catalog import COMMUNITY_ALGORITHMS


class SolverTier(Enum):
    TIER_1_NATIVE = "Tier 1 (Native Full Implementation)"
    TIER_2_CANONICAL = "Tier 2 (Canonical Literature Adapter)"
    TIER_3_EXPERIMENTAL = "Tier 3 (Experimental / Prototype)"


class SolverMetadata(NamedTuple):
    name: str
    tier: SolverTier
    reference: str
    year: int
    flags: set[str]
    line_count: int


# Explicit registry of Tier 1 Native Full Implementations
TIER_1_NATIVE_REGISTRY: dict[str, dict[str, Any]] = {
    "gcs_maoea": {
        "name": "GCS-MaOEA",
        "reference": "Grid-based Corner Sort Many-Objective Evolutionary Algorithm",
        "year": 2025,
        "flags": {"many", "multi", "real", "grid", "corner_sort"},
    },
    "dnv_maoa": {
        "name": "DNV-MAOA",
        "reference": "Directional Normal Vector Many-Objective Optimization Algorithm",
        "year": 2025,
        "flags": {"many", "multi", "real", "directional", "normal_vector"},
    },
    "ssw": {
        "name": "SSW",
        "reference": "Stochastic Steepest Weights for Vector Optimization (Schaeffler, Schultz & Weinzierl, JOTA 2002)",
        "year": 2002,
        "flags": {"many", "multi", "real", "stochastic_differential_equations", "gradient_free"},
    },
    "gsa_ssw_mud": {
        "name": "GSA-SSW-MUD",
        "reference": "Population-Based Stochastic Optimizer with Gradient Subspace Approximation and Uniform Design (Santos & METISBr 2026)",
        "year": 2026,
        "flags": {"many", "multi", "real", "gradient_subspace_approximation", "stochastic_differential", "mud"},
    },
    "ssw2": {
        "name": "GSA-SSW-MUD",
        "reference": "Population-Based Stochastic Optimizer with Gradient Subspace Approximation and Uniform Design (Santos & METISBr 2026)",
        "year": 2026,
        "flags": {"many", "multi", "real", "gradient_subspace_approximation", "stochastic_differential", "mud"},
    },
    "sswcma": {
        "name": "SSWCMA",
        "reference": "Santos, Takahashi & Moreira. A CMA Stochastic Differential Equation Approach for Many-Objective Optimization. IEEE CEC 2012 (SSW: Schaffler, Schultz & Weinzierl, JOTA 2002; CMA: Hansen 2006, Igel, Hansen & Roth 2007)",
        "year": 2012,  # unconfirmed: taken from the folder name CEC2012-A1, not from the paper text
        "flags": {"many", "multi", "real", "covariance_matrix_adaptation", "stochastic_differential_equations"},
    },
    "aos_apd_maoea": {
        "name": "AOS-APD-MaOEA",
        "reference": "Adaptive Operator Selection and Angle-Penalized Distance for Many-Objective Evolutionary Optimization",
        "year": 2026,
        "flags": {"many", "multi", "real", "adaptive_operator_selection", "angle_penalized_distance"},
    },
    "gasde": {
        "name": "GASDE",
        "reference": "Guided Adaptive Surrogate Differential Evolution",
        "year": 2025,
        "flags": {"many", "multi", "real", "differential_evolution", "surrogate"},
    },
    "sage_moea": {
        "name": "SAGE-MOEA",
        "reference": "Surrogate-Assisted Grid-based Evolutionary MOEA",
        "year": 2025,
        "flags": {"surrogate", "grid", "expensive"},
    },
    "tc_maoea": {
        "name": "TC-MaOEA",
        "reference": "Tangent-Coupled Many-Objective Evolutionary Algorithm",
        "year": 2026,
        "flags": {"many", "multi", "real", "tangent_bundle", "manifold"},
    },
}


# Packages under ``algorithms/`` that hold code shared by several solvers instead of a solver of their own.
SHARED_UTILITY_ENTRIES: frozenset[str] = frozenset({"community_utils"})

_MOEAD_FAMILY = re.compile(r"moea_?d")


def _root(root_dir: Path | None) -> Path:
    return Path(root_dir) if root_dir is not None else Path(__file__).resolve().parent.parent.parent


def list_algorithm_entries(root_dir: Path | None = None) -> list[str]:
    """Names of the catalog entries: the packages under ``algorithms/`` (one directory with an ``__init__.py`` each)."""
    algo_dir = _root(root_dir) / "algorithms"
    if not algo_dir.is_dir():
        return []
    return sorted(d.name for d in algo_dir.iterdir()
                  if d.is_dir() and not d.name.startswith((".", "_")) and (d / "__init__.py").is_file())


def list_problem_classes() -> list[str]:
    """Names of the benchmark problem classes (backend-specific aliases of the same problem are not counted)."""
    from problems.registry import list_problem_names

    return sorted(name for name in list_problem_names() if not name.endswith("_jax"))


def count_adaptations(entries: list[str]) -> int:
    """Count the algorithms published by the community in an existing catalog snapshot."""
    return sum(name in COMMUNITY_ALGORITHMS for name in entries)


def catalog_counts(root_dir: Path | None = None) -> dict[str, Any]:
    """The figures of the catalog and the rule that produces each of them.

    * ``algorithm_entries``: packages under ``algorithms/``;
    * ``community_algorithms``: entries that implement an algorithm published by the community, under its usual name;
    * ``other_entries``: the remaining entries (native solvers, solvers under the project's own short names,
      shared utilities);
    * ``shared_utility_entries``: entries that hold shared code, not a solver;
    * ``moead_family_entries``: entries whose name carries the MOEA/D stem;
    * ``problem_classes``: benchmark problem classes of ``problems.registry``.
    """
    entries = list_algorithm_entries(root_dir)
    adapted = count_adaptations(entries)
    return {
        "algorithm_entries": len(entries),
        "community_algorithms": adapted,
        "other_entries": len(entries) - adapted,
        "shared_utility_entries": sorted(e for e in entries if e in SHARED_UTILITY_ENTRIES),
        "native_tier1_entries": sorted(e for e in entries if e in TIER_1_NATIVE_REGISTRY),
        "moead_family_entries": sum(1 for e in entries if _MOEAD_FAMILY.search(e)),
        "problem_classes": len(list_problem_classes()),
    }


def print_taxonomy_summary() -> None:
    """Prints a structured summary of the algorithm catalog taxonomy."""
    counts = catalog_counts()
    native = [k for k in TIER_1_NATIVE_REGISTRY if k in set(counts["native_tier1_entries"])]
    print("=" * 70)
    print(f"  EmoPyLab Metaheuristic Catalog Taxonomy ({counts['algorithm_entries']} entries)")
    print("=" * 70)
    print(f"  - Algorithms published by the scientific community: {counts['community_algorithms']}")
    print(f"  - Other entries: {counts['other_entries']} "
          f"(of which shared utility packages: {', '.join(counts['shared_utility_entries']) or 'none'})")
    print(f"  - MOEA/D-family entries: {counts['moead_family_entries']}")
    print(f"  - Benchmark problem classes: {counts['problem_classes']}")
    print(f"  - Tier 1 Native Full Architectures: {len(native)} entries")
    for key in native:
        meta = TIER_1_NATIVE_REGISTRY[key]
        print(f"    * {meta['name']} ({meta['year']}): {meta['reference']}")
    print("  - Tier 2 Canonical Literature Adapters: every other solver entry")
    print("=" * 70)


def classify_algorithm(algo_name: str, root_dir: Path | None = None) -> SolverMetadata:
    """Classifies any registered algorithm into Tier 1, Tier 2, or Tier 3."""
    clean_name = algo_name.lower().replace("-", "_")
    if clean_name in TIER_1_NATIVE_REGISTRY:
        info = TIER_1_NATIVE_REGISTRY[clean_name]
        return SolverMetadata(
            name=info["name"],
            tier=SolverTier.TIER_1_NATIVE,
            reference=info["reference"],
            year=info["year"],
            flags=info["flags"],
            line_count=1000,
        )
    return SolverMetadata(
        name=algo_name,
        tier=SolverTier.TIER_2_CANONICAL,
        reference="Canonical Evolutionary Multi-Objective Algorithm",
        year=2020,
        flags={"multi", "real"},
        line_count=200,
    )


def get_catalog_summary(root_dir: Path | None = None) -> dict[str, Any]:
    """Returns a structured summary dictionary of the solver catalog."""
    if root_dir is None:
        root_dir = Path(__file__).resolve().parent.parent.parent
    else:
        root_dir = Path(root_dir)

    algo_dir = root_dir / "algorithms"
    solvers: list[SolverMetadata] = []

    if algo_dir.is_dir():
        for p in sorted(algo_dir.iterdir(), key=lambda x: x.name.lower()):
            if not p.is_dir() or p.name.startswith((".", "__")):
                continue
            name = p.name
            main_file = p / f"{name}.py"
            lines = 0
            if main_file.is_file():
                try:
                    lines = len(main_file.read_text(encoding="utf-8", errors="replace").splitlines())
                except Exception:
                    lines = 0

            meta = classify_algorithm(name, root_dir=root_dir)
            if lines > 0:
                meta = SolverMetadata(
                    name=meta.name,
                    tier=meta.tier,
                    reference=meta.reference,
                    year=meta.year,
                    flags=meta.flags,
                    line_count=lines,
                )
            solvers.append(meta)
    else:
        for key in sorted(TIER_1_NATIVE_REGISTRY.keys()):
            solvers.append(classify_algorithm(key, root_dir=root_dir))

    breakdown: dict[str, int] = {}
    for tier in SolverTier:
        breakdown[tier.value] = sum(1 for s in solvers if s.tier == tier)

    return {
        "total_solvers": len(solvers),
        "breakdown_by_tier": breakdown,
        "solvers": solvers,
    }


__all__ = [
    "SolverTier",
    "SolverMetadata",
    "TIER_1_NATIVE_REGISTRY",
    "COMMUNITY_ALGORITHMS",
    "SHARED_UTILITY_ENTRIES",
    "catalog_counts",
    "list_algorithm_entries",
    "list_problem_classes",
    "print_taxonomy_summary",
    "classify_algorithm",
    "get_catalog_summary",
]

