"""BEATS — Behavioral & Epistemic Analysis Test Suite.

Engine-agnostic clinical diagnostic benchmark, 8-axis pathology grader,
pure-NumPy v4.1 Mondrian Power-Noisy-OR epistemic/behavioral auto-calibrator,
layered disk corpora resolver, regression comparator, deterministic CI gates,
and zero-dependency vector SVG + interactive HTML dashboard generator.
"""
from __future__ import annotations

BEATS_NAME = "BEATS"
BEATS_FULL_NAME = "Behavioral & Epistemic Analysis Test Suite"
BEATS_VERSION = "1.0.0"

from .calibration import (  # noqa: E402
    BEH_FEATURE_NAMES,
    GEOM_FEATURE_NAMES,
    INTERACTION_FEATURE_NAMES,
    ROUTE_FAMILIES,
    UNIFIED_FEATURE_NAMES,
    audit_model_weaknesses,
    build_unified_feature_vector,
    classify_route_family,
    compute_behavioral_metrics,
    fit_all_models,
    fit_behavioral_model_auto,
    fit_route_stats,
    load_calibration_npz,
    save_calibration_npz,
    score_episode,
)
from .compare import compare_summaries, evaluate_ci_gates  # noqa: E402
from .corpora import (  # noqa: E402
    default_corpora_root,
    list_corpora,
    resolve_corpus,
    validate_corpus_tree,
)
from .grader import (  # noqa: E402
    compute_beats_health_score,
    compute_clause_coverage_gap,
    grade_run,
)

__all__ = [
    "BEATS_NAME",
    "BEATS_FULL_NAME",
    "BEATS_VERSION",
    "BEH_FEATURE_NAMES",
    "GEOM_FEATURE_NAMES",
    "INTERACTION_FEATURE_NAMES",
    "ROUTE_FAMILIES",
    "UNIFIED_FEATURE_NAMES",
    "audit_model_weaknesses",
    "build_unified_feature_vector",
    "classify_route_family",
    "compare_summaries",
    "compute_beats_health_score",
    "compute_behavioral_metrics",
    "compute_clause_coverage_gap",
    "default_corpora_root",
    "evaluate_ci_gates",
    "fit_all_models",
    "fit_behavioral_model_auto",
    "fit_route_stats",
    "grade_run",
    "list_corpora",
    "load_calibration_npz",
    "resolve_corpus",
    "save_calibration_npz",
    "score_episode",
    "validate_corpus_tree",
]
