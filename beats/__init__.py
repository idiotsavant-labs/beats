"""BEATS — Behavioral & Epistemic Analysis Test Suite.

Engine-agnostic clinical diagnostic benchmark, 8-axis pathology grader,
pure-NumPy v4.1 Mondrian Power-Noisy-OR epistemic/behavioral auto-calibrator,
layered disk corpora resolver, regression comparator, deterministic CI gates,
and zero-dependency vector SVG + interactive HTML dashboard generator.
"""
from __future__ import annotations

BEATS_NAME = "BEATS"
BEATS_FULL_NAME = "Behavioral & Epistemic Analysis Test Suite"
BEATS_VERSION = "1.1.0"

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
from .sleep_export import (  # noqa: E402
    export_sleep_bundle,
    recommend_sleep_level,
    synthesize_expected_truth,
)
from .vllm_bridge import (  # noqa: E402
    VllmSubspaceProjector,
    decode_fp16_b64_vector,
    encode_fp16_b64_vector,
    format_vllm_response_extension,
    load_vllm_epist_trace_jsonl,
    normalize_vllm_idiotsavant_telemetry,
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
    "VllmSubspaceProjector",
    "audit_model_weaknesses",
    "build_unified_feature_vector",
    "classify_route_family",
    "compare_summaries",
    "compute_beats_health_score",
    "compute_behavioral_metrics",
    "compute_clause_coverage_gap",
    "decode_fp16_b64_vector",
    "default_corpora_root",
    "encode_fp16_b64_vector",
    "evaluate_ci_gates",
    "export_sleep_bundle",
    "fit_all_models",
    "fit_behavioral_model_auto",
    "fit_route_stats",
    "format_vllm_response_extension",
    "grade_run",
    "list_corpora",
    "load_calibration_npz",
    "load_vllm_epist_trace_jsonl",
    "normalize_vllm_idiotsavant_telemetry",
    "recommend_sleep_level",
    "resolve_corpus",
    "save_calibration_npz",
    "score_episode",
    "synthesize_expected_truth",
    "validate_corpus_tree",
]
