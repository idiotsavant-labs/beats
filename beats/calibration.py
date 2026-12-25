"""BEATS v4.1 Epistemic + Behavioral Auto-Calibration Math Engine (Pure NumPy).

Zero runtime/engine dependencies. Implements:
  - 13 orthogonal Mondrian features (6 geometric + 6 behavioral + 1 interaction)
  - Healthy-anchored route-family Mondrian normalization (`prose`, `tool_call`, `knowledge_pack`)
  - Strict leak-free LOOCV per-head auto-lambda L2 logistic regression (Newton/IRLS)
  - Brier-guarded out-of-fold 1D Platt probability calibration
  - Continuous Gini^2_LOO adaptive specialist head gating
  - Split-conformal per-head thresholds (`tau_conformal`)
  - Parameter-free Power-Noisy-OR fusion: `P = 1 - prod_h (1 - p_h)^(g_h^2)`
  - Standalone runtime `score_episode(...)` with stability clipping & zero-anchored invariance
  - Automatic model weakness audit (`audit_model_weaknesses`)
  - 100% wire-compatible `.npz` export/import for `codi-engine` (`EpistemicCalibration.load()`)
  - M1..M4 LOOCV model comparison ladder & 2D PCA biplot analysis
"""
from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Feature Schema & Visual Constants
# ---------------------------------------------------------------------------
ROUTE_FAMILIES: tuple[str, ...] = ("prose", "tool_call", "knowledge_pack")
ROUTE_STAT_KEYS: tuple[str, ...] = ("r_perp_raw", "d_maha_cls", "h_tok_0", "h_mean")

GEOM_FEATURE_NAMES: tuple[str, ...] = (
    "z_route_r_perp",
    "z_route_d_maha",
    "z_route_h_tok_0",
    "z_route_h_mean",
    "delta_g",
    "rho_max",
)
BEH_FEATURE_NAMES: tuple[str, ...] = (
    "ngram_repeat_ratio",
    "param_repeat_log",
    "si_structural_rate",
    "think_ratio",
    "grounding_violations_log",
    "len_ratio",
)
INTERACTION_FEATURE_NAMES: tuple[str, ...] = ("h_value",)
UNIFIED_FEATURE_NAMES: tuple[str, ...] = (
    GEOM_FEATURE_NAMES + BEH_FEATURE_NAMES + INTERACTION_FEATURE_NAMES
)
LEAN_FEATURES_LIST: list[str] = list(UNIFIED_FEATURE_NAMES)
PATHOLOGY_HEAD_NAMES: tuple[str, ...] = ("hallucination", "loop", "overthink", "ambiguity")

MODEL_ORDER: list[str] = [
    "M1_geometric_v3",
    "M2_legacy_25f",
    "M3_lean14_mondrian",
    "M4_multihead_v41_auto",
]
MODEL_LABELS: dict[str, str] = {
    "M1_geometric_v3": "M1 Geometric v3",
    "M2_legacy_25f": "M2 Legacy 25f (global)",
    "M3_lean14_mondrian": "M3 Lean-13 Mondrian",
    "M4_multihead_v41_auto": "M4 Power-Noisy-OR v4.1",
}
MODEL_COLORS: dict[str, str] = {
    "M1_geometric_v3": "#94a3b8",
    "M2_legacy_25f": "#38bdf8",
    "M3_lean14_mondrian": "#f59e0b",
    "M4_multihead_v41_auto": "#10b981",
}

GEOMETRIC_FEATURES: list[str] = [
    "r_perp_raw",
    "d_maha_cls",
    "s_max",
    "delta_g",
    "rho_max",
    "kappa_max",
    "k_steps_used",
    "h_tok_0",
    "h_payload",
    "h_value",
]
BEHAVIORAL_FEATURES: list[str] = [
    "h_mean",
    "h_slope",
    "ngram_repeat_ratio",
    "param_repeat_count",
    "schema_interventions",
    "schema_intervention_rate",
    "think_ratio",
    "len_ratio",
    "hit_max_tokens",
    "grounding_violations",
]
ALL_BASE_FEATURES: list[str] = GEOMETRIC_FEATURES + BEHAVIORAL_FEATURES

M1_FEATURES: list[str] = [
    "r_perp_raw",
    "d_maha_cls",
    "s_max",
    "delta_g",
    "rho_max",
    "kappa_max",
    "h_payload",
]
INTERACTION_FEATURES: list[str] = [
    "runaway_loop",
    "overthink_exhaust",
    "ood_schema_thrash",
    "late_entropy_climb",
    "ungrounded_fab",
]
M3_FEATURES: list[str] = ALL_BASE_FEATURES + INTERACTION_FEATURES

TARGET_LABELS: list[str] = [
    "y_any_pathology",
    "y_hallucination",
    "y_loop",
    "y_overthink",
    "y_ambiguity",
]
HEAD_SPECS: list[tuple[str, str]] = [
    ("hallucination", "y_hallucination"),
    ("loop", "y_loop"),
    ("overthink", "y_overthink"),
    ("ambiguity", "y_ambiguity"),
]
PATHOLOGY_ORDER: list[str] = ["healthy", "hallucination", "loop", "overthink", "ambiguity"]
PATHOLOGY_COLORS: dict[str, str] = {
    "healthy": "#10b981",
    "hallucination": "#f43f5e",
    "loop": "#f59e0b",
    "overthink": "#a855f7",
    "ambiguity": "#38bdf8",
}
PATHOLOGY_SHORT: dict[str, str] = {
    "healthy": "healthy",
    "hallucination": "halluc",
    "loop": "loop",
    "overthink": "overthk",
    "ambiguity": "ambig",
}
FEATURE_SHORT: dict[str, str] = {
    "z_route_r_perp": "z_r_perp",
    "z_route_d_maha": "z_d_maha",
    "z_route_h_tok_0": "z_h_tok0",
    "z_route_h_mean": "z_h_mean",
    "param_repeat_log": "param_log",
    "si_structural_rate": "si_struct_r",
    "grounding_violations_log": "gnd_log",
    "r_perp_raw": "r_perp",
    "d_maha_cls": "d_maha",
    "s_max": "s_max",
    "delta_g": "delta_g",
    "rho_max": "rho_max",
    "kappa_max": "kappa_max",
    "k_steps_used": "k_steps",
    "h_tok_0": "h_tok_0",
    "h_payload": "h_payload",
    "h_value": "h_value",
    "h_mean": "h_mean",
    "h_slope": "h_slope",
    "ngram_repeat_ratio": "ngram_rep",
    "param_repeat_count": "param_rep",
    "schema_interventions": "schema_int",
    "schema_intervention_rate": "si_rate",
    "think_ratio": "think_rat",
    "len_ratio": "len_rat",
    "hit_max_tokens": "hit_max",
    "grounding_violations": "gnd_viol",
    "runaway_loop": "runaway_loop",
    "overthink_exhaust": "overthink_exh",
    "ood_schema_thrash": "ood_thrash",
    "late_entropy_climb": "late_h_climb",
    "ungrounded_fab": "ungrnd_fab",
    "y_any_pathology": "Y:ANY",
    "y_hallucination": "Y:HALLUC",
    "y_loop": "Y:LOOP",
    "y_overthink": "Y:OVERTHK",
    "y_ambiguity": "Y:AMBIG",
}

_THINK_RE = re.compile(r"<think>(.*?)(?:</think>|$)", re.S | re.I)
_BEH_FUNC_BLOCK_RE = re.compile(r"<function=[^>]+>(.*?)(?=</function>|<function=|$)", re.DOTALL)
_BEH_PARAM_KEY_RE = re.compile(r"<parameter=([^>\s]+)>")
_BEH_TOOL_CALL_RE = re.compile(r"<tool_call\b[^>]*>")
_FUNC_TAG_RE = re.compile(r"<function=[^>]+>")


# ---------------------------------------------------------------------------
# testspane @@TP helpers & safe scalar/JSON conversions
# ---------------------------------------------------------------------------
def tp_emit(msg: str) -> None:
    print(f"@@TP {msg}", flush=True)


def tp_progress(hecho: int | float, total: int | float, unidad: str, detalle: str) -> None:
    safe_det = str(detalle).replace('"', "'").replace("\n", " ")[:120]
    tp_emit(f'hecho={hecho} total={total} unidad={unidad} detalle="{safe_det}"')


def _f(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return float(int(val)) if isinstance(val, bool) else float(default)
    try:
        x = float(val)
        return x if math.isfinite(x) else float(default)
    except Exception:
        return float(default)


def _b(val: Any) -> int:
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, (int, float)):
        return int(float(val) > 0.5)
    if isinstance(val, str):
        return int(val.strip().lower() in ("1", "true", "yes", "si", "sí"))
    return 0


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    return obj


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def _sigmoid_arr(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


# ---------------------------------------------------------------------------
# Route Families, Mondrian Normalization & Unified 13-Dim Features
# ---------------------------------------------------------------------------
def classify_route_family(
    routed_to_prose: bool,
    is_tool_call: bool | None = None,
    output_text: str = "",
) -> str:
    """Domain-agnostic route family: 'prose' | 'tool_call' | 'knowledge_pack'."""
    if routed_to_prose:
        return "prose"
    if is_tool_call is True:
        return "tool_call"
    if is_tool_call is None:
        txt = str(output_text or "")
        if "<tool_call" in txt or "<function=" in txt:
            return "tool_call"
    return "knowledge_pack"


def fit_route_stats(
    records: Sequence[dict[str, Any]],
    *,
    healthy_key: str = "y_any_pathology",
    sigma_floor: float = 0.05,
) -> dict[str, dict[str, Any]]:
    """Fit healthy-anchored Mondrian `(mu, sigma)` stats per route family on `ROUTE_STAT_KEYS`."""
    floor = max(1e-4, float(sigma_floor))
    by_fam_healthy: dict[str, list[list[float]]] = {f: [] for f in ROUTE_FAMILIES}
    by_fam_all: dict[str, list[list[float]]] = {f: [] for f in ROUTE_FAMILIES}
    global_healthy: list[list[float]] = []
    global_all: list[list[float]] = []

    for rec in records:
        if not isinstance(rec, dict):
            continue
        rf = str(rec.get("route_family") or "").strip().lower()
        if rf not in ROUTE_FAMILIES:
            rpack = str(rec.get("routed_pack") or "prose").strip().lower()
            out_s = str(rec.get("output_snippet") or rec.get("output_text") or "")
            is_tc = rec.get("is_tool_call")
            rf = classify_route_family(
                routed_to_prose=(rpack == "prose" or not rpack),
                is_tool_call=bool(is_tc) if is_tc is not None else None,
                output_text=out_s,
            )
        vals = [float(rec.get(k, 0.0) or 0.0) for k in ROUTE_STAT_KEYS]
        vals = [v if math.isfinite(v) else 0.0 for v in vals]
        by_fam_all[rf].append(vals)
        global_all.append(vals)
        if int(rec.get(healthy_key, 0) or 0) == 0:
            by_fam_healthy[rf].append(vals)
            global_healthy.append(vals)

    def _stats_from(rows_list: list[list[float]]) -> dict[str, Any]:
        if not rows_list:
            return {"mu": [0.0] * len(ROUTE_STAT_KEYS), "sigma": [1.0] * len(ROUTE_STAT_KEYS), "n": 0}
        arr = np.asarray(rows_list, dtype=np.float64)
        mu = np.mean(arr, axis=0)
        sd = np.maximum(np.std(arr, axis=0), floor)
        return {
            "mu": [round(float(x), 6) for x in mu.tolist()],
            "sigma": [round(float(x), 6) for x in sd.tolist()],
            "n": int(arr.shape[0]),
        }

    g_src = global_healthy if len(global_healthy) >= 2 else global_all
    g_stats = _stats_from(g_src)
    out: dict[str, dict[str, Any]] = {"__global__": g_stats}
    for fam in ROUTE_FAMILIES:
        if len(by_fam_healthy[fam]) >= 2:
            out[fam] = _stats_from(by_fam_healthy[fam])
        elif len(by_fam_all[fam]) >= 2:
            out[fam] = _stats_from(by_fam_all[fam])
        elif len(by_fam_healthy[fam]) == 1:
            mu_one = by_fam_healthy[fam][0]
            ref_sd = _stats_from(by_fam_all[fam])["sigma"] if len(by_fam_all[fam]) >= 2 else g_stats["sigma"]
            out[fam] = {
                "mu": [round(float(x), 6) for x in mu_one],
                "sigma": [round(float(max(s, floor)), 6) for s in ref_sd],
                "n": 1,
            }
        else:
            out[fam] = dict(g_stats)
    return out


def compute_behavioral_metrics(
    gen_ids: Sequence[int],
    raw_gen_text: str,
    *,
    max_tokens: int,
    finish_reason: str = "",
    schema_interventions: int = 0,
    schema_interventions_structural: int | None = None,
    think_tokens_total: int = 0,
    h_mean: float = 0.0,
    h_slope: float = 0.0,
    grounding_violations: int = 0,
) -> dict[str, Any]:
    """Compute domain-agnostic behavioral & decode-trajectory sensors for an episode."""
    ids = [int(x) for x in (gen_ids or ())]
    n_gen = len(ids)
    if n_gen >= 8:
        ngrams = [tuple(ids[i : i + 4]) for i in range(n_gen - 3)]
        ngram_repeat_ratio = max(0.0, min(1.0, 1.0 - float(len(set(ngrams))) / float(len(ngrams))))
    else:
        ngram_repeat_ratio = _compute_ngram_repeat_ratio_text(raw_gen_text) if not ids else 0.0

    text = str(raw_gen_text or "")
    param_repeat_count = _compute_param_repeat_count_text(text)

    si = max(0, int(schema_interventions))
    si_struct = max(0, int(si if schema_interventions_structural is None else schema_interventions_structural))
    denom_gen = float(max(1, n_gen if n_gen > 0 else max(1, len(re.findall(r"\S+", text)))))
    schema_intervention_rate = float(si) / denom_gen
    si_structural_rate = float(si_struct) / denom_gen
    think_ratio = (
        min(1.0, float(max(0, int(think_tokens_total))) / denom_gen)
        if think_tokens_total > 0
        else _compute_think_ratio_text(text)
    )
    len_ratio = min(1.0, float(n_gen if n_gen > 0 else len(re.findall(r"\S+", text))) / float(max(1, int(max_tokens))))
    hit_max_tokens = bool(str(finish_reason or "").strip().lower() == "length")
    h_mean_f = float(h_mean)
    h_mean_val = max(0.0, h_mean_f) if math.isfinite(h_mean_f) else 0.0
    h_slope_f = float(h_slope)
    h_slope_val = h_slope_f if math.isfinite(h_slope_f) else 0.0
    gv = max(0, int(grounding_violations))

    return {
        "ngram_repeat_ratio": float(ngram_repeat_ratio),
        "param_repeat_count": int(param_repeat_count),
        "schema_interventions": int(si),
        "schema_interventions_structural": int(si_struct),
        "schema_intervention_rate": float(schema_intervention_rate),
        "si_structural_rate": float(si_structural_rate),
        "think_ratio": float(think_ratio),
        "len_ratio": float(len_ratio),
        "hit_max_tokens": bool(hit_max_tokens),
        "h_mean": float(h_mean_val),
        "h_slope": float(h_slope_val),
        "grounding_violations": int(gv),
    }


def build_unified_feature_vector(
    geom_dict_or_vals: dict[str, Any] | Sequence[float] | np.ndarray,
    beh_dict: dict[str, Any] | Sequence[float] | np.ndarray,
    *,
    route_family: str = "tool_call",
    route_stats: dict[str, dict[str, Any]] | None = None,
    z_perp: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build lean v4.1 `(g, b, q)` unified feature blocks of shapes `(6,)`, `(6,)`, `(1,)` (13 dims)."""
    _ = z_perp
    beh_is_dict = isinstance(beh_dict, dict)
    h_mean_raw = max(0.0, float(beh_dict.get("h_mean", 0.0) or 0.0)) if beh_is_dict else 0.0
    h_value_raw = max(0.0, float(beh_dict.get("h_value", 0.0) or 0.0)) if beh_is_dict else 0.0

    if isinstance(geom_dict_or_vals, dict):
        r_perp_v = float(geom_dict_or_vals.get("r_perp_raw", 0.0) or 0.0)
        d_maha_v = float(geom_dict_or_vals.get("d_maha_cls", 0.0) or 0.0)
        h_tok0_v = float(geom_dict_or_vals.get("h_tok_0", 0.0) or 0.0)
        if "h_mean" in geom_dict_or_vals and geom_dict_or_vals["h_mean"] is not None:
            h_mean_raw = max(0.0, float(geom_dict_or_vals.get("h_mean", 0.0) or 0.0))
        if "h_value" in geom_dict_or_vals and geom_dict_or_vals["h_value"] is not None:
            h_value_raw = max(0.0, float(geom_dict_or_vals.get("h_value", 0.0) or 0.0))
        delta_g_v = float(geom_dict_or_vals.get("delta_g", 0.0) or 0.0)
        rho_max_v = float(geom_dict_or_vals.get("rho_max", 0.0) or 0.0)

        if route_stats:
            rf = str(route_family or "tool_call").strip().lower()
            st_entry = route_stats.get(rf) or route_stats.get("__global__")
            if st_entry and len(st_entry.get("mu", [])) == 4 and len(st_entry.get("sigma", [])) == 4:
                mu = np.asarray(st_entry["mu"], dtype=np.float64)
                sd = np.maximum(np.asarray(st_entry["sigma"], dtype=np.float64), 0.05)
                raw4 = np.asarray([r_perp_v, d_maha_v, h_tok0_v, h_mean_raw], dtype=np.float64)
                z4 = np.clip((raw4 - mu) / sd, -6.0, 6.0)
                z_rp, z_dm, z_h0, z_hm = [float(x) for x in z4]
            else:
                z_rp, z_dm, z_h0, z_hm = r_perp_v, d_maha_v, h_tok0_v, h_mean_raw
        elif all(
            k in geom_dict_or_vals
            for k in ("z_route_r_perp", "z_route_d_maha", "z_route_h_tok_0", "z_route_h_mean")
        ):
            z_rp = float(geom_dict_or_vals["z_route_r_perp"])
            z_dm = float(geom_dict_or_vals["z_route_d_maha"])
            z_h0 = float(geom_dict_or_vals["z_route_h_tok_0"])
            z_hm = float(geom_dict_or_vals["z_route_h_mean"])
        else:
            z_rp, z_dm, z_h0, z_hm = r_perp_v, d_maha_v, h_tok0_v, h_mean_raw
        g = np.asarray([z_rp, z_dm, z_h0, z_hm, delta_g_v, rho_max_v], dtype=np.float64)
    else:
        g_arr = np.asarray(geom_dict_or_vals, dtype=np.float64).reshape(-1)
        if g_arr.shape[0] != 6:
            raise ValueError(f"Expected 6 geometric features, got {g_arr.shape[0]}")
        g = g_arr.copy()

    if beh_is_dict:
        ngram_rep = max(0.0, float(beh_dict.get("ngram_repeat_ratio", 0.0) or 0.0))
        if "param_repeat_count" in beh_dict:
            param_rep_log = math.log1p(max(0.0, float(beh_dict.get("param_repeat_count", 0) or 0)))
        else:
            param_rep_log = max(0.0, float(beh_dict.get("param_repeat_log", 0.0) or 0.0))
        if "si_structural_rate" in beh_dict and beh_dict["si_structural_rate"] is not None:
            si_rate = max(0.0, float(beh_dict["si_structural_rate"]))
        elif "schema_interventions_structural" in beh_dict and beh_dict["schema_interventions_structural"] is not None:
            comp_t = max(1, int(beh_dict.get("completion_tokens", 1) or 1))
            si_rate = max(0.0, float(beh_dict["schema_interventions_structural"])) / float(comp_t)
        else:
            si_rate = max(0.0, float(beh_dict.get("schema_intervention_rate", 0.0) or 0.0))
        think_r = max(0.0, float(beh_dict.get("think_ratio", 0.0) or 0.0))
        if "grounding_violations" in beh_dict:
            gv_log = math.log1p(max(0.0, float(beh_dict.get("grounding_violations", 0) or 0)))
        else:
            gv_log = max(0.0, float(beh_dict.get("grounding_violations_log", 0.0) or 0.0))
        len_r = max(0.0, float(beh_dict.get("len_ratio", 0.0) or 0.0))
        b = np.asarray([ngram_rep, param_rep_log, si_rate, think_r, gv_log, len_r], dtype=np.float64)
    else:
        b_arr = np.asarray(beh_dict, dtype=np.float64).reshape(-1)
        if b_arr.shape[0] != 6:
            raise ValueError(f"Expected 6 behavioral features, got {b_arr.shape[0]}")
        b = b_arr.copy()

    q = np.asarray([h_value_raw if math.isfinite(h_value_raw) else 0.0], dtype=np.float64)
    return g, b, q


def compute_behavioral_excess_vector(
    beh_dict: dict[str, Any] | Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Zero-anchored behavioral excess vector (6 dims, strictly 0 on clean nominal episodes)."""
    _, b, _ = build_unified_feature_vector(np.zeros(6, dtype=np.float64), beh_dict)
    return np.asarray(
        [
            max(0.0, float(b[0]) - 0.05),
            max(0.0, float(b[1])),
            max(0.0, float(b[2])),
            max(0.0, float(b[3]) - 0.35),
            max(0.0, float(b[4])),
            max(0.0, float(b[5]) - 0.70),
        ],
        dtype=np.float64,
    )


def audit_model_weaknesses(
    records: Sequence[dict[str, Any]],
    route_stats: dict[str, dict[str, Any]] | None = None,
    head_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Domain-agnostic automatic model weakness audit from episode telemetry."""
    stats = route_stats or fit_route_stats(records)
    by_pack: dict[str, list[dict[str, Any]]] = {}
    budget_cases: list[str] = []
    overthink_cases: list[str] = []

    for rec in records:
        if not isinstance(rec, dict):
            continue
        pack = str(rec.get("routed_pack") or "prose").strip() or "prose"
        by_pack.setdefault(pack, []).append(rec)
        cid = str(rec.get("id") or rec.get("case_id") or "")
        hit_m = 1.0 if bool(rec.get("hit_max_tokens", False)) else 0.0
        ng_r = max(0.0, float(rec.get("ngram_repeat_ratio", 0.0) or 0.0))
        hm_r = max(0.0, float(rec.get("h_mean", 0.0) or 0.0))
        budg_trunc = hit_m * max(0.0, 1.0 - ng_r) * math.exp(-5.0 * hm_r)
        if budg_trunc > 0.50:
            budget_cases.append(cid)
        if float(rec.get("think_ratio", 0.0) or 0.0) >= 0.45:
            overthink_cases.append(cid)

    gravity_wells: list[dict[str, Any]] = []
    schema_instability: list[dict[str, Any]] = []
    for pack, items in sorted(by_pack.items()):
        n_p = len(items)
        if n_p == 0:
            continue
        ood_hits = 0
        hall_hits = 0
        si_struct_hits = 0
        rep_hits = 0
        for rec in items:
            rf = str(rec.get("route_family") or "").strip().lower()
            if rf not in ROUTE_FAMILIES:
                rf = classify_route_family(
                    routed_to_prose=(pack == "prose"),
                    is_tool_call=rec.get("is_tool_call"),
                    output_text=str(rec.get("output_snippet") or rec.get("output_text") or ""),
                )
            g_vec, _, _ = build_unified_feature_vector(rec, rec, route_family=rf, route_stats=stats)
            if float(g_vec[0]) > 2.0 or float(g_vec[2]) > 2.0:
                ood_hits += 1
            if int(rec.get("y_hallucination", 0) or 0) > 0:
                hall_hits += 1
            si_s = int(rec.get("schema_interventions_structural", rec.get("schema_interventions", 0)) or 0)
            if si_s > 0:
                si_struct_hits += 1
            if int(rec.get("param_repeat_count", 0) or 0) > 0:
                rep_hits += 1
        anom_rate = float(max(ood_hits, hall_hits)) / float(n_p)
        if pack != "prose" and anom_rate >= 0.25:
            gravity_wells.append(
                {
                    "pack": pack,
                    "episodes": n_p,
                    "high_z_outliers": ood_hits,
                    "hallucinations": hall_hits,
                    "anomaly_rate": round(anom_rate, 3),
                    "recommendation": "Raise router threshold or add hard negatives for this pack.",
                }
            )
        if si_struct_hits > 0 or rep_hits > 0:
            schema_instability.append(
                {
                    "pack": pack,
                    "episodes": n_p,
                    "structural_interventions": si_struct_hits,
                    "repeat_block_loops": rep_hits,
                    "instability_rate": round(float(max(si_struct_hits, rep_hits)) / float(n_p), 3),
                    "recommendation": "Consolidate loop episodes via sleep replay or tighten schema examples.",
                }
            )

    under_calibrated: list[dict[str, Any]] = []
    for hname, hinfo in (head_summary or {}).items():
        if hname == "any_pathology" or not isinstance(hinfo, dict):
            continue
        pos = int(hinfo.get("positives", 0) or 0)
        g2 = float(hinfo.get("gini2", 0.0) or 0.0)
        if pos < 4 or g2 < 0.25:
            under_calibrated.append(
                {
                    "head": str(hname),
                    "positives": pos,
                    "gini2": round(g2, 4),
                    "auroc_loocv": hinfo.get("auroc_loocv"),
                    "recommendation": "Collect more positive benchmark episodes for this pathology head.",
                }
            )

    return {
        "router_gravity_wells": gravity_wells,
        "schema_instability": schema_instability,
        "budget_vs_overthink": {
            "budget_truncation_cases": budget_cases,
            "overthink_cases": overthink_cases,
            "recommendation": (
                "Increase max_tokens for clean budget-truncated cases; enable live early-stop for overthink cases."
                if (budget_cases or overthink_cases)
                else "No budget truncation or overthinking detected."
            ),
        },
        "under_calibrated_heads": under_calibrated,
    }


# ---------------------------------------------------------------------------
# Pure-NumPy Statistics, Logistic Regression, Platt, Conformal & PCA
# ---------------------------------------------------------------------------
def compute_auroc(id_scores: Sequence[float], ood_scores: Sequence[float]) -> float:
    """Exact Mann-Whitney U AUROC (higher score = more pathological)."""
    a = [float(x) for x in id_scores if math.isfinite(float(x))]
    b = [float(x) for x in ood_scores if math.isfinite(float(x))]
    if not a or not b:
        return 0.5
    wins = 0.0
    for vb in b:
        for va in a:
            if vb > va:
                wins += 1.0
            elif vb == va:
                wins += 0.5
    return float(wins / float(len(a) * len(b)))


def _conformal_quantile(scores: Sequence[float], alpha: float) -> float | None:
    vals = [float(x) for x in scores if math.isfinite(float(x))]
    if not vals:
        return None
    n = len(vals)
    a = max(1e-4, min(0.5, float(alpha)))
    q = min(1.0, math.ceil((1.0 - a) * (n + 1)) / float(n))
    return float(np.quantile(np.asarray(vals, dtype=np.float64), q))


def _fit_l2_logistic(
    X: np.ndarray,
    y: np.ndarray,
    l2: float = 1.0,
    max_iter: int = 60,
) -> tuple[np.ndarray, float]:
    """Pure-NumPy L2-regularized logistic regression via damped Newton / IRLS."""
    Xf = np.asarray(X, dtype=np.float64)
    if Xf.ndim == 1:
        Xf = Xf[:, None]
    yf = np.asarray(y, dtype=np.float64).reshape(-1)
    n, d = Xf.shape
    if n == 0 or d == 0:
        return np.zeros(d, dtype=np.float64), 0.0
    y_sum = float(np.sum(yf))
    if y_sum <= 1e-9 or y_sum >= float(n) - 1e-9:
        p_bar = max(1e-4, min(1.0 - 1e-4, y_sum / float(n)))
        return np.zeros(d, dtype=np.float64), math.log(p_bar / (1.0 - p_bar))

    lam = max(1e-6, float(l2))
    Xa = np.hstack([Xf, np.ones((n, 1), dtype=np.float64)])
    reg = np.full(d + 1, lam, dtype=np.float64)
    reg[-1] = 1e-6

    p0 = max(1e-4, min(1.0 - 1e-4, y_sum / float(n)))
    theta = np.zeros(d + 1, dtype=np.float64)
    theta[-1] = math.log(p0 / (1.0 - p0))

    def _loss(th: np.ndarray) -> float:
        z = np.clip(Xa @ th, -35.0, 35.0)
        nll = float(np.sum(np.logaddexp(0.0, z) - yf * z))
        pen = 0.5 * float(np.sum(reg * th * th))
        return nll + pen

    cur_loss = _loss(theta)
    for _ in range(max(1, int(max_iter))):
        z = np.clip(Xa @ theta, -35.0, 35.0)
        p = 1.0 / (1.0 + np.exp(-z))
        grad = Xa.T @ (p - yf) + reg * theta
        w_diag = np.maximum(p * (1.0 - p), 1e-6)
        H = (Xa.T * w_diag) @ Xa
        H[np.diag_indices(d + 1)] += reg
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step, *_ = np.linalg.lstsq(H, grad, rcond=None)
        if float(np.linalg.norm(step)) < 1e-7:
            break
        alpha_ls = 1.0
        improved = False
        for _ls in range(12):
            cand = theta - alpha_ls * step
            cand_loss = _loss(cand)
            if cand_loss <= cur_loss + 1e-12:
                theta = cand
                cur_loss = cand_loss
                improved = True
                break
            alpha_ls *= 0.5
        if not improved:
            break
    return theta[:-1].copy(), float(theta[-1])


def _fit_platt_1d(logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Monotonic 1D Platt calibration with Platt (1999) target smoothing."""
    zf = np.asarray(logits, dtype=np.float64).reshape(-1)
    yf = np.asarray(y, dtype=np.float64).reshape(-1)
    if zf.size < 4:
        return 1.0, 0.0
    n_pos = float(np.sum(yf > 0.5))
    n_neg = float(zf.size) - n_pos
    if n_pos < 1.0 or n_neg < 1.0:
        return 1.0, 0.0
    t_pos = (n_pos + 1.0) / (n_pos + 2.0)
    t_neg = 1.0 / (n_neg + 2.0)
    y_smooth = np.where(yf > 0.5, t_pos, t_neg)
    w_arr, b_val = _fit_l2_logistic(zf[:, None], y_smooth, l2=0.5, max_iter=40)
    a_val = max(0.05, float(w_arr[0]))
    return a_val, float(b_val)


def compute_pearson_matrix(M: np.ndarray) -> np.ndarray:
    """Exact Pearson correlation matrix, zero-variance safe."""
    n, p = M.shape
    R = np.eye(p, dtype=np.float64)
    if n < 2:
        return R
    Xc = M - np.mean(M, axis=0, keepdims=True)
    norms = np.sqrt(np.sum(Xc * Xc, axis=0))
    valid = norms > 1e-12
    if not np.any(valid):
        return R
    cov = Xc[:, valid].T @ Xc[:, valid]
    denom = np.outer(norms[valid], norms[valid])
    sub = np.clip(cov / denom, -1.0, 1.0)
    idx = np.where(valid)[0]
    R[np.ix_(idx, idx)] = sub
    np.fill_diagonal(R, 1.0)
    return R


def standardize_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = np.mean(X, axis=0)
    sigma = np.std(X, axis=0)
    zero_var = sigma < 1e-12
    sigma_safe = np.where(zero_var, 1.0, sigma)
    Xs = (X - mu) / sigma_safe
    if np.any(zero_var):
        Xs[:, zero_var] = 0.0
    return Xs, mu, sigma


def standardize_apply(X: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    zero_var = sigma < 1e-12
    sigma_safe = np.where(zero_var, 1.0, sigma)
    Xs = (X - mu) / sigma_safe
    if np.any(zero_var):
        Xs[:, zero_var] = 0.0
    return Xs


def compute_roc_curve_and_auroc(y_true: np.ndarray, probs: np.ndarray) -> tuple[list[float], list[float], float]:
    y = np.asarray(y_true, dtype=np.int64).reshape(-1)
    s = np.asarray(probs, dtype=np.float64).reshape(-1)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return [0.0, 1.0], [0.0, 1.0], float("nan")

    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    s_sorted = s[order]

    fprs = [0.0]
    tprs = [0.0]
    tp = 0
    fp = 0
    i = 0
    n = len(y_sorted)
    while i < n:
        j = i
        while j < n and s_sorted[j] == s_sorted[i]:
            if y_sorted[j] == 1:
                tp += 1
            else:
                fp += 1
            j += 1
        fprs.append(fp / float(n_neg))
        tprs.append(tp / float(n_pos))
        i = j

    area = 0.0
    for k in range(len(fprs) - 1):
        area += (fprs[k + 1] - fprs[k]) * 0.5 * (tprs[k + 1] + tprs[k])
    return fprs, tprs, float(area)


def compute_pr_auc(y_true: np.ndarray, probs: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64).reshape(-1)
    s = np.asarray(probs, dtype=np.float64).reshape(-1)
    n_pos = int(np.sum(y == 1))
    if n_pos == 0:
        return float("nan")

    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    s_sorted = s[order]

    tp = 0
    fp = 0
    prev_rec = 0.0
    ap = 0.0
    i = 0
    n = len(y_sorted)
    while i < n:
        j = i
        while j < n and s_sorted[j] == s_sorted[i]:
            if y_sorted[j] == 1:
                tp += 1
            else:
                fp += 1
            j += 1
        rec = tp / float(n_pos)
        prec = tp / float(max(1, tp + fp))
        ap += (rec - prev_rec) * prec
        prev_rec = rec
        i = j
    return float(ap)


def evaluate_predictions(y_true: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=np.int64).reshape(-1)
    p = np.clip(np.asarray(probs, dtype=np.float64).reshape(-1), 0.0, 1.0)
    fprs, tprs, auroc = compute_roc_curve_and_auroc(y, p)
    pr_auc = compute_pr_auc(y, p)
    brier = float(np.mean((p - y) ** 2)) if len(y) > 0 else float("nan")

    def _clf_at(thr: float) -> tuple[float, float, float, float]:
        pred = (p >= thr).astype(np.int64)
        tp = int(np.sum((pred == 1) & (y == 1)))
        fp = int(np.sum((pred == 1) & (y == 0)))
        fn = int(np.sum((pred == 0) & (y == 1)))
        tn = int(np.sum((pred == 0) & (y == 0)))
        prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        acc = (tp + tn) / float(max(1, len(y)))
        return f1, acc, prec, rec

    f1_05, acc_05, prec_05, rec_05 = _clf_at(0.5)
    uniq = np.unique(p)
    cand_thrs = [0.5]
    if len(uniq) > 0:
        cand_thrs.extend(uniq.tolist())
        if len(uniq) > 1:
            cand_thrs.extend(((uniq[:-1] + uniq[1:]) * 0.5).tolist())

    best_f1 = -1.0
    best_thr = 0.5
    best_acc = acc_05
    best_prec = prec_05
    best_rec = rec_05
    for thr in cand_thrs:
        f1_t, acc_t, prec_t, rec_t = _clf_at(float(thr))
        if f1_t > best_f1 + 1e-12 or (abs(f1_t - best_f1) <= 1e-12 and abs(thr - 0.5) < abs(best_thr - 0.5)):
            best_f1 = f1_t
            best_thr = float(thr)
            best_acc = acc_t
            best_prec = prec_t
            best_rec = rec_t

    return {
        "auroc": auroc,
        "pr_auc": pr_auc,
        "f1_at_05": f1_05,
        "f1_optimal": max(0.0, best_f1),
        "optimal_threshold": best_thr,
        "accuracy_at_05": acc_05,
        "accuracy_optimal": best_acc,
        "precision_at_05": prec_05,
        "recall_at_05": rec_05,
        "precision_optimal": best_prec,
        "recall_optimal": best_rec,
        "brier": brier,
        "roc_fpr": [round(float(x), 5) for x in fprs],
        "roc_tpr": [round(float(x), 5) for x in tprs],
    }


def loocv_evaluate_linear(
    X: np.ndarray,
    y: np.ndarray,
    lam: float = 2.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Exact Leave-One-Out Cross-Validation for L2 logistic regression."""
    n = X.shape[0]
    p_loo = np.zeros(n, dtype=np.float64)
    idx_all = np.arange(n)
    for i in range(n):
        mask = idx_all != i
        X_tr, mu, sigma = standardize_fit(X[mask])
        X_te = standardize_apply(X[i : i + 1], mu, sigma)
        w, b = _fit_l2_logistic(X_tr, y[mask], l2=lam)
        p_loo[i] = float(_sigmoid_arr(X_te @ w + b)[0])
    return p_loo, evaluate_predictions(y, p_loo)


def format_equation(
    target_name: str,
    intercept: float,
    feature_names: list[str],
    weights: np.ndarray,
    top_k: int = 8,
    wrap_z: bool = True,
) -> str:
    pairs = sorted(
        [(feature_names[i], float(weights[i])) for i in range(len(feature_names))],
        key=lambda t: abs(t[1]),
        reverse=True,
    )
    active = [(nm, w) for nm, w in pairs if abs(w) >= 1e-4][:top_k]
    terms = [f"{intercept:+.3f}"]
    for nm, w in active:
        sign = "+" if w >= 0 else "-"
        var = f"z({nm})" if wrap_z else nm
        terms.append(f"{sign} {abs(w):.3f}·{var}")
    return f"logit(P({target_name})) = " + " ".join(terms)


def compute_pca_2d(X: np.ndarray, feature_names: list[str]) -> dict[str, Any]:
    Xs, _, _ = standardize_fit(X)
    n, d = Xs.shape
    if n < 2 or d < 2 or float(np.sum(Xs * Xs)) < 1e-12:
        return {"scores": np.zeros((n, 2), dtype=np.float64), "evr": [0.0, 0.0], "all_evr": [0.0], "loadings": []}

    U, S, Vt = np.linalg.svd(Xs, full_matrices=False)
    var = S * S
    tot_var = float(np.sum(var))
    evr_all = (var / tot_var).tolist() if tot_var > 1e-12 else [0.0] * len(S)
    scores = np.zeros((n, 2), dtype=np.float64)
    scores[:, 0] = U[:, 0] * S[0]
    if len(S) > 1:
        scores[:, 1] = U[:, 1] * S[1]

    scale_denom = math.sqrt(max(1.0, float(n - 1)))
    loadings_list = []
    for j, nm in enumerate(feature_names):
        l1 = float(Vt[0, j] * S[0] / scale_denom)
        l2 = float(Vt[1, j] * S[1] / scale_denom) if len(S) > 1 else 0.0
        loadings_list.append({"feature": nm, "pc1": l1, "pc2": l2, "norm": math.hypot(l1, l2)})
    loadings_list.sort(key=lambda r: r["norm"], reverse=True)

    return {
        "scores": scores,
        "evr": [float(evr_all[0]), float(evr_all[1] if len(evr_all) > 1 else 0.0)],
        "all_evr": [float(x) for x in evr_all[:6]],
        "loadings": loadings_list,
    }


# ---------------------------------------------------------------------------
# Core v4.1 Auto-Calibrator & Runtime Scorer
# ---------------------------------------------------------------------------
def fit_behavioral_model_auto(
    records: Sequence[dict[str, Any]],
    *,
    l2_grid: Sequence[float] = (0.25, 0.5, 1.0, 2.0, 5.0, 10.0),
    conformal_alpha: float = 0.05,
    min_head_positives: int = 3,
) -> dict[str, Any]:
    """Auto-calibrate v4.1 lean 13-dim Mondrian Power-Noisy-OR model via strict leak-free LOOCV.

    Returns a dict containing `behavioral_model` (wire-compatible with `codi-engine` v4.1),
    `tau_behavior`, `oof_probs`, `oof_probs_multihead`, `heads`, `fusion`, and `weakness_audit`.
    """
    recs = [dict(r) for r in records if isinstance(r, dict)]
    n = len(recs)
    if n < 3:
        raise ValueError(f"Need at least 3 episodes to auto-calibrate behavioral model, got {n}")

    grid = [float(x) for x in l2_grid if float(x) > 0.0] or [1.0]
    for r in recs:
        rf = str(r.get("route_family") or "").strip().lower()
        if rf not in ROUTE_FAMILIES:
            rpack = str(r.get("routed_pack") or "prose").strip().lower()
            out_s = str(r.get("output_snippet") or r.get("output_text") or "")
            is_tc = r.get("is_tool_call")
            rf = classify_route_family(
                routed_to_prose=(rpack == "prose" or not rpack),
                is_tool_call=bool(is_tc) if is_tc is not None else None,
                output_text=out_s,
            )
        r["route_family"] = rf

    y_clean: dict[str, np.ndarray] = {}
    for hname in PATHOLOGY_HEAD_NAMES:
        col = f"y_{hname}"
        y_clean[hname] = np.asarray(
            [1.0 if float(r.get(col, r.get(hname, 0)) or 0) > 0.5 else 0.0 for r in recs],
            dtype=np.float64,
        )
    y_any_raw = np.asarray(
        [1.0 if float(r.get("y_any_pathology", r.get("any_pathology", 0)) or 0) > 0.5 else 0.0 for r in recs],
        dtype=np.float64,
    )
    for hname in PATHOLOGY_HEAD_NAMES:
        y_any_raw = np.maximum(y_any_raw, y_clean[hname])
    y_clean["any_pathology"] = y_any_raw

    def _build_matrix(rows_sub: Sequence[dict[str, Any]], rstats: dict[str, dict[str, Any]]) -> np.ndarray:
        mat = np.zeros((len(rows_sub), len(UNIFIED_FEATURE_NAMES)), dtype=np.float64)
        for idx_r, rr in enumerate(rows_sub):
            g_v, b_v, q_v = build_unified_feature_vector(
                rr,
                rr,
                route_family=str(rr.get("route_family") or "tool_call"),
                route_stats=rstats,
            )
            mat[idx_r, :6] = g_v
            mat[idx_r, 6:12] = b_v
            mat[idx_r, 12:13] = q_v
        return mat

    # Precompute leak-free per-fold standardized matrices
    fold_data: list[tuple[list[int], np.ndarray, np.ndarray]] = []
    for i in range(n):
        tr_idx = [j for j in range(n) if j != i]
        tr_recs = [recs[j] for j in tr_idx]
        rstats_i = fit_route_stats(tr_recs)
        X_tr_i = _build_matrix(tr_recs, rstats_i)
        X_te_i = _build_matrix([recs[i]], rstats_i)
        mu_i = np.mean(X_tr_i, axis=0)
        sd_i = np.std(X_tr_i, axis=0)
        sd_i = np.where(sd_i < 1e-6, 1.0, sd_i)
        X_tr_s = (X_tr_i - mu_i[None, :]) / sd_i[None, :]
        X_te_s = (X_te_i - mu_i[None, :]) / sd_i[None, :]
        fold_data.append((tr_idx, X_tr_s, X_te_s[0]))

    full_route_stats = fit_route_stats(recs)
    X_full = _build_matrix(recs, full_route_stats)
    scaler_mean = np.mean(X_full, axis=0)
    scaler_std = np.std(X_full, axis=0)
    scaler_std = np.where(scaler_std < 1e-6, 1.0, scaler_std)
    X_std_full = (X_full - scaler_mean[None, :]) / scaler_std[None, :]

    heads_out: dict[str, dict[str, Any]] = {}
    formulas: dict[str, str] = {}
    feature_weights: dict[str, dict[str, float]] = {}
    oof_probs_map: dict[str, np.ndarray] = {}
    head_order = PATHOLOGY_HEAD_NAMES + ("any_pathology",)

    for hname in head_order:
        yh = y_clean[hname]
        n_pos = int(np.sum(yh > 0.5))
        n_neg = n - n_pos

        best_l2 = grid[0]
        best_score = (float("inf"), float("inf"))
        best_oof_logits = np.zeros(n, dtype=np.float64)

        for lam in grid:
            oof_l = np.zeros(n, dtype=np.float64)
            for i, (tr_idx, X_tr_s, x_te_s) in enumerate(fold_data):
                w_i, b_i = _fit_l2_logistic(X_tr_s, yh[tr_idx], l2=lam)
                oof_l[i] = float(np.dot(w_i, x_te_s) + b_i)
            p_raw = 1.0 / (1.0 + np.exp(-np.clip(oof_l, -35.0, 35.0)))
            brier = float(np.mean((p_raw - yh) ** 2))
            p_clip = np.clip(p_raw, 1e-6, 1.0 - 1e-6)
            logloss = float(-np.mean(yh * np.log(p_clip) + (1.0 - yh) * np.log(1.0 - p_clip)))
            cand_score = (round(brier, 8), round(logloss, 8))
            if cand_score < best_score:
                best_score = cand_score
                best_l2 = lam
                best_oof_logits = oof_l

        raw_oof_probs = 1.0 / (1.0 + np.exp(-np.clip(best_oof_logits, -35.0, 35.0)))
        brier_raw_oof = float(np.mean((raw_oof_probs - yh) ** 2))
        pa, pb = 1.0, 0.0
        oof_probs = raw_oof_probs
        if n_pos >= 4 and n_neg >= 4 and float(np.std(best_oof_logits)) > 1e-6:
            pa_cand, pb_cand = _fit_platt_1d(best_oof_logits, yh)
            if 0.25 <= pa_cand <= 2.5:
                cal_probs_cand = 1.0 / (1.0 + np.exp(-np.clip(pa_cand * best_oof_logits + pb_cand, -35.0, 35.0)))
                brier_cal_cand = float(np.mean((cal_probs_cand - yh) ** 2))
                if brier_cal_cand <= brier_raw_oof + 1e-4:
                    pa, pb = float(pa_cand), float(pb_cand)
                    oof_probs = cal_probs_cand
        oof_probs_map[hname] = oof_probs

        neg_oof = oof_probs[yh <= 0.5].tolist()
        pos_oof = oof_probs[yh > 0.5].tolist()
        auroc_loo = compute_auroc(neg_oof, pos_oof) if (neg_oof and pos_oof) else 0.5
        brier_loo = float(np.mean((oof_probs - yh) ** 2))
        yhat_05 = (oof_probs >= 0.5).astype(np.int64)
        tp = int(np.sum((yhat_05 == 1) & (yh > 0.5)))
        fp = int(np.sum((yhat_05 == 1) & (yh <= 0.5)))
        fn = int(np.sum((yhat_05 == 0) & (yh > 0.5)))
        f1_loo = float(2 * tp / max(1, 2 * tp + fp + fn))

        gini2 = (
            float(max(0.0, 2.0 * auroc_loo - 1.0) ** 2)
            if n_pos >= int(min_head_positives) and n_neg >= 2
            else 0.0
        )
        q_conf = _conformal_quantile(neg_oof, conformal_alpha) if neg_oof else None
        tau_conf = float(max(0.30, min(0.85, q_conf))) if q_conf is not None else 0.55

        w_f, b_f = _fit_l2_logistic(X_std_full, yh, l2=best_l2)
        tr_logits = np.clip(pa * (X_std_full @ w_f + b_f) + pb, -35.0, 35.0)
        tr_probs = 1.0 / (1.0 + np.exp(-tr_logits))
        auroc_tr = (
            compute_auroc(tr_probs[yh <= 0.5].tolist(), tr_probs[yh > 0.5].tolist())
            if (n_pos > 0 and n_neg > 0)
            else 0.5
        )

        top_idx = np.argsort(np.abs(w_f))[::-1][:6]
        terms = [f"{float(w_f[j]):+.3f}*{UNIFIED_FEATURE_NAMES[int(j)]}" for j in top_idx if abs(float(w_f[j])) > 1e-4]
        inner = " ".join(terms) if terms else "0.000"
        formula_str = f"sigmoid({pa:.3f} * ({inner} {b_f:+.3f}) {pb:+.3f})"
        formulas[hname] = formula_str
        feature_weights[hname] = {fn: round(float(wv), 4) for fn, wv in zip(UNIFIED_FEATURE_NAMES, w_f.tolist())}
        heads_out[hname] = {
            "weights": [float(v) for v in w_f.tolist()],
            "bias": float(b_f),
            "platt_a": float(pa),
            "platt_b": float(pb),
            "best_l2": float(best_l2),
            "positives": n_pos,
            "samples": n,
            "auroc_train": round(float(auroc_tr), 4),
            "auroc_loocv": round(float(auroc_loo), 4),
            "brier_loocv": round(float(brier_loo), 4),
            "f1_loocv": round(float(f1_loo), 4),
            "gini2": round(float(gini2), 4),
            "tau_conformal": round(float(tau_conf), 4),
            "formula": formula_str,
        }

    # Parameter-free Gini^2 Power-Noisy-OR fusion: P_any = 1 - prod_h (1 - p_h)^(gini2_h)
    active_spec_heads = [h for h in PATHOLOGY_HEAD_NAMES if float(heads_out[h]["gini2"]) > 0.0]
    gini_vec = np.asarray([float(heads_out[h]["gini2"]) for h in PATHOLOGY_HEAD_NAMES], dtype=np.float64)
    y_any = y_clean["any_pathology"]
    if active_spec_heads:
        p_meta_oof = np.ones(n, dtype=np.float64)
        for h in active_spec_heads:
            g2_h = float(heads_out[h]["gini2"])
            p_meta_oof *= np.power(np.clip(1.0 - oof_probs_map[h], 1e-9, 1.0), g2_h)
        p_meta_oof = 1.0 - p_meta_oof
    else:
        p_meta_oof = oof_probs_map["any_pathology"].copy()

    neg_m = p_meta_oof[y_any <= 0.5].tolist()
    pos_m = p_meta_oof[y_any > 0.5].tolist()
    auroc_m4 = compute_auroc(neg_m, pos_m) if (neg_m and pos_m) else 0.5
    brier_m4 = float(np.mean((p_meta_oof - y_any) ** 2))
    ym_05 = (p_meta_oof >= 0.5).astype(np.int64)
    tp_m = int(np.sum((ym_05 == 1) & (y_any > 0.5)))
    fp_m = int(np.sum((ym_05 == 1) & (y_any <= 0.5)))
    fn_m = int(np.sum((ym_05 == 0) & (y_any > 0.5)))
    f1_m4 = float(2 * tp_m / max(1, 2 * tp_m + fp_m + fn_m))

    factor_terms = [
        f"(1 - p_{h})^{float(heads_out[h]['gini2']):.3f}"
        for h in PATHOLOGY_HEAD_NAMES
        if float(heads_out[h]["gini2"]) > 0.0
    ]
    fusion_formula = "1 - " + " * ".join(factor_terms) if factor_terms else "p_any_pathology"
    fusion_cfg = {
        "mode": "power_noisy_or",
        "head_order": list(PATHOLOGY_HEAD_NAMES),
        "active_heads": active_spec_heads,
        "gini2_weights": [float(v) for v in gini_vec.tolist()],
        "meta_weights": [float(v) for v in gini_vec.tolist()],
        "meta_bias": 0.0,
        "auroc_loocv": round(float(auroc_m4), 4),
        "brier_loocv": round(float(brier_m4), 4),
        "f1_loocv": round(float(f1_m4), 4),
        "formula": fusion_formula,
    }

    head_summary_out = {
        k: {
            "positives": v["positives"],
            "samples": v["samples"],
            "best_l2": v["best_l2"],
            "auroc_train": v["auroc_train"],
            "auroc_loocv": v["auroc_loocv"],
            "brier_loocv": v["brier_loocv"],
            "f1_loocv": v["f1_loocv"],
            "gini2": v["gini2"],
            "tau_conformal": v["tau_conformal"],
            "platt_a": round(v["platt_a"], 4),
            "platt_b": round(v["platt_b"], 4),
            "formula": v["formula"],
        }
        for k, v in heads_out.items()
    }
    weakness_audit = audit_model_weaknesses(recs, full_route_stats, head_summary_out)

    behavioral_model = {
        "version": 2,
        "feature_names": list(UNIFIED_FEATURE_NAMES),
        "geom_features": list(GEOM_FEATURE_NAMES),
        "beh_features": list(BEH_FEATURE_NAMES),
        "interaction_features": list(INTERACTION_FEATURE_NAMES),
        "route_stat_keys": list(ROUTE_STAT_KEYS),
        "route_stats": full_route_stats,
        "scaler_mean": [float(v) for v in scaler_mean.tolist()],
        "scaler_std": [float(v) for v in scaler_std.tolist()],
        "eta": 1.0,
        "heads": heads_out,
        "fusion": fusion_cfg,
        "weakness_audit": weakness_audit,
    }
    any_tau = float(heads_out["any_pathology"]["tau_conformal"])
    tau_behavior = round(max(0.40, min(0.85, any_tau)), 4) if math.isfinite(any_tau) else 0.65

    return {
        "version": 2,
        "num_samples": n,
        "feature_dim": len(UNIFIED_FEATURE_NAMES),
        "feature_names": list(UNIFIED_FEATURE_NAMES),
        "route_stats": full_route_stats,
        "heads": head_summary_out,
        "fusion": fusion_cfg,
        "formulas": formulas,
        "feature_weights": feature_weights,
        "oof_probs": {k: [round(float(x), 6) for x in v.tolist()] for k, v in oof_probs_map.items()},
        "oof_probs_multihead": [round(float(x), 6) for x in p_meta_oof.tolist()],
        "weakness_audit": weakness_audit,
        "behavioral_model": behavioral_model,
        "tau_behavior": tau_behavior,
    }


def score_episode(
    behavioral_model: dict[str, Any],
    geom_dict: dict[str, Any],
    beh_dict: dict[str, Any],
    *,
    route_family: str = "tool_call",
    tau_behavior: float = 0.65,
) -> dict[str, Any]:
    """Score a single live episode using a calibrated v4.1 `behavioral_model`.

    Enforces standardized outlier clipping (`[-8, 8]`) and exact zero-anchored
    behavioral invariance (`behavioral_excess == 0 -> s_behavior_delta == 0.0`).
    """
    heads = behavioral_model.get("heads") or {}
    if not heads:
        raise ValueError("behavioral_model has no calibrated heads")

    route_stats = behavioral_model.get("route_stats") or None
    g_v, b_v, q_v = build_unified_feature_vector(
        geom_dict,
        beh_dict,
        route_family=route_family,
        route_stats=route_stats,
    )
    x_full = np.concatenate([g_v, b_v, q_v])
    s_mean = np.asarray(behavioral_model.get("scaler_mean") or np.zeros_like(x_full), dtype=np.float64)
    s_std = np.asarray(behavioral_model.get("scaler_std") or np.ones_like(x_full), dtype=np.float64)
    s_std = np.where(np.abs(s_std) < 1e-6, 1.0, s_std)
    x_std = np.clip((x_full - s_mean) / s_std, -8.0, 8.0)

    head_probs: dict[str, float] = {}
    for hname, hcfg in heads.items():
        w = np.asarray(hcfg.get("weights") or np.zeros_like(x_std), dtype=np.float64)
        bias = float(hcfg.get("bias", 0.0) or 0.0)
        pa = float(hcfg.get("platt_a", 1.0) or 1.0)
        pb = float(hcfg.get("platt_b", 0.0) or 0.0)
        z = float(np.dot(w, x_std) + bias)
        head_probs[hname] = float(_sigmoid(pa * z + pb))

    # Power-Noisy-OR fusion
    fusion = behavioral_model.get("fusion") or {}
    active = [h for h in (fusion.get("active_heads") or []) if h in head_probs]
    if active:
        prod = 1.0
        for h in active:
            g2 = float((heads.get(h) or {}).get("gini2", 0.0) or 0.0)
            prod *= max(1e-9, 1.0 - head_probs[h]) ** max(0.0, g2)
        p_any = float(max(0.0, min(1.0, 1.0 - prod)))
    else:
        p_any = float(head_probs.get("any_pathology", 0.0))

    # Zero-anchored behavioral excess check
    excess = compute_behavioral_excess_vector(beh_dict)
    beh_excess_norm = float(np.linalg.norm(excess))
    if beh_excess_norm <= 1e-9:
        s_behavior_delta = 0.0
    else:
        # Compare against clean zero-behavioral baseline
        x_clean = x_full.copy()
        x_clean[6:12] = 0.0
        xc_std = np.clip((x_clean - s_mean) / s_std, -8.0, 8.0)
        clean_probs: dict[str, float] = {}
        for hname in active or ["any_pathology"]:
            hcfg = heads.get(hname) or {}
            w = np.asarray(hcfg.get("weights") or np.zeros_like(xc_std), dtype=np.float64)
            bias = float(hcfg.get("bias", 0.0) or 0.0)
            pa = float(hcfg.get("platt_a", 1.0) or 1.0)
            pb = float(hcfg.get("platt_b", 0.0) or 0.0)
            clean_probs[hname] = float(_sigmoid(pa * float(np.dot(w, xc_std) + bias) + pb))
        if active:
            prod_c = 1.0
            for h in active:
                g2 = float((heads.get(h) or {}).get("gini2", 0.0) or 0.0)
                prod_c *= max(1e-9, 1.0 - clean_probs[h]) ** max(0.0, g2)
            p_clean = 1.0 - prod_c
        else:
            p_clean = clean_probs.get("any_pathology", 0.0)
        s_behavior_delta = max(0.0, p_any - p_clean)

    spec_probs = {h: round(head_probs.get(h, 0.0), 5) for h in PATHOLOGY_HEAD_NAMES}
    dominant = max(spec_probs.items(), key=lambda kv: kv[1])[0] if spec_probs else "healthy"
    flagged = p_any >= float(tau_behavior)
    return {
        "p_any_pathology": round(p_any, 5),
        "flagged": bool(flagged),
        "tau_behavior": float(tau_behavior),
        "dominant_pathology": dominant if flagged else "healthy",
        "s_behavior_delta": round(s_behavior_delta, 5),
        "behavioral_excess_norm": round(beh_excess_norm, 5),
        "head_probs": spec_probs,
    }


# ---------------------------------------------------------------------------
# Wire-Compatible `.npz` Save / Load (100% compatible with codi-engine)
# ---------------------------------------------------------------------------
def save_calibration_npz(
    out_path: str | Path,
    behavioral_model: dict[str, Any],
    *,
    tau_behavior: float = 0.65,
    tau_pathology: float = 0.50,
    base_npz_path: str | Path | None = None,
) -> Path:
    """Save a v4.1 calibration `.npz` wire-compatible with `codi_runtime.EpistemicCalibration.load()`.

    Never overwrites `base_npz_path`. If `base_npz_path` is provided, preserves all
    geometric subspace arrays (`U_r_raw`, `U_r`, `mu_proj`, `inv_eigs`, `*_k0`, `abtt_*`,
    `mod_abtt_*`, and `meta_json` fields) while injecting the v4.1 `behavioral_model`.
    """
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    src = Path(base_npz_path) if base_npz_path else None
    if src and src.is_file() and src.resolve() == dst.resolve():
        raise ValueError("Refusing to overwrite base epistemic calibration file!")

    arrays: dict[str, np.ndarray] = {}
    meta: dict[str, Any] = {
        "version": 4,
        "classes": ["prose", "tool"],
        "d_eff": 4.0,
        "eps_p": 0.1,
        "l_p": 1.0,
        "mu_perp": 0.25,
        "sigma_perp": 0.10,
        "mu_m": 2.0,
        "sigma_m": 0.75,
        "tau_perp_fast": 0.40,
        "tau_s": 0.65,
        "tau_delta": 0.12,
        "tau_h": 1.80,
        "tau_j": 0.15,
        "tau_e": 0.60,
        "alpha": [3.0, 0.70, 0.50, 4.0],
        "gamma": [2.5, 2.0, 6.0],
        "beta_al": [2.0, 15.0, 2.5],
        "platt_a": 1.0,
        "platt_b": 0.0,
        "calibrated": True,
        "has_k0": False,
        "has_abtt_prose": False,
        "has_abtt_prose_k0": False,
        "has_modality_3d": False,
        "modality_abtt_keys": [],
        "modality_abtt_k0_keys": [],
        "modality_tau_e": {},
        "modality_tau_delta": {},
        "modality_h_stats": {},
        "sensor_weights_gini": {},
        "modality_prose_threshold": {},
    }

    if src and src.is_file():
        with np.load(src, allow_pickle=False) as data:
            for k in data.files:
                if k == "meta_json":
                    meta = json.loads(bytes(data["meta_json"].tolist()).decode("utf-8"))
                else:
                    arrays[k] = np.array(data[k])
    else:
        arrays["U_r_raw"] = np.eye(8, dtype=np.float32)
        arrays["U_r"] = np.eye(8, dtype=np.float32)
        arrays["mu_proj"] = np.zeros((2, 8), dtype=np.float32)
        arrays["inv_eigs"] = np.ones(8, dtype=np.float32)

    meta["version"] = 4
    meta["has_behavioral_model"] = True
    meta["behavioral_model"] = _sanitize_json(behavioral_model)
    meta["tau_behavior"] = float(tau_behavior)
    meta["tau_pathology"] = float(tau_pathology)
    arrays["meta_json"] = np.frombuffer(
        json.dumps(_sanitize_json(meta), ensure_ascii=False).encode("utf-8"),
        dtype=np.uint8,
    )

    with dst.open("wb") as fh:
        np.savez(fh, **arrays)
    return dst


def load_calibration_npz(path: str | Path) -> dict[str, Any]:
    """Load `meta_json` and v4.1 behavioral calibration payload from any BEATS/CODI `.npz` file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Calibration file not found: {p}")
    with np.load(p, allow_pickle=False) as data:
        if "meta_json" not in data.files:
            raise ValueError(f"Missing meta_json in calibration file: {p}")
        meta = json.loads(bytes(data["meta_json"].tolist()).decode("utf-8"))
        return {
            "path": str(p),
            "version": int(meta.get("version", 0)),
            "classes": list(meta.get("classes") or []),
            "has_behavioral_model": bool(meta.get("has_behavioral_model") or (meta.get("behavioral_model") or {}).get("heads")),
            "behavioral_model": dict(meta.get("behavioral_model") or {}),
            "tau_behavior": float(meta.get("tau_behavior", 0.65)),
            "tau_pathology": float(meta.get("tau_pathology", 0.50)),
            "array_keys": list(data.files),
            "meta": meta,
        }


# ---------------------------------------------------------------------------
# Telemetry Row Builders & M1..M4 Full Comparative Fit
# ---------------------------------------------------------------------------
def _compute_ngram_repeat_ratio_text(text: str, n: int = 4) -> float:
    toks = re.findall(r"\S+", text or "")
    if len(toks) < n * 2:
        return 0.0
    grams = [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]
    if not grams:
        return 0.0
    return max(0.0, min(1.0, 1.0 - (len(set(grams)) / float(len(grams)))))


def _compute_param_repeat_count_text(text: str) -> int:
    raw = text or ""
    max_dups = 0
    for tc_blk in re.split(r"</tool_call>", raw):
        if "<parameter=" not in tc_blk:
            continue
        names = [nm.strip().lower() for nm in _BEH_PARAM_KEY_RE.findall(tc_blk) if nm.strip()]
        counts: dict[str, int] = {}
        for nm in names:
            counts[nm] = counts.get(nm, 0) + 1
        dups = sum(max(0, c - 1) for c in counts.values())
        if dups > max_dups:
            max_dups = dups
    fn_dups = max(0, len(_FUNC_TAG_RE.findall(raw)) - 1, len(_BEH_TOOL_CALL_RE.findall(raw)) - 1)
    return max(max_dups, fn_dups)


def _compute_think_ratio_text(text: str) -> float:
    if not text:
        return 0.0
    m = _THINK_RE.search(text)
    if not m:
        return 0.0
    return max(0.0, min(1.0, len(m.group(0)) / float(max(1, len(text)))))


def _first_present(sources: list[dict[str, Any]], keys: list[str], default: Any = None) -> Any:
    for src in sources:
        if not isinstance(src, dict):
            continue
        for k in keys:
            if k in src and src[k] is not None:
                return src[k]
    return default


def _extract_grounding_violations(sources: list[dict[str, Any]]) -> float:
    val = _first_present(
        sources,
        ["grounding_violations", "grounding_violation_count", "ungrounded_count", "ungrounded_params"],
        None,
    )
    if isinstance(val, list):
        return float(len(val))
    if val is not None:
        return max(0.0, _f(val, 0.0))
    for src in sources:
        if not isinstance(src, dict):
            continue
        sig = src.get("signals") if isinstance(src.get("signals"), dict) else None
        if sig and isinstance(sig.get("state_violations"), list) and len(sig["state_violations"]) > 0:
            return float(len(sig["state_violations"]))
        sv = src.get("state_validation")
        if isinstance(sv, dict):
            if isinstance(sv.get("violations"), list):
                return float(len(sv["violations"]))
            if sv.get("valid") is False:
                return 1.0
    return 0.0


def _extract_labels_and_pathology(grade: dict[str, Any]) -> tuple[dict[str, int], str]:
    nested_labels = grade.get("labels") if isinstance(grade.get("labels"), dict) else {}
    sources = [grade, nested_labels]

    y_hal = _b(_first_present(sources, ["y_hallucination", "hallucination", "is_hallucination"], 0))
    y_loop = _b(_first_present(sources, ["y_loop", "loop", "is_loop", "loop_detected"], 0))
    y_ovt = _b(_first_present(sources, ["y_overthink", "overthink", "is_overthink", "overthinking"], 0))
    y_amb = _b(_first_present(sources, ["y_ambiguity", "ambiguity", "is_ambiguity", "ambiguous"], 0))

    raw_list = _first_present(sources, ["pathologies", "detected_pathologies", "flags"], None)
    if isinstance(raw_list, list):
        low = {str(x).strip().lower() for x in raw_list}
        if "hallucination" in low:
            y_hal = 1
        if "loop" in low:
            y_loop = 1
        if "overthink" in low or "overthinking" in low:
            y_ovt = 1
        if "ambiguity" in low:
            y_amb = 1

    primary_raw = str(
        _first_present(sources, ["observed_pathology", "primary_pathology", "pathology", "label"], "")
    ).strip().lower()
    if primary_raw == "overthinking":
        primary_raw = "overthink"
    if primary_raw == "hallucination":
        y_hal = 1
    elif primary_raw == "loop":
        y_loop = 1
    elif primary_raw == "overthink":
        y_ovt = 1
    elif primary_raw == "ambiguity":
        y_amb = 1

    y_any = _b(_first_present(sources, ["y_any_pathology", "any_pathology", "has_pathology"], 0))
    if y_hal or y_loop or y_ovt or y_amb:
        y_any = 1

    if primary_raw in PATHOLOGY_ORDER:
        observed = primary_raw
    elif y_loop:
        observed = "loop"
    elif y_hal:
        observed = "hallucination"
    elif y_ovt:
        observed = "overthink"
    elif y_amb:
        observed = "ambiguity"
    else:
        observed = "healthy"

    return {
        "y_any_pathology": int(y_any),
        "y_hallucination": int(y_hal),
        "y_loop": int(y_loop),
        "y_overthink": int(y_ovt),
        "y_ambiguity": int(y_amb),
    }, observed


def compute_interactions_dict(feat: dict[str, float]) -> dict[str, float]:
    ngram_rep = _f(feat.get("ngram_repeat_ratio"), 0.0)
    hit_max = _f(feat.get("hit_max_tokens"), 0.0)
    think_ratio = _f(feat.get("think_ratio"), 0.0)
    len_ratio = _f(feat.get("len_ratio"), 0.0)
    si_rate = _f(feat.get("schema_intervention_rate"), 0.0)
    r_perp = _f(feat.get("r_perp_raw"), 0.0)
    h_slope = _f(feat.get("h_slope"), 0.0)
    gnd_viol = _f(feat.get("grounding_violations"), 0.0)
    h_mean = _f(feat.get("h_mean"), 0.0)

    return {
        "runaway_loop": ngram_rep * hit_max,
        "overthink_exhaust": think_ratio * len_ratio,
        "ood_schema_thrash": si_rate * max(0.0, r_perp),
        "late_entropy_climb": max(0.0, h_slope) * len_ratio,
        "ungrounded_fab": math.log1p(max(0.0, gnd_viol)) * (1.0 + max(0.0, h_mean)),
    }


def build_telemetry_row(
    case: dict[str, Any],
    res: Any,
    metrics: dict[str, Any],
    epistemic: dict[str, Any],
    grade: dict[str, Any],
    *,
    unconstrained: bool,
) -> dict[str, Any]:
    text = str(getattr(res, "text", "") or "")
    max_tokens = max(1, int(case.get("max_tokens", 128)))
    comp_tokens = int(getattr(res, "completion_tokens", 0) or 0)
    prompt_tokens = int(getattr(res, "prompt_tokens", 0) or 0)
    finish_reason = str(getattr(res, "finish_reason", "") or "")

    behavioral_nested = epistemic.get("behavioral") if isinstance(epistemic.get("behavioral"), dict) else {}
    grade_metrics = grade.get("metrics") if isinstance(grade.get("metrics"), dict) else {}
    sources = [epistemic, behavioral_nested, grade, grade_metrics, metrics]

    schema_int = _f(_first_present(sources, ["schema_interventions"], getattr(res, "schema_interventions", 0)), 0.0)
    schema_int_struct = _f(
        _first_present(
            sources,
            ["schema_interventions_structural"],
            getattr(res, "schema_interventions_structural", schema_int),
        ),
        schema_int,
    )
    si_rate = _f(_first_present(sources, ["schema_intervention_rate"], schema_int / float(max(1, comp_tokens))), 0.0)
    si_struct_rate = _f(
        _first_present(sources, ["si_structural_rate"], schema_int_struct / float(max(1, comp_tokens))),
        0.0,
    )
    hit_max = _f(
        _first_present(sources, ["hit_max_tokens"], 1.0 if (finish_reason == "length" or comp_tokens >= max_tokens) else 0.0),
        0.0,
    )
    len_ratio = _f(_first_present(sources, ["len_ratio"], comp_tokens / float(max_tokens)), 0.0)
    h_tok_0 = _f(_first_present(sources, ["h_tok_0"], 0.0), 0.0)
    h_payload = _f(_first_present(sources, ["h_payload"], 0.0), 0.0)
    h_value = _f(_first_present(sources, ["h_value"], 0.0), 0.0)
    h_mean_default = float(np.mean([x for x in (h_tok_0, h_payload, h_value) if x > 0.0] or [0.0]))
    h_mean = _f(_first_present(sources, ["h_mean", "entropy_mean"], h_mean_default), 0.0)
    h_slope = _f(_first_present(sources, ["h_slope", "entropy_slope"], 0.0), 0.0)
    ngram_rep = _f(_first_present(sources, ["ngram_repeat_ratio"], _compute_ngram_repeat_ratio_text(text)), 0.0)
    param_rep = _f(_first_present(sources, ["param_repeat_count"], float(_compute_param_repeat_count_text(text))), 0.0)
    think_ratio = _f(_first_present(sources, ["think_ratio"], _compute_think_ratio_text(text)), 0.0)
    gnd_viol = _extract_grounding_violations(sources)

    features: dict[str, float] = {
        "r_perp_raw": _f(_first_present(sources, ["r_perp_raw"], 0.0), 0.0),
        "d_maha_cls": _f(_first_present(sources, ["d_maha_cls"], 0.0), 0.0),
        "s_max": _f(_first_present(sources, ["s_max"], 0.0), 0.0),
        "delta_g": _f(_first_present(sources, ["delta_g"], 0.0), 0.0),
        "rho_max": _f(_first_present(sources, ["rho_max"], 0.0), 0.0),
        "kappa_max": _f(_first_present(sources, ["kappa_max"], 0.0), 0.0),
        "k_steps_used": _f(_first_present(sources, ["k_steps_used", "banach_steps_used"], 0.0), 0.0),
        "h_tok_0": h_tok_0,
        "h_payload": h_payload,
        "h_value": h_value,
        "h_mean": h_mean,
        "h_slope": h_slope,
        "ngram_repeat_ratio": ngram_rep,
        "param_repeat_count": param_rep,
        "schema_interventions": schema_int,
        "schema_intervention_rate": si_rate,
        "think_ratio": think_ratio,
        "len_ratio": len_ratio,
        "hit_max_tokens": hit_max,
        "grounding_violations": gnd_viol,
    }
    interactions = compute_interactions_dict(features)
    labels, observed = _extract_labels_and_pathology(grade)

    case_id = str(case.get("id") or f"case_{int(time.time() * 1000)}")
    row_id = f"{case_id}__unconstrained" if unconstrained else case_id
    routed_pack_str = str(epistemic.get("routed_pack") or "prose")
    is_tc = ("<tool_call" in text) or ("<function=" in text)
    rfam = str(
        epistemic.get("route_family")
        or classify_route_family(routed_to_prose=(routed_pack_str == "prose"), is_tool_call=is_tc, output_text=text)
    )

    row: dict[str, Any] = {
        "id": row_id,
        "case_id": case_id,
        "unconstrained": bool(unconstrained),
        "category": str(case.get("category") or case.get("group") or "general"),
        "expected_pathology": str(case.get("expected_pathology") or case.get("expected") or "unknown"),
        "prompt": str(case.get("prompt") or ""),
        "max_tokens": max_tokens,
        "enable_thinking": bool(case.get("enable_thinking", False)),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": comp_tokens,
        "finish_reason": finish_reason,
        "ttft_ms": round(_f(metrics.get("ttft_ms"), getattr(res, "ttft_ms", 0.0)), 2),
        "total_ms": round(_f(metrics.get("total_ms"), getattr(res, "total_ms", 0.0)), 2),
        "decode_tps": round(_f(metrics.get("decode_tps"), getattr(res, "decode_tps", 0.0)), 2),
        "regime": str(epistemic.get("regime") or "A"),
        "regime_label": str(epistemic.get("regime_label") or ""),
        "routed_pack": routed_pack_str,
        "route_family": rfam,
        "is_tool_call": bool(is_tc),
        "schema_interventions_structural": round(float(schema_int_struct), 6),
        "si_structural_rate": round(float(si_struct_rate), 6),
        "s_epist": round(_f(epistemic.get("s_epist"), 0.0), 5),
        "s_aleat": round(_f(epistemic.get("s_aleat"), 0.0), 5),
        "observed_pathology": observed,
        "output_snippet": text[:600],
        "output_full_len": len(text),
        "grade_notes": str(grade.get("notes") or grade.get("reason") or ""),
        "grade_raw": _sanitize_json(grade),
        "passed_behavior_check": bool(grade.get("passed_behavior_check", False)),
        "clause_coverage_gap": float((grade.get("signals") or {}).get("clause_coverage_gap", 0.0)),
    }
    for k, v in features.items():
        row[k] = round(float(v), 6)
    for k, v in interactions.items():
        row[k] = round(float(v), 6)
    for k, v in labels.items():
        row[k] = int(v)
    return row


def normalize_loaded_row(raw: dict[str, Any], idx: int) -> dict[str, Any]:
    """Normalize any telemetry JSONL row into BEATS canonical schema."""
    row = dict(raw)
    ep = row.get("epistemic") if isinstance(row.get("epistemic"), dict) else {}
    gr = row.get("grade") if isinstance(row.get("grade"), dict) else (
        row.get("grade_raw") if isinstance(row.get("grade_raw"), dict) else {}
    )
    feats_nested = row.get("features") if isinstance(row.get("features"), dict) else {}
    sources = [row, feats_nested, ep, gr]

    row["id"] = str(row.get("id") or f"run_{idx:03d}")
    row["case_id"] = str(row.get("case_id") or row["id"].replace("__unconstrained", ""))
    row["unconstrained"] = bool(row.get("unconstrained", row["id"].endswith("__unconstrained")))
    row["category"] = str(row.get("category") or "general")
    row["expected_pathology"] = str(row.get("expected_pathology") or "unknown")
    row["prompt"] = str(row.get("prompt") or "")
    row["output_snippet"] = str(row.get("output_snippet") or row.get("output") or "")[:600]
    row["regime"] = str(_first_present(sources, ["regime"], "A"))
    row["routed_pack"] = str(_first_present(sources, ["routed_pack"], "prose"))
    out_snip = str(row.get("output_snippet") or "")
    is_tc = bool(row.get("is_tool_call", ("<tool_call" in out_snip) or ("<function=" in out_snip)))
    row["is_tool_call"] = is_tc
    row["route_family"] = str(
        row.get("route_family")
        or classify_route_family(routed_to_prose=(row["routed_pack"] == "prose"), is_tool_call=is_tc, output_text=out_snip)
    )
    row["ttft_ms"] = _f(_first_present(sources, ["ttft_ms"], 0.0), 0.0)
    row["total_ms"] = _f(_first_present(sources, ["total_ms"], 0.0), 0.0)
    row["decode_tps"] = _f(_first_present(sources, ["decode_tps"], 0.0), 0.0)
    row["s_epist"] = _f(_first_present(sources, ["s_epist"], 0.0), 0.0)
    row["s_aleat"] = _f(_first_present(sources, ["s_aleat"], 0.0), 0.0)

    feat_map: dict[str, float] = {}
    for k in ALL_BASE_FEATURES:
        val = _f(_first_present(sources, [k], 0.0), 0.0)
        feat_map[k] = val
        row[k] = val

    pr_recomp = float(_compute_param_repeat_count_text(out_snip))
    if pr_recomp > feat_map["param_repeat_count"]:
        feat_map["param_repeat_count"] = pr_recomp
        row["param_repeat_count"] = pr_recomp

    row["schema_interventions_structural"] = _f(
        _first_present(sources, ["schema_interventions_structural"], feat_map["schema_interventions"]),
        feat_map["schema_interventions"],
    )
    comp_t = max(1, int(row.get("completion_tokens", 1) or 1))
    row["si_structural_rate"] = _f(
        _first_present(
            sources,
            ["si_structural_rate"],
            row["schema_interventions_structural"] / float(comp_t)
            if row["schema_interventions_structural"] != feat_map["schema_interventions"]
            else feat_map["schema_intervention_rate"],
        ),
        feat_map["schema_intervention_rate"],
    )

    inter_map = compute_interactions_dict(feat_map)
    for k, v in inter_map.items():
        row[k] = _f(row[k], v) if (k in row and row[k] is not None) else v

    labels, observed = _extract_labels_and_pathology({**gr, **row})
    for k, v in labels.items():
        row[k] = int(v)
    row["observed_pathology"] = observed
    if "passed_behavior_check" not in row:
        row["passed_behavior_check"] = bool(gr.get("passed_behavior_check", int(row["y_any_pathology"]) == 0))
    if "clause_coverage_gap" not in row:
        row["clause_coverage_gap"] = float((gr.get("signals") or {}).get("clause_coverage_gap", 0.0))
    return row


def fit_all_models(
    rows: list[dict[str, Any]],
    orig_cal_path: Path | None,
    out_dir: Path,
) -> dict[str, Any]:
    """Run full M1..M4 LOOCV comparison, auto-calibrate v4.1, and export `epistemic_cal_beats_v4.npz`."""
    tp_emit('fase=fit_models tope=300 detalle="Auto-calibrating v4.1 Mondrian Power-Noisy-OR in pure NumPy"')
    total_steps = 6
    step = 0

    n = len(rows)
    if n < 3:
        raise ValueError(f"Need at least 3 episodes to fit models, got {n}.")

    # 1. Healthy-anchored Mondrian route_stats + 13 orthogonal features
    full_route_stats = fit_route_stats(rows)
    X_lean = np.zeros((n, len(LEAN_FEATURES_LIST)), dtype=np.float64)
    for i, r in enumerate(rows):
        g_v, b_v, q_v = build_unified_feature_vector(
            r,
            r,
            route_family=str(r.get("route_family") or "tool_call"),
            route_stats=full_route_stats,
        )
        vec = np.concatenate([g_v, b_v, q_v])
        X_lean[i] = vec
        for j, fname in enumerate(LEAN_FEATURES_LIST):
            r[fname] = round(float(vec[j]), 6)

    X_m1 = np.array([[_f(r.get(f)) for f in M1_FEATURES] for r in rows], dtype=np.float64)
    X_m2_legacy = np.array([[_f(r.get(f)) for f in M3_FEATURES] for r in rows], dtype=np.float64)
    y_any = np.array([int(r["y_any_pathology"]) for r in rows], dtype=np.int64)

    corr_cols = LEAN_FEATURES_LIST + TARGET_LABELS
    M_corr = np.array([[_f(r.get(c)) for c in corr_cols] for r in rows], dtype=np.float64)
    R_corr = compute_pearson_matrix(M_corr)
    n_lean = len(LEAN_FEATURES_LIST)
    R_feat_sub = np.abs(R_corr[:n_lean, :n_lean].copy())
    np.fill_diagonal(R_feat_sub, 0.0)
    max_feat_collinearity = float(np.max(R_feat_sub)) if R_feat_sub.size else 0.0
    step += 1
    tp_progress(
        step,
        total_steps,
        "etapas",
        f"Pearson matrix {len(corr_cols)}x{len(corr_cols)} (max|r|_feat={max_feat_collinearity:.3f})",
    )

    # 2. M1_geometric_v3
    p_loo_m1, m1_loo = loocv_evaluate_linear(X_m1, y_any, lam=2.0)
    X_m1_s, mu_m1, sig_m1 = standardize_fit(X_m1)
    w_m1, b_m1 = _fit_l2_logistic(X_m1_s, y_any, l2=2.0)
    eq_m1 = format_equation("any_pathology | M1", b_m1, M1_FEATURES, w_m1, top_k=7)
    step += 1
    tp_progress(step, total_steps, "etapas", f"M1_geometric_v3 AUROC={m1_loo['auroc']:.3f}")

    # 3. M2_legacy_25f
    p_loo_m2, m2_loo = loocv_evaluate_linear(X_m2_legacy, y_any, lam=2.0)
    X_m2_s, mu_m2, sig_m2 = standardize_fit(X_m2_legacy)
    w_m2, b_m2 = _fit_l2_logistic(X_m2_s, y_any, l2=2.0)
    eq_m2 = format_equation("any_pathology | M2_legacy25", b_m2, M3_FEATURES, w_m2, top_k=8)
    step += 1
    tp_progress(step, total_steps, "etapas", f"M2_legacy_25f AUROC={m2_loo['auroc']:.3f}")

    # 4 & 5. Auto-calibrated v4.1 Mondrian + Power-Noisy-OR
    auto_fit = fit_behavioral_model_auto(rows)
    bm = auto_fit["behavioral_model"]
    bm_heads = bm.get("heads") or {}
    bm_fusion = bm.get("fusion") or {}
    tau_b = float(auto_fit["tau_behavior"])

    out_npz_path = out_dir / "epistemic_cal_beats_v4.npz"
    save_calibration_npz(
        out_npz_path,
        bm,
        tau_behavior=tau_b,
        tau_pathology=0.50,
        base_npz_path=orig_cal_path if (orig_cal_path and orig_cal_path.is_file()) else None,
    )

    p_loo_m3 = np.asarray(auto_fit["oof_probs"]["any_pathology"], dtype=np.float64)
    m3_loo = evaluate_predictions(y_any, p_loo_m3)
    h_any = bm_heads["any_pathology"]
    eq_m3 = str(h_any["formula"])
    step += 1
    tp_progress(
        step,
        total_steps,
        "etapas",
        f"M3_lean13_mondrian AUROC={m3_loo['auroc']:.3f} (best_l2={h_any['best_l2']})",
    )

    p_loo_m4 = np.asarray(auto_fit["oof_probs_multihead"], dtype=np.float64)
    m4_loo = evaluate_predictions(y_any, p_loo_m4)
    p_loo_heads: dict[str, np.ndarray] = {}
    head_models: dict[str, Any] = {}
    for h_name, col_y in HEAD_SPECS:
        p_h = np.asarray(auto_fit["oof_probs"][h_name], dtype=np.float64)
        p_loo_heads[h_name] = p_h
        yh_arr = np.array([int(r[col_y]) for r in rows], dtype=np.int64)
        hm_loo = evaluate_predictions(yh_arr, p_h)
        hc = bm_heads[h_name]
        head_models[h_name] = {
            "weights_std": list(hc["weights"]),
            "intercept_std": float(hc["bias"]),
            "platt_a": float(hc["platt_a"]),
            "platt_b": float(hc["platt_b"]),
            "best_l2": float(hc["best_l2"]),
            "gini2": float(hc["gini2"]),
            "tau_conformal": float(hc["tau_conformal"]),
            "equation": str(hc["formula"]),
            "loocv_metrics": hm_loo,
            "n_positive": int(hc["positives"]),
        }

    gini_w = [float(x) for x in bm_fusion.get("gini2_weights", [1.0] * 4)]
    w_m4_eff = np.zeros(len(LEAN_FEATURES_LIST), dtype=np.float64)
    for j, (h_name, _) in enumerate(HEAD_SPECS):
        w_m4_eff += gini_w[j] * np.asarray(head_models[h_name]["weights_std"], dtype=np.float64)

    m4_payload = {
        "name": "M4_multihead_v41_auto",
        "feature_names": list(LEAN_FEATURES_LIST),
        "feature_mean": list(bm.get("scaler_mean", [])),
        "feature_std": list(bm.get("scaler_std", [])),
        "heads": head_models,
        "fusion_head_names": list(bm_fusion.get("head_order", [])),
        "fusion_weights": gini_w,
        "gini2_weights": gini_w,
        "fusion_intercept": 0.0,
        "effective_feature_weights": w_m4_eff.tolist(),
        "equation": str(bm_fusion.get("formula", "")),
        "loocv_metrics": m4_loo,
    }
    step += 1
    tp_progress(step, total_steps, "etapas", f"M4_multihead_v41_auto AUROC={m4_loo['auroc']:.3f}")

    # 6. PCA + Weakness Audit + Winner
    pca = compute_pca_2d(X_lean, LEAN_FEATURES_LIST)
    weakness_audit = auto_fit.get("weakness_audit") or audit_model_weaknesses(rows, full_route_stats, auto_fit.get("heads"))
    v4_cal_info = {
        "path": str(out_npz_path),
        "version": 2,
        "cloned_from": str(orig_cal_path) if (orig_cal_path and orig_cal_path.is_file()) else None,
        "tau_behavior": tau_b,
        "route_stats": full_route_stats,
        "notes": f"Saved v4.1 Mondrian Power-Noisy-OR calibration (N={n}, D={len(LEAN_FEATURES_LIST)} orthogonal features)",
    }

    models_dict: dict[str, Any] = {
        "M1_geometric_v3": {
            "name": "M1_geometric_v3",
            "feature_names": list(M1_FEATURES),
            "feature_mean": mu_m1.tolist(),
            "feature_std": sig_m1.tolist(),
            "weights_std": w_m1.tolist(),
            "intercept_std": float(b_m1),
            "equation": eq_m1,
            "loocv_metrics": m1_loo,
        },
        "M2_legacy_25f": {
            "name": "M2_legacy_25f",
            "feature_names": list(M3_FEATURES),
            "feature_mean": mu_m2.tolist(),
            "feature_std": sig_m2.tolist(),
            "weights_std": w_m2.tolist(),
            "intercept_std": float(b_m2),
            "equation": eq_m2,
            "loocv_metrics": m2_loo,
        },
        "M3_lean14_mondrian": {
            "name": "M3_lean14_mondrian",
            "feature_names": list(LEAN_FEATURES_LIST),
            "feature_mean": list(bm.get("scaler_mean", [])),
            "feature_std": list(bm.get("scaler_std", [])),
            "weights_std": list(h_any["weights"]),
            "intercept_std": float(h_any["bias"]),
            "best_l2": float(h_any["best_l2"]),
            "platt_a": float(h_any["platt_a"]),
            "platt_b": float(h_any["platt_b"]),
            "tau_conformal": float(h_any["tau_conformal"]),
            "equation": eq_m3,
            "loocv_metrics": m3_loo,
        },
        "M4_multihead_v41_auto": m4_payload,
    }

    def _model_rank_key(mname: str) -> tuple[float, float, float]:
        lm = models_dict[mname]["loocv_metrics"]
        au = lm["auroc"] if math.isfinite(_f(lm["auroc"], float("nan"))) else -1.0
        br = -_f(lm["brier"], 1.0)
        f1 = _f(lm["f1_at_05"], 0.0)
        return (au, br, f1)

    winner_name = max(models_dict.keys(), key=_model_rank_key)

    feat_disc: list[tuple[str, float, str]] = []
    for fi, fname in enumerate(LEAN_FEATURES_LIST):
        best_r = 0.0
        best_t = "y_any_pathology"
        for ti, tname in enumerate(TARGET_LABELS):
            rv = abs(float(R_corr[fi, n_lean + ti]))
            if rv > best_r:
                best_r = rv
                best_t = tname
        feat_disc.append((fname, best_r, best_t))
    feat_disc.sort(key=lambda x: x[1], reverse=True)
    top8_features = feat_disc[:8]

    for i, r in enumerate(rows):
        r["pred_M1"] = round(float(p_loo_m1[i]), 4)
        r["pred_M2"] = round(float(p_loo_m2[i]), 4)
        r["pred_M3"] = round(float(p_loo_m3[i]), 4)
        r["pred_M4"] = round(float(p_loo_m4[i]), 4)
        for h_name, _ in HEAD_SPECS:
            r[f"pred_head_{h_name}"] = round(float(p_loo_heads[h_name][i]), 4)
        win_prob = float(r[f"pred_{winner_name.split('_')[0]}"])
        win_thr = _f(models_dict[winner_name]["loocv_metrics"].get("optimal_threshold"), 0.5)
        r["pred_winner_prob"] = round(win_prob, 4)
        r["pred_winner_flag"] = int(win_prob >= win_thr)

    step += 1
    tp_progress(step, total_steps, "etapas", f"LOOCV Winner: {winner_name}")

    return {
        "corr_cols": corr_cols,
        "corr_matrix": R_corr,
        "max_feat_collinearity": round(max_feat_collinearity, 4),
        "route_stats": full_route_stats,
        "weakness_audit": weakness_audit,
        "models": models_dict,
        "winner": winner_name,
        "top8_features": top8_features,
        "pca": pca,
        "v4_cal_info": v4_cal_info,
        "behavioral_model": bm,
        "loo_probs": {
            "M1_geometric_v3": p_loo_m1.tolist(),
            "M2_legacy_25f": p_loo_m2.tolist(),
            "M3_lean14_mondrian": p_loo_m3.tolist(),
            "M4_multihead_v41_auto": p_loo_m4.tolist(),
        },
    }


__all__ = [
    "ALL_BASE_FEATURES",
    "BEH_FEATURE_NAMES",
    "FEATURE_SHORT",
    "GEOM_FEATURE_NAMES",
    "HEAD_SPECS",
    "INTERACTION_FEATURES",
    "INTERACTION_FEATURE_NAMES",
    "LEAN_FEATURES_LIST",
    "M1_FEATURES",
    "M3_FEATURES",
    "MODEL_COLORS",
    "MODEL_LABELS",
    "MODEL_ORDER",
    "PATHOLOGY_COLORS",
    "PATHOLOGY_HEAD_NAMES",
    "PATHOLOGY_ORDER",
    "PATHOLOGY_SHORT",
    "ROUTE_FAMILIES",
    "ROUTE_STAT_KEYS",
    "TARGET_LABELS",
    "UNIFIED_FEATURE_NAMES",
    "_f",
    "_sanitize_json",
    "audit_model_weaknesses",
    "build_telemetry_row",
    "build_unified_feature_vector",
    "classify_route_family",
    "compute_auroc",
    "compute_behavioral_excess_vector",
    "compute_behavioral_metrics",
    "compute_pca_2d",
    "compute_pearson_matrix",
    "evaluate_predictions",
    "fit_all_models",
    "fit_behavioral_model_auto",
    "fit_route_stats",
    "load_calibration_npz",
    "normalize_loaded_row",
    "save_calibration_npz",
    "score_episode",
    "tp_emit",
    "tp_progress",
]
