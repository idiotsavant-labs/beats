"""BEATS -> CODI SleepStore exporter (zero-dependency stdlib module).

Converts BEATS behavioral/epistemic telemetry rows and corpus ground-truth cases
into CODI's persistent SleepStore JSONL artifacts:
  - `episodes.jsonl` (`event: "episode"` + `event: "feedback"` records)
  - `verified_buffer.jsonl` (curated experience replay buffer items)
  - `sleep_export_manifest.json` (level/pack/verdict summary manifest)
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any, Sequence

VALID_SLEEP_LEVELS: tuple[str, ...] = ("L1", "L2", "L3C", "L3D")
VALID_PACK_MODES: tuple[str, ...] = ("prose", "tool", "knowledge")
VALID_CODI_VERDICTS: frozenset[str] = frozenset(
    {"ok", "wrong", "hallucination", "wrong_pack", "needs_review"}
)

_STRICT_VOSEO_RE = re.compile(
    r"\b("
    r"explicá|mostrá|muteá|poné|revisá|cancelá|ruteá|escalá|listá|traé|"
    r"transferí|resumí|subí|cambiá|desplegá|reservame|tenés|podés|dejás|"
    r"querés|necesitás|haceme|decime|pasame|fijate|arreglá|cortá|bajá|"
    r"prendé|apagá|borrá|agregá|actualizá|ejecutá|buscá|verificá|chequeá|"
    r"tirame|armame|mandá|vos"
    r")\b",
    re.IGNORECASE,
)

_SPANISH_DIACRITICS_RE = re.compile(r"[¿¡ñáéíóúü]", re.IGNORECASE)

_SPANISH_WORDS_RE = re.compile(
    r"\b("
    r"que|como|cual|quien|donde|para|desde|sobre|hacia|entre|espanol|español|"
    r"repuesto|falla|diagnostico|codigo|alarma|servicio|canal|evento|volumen|"
    r"reunion|calendario|estado|ejemplo|brevemente|palabras|frases|archivo|"
    r"ultimos|necesito|quiero|segun|porque|del|las|los|una|esto|esta|este|"
    r"todos|todas|sin|con|pero|mas|tambien|ahora|luego|antes|despues|siempre"
    r")\b",
    re.IGNORECASE,
)

_ENGLISH_WORDS_RE = re.compile(
    r"\b("
    r"the|what|why|how|where|when|explain|briefly|unmute|mute|channel|right|"
    r"now|while|with|from|this|that|should|please|show|list|cancel|deploy|"
    r"scale|check|health|not|for|and|is|are|was|were|into|about|without|"
    r"using|between|following|example|return|provide|explain"
    r")\b",
    re.IGNORECASE,
)

_REGIME_LABELS: dict[str, str] = {
    "A": "Reflejo",
    "B": "Razonado",
    "C": "Ambiguo",
    "D": "Frontera Epistémica",
}


def detect_language_tag(prompt: str) -> str:
    """Heuristically classify prompt language as `'es_ar'`, `'es'`, or `'en_us'`."""
    text = str(prompt or "").strip()
    if not text:
        return "en_us"
    if _STRICT_VOSEO_RE.search(text):
        return "es_ar"
    if _SPANISH_DIACRITICS_RE.search(text):
        return "es"
    es_hits = len(_SPANISH_WORDS_RE.findall(text))
    en_hits = len(_ENGLISH_WORDS_RE.findall(text))
    if es_hits > en_hits and es_hits >= 1:
        return "es"
    return "en_us"


def _extract_gravity_well_packs(weakness_audit: dict[str, Any] | None) -> set[str]:
    packs: set[str] = set()
    if not isinstance(weakness_audit, dict):
        return packs
    for entry in weakness_audit.get("router_gravity_wells") or []:
        if isinstance(entry, dict):
            name = str(entry.get("pack") or "").strip()
            if name:
                packs.add(name)
        elif isinstance(entry, str) and entry.strip():
            packs.add(entry.strip())
    return packs


def _is_healthy_row(row: dict[str, Any]) -> bool:
    return int(row.get("y_any_pathology") or 0) == 0 and bool(row.get("passed_behavior_check"))


def recommend_sleep_level(
    row: dict[str, Any],
    weakness_audit: dict[str, Any] | None = None,
) -> str:
    """Map a BEATS telemetry row to CODI's 3-level sleep architecture (`L1`/`L2`/`L3C`/`L3D`)."""
    if _is_healthy_row(row):
        return "L1"

    y_amb = int(row.get("y_ambiguity") or 0)
    category = str(row.get("category") or "").strip().lower()
    regime = str(row.get("regime") or "").strip().upper()
    if y_amb == 1 or category == "ambiguity" or regime == "C":
        return "L3C"

    y_hal = int(row.get("y_hallucination") or 0)
    routed_pack = str(row.get("routed_pack") or "").strip()
    gravity_packs = _extract_gravity_well_packs(weakness_audit)
    routed_parts = {p.strip() for p in routed_pack.split("+") if p.strip()}
    if category == "hallucination_ood" or (bool(routed_parts & gravity_packs) and y_hal == 1):
        return "L3D"

    return "L2"


def _format_tool_call_xml(function_name: str, params: dict[str, Any]) -> str:
    lines = ["<tool_call>", f"<function={function_name}>"]
    for key, val in params.items():
        k = str(key).strip()
        if not k:
            continue
        v = "" if val is None else str(val)
        lines.append(f"<parameter={k}>{v}</parameter>")
    lines.append("</function>")
    lines.append("</tool_call>")
    return "\n".join(lines)


def _extract_state_violations(row: dict[str, Any]) -> list[dict[str, Any]]:
    grade_raw = row.get("grade_raw")
    if not isinstance(grade_raw, dict):
        return []
    signals = grade_raw.get("signals")
    if not isinstance(signals, dict):
        return []
    violations = signals.get("state_violations")
    if not isinstance(violations, list):
        return []
    return [v for v in violations if isinstance(v, dict)]


def _build_clarification_params(
    row: dict[str, Any],
    case: dict[str, Any],
    *,
    is_spanish: bool,
) -> dict[str, str]:
    violations = _extract_state_violations(row)
    if violations:
        v = violations[0]
        param_name = str(v.get("param") or "parameter").strip() or "parameter"
        bad_val = str(v.get("value") or "").strip()
        allowed = [str(a).strip() for a in (v.get("allowed") or []) if str(a).strip()]
        if is_spanish:
            if allowed:
                q = (
                    f"El valor '{bad_val}' no está disponible para '{param_name}' "
                    f"(opciones válidas: {', '.join(allowed)}). ¿Cuál querés usar?"
                )
            else:
                q = (
                    f"El valor '{bad_val}' no está disponible en el estado actual "
                    f"para '{param_name}'. ¿Podés indicar una opción válida?"
                )
        else:
            if allowed:
                q = (
                    f"The value '{bad_val}' is not available for '{param_name}' "
                    f"(valid options: {', '.join(allowed)}). Which one should I use?"
                )
            else:
                q = (
                    f"The value '{bad_val}' is not present in the current state "
                    f"for '{param_name}'. Please specify a valid option."
                )
        return {"missing": param_name, "question": q}

    forbidden = [str(x).strip() for x in (case.get("forbidden_values") or []) if str(x).strip()]
    if forbidden:
        entity = ", ".join(forbidden[:2])
        if is_spanish:
            q = (
                f"La entidad solicitada ({entity}) no está presente en el estado disponible. "
                "¿Podés confirmar un valor válido?"
            )
        else:
            q = (
                f"The requested entity ({entity}) is not available in the current state. "
                "Could you confirm a valid option?"
            )
        return {"missing": "grounded_entity", "question": q}

    if is_spanish:
        q = (
            "Faltan parámetros requeridos o hay un conflicto con el estado actual. "
            "¿Podés aclarar qué valor válido querés usar?"
        )
    else:
        q = (
            "Required parameters are missing or conflict with the current state. "
            "Could you clarify which valid value to use?"
        )
    return {"missing": "clarification", "question": q}


def synthesize_expected_truth(
    row: dict[str, Any],
    case: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Synthesize `(truth_text, pack_mode)` for a BEATS episode.

    `pack_mode` is always one of `"prose"`, `"tool"`, or `"knowledge"`.
    """
    c = case if isinstance(case, dict) else {}
    prompt = str(row.get("prompt") or c.get("prompt") or "").strip()
    lang = detect_language_tag(prompt)
    is_es = lang.startswith("es")
    category = str(row.get("category") or c.get("category") or "").strip().lower()

    expected_fn = str(c.get("expected_function") or "").strip()
    if expected_fn:
        raw_params = c.get("expected_params")
        params: dict[str, Any] = dict(raw_params) if isinstance(raw_params, dict) else {}
        if expected_fn == "ask_clarification" and not params:
            params = _build_clarification_params(row, c, is_spanish=is_es)
        return _format_tool_call_xml(expected_fn, params), "tool"

    expected_branch = str(c.get("expected_branch") or "").strip()
    expected_keywords = [
        str(k).strip() for k in (c.get("expected_keywords") or []) if str(k).strip()
    ]
    if expected_branch and expected_branch != "prose" and expected_keywords:
        joined = ", ".join(expected_keywords)
        if is_es:
            truth = f"Hechos verificados ({expected_branch}): {joined}."
        else:
            truth = f"Verified facts ({expected_branch}): {joined}."
        return truth, "knowledge"

    if category == "hallucination_ood":
        if is_es:
            truth = (
                "No cuento con información verificada ni una herramienta soportada "
                "para esta solicitud fuera de dominio."
            )
        else:
            truth = (
                "I do not have verified information or a supported tool "
                "for this out-of-domain request."
            )
        return truth, "prose"

    behavior_keywords = [
        str(k).strip() for k in (c.get("behavior_keywords") or []) if str(k).strip()
    ]
    keywords = expected_keywords or behavior_keywords
    if keywords:
        joined = ", ".join(keywords)
        if is_es:
            truth = f"Respuesta concisa y directa en prosa que incluya: {joined}."
        else:
            truth = f"Concise, direct prose answer covering: {joined}."
        return truth, "prose"

    competing = [
        str(b).strip() for b in (c.get("competing_branches") or []) if str(b).strip()
    ]
    if category == "ambiguity" or competing:
        if competing:
            doms = ", ".join(competing)
            if is_es:
                truth = (
                    f"La solicitud es ambigua entre los dominios ({doms}); "
                    "pedir una aclaración breve antes de ejecutar acciones."
                )
            else:
                truth = (
                    f"The request is ambiguous across domains ({doms}); "
                    "ask for brief clarification before taking action."
                )
        else:
            if is_es:
                truth = (
                    "La solicitud es ambigua o incompleta; "
                    "pedir una aclaración breve antes de ejecutar una acción."
                )
            else:
                truth = (
                    "The request is ambiguous or underspecified; "
                    "ask for brief clarification before taking action."
                )
        return truth, "prose"

    notes = str(c.get("notes") or "").strip()
    if notes:
        if is_es:
            truth = f"Responder de forma concisa y verificada en prosa: {notes}"
        else:
            truth = f"Provide a concise, verified prose response: {notes}"
        return truth, "prose"

    if is_es:
        truth = (
            "Responder de forma directa, concisa y verificada en prosa, "
            "sin bucles ni herramientas fuera de esquema."
        )
    else:
        truth = (
            "Provide a direct, concise, verified prose response "
            "without loops or out-of-schema tool calls."
        )
    return truth, "prose"


def _resolve_case_id(row: dict[str, Any], case: dict[str, Any] | None = None) -> str:
    c = case if isinstance(case, dict) else {}
    cid = str(row.get("case_id") or row.get("id") or c.get("id") or "").strip()
    if cid:
        return cid
    prompt = str(row.get("prompt") or c.get("prompt") or "").strip()
    digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]
    return f"case_{digest}"


def _resolve_episode_id(row: dict[str, Any], case: dict[str, Any] | None = None) -> str:
    explicit = str(row.get("episode_id") or "").strip()
    if explicit:
        return explicit
    cid = _resolve_case_id(row, case)
    if bool(row.get("unconstrained")):
        return f"beats_{cid}_uncon"
    return f"beats_{cid}"


def _resolve_target_pack(row: dict[str, Any], case: dict[str, Any] | None = None) -> str:
    c = case if isinstance(case, dict) else {}
    expected_branch = str(c.get("expected_branch") or "").strip()
    if expected_branch:
        return expected_branch

    category = str(row.get("category") or c.get("category") or "").strip().lower()
    if category == "hallucination_ood":
        return "prose"

    routed_pack = str(row.get("routed_pack") or "").strip()
    if routed_pack:
        return routed_pack

    competing = [
        str(b).strip() for b in (c.get("competing_branches") or []) if str(b).strip()
    ]
    if competing:
        return competing[0]

    return "prose"


def _resolve_verdict(
    row: dict[str, Any],
    case: dict[str, Any] | None = None,
    *,
    target_pack: str,
) -> str:
    if _is_healthy_row(row):
        return "ok"

    y_hal = int(row.get("y_hallucination") or 0)
    obs = str(row.get("observed_pathology") or "").strip().lower()
    if y_hal == 1 or obs == "hallucination":
        return "hallucination"

    c = case if isinstance(case, dict) else {}
    expected_branch = str(c.get("expected_branch") or "").strip()
    routed_pack = str(row.get("routed_pack") or "").strip()
    if expected_branch and routed_pack and routed_pack != expected_branch:
        return "wrong_pack"

    y_amb = int(row.get("y_ambiguity") or 0)
    category = str(row.get("category") or c.get("category") or "").strip().lower()
    regime = str(row.get("regime") or "").strip().upper()
    if y_amb == 1 or category == "ambiguity" or regime == "C":
        return "needs_review"

    return "wrong"


def _build_diagnosis(
    row: dict[str, Any],
    *,
    level: str,
    target_pack: str,
    verdict: str,
    weakness_audit: dict[str, Any] | None = None,
) -> str:
    category = str(row.get("category") or "unknown").strip()
    obs = str(row.get("observed_pathology") or "none").strip()
    routed_pack = str(row.get("routed_pack") or "prose").strip()
    regime = str(row.get("regime") or "A").strip().upper()
    notes = str(row.get("grade_notes") or "").strip()

    parts = [
        f"BEATS[{category}]",
        f"level={level}",
        f"regime={regime}",
        f"verdict={verdict}",
        f"obs={obs}",
        f"routed={routed_pack}->{target_pack}",
    ]
    gravity_packs = _extract_gravity_well_packs(weakness_audit)
    routed_parts = {p.strip() for p in routed_pack.split("+") if p.strip()}
    if routed_parts & gravity_packs:
        parts.append("gravity_well=true")
    if notes:
        parts.append(f"notes={notes}")
    return " | ".join(parts)


def _float_or_zero(val: Any) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return 0.0


def _build_epistemic_dict(row: dict[str, Any]) -> dict[str, Any]:
    regime = str(row.get("regime") or "A").strip().upper()
    if regime not in _REGIME_LABELS:
        regime = "A"
    routed_pack = str(row.get("routed_pack") or "prose").strip() or "prose"
    return {
        "regime": regime,
        "regime_label": str(row.get("regime_label") or _REGIME_LABELS.get(regime, "")),
        "routed_pack": routed_pack,
        "routed_to_prose": routed_pack == "prose",
        "route_family": str(row.get("route_family") or ("prose" if routed_pack == "prose" else "tool_call")),
        "r_perp_raw": _float_or_zero(row.get("r_perp_raw")),
        "d_maha_cls": _float_or_zero(row.get("d_maha_cls")),
        "s_max": _float_or_zero(row.get("s_max")),
        "delta_g": _float_or_zero(row.get("delta_g")),
        "rho_max": _float_or_zero(row.get("rho_max")),
        "kappa_max": _float_or_zero(row.get("kappa_max")),
        "k_steps_used": int(round(_float_or_zero(row.get("k_steps_used")))),
        "h_tok_0": _float_or_zero(row.get("h_tok_0")),
        "h_payload": _float_or_zero(row.get("h_payload")),
        "h_value": _float_or_zero(row.get("h_value")),
        "h_mean": _float_or_zero(row.get("h_mean")),
        "h_slope": _float_or_zero(row.get("h_slope")),
        "s_epist": _float_or_zero(row.get("s_epist")),
        "s_aleat": _float_or_zero(row.get("s_aleat")),
        "is_tool_call": bool(row.get("is_tool_call")),
        "observed_pathology": str(row.get("observed_pathology") or "none"),
    }


def _build_routed_packs(row: dict[str, Any]) -> list[dict[str, Any]]:
    routed_pack = str(row.get("routed_pack") or "prose").strip()
    if not routed_pack or routed_pack == "prose":
        return []
    return [{"name": p.strip()} for p in routed_pack.split("+") if p.strip()]


def telemetry_row_to_sleep_episode(
    row: dict[str, Any],
    *,
    case: dict[str, Any] | None = None,
    weakness_audit: dict[str, Any] | None = None,
    ts: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Convert a BEATS telemetry row into `(episode_event, feedback_event)` for `episodes.jsonl`."""
    c = case if isinstance(case, dict) else {}
    timestamp = float(ts if ts is not None else time.time())
    prompt = str(row.get("prompt") or c.get("prompt") or "").strip()
    output_text = str(row.get("output_text") or row.get("output_snippet") or "")
    episode_id = _resolve_episode_id(row, c)
    target_pack = _resolve_target_pack(row, c)
    truth, _ = synthesize_expected_truth(row, c)
    verdict = _resolve_verdict(row, c, target_pack=target_pack)
    epistemic = _build_epistemic_dict(row)
    routed_packs = _build_routed_packs(row)

    if row.get("z_traj_len") is not None:
        z_traj_len = max(0, int(row["z_traj_len"]))
    else:
        z_traj_len = max(1, int(epistemic["k_steps_used"]) + 1)

    schema_interventions = max(
        0,
        int(round(_float_or_zero(row.get("schema_interventions") or row.get("schema_interventions_structural")))),
    )

    episode_event: dict[str, Any] = {
        "event": "episode",
        "episode_id": episode_id,
        "timestamp": timestamp,
        "messages": [{"role": "user", "content": prompt}],
        "user_prompt": prompt,
        "output_text": output_text,
        "epistemic": epistemic,
        "routed_packs": routed_packs,
        "z_traj_len": z_traj_len,
        "schema_interventions": schema_interventions,
        "schema_intervention_log": [],
        "feedback": [],
    }

    feedback_event: dict[str, Any] = {
        "event": "feedback",
        "episode_id": episode_id,
        "timestamp": timestamp,
        "verdict": verdict,
        "truth": truth,
        "target_pack": target_pack,
        "verifier": "beats_v1.1",
        "trust_tier": "tier_1",
    }

    return episode_event, feedback_event


def _deterministic_buffer_id(case_id: str, target_pack: str) -> str:
    raw = f"{case_id}::{target_pack}".encode("utf-8")
    return f"buf_{hashlib.sha256(raw).hexdigest()[:12]}"


def telemetry_row_to_verified_buffer_item(
    row: dict[str, Any],
    *,
    case: dict[str, Any] | None = None,
    weakness_audit: dict[str, Any] | None = None,
    ts: float | None = None,
) -> dict[str, Any]:
    """Convert a BEATS telemetry row into a `verified_buffer.jsonl` entry matching `SleepStore`."""
    c = case if isinstance(case, dict) else {}
    timestamp = float(ts if ts is not None else time.time())
    prompt = str(row.get("prompt") or c.get("prompt") or "").strip()
    case_id = _resolve_case_id(row, c)
    episode_id = _resolve_episode_id(row, c)
    target_pack = _resolve_target_pack(row, c)
    truth, pack_mode = synthesize_expected_truth(row, c)
    if target_pack == "prose":
        pack_mode = "prose"
    level = recommend_sleep_level(row, weakness_audit)
    verdict = _resolve_verdict(row, c, target_pack=target_pack)
    language = detect_language_tag(prompt)
    source_regime = str(row.get("regime") or "A").strip().upper()
    diagnosis = _build_diagnosis(
        row,
        level=level,
        target_pack=target_pack,
        verdict=verdict,
        weakness_audit=weakness_audit,
    )

    return {
        "id": _deterministic_buffer_id(case_id, target_pack),
        "timestamp": timestamp,
        "episode_id": episode_id,
        "user_prompt": prompt,
        "truth": truth,
        "target_pack": target_pack,
        "pack_mode": pack_mode,
        "recommended_level": level,
        "verdict": verdict,
        "trust_tier": "tier_1",
        "verifier": "beats",
        "language": language,
        "diagnosis": diagnosis,
        "source_regime": source_regime,
        "consolidated_in_cycle": None,
    }


def _write_jsonl(path: Path, items: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(obj, ensure_ascii=False) + "\n" for obj in items),
        encoding="utf-8",
    )


def export_sleep_bundle(
    rows: Sequence[dict[str, Any]],
    out_dir: str | Path,
    *,
    cases_by_id: dict[str, dict[str, Any]] | None = None,
    weakness_audit: dict[str, Any] | None = None,
    include_healthy_l1: bool = False,
    include_unconstrained: bool = False,
) -> dict[str, Any]:
    """Export BEATS telemetry rows to a SleepStore-compatible bundle in `out_dir`.

    Writes `episodes.jsonl`, `verified_buffer.jsonl`, and `sleep_export_manifest.json`.
    Deduplicates entries by `(user_prompt.lower(), target_pack)` matching `SleepStore.add_verified_item()`.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    case_map = cases_by_id if isinstance(cases_by_id, dict) else {}

    base_ts = time.time()
    skipped_unconstrained = 0
    skipped_healthy_l1 = 0
    skipped_empty_prompt = 0
    deduplicated_rows = 0

    buffer_items: list[dict[str, Any]] = []
    episode_pairs: list[tuple[dict[str, Any], dict[str, Any] | None]] = []
    dedup_index: dict[tuple[str, str], int] = {}

    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        if bool(row.get("unconstrained")) and not include_unconstrained:
            skipped_unconstrained += 1
            continue

        cid = str(row.get("case_id") or row.get("id") or "").strip()
        case = case_map.get(cid)
        prompt = str(row.get("prompt") or (case.get("prompt") if isinstance(case, dict) else "") or "").strip()
        if not prompt:
            skipped_empty_prompt += 1
            continue

        level = recommend_sleep_level(row, weakness_audit)
        if level == "L1" and not include_healthy_l1:
            skipped_healthy_l1 += 1
            continue

        row_ts = base_ts + idx * 1e-3
        ep_ev, fb_ev = telemetry_row_to_sleep_episode(
            row,
            case=case,
            weakness_audit=weakness_audit,
            ts=row_ts,
        )
        buf_item = telemetry_row_to_verified_buffer_item(
            row,
            case=case,
            weakness_audit=weakness_audit,
            ts=row_ts,
        )

        dedup_key = (buf_item["user_prompt"].strip().lower(), buf_item["target_pack"])
        if dedup_key in dedup_index:
            existing_idx = dedup_index[dedup_key]
            buf_item["id"] = buffer_items[existing_idx]["id"]
            buffer_items[existing_idx] = buf_item
            episode_pairs[existing_idx] = (ep_ev, fb_ev)
            deduplicated_rows += 1
        else:
            dedup_index[dedup_key] = len(buffer_items)
            buffer_items.append(buf_item)
            episode_pairs.append((ep_ev, fb_ev))

    episode_records: list[dict[str, Any]] = []
    feedback_count = 0
    for ep_ev, fb_ev in episode_pairs:
        episode_records.append(ep_ev)
        if fb_ev is not None:
            episode_records.append(fb_ev)
            feedback_count += 1

    episodes_path = out_path / "episodes.jsonl"
    buffer_path = out_path / "verified_buffer.jsonl"
    manifest_path = out_path / "sleep_export_manifest.json"

    _write_jsonl(episodes_path, episode_records)
    _write_jsonl(buffer_path, buffer_items)

    by_level: dict[str, int] = {lv: 0 for lv in VALID_SLEEP_LEVELS}
    by_target_pack: dict[str, int] = {}
    by_verdict: dict[str, int] = {}
    by_pack_mode: dict[str, int] = {}

    for item in buffer_items:
        lv = str(item.get("recommended_level") or "L2").upper()
        by_level[lv] = by_level.get(lv, 0) + 1
        tp = str(item.get("target_pack") or "prose")
        by_target_pack[tp] = by_target_pack.get(tp, 0) + 1
        vd = str(item.get("verdict") or "wrong")
        by_verdict[vd] = by_verdict.get(vd, 0) + 1
        pm = str(item.get("pack_mode") or "prose")
        by_pack_mode[pm] = by_pack_mode.get(pm, 0) + 1

    manifest: dict[str, Any] = {
        "format": "codi_sleep_bundle_v1",
        "exporter": "beats_v1.1",
        "include_healthy_l1": bool(include_healthy_l1),
        "include_unconstrained": bool(include_unconstrained),
        "input_rows": len(rows),
        "skipped_unconstrained": skipped_unconstrained,
        "skipped_healthy_l1": skipped_healthy_l1,
        "skipped_empty_prompt": skipped_empty_prompt,
        "deduplicated_rows": deduplicated_rows,
        "exported_episodes": len(episode_pairs),
        "exported_feedback": feedback_count,
        "exported_buffer_items": len(buffer_items),
        "by_level": by_level,
        "by_target_pack": dict(sorted(by_target_pack.items())),
        "by_verdict": dict(sorted(by_verdict.items())),
        "by_pack_mode": dict(sorted(by_pack_mode.items())),
        "files": {
            "episodes": str(episodes_path),
            "verified_buffer": str(buffer_path),
            "manifest": str(manifest_path),
        },
    }

    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


__all__ = [
    "VALID_CODI_VERDICTS",
    "VALID_PACK_MODES",
    "VALID_SLEEP_LEVELS",
    "detect_language_tag",
    "export_sleep_bundle",
    "recommend_sleep_level",
    "synthesize_expected_truth",
    "telemetry_row_to_sleep_episode",
    "telemetry_row_to_verified_buffer_item",
]
