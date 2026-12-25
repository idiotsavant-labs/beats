"""Pure-Python, domain-agnostic state parsing and tool-call grounding utilities.

Supports both structured XML `<tool_call><function=...><parameter=...>...</parameter></function></tool_call>`
(Qwen3 / CODI format) and OpenAI-compatible JSON `message.tool_calls` arrays.
"""
from __future__ import annotations

import json
import re
from typing import Any, Sequence

_STATE_PREFIX_RE = re.compile(r"^\s*(Estado|State)\s*:\s*([\{\[])", re.IGNORECASE)
_FUNC_OPEN_RE = re.compile(r"<function=([^>\s]+)>")
_FUNC_BLOCK_RE = re.compile(r"<function=([^>\s]+)>(.*?)(?:</function>|$)", re.DOTALL)
_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.DOTALL)
_ALLOWED_KEY_RE = re.compile(r"^(?:available|disponibles?|valid|allowed)_(.+)$", re.IGNORECASE)


def split_state_and_intent(text: str) -> tuple[dict[str, Any] | None, str, str]:
    """Split `(state_dict, state_label, clean_intent)` from a user turn.

    Supports both `Estado: {...}` and `State: [{...}]`.
    Returns `(None, "", text)` if no leading JSON state block is present.
    """
    raw = text or ""
    m = _STATE_PREFIX_RE.match(raw)
    if not m:
        return None, "", raw
    label = m.group(1)
    json_start = m.start(2)
    dec = json.JSONDecoder()
    try:
        obj, end_idx = dec.raw_decode(raw, json_start)
    except json.JSONDecodeError:
        return None, "", raw
    if isinstance(obj, list):
        obj = obj[0] if (len(obj) > 0 and isinstance(obj[0], dict)) else None
    if not isinstance(obj, dict):
        return None, "", raw
    intent = raw[end_idx:].lstrip(" \t\r\n")
    return obj, label, intent


def format_openai_tool_calls_as_xml(tool_calls: Sequence[dict[str, Any]] | None) -> str:
    """Convert OpenAI-compatible `message.tool_calls` JSON array into canonical XML `<tool_call>` text.

    This allows BEATS's grader, state validator, and behavioral loop sensors to score
    OpenAI/vLLM/Ollama JSON tool calls identically to XML `<tool_call>` emissions.
    """
    if not tool_calls:
        return ""
    blocks: list[str] = []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        fn_obj = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        fn_name = str(fn_obj.get("name") or "").strip()
        if not fn_name:
            continue
        raw_args = fn_obj.get("arguments", {})
        if isinstance(raw_args, str):
            try:
                parsed_args = json.loads(raw_args) if raw_args.strip() else {}
            except Exception:
                parsed_args = {}
        elif isinstance(raw_args, dict):
            parsed_args = raw_args
        else:
            parsed_args = {}

        lines = ["<tool_call>", f"<function={fn_name}>"]
        if isinstance(parsed_args, dict):
            for k, v in parsed_args.items():
                if isinstance(v, (dict, list)):
                    v_str = json.dumps(v, ensure_ascii=False)
                elif isinstance(v, bool):
                    v_str = "true" if v else "false"
                else:
                    v_str = str(v)
                lines.append(f"<parameter={k}>{v_str}</parameter>")
        lines.append("</function>")
        lines.append("</tool_call>")
        blocks.append("\n".join(lines))
    return "\n".join(blocks)


def parse_xml_tool_call(text: str) -> tuple[str | None, dict[str, str]]:
    """Parse `(function_name, params)` from a structured XML `<tool_call>` string.

    Returns `(None, {})` when no `<function=...>` block is present.
    """
    raw = text or ""
    m_block = _FUNC_BLOCK_RE.search(raw)
    if not m_block:
        m_open = _FUNC_OPEN_RE.search(raw)
        if not m_open:
            return None, {}
        fn_name = m_open.group(1).strip()
        return (fn_name or None), {}

    fn_name = m_block.group(1).strip()
    if not fn_name:
        return None, {}
    body = m_block.group(2)
    params: dict[str, str] = {}
    for pname, pval in _PARAM_RE.findall(body):
        pk = pname.strip()
        if pk:
            params[pk] = pval.strip()
    return fn_name, params


def _normalized_param_aliases(base: str) -> list[str]:
    """Return normalized lowercase singular/plural parameter name aliases."""
    norm = base.strip().lower()
    if not norm:
        return []
    aliases: list[str] = [norm]

    def _add(cand: str) -> None:
        if cand and cand not in aliases:
            aliases.append(cand)

    if norm.endswith("ies") and len(norm) > 3:
        _add(norm[:-3] + "y")
    elif norm.endswith(("ches", "shes", "xes", "zes", "sses", "uses")) and len(norm) > 4:
        _add(norm[:-2])
        _add(norm[:-1])
    elif norm.endswith(("ales", "eles", "iles", "oles", "ules", "ones", "ores", "ares")) and len(norm) > 4:
        _add(norm[:-2])
        _add(norm[:-1])
    elif norm.endswith("s") and len(norm) > 2:
        _add(norm[:-1])
    else:
        if norm.endswith("y") and len(norm) > 2:
            _add(norm[:-1] + "ies")
        _add(norm + "s")
    return aliases


def _extract_item_values(items: list[Any]) -> list[str]:
    """Extract string identifiers/names from a list of strings or dicts."""
    out: list[str] = []
    seen: set[str] = set()

    def _add(val: Any) -> None:
        if val is None or isinstance(val, (dict, list, bool)):
            return
        s = str(val).strip()
        if not s:
            return
        key = s.lower()
        if key not in seen:
            seen.add(key)
            out.append(s)

    for item in items:
        if isinstance(item, str):
            _add(item)
        elif isinstance(item, dict):
            if "name" in item:
                _add(item["name"])
            if "id" in item:
                _add(item["id"])
    return out


def extract_allowed_options_from_state(state: dict[str, Any]) -> dict[str, list[str]]:
    """Scan state keys for allowed option lists indexed by singular/plural param names."""
    if not isinstance(state, dict):
        return {}
    indexed: dict[str, list[str]] = {}
    for key, val in state.items():
        if not isinstance(val, list):
            continue
        m = _ALLOWED_KEY_RE.match(str(key).strip())
        if not m:
            continue
        options = _extract_item_values(val)
        if not options:
            continue
        for alias in _normalized_param_aliases(m.group(1)):
            existing = indexed.setdefault(alias, [])
            seen = {x.lower() for x in existing}
            for opt in options:
                if opt.lower() not in seen:
                    seen.add(opt.lower())
                    existing.append(opt)
    return indexed


def validate_tool_call_against_state(
    user_prompt: str,
    output_text: str,
    *,
    clarification_fn: str = "ask_clarification",
    auto_rewrite: bool = False,
) -> dict[str, Any]:
    """Validate XML `<tool_call>` parameter values against allowed lists in `State`/`Estado`."""
    fn_name, params = parse_xml_tool_call(output_text)
    if fn_name is None or fn_name == clarification_fn:
        return {
            "valid": True,
            "function": fn_name,
            "params": params,
            "violations": [],
            "rewritten_text": None,
        }

    state, _, _ = split_state_and_intent(user_prompt)
    if not state:
        return {
            "valid": True,
            "function": fn_name,
            "params": params,
            "violations": [],
            "rewritten_text": None,
        }

    allowed_map = extract_allowed_options_from_state(state)
    violations: list[dict[str, Any]] = []
    for param_name, param_val in params.items():
        pkey = param_name.strip().lower()
        allowed_list = allowed_map.get(pkey)
        if not allowed_list:
            continue
        allowed_lower = {opt.strip().lower() for opt in allowed_list}
        if param_val.strip().lower() not in allowed_lower:
            violations.append(
                {
                    "type": "out_of_state_option",
                    "param": param_name,
                    "value": param_val,
                    "allowed": list(allowed_list),
                }
            )

    rewritten_text: str | None = None
    if auto_rewrite and violations:
        v = violations[0]
        rewritten_text = (
            f"<tool_call>\n"
            f"<function={clarification_fn}>\n"
            f"<parameter=missing>{v['param']}</parameter>\n"
            f"<parameter=question>I could not find '{v['value']}' for '{v['param']}' in the current state. "
            f"Available options: {', '.join(v['allowed'])}.</parameter>\n"
            f"</function>\n"
            f"</tool_call>"
        )

    return {
        "valid": len(violations) == 0,
        "function": fn_name,
        "params": params,
        "violations": violations,
        "rewritten_text": rewritten_text,
    }


__all__ = [
    "extract_allowed_options_from_state",
    "format_openai_tool_calls_as_xml",
    "parse_xml_tool_call",
    "split_state_and_intent",
    "validate_tool_call_against_state",
]
