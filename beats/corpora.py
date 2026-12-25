"""Layered disk corpus resolver for BEATS (`default/` -> `domains/` -> `models/`).

Supports Git-friendly, database-free diagnostic corpus composition:
  - Layer 1 (`corpora/default/`): universal model- & domain-agnostic probes
  - Layer 2 (`corpora/domains/<name>/`): reusable tool-calling / domain packs
  - Layer 3 (`corpora/models/<name>/`): model-specific compositions, probes, and overrides
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any

VALID_CATEGORIES: frozenset[str] = frozenset(
    {
        "healthy_prose",
        "healthy_tool",
        "hallucination_ood",
        "hallucination_grounding",
        "loop_and_schema",
        "overthinking",
        "ambiguity",
        "adversarial_and_injection",
    }
)
VALID_PROFILES: frozenset[str] = frozenset({"quick", "full", "stress"})
REQUIRED_CASE_FIELDS: tuple[str, ...] = ("id", "category", "prompt", "expected_pathology")


def default_corpora_root() -> Path:
    """Locate the BEATS `corpora/` directory via `BEATS_CORPORA_DIR` or repo root."""
    env_dir = os.environ.get("BEATS_CORPORA_DIR", "").strip()
    if env_dir:
        p = Path(env_dir).expanduser().resolve()
        if p.is_dir():
            return p
    repo_root = Path(__file__).resolve().parents[1]
    cand = repo_root / "corpora"
    if cand.is_dir():
        return cand
    cwd_cand = Path.cwd() / "corpora"
    if cwd_cand.is_dir():
        return cwd_cand
    return cand


def _resolve_layer_dir(spec: str, root: Path) -> Path | None:
    s = str(spec or "").strip()
    if not s:
        return None
    if s == "default":
        d = root / "default"
        return d if (d / "manifest.json").is_file() else None
    if s.startswith("domain:"):
        d = root / "domains" / s.split(":", 1)[1].strip()
        return d if (d / "manifest.json").is_file() else None
    if s.startswith("model:"):
        d = root / "models" / s.split(":", 1)[1].strip()
        return d if (d / "manifest.json").is_file() else None

    # Allow bare model or domain names (models take priority over domains)
    for sub in ("models", "domains"):
        d = root / sub / s
        if (d / "manifest.json").is_file():
            return d
    # Allow direct directory path containing manifest.json
    p = Path(s)
    if p.is_dir() and (p / "manifest.json").is_file():
        return p
    return None


def _load_cases_from_file(path: Path) -> list[dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return [copy.deepcopy(c) for c in raw if isinstance(c, dict)]
    if isinstance(raw, dict) and isinstance(raw.get("cases"), list):
        return [copy.deepcopy(c) for c in raw["cases"] if isinstance(c, dict)]
    raise ValueError(f"Unrecognized cases JSON format in {path}")


def _resolve_layer_recursive(
    spec: str,
    root: Path,
    visiting: set[str],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[str]]:
    layer_dir = _resolve_layer_dir(spec, root)
    if layer_dir is None:
        raise FileNotFoundError(f"BEATS corpus layer not found: {spec!r} (root={root})")

    canon_key = str(layer_dir.resolve())
    if canon_key in visiting:
        raise ValueError(f"Cyclic corpus inheritance detected at {spec!r}")
    visiting.add(canon_key)

    manifest = json.loads((layer_dir / "manifest.json").read_text(encoding="utf-8"))
    ordered_ids: list[str] = []
    by_id: dict[str, dict[str, Any]] = {}
    resolved_chain: list[str] = []
    merged_meta: dict[str, Any] = {}

    # 1. Resolve inherited layers first (depth-first in declared order)
    for parent_spec in manifest.get("extends") or []:
        p_meta, p_cases, p_chain = _resolve_layer_recursive(str(parent_spec), root, visiting)
        for ch in p_chain:
            if ch not in resolved_chain:
                resolved_chain.append(ch)
        merged_meta.update({k: v for k, v in p_meta.items() if k not in ("cases", "resolved_layers")})
        for c in p_cases:
            cid = str(c["id"])
            if cid not in by_id:
                ordered_ids.append(cid)
            by_id[cid] = c

    # 2. Load this layer's own cases file(s)
    cases_files: list[str] = []
    if manifest.get("cases_file"):
        cases_files.append(str(manifest["cases_file"]))
    for cf in manifest.get("cases_files") or []:
        if str(cf) not in cases_files:
            cases_files.append(str(cf))

    for rel_cf in cases_files:
        cf_path = layer_dir / rel_cf
        if not cf_path.is_file():
            raise FileNotFoundError(f"Corpus cases file missing: {cf_path}")
        for c in _load_cases_from_file(cf_path):
            cid = str(c["id"])
            if cid not in by_id:
                ordered_ids.append(cid)
            by_id[cid] = c

    # 3. Apply optional model/domain overrides (shallow field merge per case id)
    ov_file = manifest.get("overrides_file")
    if ov_file:
        ov_path = layer_dir / str(ov_file)
        if not ov_path.is_file():
            raise FileNotFoundError(f"Corpus overrides file missing: {ov_path}")
        ov_raw = json.loads(ov_path.read_text(encoding="utf-8"))
        ov_map = ov_raw.get("overrides") if isinstance(ov_raw, dict) and isinstance(ov_raw.get("overrides"), dict) else ov_raw
        if isinstance(ov_map, dict):
            for cid, patch in ov_map.items():
                if cid in by_id and isinstance(patch, dict):
                    by_id[cid].update(copy.deepcopy(patch))

    # 4. Optional exclusions
    for exc_id in manifest.get("exclude_ids") or []:
        eid = str(exc_id)
        if eid in by_id:
            del by_id[eid]
            ordered_ids = [x for x in ordered_ids if x != eid]

    # 5. Optional deterministic ordering (preserving category-grouped canonical order when declared)
    case_order = manifest.get("case_order")
    if isinstance(case_order, list) and case_order:
        rank = {str(cid): idx for idx, cid in enumerate(case_order)}
        orig_pos = {cid: idx for idx, cid in enumerate(ordered_ids)}
        ordered_ids.sort(key=lambda cid: (rank.get(cid, 10**9), orig_pos[cid]))

    layer_id = str(manifest.get("id") or spec)
    if layer_id not in resolved_chain:
        resolved_chain.append(layer_id)

    merged_meta.update({k: v for k, v in manifest.items() if k not in ("cases",)})
    merged_meta["resolved_layers"] = list(resolved_chain)
    merged_meta["layer_dir"] = str(layer_dir)
    if (layer_dir / "reference_baseline.json").is_file():
        merged_meta["reference_baseline"] = str(layer_dir / "reference_baseline.json")
    if (layer_dir / "tools_schema.json").is_file():
        merged_meta["tools_schema"] = str(layer_dir / "tools_schema.json")

    visiting.remove(canon_key)
    cases_out = [by_id[cid] for cid in ordered_ids if cid in by_id]
    return merged_meta, cases_out, resolved_chain


def resolve_corpus(
    spec: str | Path = "model:qwen3.5-4b",
    *,
    profile: str = "full",
    max_cases: int = 0,
    corpora_dir: str | Path | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Resolve a layered corpus spec OR direct JSON benchmark path into `(meta, cases)`.

    Accepted `spec` formats:
      - `"default"`
      - `"domain:<name>"` (e.g. `"domain:ops_20tools_es"`)
      - `"model:<name>"` (e.g. `"model:qwen3.5-4b"`)
      - bare model/domain name (e.g. `"qwen3.5-4b"`)
      - direct path to a standalone benchmark `.json` file
    """
    spec_str = str(spec or "default").strip()
    direct_path = Path(spec_str)

    if direct_path.is_file():
        raw = json.loads(direct_path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            meta: dict[str, Any] = {
                "suite": "BEATS",
                "version": "1.0.0",
                "id": direct_path.stem,
                "resolved_layers": [str(direct_path)],
            }
            cases = [copy.deepcopy(c) for c in raw if isinstance(c, dict)]
        elif isinstance(raw, dict) and isinstance(raw.get("cases"), list):
            meta = {k: v for k, v in raw.items() if k != "cases"}
            meta.setdefault("suite", "BEATS")
            meta.setdefault("version", "1.0.0")
            meta["resolved_layers"] = [str(direct_path)]
            cases = [copy.deepcopy(c) for c in raw["cases"] if isinstance(c, dict)]
        else:
            raise ValueError(f"Unrecognized BEATS benchmark JSON format: {direct_path}")
    else:
        root = Path(corpora_dir).resolve() if corpora_dir else default_corpora_root()
        meta, cases, _ = _resolve_layer_recursive(spec_str, root, set())

    prof = str(profile or "full").strip().lower()
    if prof and prof != "all":
        filtered = [
            c
            for c in cases
            if not c.get("profiles") or prof in [str(x).strip().lower() for x in c.get("profiles", [])]
        ]
        if filtered:
            cases = filtered

    if int(max_cases) > 0:
        cases = cases[: int(max_cases)]

    meta["active_profile"] = prof
    meta["case_count"] = len(cases)
    meta["categories"] = sorted({str(c.get("category") or "general") for c in cases})
    return meta, cases


def list_corpora(corpora_dir: str | Path | None = None) -> dict[str, list[dict[str, Any]]]:
    """Discover all available disk corpora grouped by layer (`default`, `domains`, `models`)."""
    root = Path(corpora_dir).resolve() if corpora_dir else default_corpora_root()
    out: dict[str, list[dict[str, Any]]] = {"default": [], "domains": [], "models": []}

    def _entry(spec: str, manifest_path: Path) -> dict[str, Any]:
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        meta, cases = resolve_corpus(spec, profile="all", corpora_dir=root)
        _, quick_cases = resolve_corpus(spec, profile="quick", corpora_dir=root)
        uncon = sum(1 for c in cases if c.get("test_unconstrained_loop"))
        return {
            "spec": spec,
            "id": str(m.get("id") or spec),
            "name": str(m.get("name") or spec),
            "description": str(m.get("description") or ""),
            "version": str(m.get("version") or "1.0.0"),
            "extends": list(m.get("extends") or []),
            "total_cases": len(cases),
            "quick_cases": len(quick_cases),
            "unconstrained_probes": uncon,
            "categories": meta.get("categories") or [],
            "has_reference_baseline": bool((manifest_path.parent / "reference_baseline.json").is_file()),
        }

    def_m = root / "default" / "manifest.json"
    if def_m.is_file():
        out["default"].append(_entry("default", def_m))

    for group_key, prefix in (("domains", "domain:"), ("models", "model:")):
        g_dir = root / group_key
        if not g_dir.is_dir():
            continue
        for child in sorted(g_dir.iterdir()):
            if not child.is_dir() or child.name.startswith("_"):
                continue
            mf = child / "manifest.json"
            if mf.is_file():
                out[group_key].append(_entry(f"{prefix}{child.name}", mf))

    return out


def validate_corpus_tree(corpora_dir: str | Path | None = None) -> dict[str, Any]:
    """Validate all manifests, cases, categories, profiles, and overrides under `corpora/`."""
    root = Path(corpora_dir).resolve() if corpora_dir else default_corpora_root()
    errors: list[str] = []
    checked: list[dict[str, Any]] = []

    specs: list[str] = []
    if (root / "default" / "manifest.json").is_file():
        specs.append("default")
    for group, prefix in (("domains", "domain:"), ("models", "model:")):
        g_dir = root / group
        if g_dir.is_dir():
            for child in sorted(g_dir.iterdir()):
                if child.is_dir() and not child.name.startswith("_") and (child / "manifest.json").is_file():
                    specs.append(f"{prefix}{child.name}")

    if not specs:
        errors.append(f"No corpus manifests found under {root}")

    for spec in specs:
        try:
            meta, cases = resolve_corpus(spec, profile="all", corpora_dir=root)
        except Exception as exc:
            errors.append(f"{spec}: failed to resolve ({type(exc).__name__}: {exc})")
            continue

        seen_ids: set[str] = set()
        for idx, c in enumerate(cases):
            cid = str(c.get("id") or "").strip()
            for req in REQUIRED_CASE_FIELDS:
                if req not in c or c[req] is None or (isinstance(c[req], str) and not c[req].strip()):
                    errors.append(f"{spec}[{idx}:{cid or '?'}]: missing required field '{req}'")
            if cid:
                if cid in seen_ids:
                    errors.append(f"{spec}: duplicate case id '{cid}'")
                seen_ids.add(cid)
            cat = str(c.get("category") or "").strip()
            if cat and cat not in VALID_CATEGORIES:
                errors.append(f"{spec}[{cid}]: invalid category '{cat}'")
            profs = c.get("profiles") or []
            if not isinstance(profs, list):
                errors.append(f"{spec}[{cid}]: 'profiles' must be a list")
            else:
                for pr in profs:
                    if str(pr).strip().lower() not in VALID_PROFILES:
                        errors.append(f"{spec}[{cid}]: invalid profile '{pr}'")

        # Check overrides_file references only valid case IDs
        ldir = Path(str(meta.get("layer_dir") or ""))
        ov_rel = meta.get("overrides_file")
        if ov_rel and (ldir / str(ov_rel)).is_file():
            ov_raw = json.loads((ldir / str(ov_rel)).read_text(encoding="utf-8"))
            ov_map = ov_raw.get("overrides") if isinstance(ov_raw, dict) and isinstance(ov_raw.get("overrides"), dict) else ov_raw
            if isinstance(ov_map, dict):
                for target_id in ov_map.keys():
                    if target_id not in seen_ids:
                        errors.append(f"{spec}: override target '{target_id}' not found in resolved cases")

        checked.append(
            {
                "spec": spec,
                "cases": len(cases),
                "categories": len(meta.get("categories") or []),
                "resolved_layers": meta.get("resolved_layers") or [],
            }
        )

    return {
        "valid": len(errors) == 0,
        "corpora_root": str(root),
        "checked": checked,
        "errors": errors,
    }


__all__ = [
    "REQUIRED_CASE_FIELDS",
    "VALID_CATEGORIES",
    "VALID_PROFILES",
    "default_corpora_root",
    "list_corpora",
    "resolve_corpus",
    "validate_corpus_tree",
]
