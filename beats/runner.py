"""BEATS Runner — Orchestrates corpora resolution, backend execution, v4.1 calibration, diffs, CI gates & reports."""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import time
from pathlib import Path
from typing import Any

from . import BEATS_VERSION
from .backends import CodiNativeBackend, HttpOpenAIBackend, load_jsonl_rows
from .calibration import (
    LEAN_FEATURES_LIST,
    PATHOLOGY_ORDER,
    TARGET_LABELS,
    _f,
    _sanitize_json,
    fit_all_models,
    tp_emit,
    tp_progress,
)
from .charts import render_beats_report
from .compare import compare_summaries, evaluate_ci_gates
from .corpora import resolve_corpus
from .grader import compute_beats_health_score
from .sleep_export import export_sleep_bundle


def run_beats(args: argparse.Namespace) -> int:
    """Execute a complete BEATS run and return exit code (0 = PASS, 2 = CI gate FAIL)."""
    t0 = time.perf_counter()
    backend = str(getattr(args, "backend", "http") or "http").strip().lower()
    if getattr(args, "from_jsonl", "") or getattr(args, "http_url", "") or backend in ("cpu", "http"):
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tp_emit("pasos=load_model,run_beats,fit_models,render_report")

    executed_cases: list[dict[str, Any]] = []
    if getattr(args, "from_jsonl", ""):
        src_jsonl = Path(args.from_jsonl)
        tp_emit('fase=load_model tope=60 detalle="Mode --from-jsonl: skipping runtime load"')
        tp_progress(1, 1, "componentes", "Runtime skipped (--from-jsonl)")
        tp_emit('fase=run_beats tope=120 detalle="Loading BEATS telemetry JSONL"')
        rows = load_jsonl_rows(src_jsonl, max_cases=int(getattr(args, "max_cases", 0) or 0))
        tp_progress(len(rows), max(1, len(rows)), "casos", f"Loaded {len(rows)} episodes")
        run_meta: dict[str, Any] = {
            "source": f"from_jsonl:{src_jsonl.name}",
            "backend": "from_jsonl",
            "profile": str(getattr(args, "profile", "full")),
            "model": str(getattr(args, "model_label", "") or getattr(args, "http_model", "") or "replay"),
            "threads": int(getattr(args, "threads", 16) or 16),
            "jsonl_path": str(src_jsonl),
        }
    else:
        corpus_spec = getattr(args, "benchmark", "") or getattr(args, "corpus", "model:qwen3.5-4b")
        meta, cases = resolve_corpus(
            corpus_spec,
            profile=str(getattr(args, "profile", "full")),
            max_cases=int(getattr(args, "max_cases", 0) or 0),
            corpora_dir=getattr(args, "corpora_dir", None) or None,
        )
        if not cases:
            raise RuntimeError(f"No BEATS cases found for corpus={corpus_spec!r}, profile={args.profile!r}")
        executed_cases = list(cases)

        if getattr(args, "http_url", "") or backend == "http":
            http_url = str(getattr(args, "http_url", "") or "").strip()
            if not http_url:
                raise ValueError("--http-url is required when --backend http (or pass --from-jsonl for offline replay)")
            tools_schema = None
            if getattr(args, "send_tools", False) and meta.get("tools_schema"):
                ts_path = Path(str(meta["tools_schema"]))
                if ts_path.is_file():
                    tools_schema = json.loads(ts_path.read_text(encoding="utf-8"))
            client = HttpOpenAIBackend(
                http_url=http_url,
                model=str(getattr(args, "http_model", "auto") or "auto"),
                api_key=str(getattr(args, "api_key", "") or ""),
                request_logprobs=bool(getattr(args, "http_logprobs", False)),
                timeout_sec=float(getattr(args, "http_timeout", 120.0) or 120.0),
                tools_schema=tools_schema,
                subspace_cal_path=str(getattr(args, "vllm_subspace_cal", "") or ""),
                vllm_trace_jsonl=str(getattr(args, "vllm_trace_jsonl", "") or ""),
            )
            rows, run_meta = client.run_cases(cases, out_dir=out_dir, profile=str(args.profile))
            run_meta["corpus"] = str(corpus_spec)
            run_meta["resolved_layers"] = meta.get("resolved_layers") or []
        else:
            if not getattr(args, "model", "") or not getattr(args, "tokenizer", ""):
                raise ValueError("--model and --tokenizer are required for CODI native --backend cpu|cuda")
            native = CodiNativeBackend(
                backend=backend,
                model=str(args.model),
                tokenizer=str(args.tokenizer),
                toolpacks_dir=str(getattr(args, "toolpacks_dir", "") or ""),
                router=str(getattr(args, "router", "") or ""),
                epistemic_cal=str(getattr(args, "epistemic_cal", "") or ""),
                lib=str(getattr(args, "lib", "build-cpu/libcodi_cpu.so")),
                threads=int(getattr(args, "threads", 16) or 16),
                device=int(getattr(args, "device", 0) or 0),
                live_early_stop=bool(getattr(args, "live_early_stop", False)),
                codi_repo=str(getattr(args, "codi_repo", "") or ""),
            )
            rows, run_meta = native.run_cases(cases, out_dir=out_dir, profile=str(args.profile))
            run_meta["corpus"] = str(corpus_spec)
            run_meta["resolved_layers"] = meta.get("resolved_layers") or []

    orig_cal = getattr(args, "epistemic_cal", "")
    orig_cal_path = Path(orig_cal) if orig_cal else None
    fit_res = fit_all_models(rows, orig_cal_path, out_dir)
    beats_npz = out_dir / "epistemic_cal_beats_v4.npz"

    winner = fit_res["winner"]
    win_metrics = fit_res["models"][winner]["loocv_metrics"]
    beats_health = compute_beats_health_score(rows, win_metrics)

    category_summary: dict[str, dict[str, Any]] = {}
    for cat in sorted({str(r.get("category") or "general") for r in rows}):
        c_rows = [r for r in rows if r.get("category") == cat]
        con_c = [r for r in c_rows if not r.get("unconstrained")] or c_rows
        pass_c = sum(1 for r in con_c if bool(r.get("passed_behavior_check", False)))
        category_summary[cat] = {
            "runs": len(c_rows),
            "constrained_runs": len(con_c),
            "passed": pass_c,
            "pass_rate": round(pass_c / float(max(1, len(con_c))), 4),
            "pathologies": {p: sum(1 for r in c_rows if r.get("observed_pathology") == p) for p in PATHOLOGY_ORDER},
        }

    loocv_summary = {
        mname: {k: v for k, v in mdata["loocv_metrics"].items() if k not in ("roc_fpr", "roc_tpr")}
        for mname, mdata in fit_res["models"].items()
    }
    pathology_counts = {p: sum(1 for r in rows if r["observed_pathology"] == p) for p in PATHOLOGY_ORDER}

    prelim_summary: dict[str, Any] = {
        "suite": "BEATS",
        "full_name": "Behavioral & Epistemic Analysis Test Suite",
        "version": BEATS_VERSION,
        "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "run_meta": run_meta,
        "n_runs": len(rows),
        "n_constrained": sum(1 for r in rows if not r.get("unconstrained")),
        "n_unconstrained": sum(1 for r in rows if r.get("unconstrained")),
        "beats_health": beats_health,
        "pathology_counts": pathology_counts,
        "category_summary": category_summary,
        "winner_model": winner,
        "max_feature_collinearity": fit_res.get("max_feat_collinearity"),
        "route_stats": fit_res.get("route_stats"),
        "weakness_audit": fit_res.get("weakness_audit"),
        "loocv_comparison": loocv_summary,
        "equations": {mname: mdata["equation"] for mname, mdata in fit_res["models"].items()},
    }

    diff_payload: dict[str, Any] | None = None
    compare_path = getattr(args, "compare", "")
    if compare_path:
        base_p = Path(compare_path)
        if base_p.is_file():
            base_summary = json.loads(base_p.read_text(encoding="utf-8"))
            diff_payload = compare_summaries(prelim_summary, base_summary, current_rows=rows)
            (out_dir / "beats_diff.json").write_text(
                json.dumps(_sanitize_json(diff_payload), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

    ci_gates = evaluate_ci_gates(
        prelim_summary,
        diff_payload,
        min_auroc=getattr(args, "gate_min_auroc", None),
        max_brier=getattr(args, "gate_max_brier", None),
        min_pass_rate=getattr(args, "gate_min_pass_rate", None),
        max_regressions=getattr(args, "gate_max_regressions", None),
    )

    tp_emit('fase=render_report tope=180 detalle="Rendering 5 vector SVGs and beats_dashboard.html"')
    chart_paths = render_beats_report(
        rows,
        fit_res,
        run_meta,
        beats_health,
        out_dir,
        diff=diff_payload,
        ci_gates=ci_gates,
        tp_progress_cb=tp_progress,
    )

    model_path = out_dir / "beats_model.json"
    model_path.write_text(
        json.dumps(
            _sanitize_json(
                {
                    "suite": "BEATS",
                    "version": BEATS_VERSION,
                    "generated_at": prelim_summary["generated_at"],
                    "winner": winner,
                    "n_runs": len(rows),
                    "lean_features": LEAN_FEATURES_LIST,
                    "max_feature_collinearity": fit_res.get("max_feat_collinearity"),
                    "route_stats": fit_res.get("route_stats"),
                    "weakness_audit": fit_res.get("weakness_audit"),
                    "targets": TARGET_LABELS,
                    "models": fit_res["models"],
                    "v4_calibration": fit_res["v4_cal_info"],
                }
            ),
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    prelim_summary["ci_gates"] = ci_gates
    if diff_payload is not None:
        prelim_summary["regression_diff"] = diff_payload
    artifacts: dict[str, str] = {
        "beats_model": str(model_path),
        "epistemic_cal_beats_v4": str(beats_npz),
        **{k: str(v) for k, v in chart_paths.items()},
    }
    export_sleep_dir = str(getattr(args, "export_sleep", "") or "").strip()
    if export_sleep_dir:
        cases_by_id: dict[str, dict[str, Any]] = {
            str(c["id"]): c for c in executed_cases if isinstance(c, dict) and c.get("id")
        }
        if not cases_by_id:
            corpus_spec_hint = getattr(args, "benchmark", "") or getattr(args, "corpus", "")
            if corpus_spec_hint:
                try:
                    _, hinted_cases = resolve_corpus(
                        corpus_spec_hint,
                        profile="all",
                        corpora_dir=getattr(args, "corpora_dir", None) or None,
                    )
                    cases_by_id = {
                        str(c["id"]): c for c in hinted_cases if isinstance(c, dict) and c.get("id")
                    }
                except Exception:
                    cases_by_id = {}
        sleep_manifest = export_sleep_bundle(
            rows,
            Path(export_sleep_dir),
            cases_by_id=cases_by_id,
            weakness_audit=fit_res.get("weakness_audit"),
            include_healthy_l1=bool(getattr(args, "sleep_include_l1", False)),
        )
        prelim_summary["sleep_export"] = sleep_manifest
        artifacts["sleep_export_manifest"] = str(sleep_manifest["files"]["manifest"])
    prelim_summary["artifacts"] = artifacts
    summary_path = out_dir / "beats_summary.json"
    summary_path.write_text(
        json.dumps(_sanitize_json(prelim_summary), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    win_au = _f(win_metrics.get("auroc"), 0.0)
    gate_tag = "" if ci_gates["num_checks"] == 0 else (" | CI=PASS" if ci_gates["passed"] else " | CI=FAIL")
    tp_emit(
        f'resultado="ok BEATS {len(rows)} runs | Health={beats_health["score"]:.1f}/100 ({beats_health["grade"]}) '
        f'| {winner} AUROC={win_au:.3f}{gate_tag}"'
    )
    return 0 if ci_gates["passed"] else 2


__all__ = ["run_beats"]
