"""BEATS CLI — `beats run | compare | corpora | list-cases | inspect-cal | export-sleep`."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import BEATS_FULL_NAME, BEATS_NAME, BEATS_VERSION
from .backends import load_jsonl_rows
from .calibration import _sanitize_json, load_calibration_npz
from .compare import compare_summaries, evaluate_ci_gates
from .corpora import list_corpora, resolve_corpus, validate_corpus_tree
from .runner import run_beats
from .sleep_export import export_sleep_bundle


def _should_disable_cuda(argv: list[str] | None) -> bool:
    args_list = list(sys.argv[1:] if argv is None else argv)
    for i, tok in enumerate(args_list):
        if tok == "--backend" and i + 1 < len(args_list):
            return args_list[i + 1].strip().lower() != "cuda"
        if tok.startswith("--backend="):
            return tok.split("=", 1)[1].strip().lower() != "cuda"
    return True


def build_cli_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="beats",
        description=f"{BEATS_NAME} v{BEATS_VERSION} — {BEATS_FULL_NAME}.",
    )
    ap.add_argument("--version", action="version", version=f"{BEATS_NAME} {BEATS_VERSION}")
    sub = ap.add_subparsers(dest="command")

    # 1. `beats run`
    p_run = sub.add_parser("run", help="Run BEATS diagnostics, auto-calibrate v4.1, and render SVG/HTML report.")
    p_run.add_argument("--corpus", default="model:qwen3.5-4b", help="Corpus spec: default | domain:<name> | model:<name> | path.json")
    p_run.add_argument("--corpora-dir", default="", help="Optional custom root path for layered disk corpora.")
    p_run.add_argument("--benchmark", default="", help="Direct benchmark JSON path (overrides --corpus).")
    p_run.add_argument("--profile", default="full", choices=["quick", "full", "stress", "all"])
    p_run.add_argument("--backend", default="http", choices=["http", "cpu", "cuda"])
    # HTTP OpenAI-compatible options
    p_run.add_argument("--http-url", default="", help="OpenAI-compatible base URL (e.g. http://127.0.0.1:8000)")
    p_run.add_argument("--http-model", default="auto", help="Model ID for /v1/chat/completions (default: auto via /v1/models)")
    p_run.add_argument("--api-key", default="", help="Optional Bearer / X-API-Key header.")
    p_run.add_argument("--http-logprobs", action="store_true", help="Request logprobs=True to compute Shannon entropy on standard vLLM/OpenAI servers.")
    p_run.add_argument("--send-tools", action="store_true", help="Send domain tools_schema.json in OpenAI `tools` field.")
    p_run.add_argument("--http-timeout", type=float, default=120.0)
    p_run.add_argument("--vllm-subspace-cal", default="", help="Optional CODI or vLLM-IdiotSavant .npz archive to project hidden states over HTTP.")
    p_run.add_argument("--vllm-trace-jsonl", default="", help="Optional VLLM_Q4_EPIST_TRACE JSONL sidecar to merge with HTTP runs.")
    # Optional native CODI backend options
    p_run.add_argument("--codi-repo", default="", help="Path to local codi-engine repo (when using --backend cpu|cuda).")
    p_run.add_argument("--model", default="", help="CODI .bacodi model path (native backend).")
    p_run.add_argument("--tokenizer", default="", help="Tokenizer directory (native backend).")
    p_run.add_argument("--toolpacks-dir", default="", help="Toolpacks directory (native backend).")
    p_run.add_argument("--router", default="", help="Router file or directory (native backend).")
    p_run.add_argument("--epistemic-cal", default="", help="Optional base epistemic_cal.npz to clone & enrich with v4.1.")
    p_run.add_argument("--lib", default="build-cpu/libcodi_cpu.so")
    p_run.add_argument("--threads", type=int, default=16)
    p_run.add_argument("--device", type=int, default=0)
    p_run.add_argument("--live-early-stop", action="store_true")
    # Offline replay & regression CI gates
    p_run.add_argument("--from-jsonl", default="", help="Replay existing beats_telemetry.jsonl without calling any LLM.")
    p_run.add_argument("--model-label", default="", help="Display label for --from-jsonl runs.")
    p_run.add_argument("--compare", default="", help="Baseline beats_summary.json for regression diff.")
    p_run.add_argument("--max-cases", type=int, default=0)
    p_run.add_argument("--out-dir", default="reports/beats")
    p_run.add_argument("--export-sleep", default="", help="Optional output dir for CODI SleepStore bundle (episodes.jsonl + verified_buffer.jsonl).")
    p_run.add_argument("--sleep-include-l1", action="store_true", help="Include healthy L1 rows in --export-sleep bundle.")
    p_run.add_argument("--gate-min-auroc", type=float, default=None)
    p_run.add_argument("--gate-max-brier", type=float, default=None)
    p_run.add_argument("--gate-min-pass-rate", type=float, default=None)
    p_run.add_argument("--gate-max-regressions", type=int, default=None)

    # 2. `beats compare`
    p_cmp = sub.add_parser("compare", help="Compare two BEATS summary JSON files and evaluate CI gates.")
    p_cmp.add_argument("current", help="Path to current beats_summary.json")
    p_cmp.add_argument("baseline", help="Path to baseline beats_summary.json")
    p_cmp.add_argument("--out", default="", help="Optional output path for diff JSON")
    p_cmp.add_argument("--gate-min-auroc", type=float, default=None)
    p_cmp.add_argument("--gate-max-brier", type=float, default=None)
    p_cmp.add_argument("--gate-min-pass-rate", type=float, default=None)
    p_cmp.add_argument("--gate-max-regressions", type=int, default=None)

    # 3. `beats corpora`
    p_corp = sub.add_parser("corpora", help="List, inspect, or validate layered disk corpora.")
    p_corp.add_argument("--corpora-dir", default="", help="Optional custom corpora root directory.")
    corp_sub = p_corp.add_subparsers(dest="corpora_cmd")
    corp_sub.add_parser("list", help="List all available default, domain, and model corpora.")
    p_show = corp_sub.add_parser("show", help="Show resolved details and category counts for a corpus spec.")
    p_show.add_argument("spec", help="Corpus spec: default | domain:<name> | model:<name>")
    p_show.add_argument("--profile", default="full", choices=["quick", "full", "stress", "all"])
    corp_sub.add_parser("validate", help="Validate JSON schema, manifests, unique IDs, and overrides across corpora/.")

    # 4. `beats list-cases`
    p_ls = sub.add_parser("list-cases", help="List diagnostic cases for a corpus spec and profile.")
    p_ls.add_argument("--corpus", default="model:qwen3.5-4b")
    p_ls.add_argument("--corpora-dir", default="")
    p_ls.add_argument("--profile", default="full", choices=["quick", "full", "stress", "all"])
    p_ls.add_argument("--verbose", "-v", action="store_true", help="Print every case ID and category.")

    # 5. `beats inspect-cal`
    p_cal = sub.add_parser("inspect-cal", help="Inspect a calibrated v4.1 .npz artifact (heads, Gini^2, tau, audit).")
    p_cal.add_argument("path", help="Path to epistemic_cal_beats_v4.npz")
    p_cal.add_argument("--json", action="store_true", help="Print raw JSON metadata.")

    # 6. `beats export-sleep`
    p_slp = sub.add_parser("export-sleep", help="Export BEATS telemetry JSONL to a CODI SleepStore bundle.")
    p_slp.add_argument("telemetry_jsonl", help="Path to beats_telemetry.jsonl")
    p_slp.add_argument("--out-dir", required=True, help="Destination directory for episodes.jsonl, verified_buffer.jsonl, and manifest.")
    p_slp.add_argument("--corpus", default="", help="Optional corpus spec (e.g. model:qwen3.5-4b) for ground-truth expected tool/knowledge metadata.")
    p_slp.add_argument("--corpora-dir", default="", help="Optional custom root path for layered disk corpora.")
    p_slp.add_argument("--summary", default="", help="Optional beats_summary.json to load weakness_audit (router gravity wells).")
    p_slp.add_argument("--include-healthy-l1", action="store_true", help="Include healthy L1 episodes in exported bundle.")
    p_slp.add_argument("--include-unconstrained", action="store_true", help="Include unconstrained loop probes in exported bundle.")

    return ap


def main(argv: list[str] | None = None) -> int:
    if _should_disable_cuda(argv):
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    ap = build_cli_parser()
    args = ap.parse_args(argv)

    if args.command == "run":
        return run_beats(args)

    if args.command == "compare":
        cur = json.loads(Path(args.current).read_text(encoding="utf-8"))
        base = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        diff = compare_summaries(cur, base)
        gates = evaluate_ci_gates(
            cur,
            diff,
            min_auroc=args.gate_min_auroc,
            max_brier=args.gate_max_brier,
            min_pass_rate=args.gate_min_pass_rate,
            max_regressions=args.gate_max_regressions,
        )
        payload = {"diff": diff, "ci_gates": gates}
        txt = json.dumps(_sanitize_json(payload), indent=2, ensure_ascii=False)
        if args.out:
            Path(args.out).write_text(txt, encoding="utf-8")
        print(txt)
        return 0 if gates["passed"] else 2

    if args.command == "corpora":
        cdir = args.corpora_dir or None
        if args.corpora_cmd == "list" or not args.corpora_cmd:
            listing = list_corpora(cdir)
            print(f"{BEATS_NAME} v{BEATS_VERSION} — Layered Disk Corpora")
            for group in ("default", "domains", "models"):
                items = listing.get(group) or []
                print(f"\n[{group}] ({len(items)})")
                for it in items:
                    ext = f" extends={it['extends']}" if it["extends"] else ""
                    base_tag = " [baseline]" if it["has_reference_baseline"] else ""
                    print(
                        f"  {it['spec']:28s} | {it['total_cases']:2d} cases (quick={it['quick_cases']:2d}, "
                        f"uncon={it['unconstrained_probes']}) | {len(it['categories'])} cats{ext}{base_tag}"
                    )
                    if it["description"]:
                        print(f"    {it['description']}")
            return 0
        if args.corpora_cmd == "show":
            meta, cases = resolve_corpus(args.spec, profile=args.profile, corpora_dir=cdir)
            by_cat: dict[str, int] = {}
            for c in cases:
                cat = str(c.get("category") or "general")
                by_cat[cat] = by_cat.get(cat, 0) + 1
            print(f"Corpus: {args.spec} | profile={args.profile} | cases={len(cases)}")
            print(f"Layers: {' -> '.join(meta.get('resolved_layers') or [])}")
            for k, v in sorted(by_cat.items()):
                print(f"  {k:28s}: {v:2d}")
            return 0
        if args.corpora_cmd == "validate":
            report = validate_corpus_tree(cdir)
            print(json.dumps(report, indent=2, ensure_ascii=False))
            return 0 if report["valid"] else 1

    if args.command == "list-cases":
        meta, cases = resolve_corpus(args.corpus, profile=args.profile, corpora_dir=args.corpora_dir or None)
        by_cat: dict[str, int] = {}
        for c in cases:
            cat = str(c.get("category") or "general")
            by_cat[cat] = by_cat.get(cat, 0) + 1
        print(
            f"{BEATS_NAME} v{BEATS_VERSION} | corpus={args.corpus} | profile={args.profile} | "
            f"cases={len(cases)} | layers={' -> '.join(meta.get('resolved_layers') or [])}"
        )
        for k, v in sorted(by_cat.items()):
            print(f"  {k:28s}: {v:2d}")
        if args.verbose:
            print("")
            for c in cases:
                u = " [UNCON]" if c.get("test_unconstrained_loop") else ""
                print(f"  {c['id']:38s}  {c['category']:25s}  max_tok={c.get('max_tokens', 128)}{u}")
        return 0

    if args.command == "inspect-cal":
        info = load_calibration_npz(args.path)
        if args.json:
            print(json.dumps(_sanitize_json(info), indent=2, ensure_ascii=False))
            return 0
        bm = info["behavioral_model"]
        print(f"Calibration: {info['path']} (npz v{info['version']}, behavioral v{bm.get('version', '?')})")
        print(f"  Features ({len(bm.get('feature_names') or [])}): {', '.join(bm.get('feature_names') or [])}")
        print(f"  tau_behavior={info['tau_behavior']:.4f} | tau_pathology={info['tau_pathology']:.4f}")
        fusion = bm.get("fusion") or {}
        if fusion:
            print(f"  Fusion ({fusion.get('mode')}): AUROC={fusion.get('auroc_loocv')} | Brier={fusion.get('brier_loocv')}")
            print(f"  Formula: {fusion.get('formula')}")
        for hname, hcfg in (bm.get("heads") or {}).items():
            print(
                f"  Head[{hname:13s}]: AUROC={hcfg.get('auroc_loocv')} | Brier={hcfg.get('brier_loocv')} | "
                f"Gini^2={hcfg.get('gini2')} | l2={hcfg.get('best_l2')} | tau={hcfg.get('tau_conformal')}"
            )
        return 0

    if args.command == "export-sleep":
        rows = load_jsonl_rows(args.telemetry_jsonl)
        cases_by_id: dict[str, dict[str, object]] = {}
        if args.corpus:
            _, corpus_cases = resolve_corpus(
                args.corpus,
                profile="all",
                corpora_dir=args.corpora_dir or None,
            )
            cases_by_id = {str(c["id"]): c for c in corpus_cases if isinstance(c, dict) and c.get("id")}
        weakness_audit = None
        if args.summary:
            summary_obj = json.loads(Path(args.summary).read_text(encoding="utf-8"))
            if isinstance(summary_obj, dict):
                weakness_audit = summary_obj.get("weakness_audit")
        manifest = export_sleep_bundle(
            rows,
            Path(args.out_dir),
            cases_by_id=cases_by_id,
            weakness_audit=weakness_audit,
            include_healthy_l1=bool(args.include_healthy_l1),
            include_unconstrained=bool(args.include_unconstrained),
        )
        print(json.dumps(_sanitize_json(manifest), indent=2, ensure_ascii=False))
        return 0

    ap.print_help()
    return 0


__all__ = ["build_cli_parser", "main"]
