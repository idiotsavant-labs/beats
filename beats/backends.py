"""Pluggable inference backends for BEATS.

Backends:
  - `HttpOpenAIBackend`: Engine-agnostic HTTP client for OpenAI-compatible servers
    (vLLM, vLLM-IdiotSavant, CODI Server, Ollama, llama.cpp, OpenRouter).
    Supports automatic `/v1/models` discovery, OpenAI `tool_calls` -> XML normalization,
    optional `logprobs=True` Shannon entropy extraction (`h_tok_0`, `h_mean`), and
    optional rich `epistemic_telemetry` / `codi_metrics` passthrough.
  - `CodiNativeBackend`: Optional lazy adapter for `codi-engine` CPU/CUDA runtimes
    (no top-level `codi_runtime` dependency!).
  - `load_jsonl_rows`: Offline `--from-jsonl` telemetry replay.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .calibration import (
    _f,
    _sanitize_json,
    build_telemetry_row,
    normalize_loaded_row,
    tp_emit,
    tp_progress,
)
from .grader import grade_run
from .state import format_openai_tool_calls_as_xml
from .vllm_bridge import (
    VllmSubspaceProjector,
    load_vllm_epist_trace_jsonl,
    normalize_vllm_idiotsavant_telemetry,
)


def _entropy_from_top_logprobs(top_entries: list[dict[str, Any]]) -> float:
    """Compute approximate per-token Shannon entropy (nats) from OpenAI `top_logprobs`."""
    if not top_entries:
        return 0.0
    probs: list[float] = []
    for entry in top_entries:
        lp = entry.get("logprob")
        if lp is None:
            continue
        try:
            p = math.exp(float(lp))
        except OverflowError:
            p = 0.0
        if math.isfinite(p) and p > 1e-12:
            probs.append(p)
    if not probs:
        return 0.0
    total_p = sum(probs)
    tail = max(0.0, 1.0 - total_p)
    norm_p = [p / max(total_p, 1.0) for p in probs]
    h = -sum(p * math.log(max(p, 1e-12)) for p in norm_p)
    if tail > 1e-6:
        h += -tail * math.log(tail)
    return max(0.0, float(h))


def extract_entropy_from_openai_logprobs(choice: dict[str, Any]) -> tuple[float, float]:
    """Return `(h_tok_0, h_mean)` in nats from OpenAI Chat Completions `choice.logprobs`."""
    lp_obj = choice.get("logprobs")
    if not isinstance(lp_obj, dict):
        return 0.0, 0.0
    content = lp_obj.get("content")
    if not isinstance(content, list) or not content:
        return 0.0, 0.0
    entropies: list[float] = []
    for tok_info in content:
        if not isinstance(tok_info, dict):
            continue
        top = tok_info.get("top_logprobs")
        if isinstance(top, list) and top:
            entropies.append(_entropy_from_top_logprobs(top))
        elif tok_info.get("logprob") is not None:
            # Fallback single-token surprisal `-log p`
            try:
                entropies.append(max(0.0, -float(tok_info["logprob"])))
            except (TypeError, ValueError):
                pass
    if not entropies:
        return 0.0, 0.0
    return float(entropies[0]), float(sum(entropies) / len(entropies))


class HttpOpenAIBackend:
    """Engine-agnostic OpenAI-compatible HTTP backend (vLLM, vLLM-IdiotSavant, CODI, Ollama, llama.cpp)."""

    def __init__(
        self,
        http_url: str,
        *,
        model: str = "auto",
        api_key: str = "",
        request_logprobs: bool = False,
        top_logprobs: int = 20,
        timeout_sec: float = 120.0,
        tools_schema: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        subspace_cal_path: str = "",
        vllm_trace_jsonl: str = "",
    ) -> None:
        self.base_url = http_url.rstrip("/")
        self.model = str(model or "auto").strip()
        self.api_key = str(api_key or "").strip()
        self.request_logprobs = bool(request_logprobs)
        self.top_logprobs = max(1, min(20, int(top_logprobs)))
        self.timeout_sec = float(timeout_sec)
        self.tools_schema = tools_schema
        self.temperature = float(temperature)
        self.subspace_cal_path = str(subspace_cal_path or "").strip()
        self.vllm_trace_jsonl = str(vllm_trace_jsonl or "").strip()
        self._projector = (
            VllmSubspaceProjector.load(self.subspace_cal_path)
            if self.subspace_cal_path
            else None
        )
        self._trace_entries = (
            load_vllm_epist_trace_jsonl(self.vllm_trace_jsonl, projector=self._projector)
            if self.vllm_trace_jsonl
            else []
        )

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
            h["X-API-Key"] = self.api_key
        return h

    def _discover_model(self) -> str:
        if self.model and self.model.lower() != "auto":
            return self.model
        try:
            req = urllib.request.Request(
                f"{self.base_url}/v1/models",
                headers=self._headers(),
                method="GET",
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            models = data.get("data") or []
            if isinstance(models, list) and models and isinstance(models[0], dict) and models[0].get("id"):
                return str(models[0]["id"])
        except Exception:
            pass
        return "default"

    def run_cases(
        self,
        cases: list[dict[str, Any]],
        *,
        out_dir: Path,
        profile: str = "full",
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        tp_emit('fase=load_model tope=60 detalle="Connecting to OpenAI-compatible HTTP endpoint"')
        resolved_model = self._discover_model()
        tp_progress(1, 1, "componentes", f"HTTP {self.base_url} (model={resolved_model})")

        tp_emit('fase=run_beats tope=1800 detalle="Running BEATS over HTTP"')
        jsonl_path = out_dir / "beats_telemetry.jsonl"
        rows: list[dict[str, Any]] = []
        total_runs = len(cases)
        headers = self._headers()

        with jsonl_path.open("w", encoding="utf-8") as fh:
            for idx, case in enumerate(cases, 1):
                t0 = time.perf_counter()
                payload: dict[str, Any] = {
                    "model": resolved_model,
                    "messages": [{"role": "user", "content": str(case["prompt"])}],
                    "max_tokens": int(case.get("max_tokens", 128)),
                    "temperature": self.temperature,
                    "stream": False,
                }
                if self.request_logprobs:
                    payload["logprobs"] = True
                    payload["top_logprobs"] = self.top_logprobs
                if self.tools_schema:
                    payload["tools"] = self.tools_schema
                # Pass optional CODI/IdiotSavant extension fields harmlessly
                payload["include_epistemic"] = True
                payload["enable_thinking"] = bool(case.get("enable_thinking", False))

                req = urllib.request.Request(
                    f"{self.base_url}/v1/chat/completions",
                    data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                    headers=headers,
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    data = json.loads(resp.read().decode("utf-8", errors="replace"))
                dt_ms = (time.perf_counter() - t0) * 1000.0

                choice = (data.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                text = str(msg.get("content") or "")
                # Normalize OpenAI native JSON `tool_calls` to canonical XML if content has no `<tool_call>`
                if msg.get("tool_calls") and "<function=" not in text:
                    xml_tc = format_openai_tool_calls_as_xml(msg.get("tool_calls"))
                    text = f"{text}\n{xml_tc}".strip() if text.strip() else xml_tc

                usage = data.get("usage") or {}
                cm = dict(data.get("codi_metrics") or {})
                ep = dict(
                    data.get("epistemic_telemetry")
                    or data.get("idiotsavant_telemetry")
                    or data.get("epist_think")
                    or data.get("epistemic")
                    or cm.get("epistemic_telemetry")
                    or {}
                )
                if ep:
                    norm_ep = normalize_vllm_idiotsavant_telemetry(data, projector=self._projector)
                    for k, v in norm_ep.items():
                        ep.setdefault(k, v)
                if self._trace_entries and (idx - 1) < len(self._trace_entries):
                    for k, v in self._trace_entries[idx - 1].items():
                        ep.setdefault(k, v)

                # Extract approximate entropy from OpenAI logprobs when server didn't report h_tok_0/h_mean
                if self.request_logprobs and ("h_tok_0" not in ep or "h_mean" not in ep):
                    h0_lp, hm_lp = extract_entropy_from_openai_logprobs(choice)
                    ep.setdefault("h_tok_0", h0_lp)
                    ep.setdefault("h_mean", hm_lp)

                comp_toks = int(usage.get("completion_tokens", 0) or 0)
                decode_tps = _f(
                    cm.get("decode_tps"),
                    (comp_toks / max(dt_ms / 1000.0, 1e-4)) if comp_toks > 0 else 0.0,
                )
                res_ns = SimpleNamespace(
                    text=text,
                    prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
                    completion_tokens=comp_toks,
                    finish_reason=str(choice.get("finish_reason") or "stop"),
                    ttft_ms=_f(cm.get("ttft_ms"), dt_ms),
                    total_ms=_f(cm.get("total_ms"), dt_ms),
                    decode_tps=decode_tps,
                    schema_interventions=int(cm.get("schema_interventions", ep.get("schema_interventions", 0)) or 0),
                    schema_interventions_structural=int(
                        cm.get("schema_interventions_structural", ep.get("schema_interventions_structural", 0)) or 0
                    ),
                )
                grade = grade_run(case, text, cm, ep, unconstrained=False)
                row = build_telemetry_row(case, res_ns, cm, ep, grade, unconstrained=False)
                rows.append(row)
                fh.write(json.dumps(_sanitize_json(row), ensure_ascii=False) + "\n")
                fh.flush()
                tp_progress(idx, total_runs, "casos", f"{row['id']} -> {row['observed_pathology']} ({row['total_ms']:.0f}ms)")

        meta_out: dict[str, Any] = {
            "source": "http_live",
            "backend": "http",
            "profile": str(profile),
            "model": resolved_model,
            "http_url": self.base_url,
            "logprobs_enabled": self.request_logprobs,
            "jsonl_path": str(jsonl_path),
        }
        if self.subspace_cal_path:
            meta_out["vllm_subspace_cal"] = self.subspace_cal_path
        if self.vllm_trace_jsonl:
            meta_out["vllm_trace_jsonl"] = self.vllm_trace_jsonl
        return rows, meta_out


class CodiNativeBackend:
    """Optional native CODI Engine backend (lazy-imports `codi_runtime` only when invoked)."""

    def __init__(
        self,
        *,
        backend: str = "cpu",
        model: str,
        tokenizer: str,
        toolpacks_dir: str = "",
        router: str = "",
        epistemic_cal: str = "",
        lib: str = "build-cpu/libcodi_cpu.so",
        threads: int = 16,
        device: int = 0,
        live_early_stop: bool = False,
        codi_repo: str = "",
    ) -> None:
        self.backend = str(backend or "cpu").strip().lower()
        self.model = model
        self.tokenizer = tokenizer
        self.toolpacks_dir = toolpacks_dir
        self.router = router
        self.epistemic_cal = epistemic_cal
        self.lib = lib
        self.threads = int(threads)
        self.device = int(device)
        self.live_early_stop = bool(live_early_stop)
        self.codi_repo = str(codi_repo or "").strip()

    def _import_codi_runtime(self) -> tuple[Any, Any]:
        if self.backend == "cpu":
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
        if self.codi_repo:
            py_dir = Path(self.codi_repo).expanduser().resolve() / "python"
            if py_dir.is_dir() and str(py_dir) not in sys.path:
                sys.path.insert(0, str(py_dir))
        try:
            from codi_runtime import CodiRuntime, ContinuousBatchScheduler  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "CODI native backend requested, but `codi_runtime` is not installed. "
                "Pass `--codi-repo /path/to/codi-engine` or use `--backend http --http-url ...`."
            ) from exc
        return CodiRuntime, ContinuousBatchScheduler

    def run_cases(
        self,
        cases: list[dict[str, Any]],
        *,
        out_dir: Path,
        profile: str = "full",
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        CodiRuntime, ContinuousBatchScheduler = self._import_codi_runtime()

        tp_emit(f'fase=load_model tope=600 detalle="Loading CODI model ({self.backend.upper()})"')
        tp_files = sorted(Path(self.toolpacks_dir).glob("*.toolpack")) if (self.toolpacks_dir and Path(self.toolpacks_dir).is_dir()) else []
        total_load = 1 + len(tp_files) + 2
        done_load = 0

        t_load0 = time.perf_counter()
        rt_kwargs: dict[str, Any] = {
            "model_path": self.model,
            "tokenizer": self.tokenizer,
            "backend": self.backend,
            "max_slots": 1,
            "max_context": 2048,
        }
        if self.backend == "cpu":
            rt_kwargs["lib_path"] = self.lib
            rt_kwargs["threads"] = self.threads
        else:
            rt_kwargs["device"] = self.device

        rt = CodiRuntime(**rt_kwargs)
        done_load += 1
        tp_progress(done_load, total_load, "componentes", f"CODI {self.backend.upper()} runtime loaded")

        loaded_packs: list[str] = []
        try:
            for tp_path in tp_files:
                info = rt.load_toolpack(tp_path)
                loaded_packs.append(getattr(info, "branch_name", tp_path.stem))
                done_load += 1
                tp_progress(done_load, total_load, "componentes", f"Toolpack {tp_path.name}")

            loaded_routers: list[str] = []
            if self.router:
                router_path = Path(self.router)
                if router_path.is_dir():
                    main_r = router_path / "root.codirouter"
                    if main_r.is_file():
                        rt.load_router(main_r)
                        loaded_routers.append(main_r.name)
                    k0_r = router_path / "root_k0.codirouter"
                    if k0_r.is_file():
                        rt.load_anytime_k0_router(k0_r)
                        loaded_routers.append(k0_r.name)
                elif router_path.is_file():
                    rt.load_router(router_path)
                    loaded_routers.append(router_path.name)
            done_load += 1
            tp_progress(done_load, total_load, "componentes", f"Routers: {', '.join(loaded_routers) or 'none'}")

            cal_path = Path(self.epistemic_cal) if self.epistemic_cal else None
            if cal_path and cal_path.is_file():
                rt.load_epistemic_calibration(cal_path)
            done_load += 1
            tp_progress(done_load, total_load, "componentes", f"Calibration loaded ({cal_path.name if cal_path else 'none'})")
            load_sec = time.perf_counter() - t_load0

            tp_emit(f'fase=run_beats tope=3600 detalle="Running BEATS ({profile}) on CODI {self.backend.upper()}"')
            total_runs = sum(2 if c.get("test_unconstrained_loop") else 1 for c in cases)
            sched = ContinuousBatchScheduler(
                rt,
                banach_tau=0.70,
                enable_session_cache=False,
                enable_live_pathology_stop=self.live_early_stop,
            )
            sched.start()

            jsonl_path = out_dir / "beats_telemetry.jsonl"
            rows: list[dict[str, Any]] = []
            done_runs = 0
            try:
                with jsonl_path.open("w", encoding="utf-8") as fh:
                    for case in cases:
                        max_tok = int(case.get("max_tokens", 128))
                        en_think = bool(case.get("enable_thinking", False))

                        res = sched.generate(
                            prompt=str(case["prompt"]),
                            max_tokens=max_tok,
                            enable_thinking=en_think,
                            include_epistemic=True,
                        )
                        metrics = res.metrics_dict()
                        ep = res.epistemic or {}
                        grade = grade_run(case, res.text, metrics, ep, unconstrained=False)
                        row = build_telemetry_row(case, res, metrics, ep, grade, unconstrained=False)
                        rows.append(row)
                        fh.write(json.dumps(_sanitize_json(row), ensure_ascii=False) + "\n")
                        fh.flush()
                        done_runs += 1
                        tp_progress(done_runs, total_runs, "casos", f"{row['id']} -> {row['observed_pathology']} ({row['total_ms']:.0f}ms)")

                        if case.get("test_unconstrained_loop"):
                            orig_get_sc = rt.get_schema_constrainer_for_packs
                            try:
                                rt.get_schema_constrainer_for_packs = lambda *a, **kw: None
                                res_u = sched.generate(
                                    prompt=str(case["prompt"]),
                                    max_tokens=max_tok,
                                    enable_thinking=en_think,
                                    include_epistemic=True,
                                )
                            finally:
                                rt.get_schema_constrainer_for_packs = orig_get_sc

                            metrics_u = res_u.metrics_dict()
                            ep_u = res_u.epistemic or {}
                            grade_u = grade_run(case, res_u.text, metrics_u, ep_u, unconstrained=True)
                            row_u = build_telemetry_row(case, res_u, metrics_u, ep_u, grade_u, unconstrained=True)
                            rows.append(row_u)
                            fh.write(json.dumps(_sanitize_json(row_u), ensure_ascii=False) + "\n")
                            fh.flush()
                            done_runs += 1
                            tp_progress(done_runs, total_runs, "casos", f"{row_u['id']} -> {row_u['observed_pathology']} ({row_u['total_ms']:.0f}ms)")
            finally:
                sched.stop()

            return rows, {
                "source": f"live_{self.backend}",
                "backend": self.backend,
                "profile": str(profile),
                "live_early_stop": self.live_early_stop,
                "model": Path(self.model).name,
                "threads": self.threads if self.backend == "cpu" else 1,
                "loaded_toolpacks": loaded_packs,
                "loaded_routers": loaded_routers,
                "load_seconds": round(load_sec, 2),
                "jsonl_path": str(jsonl_path),
            }
        finally:
            try:
                rt.close()
            except Exception:
                pass


def load_jsonl_rows(src_jsonl: str | Path, *, max_cases: int = 0) -> list[dict[str, Any]]:
    """Load and normalize existing telemetry JSONL rows for zero-runtime calibration & reporting."""
    p = Path(src_jsonl)
    if not p.is_file():
        raise FileNotFoundError(f"--from-jsonl not found: {p}")
    rows: list[dict[str, Any]] = []
    for idx, line in enumerate(p.read_text(encoding="utf-8").splitlines()):
        s = line.strip()
        if not s:
            continue
        rows.append(normalize_loaded_row(json.loads(s), idx))
    if int(max_cases) > 0:
        rows = rows[: int(max_cases)]
    return rows


__all__ = [
    "CodiNativeBackend",
    "HttpOpenAIBackend",
    "extract_entropy_from_openai_logprobs",
    "load_jsonl_rows",
]
