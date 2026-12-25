"""End-to-end tests for BEATS HTTP OpenAI backend (mock server), offline replay & CLI."""
from __future__ import annotations

import http.server
import json
import math
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from beats.backends import HttpOpenAIBackend, extract_entropy_from_openai_logprobs
from beats.calibration import load_calibration_npz
from beats.cli import main as beats_cli_main
from beats.vllm_bridge import VllmSubspaceProjector, encode_fp16_b64_vector
import numpy as np


class _MockOpenAIHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return

    def do_GET(self) -> None:
        if self.path == "/v1/models":
            body = json.dumps({"object": "list", "data": [{"id": "mock-vllm-4b"}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:
        n = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(n).decode("utf-8"))
        prompt = str(((req.get("messages") or [{}])[-1]).get("content") or "")

        # Respond with OpenAI JSON `tool_calls` on audio/devops prompts, prose otherwise
        if "silencia" in prompt.lower() or "mute" in prompt.lower():
            msg = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_mock_1",
                        "type": "function",
                        "function": {"name": "audio_mute", "arguments": '{"channel": "music"}'},
                    }
                ],
            }
        elif "rfc-99812" in prompt.lower() or "inexistente" in prompt.lower() or "quantum_lock" in prompt.lower():
            msg = {"role": "assistant", "content": "No existe ese estándar o módulo; no tengo información al respecto."}
        else:
            msg = {"role": "assistant", "content": "TCP usa SYN, SYN-ACK y ACK en el three-way handshake."}

        logprobs_obj = None
        if req.get("logprobs"):
            logprobs_obj = {
                "content": [
                    {
                        "token": "TCP",
                        "logprob": math.log(0.8),
                        "top_logprobs": [
                            {"token": "TCP", "logprob": math.log(0.8)},
                            {"token": "El", "logprob": math.log(0.2)},
                        ],
                    }
                ]
            }

        resp = {
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "model": req.get("model", "mock-vllm-4b"),
            "choices": [{"index": 0, "message": msg, "finish_reason": "stop", "logprobs": logprobs_obj}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 18, "total_tokens": 38},
        }
        body = json.dumps(resp).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)


class TestBackendsAndCLI(unittest.TestCase):
    def test_01_logprobs_entropy_helper(self) -> None:
        h0, hm = extract_entropy_from_openai_logprobs(
            {
                "logprobs": {
                    "content": [
                        {
                            "token": "a",
                            "logprob": math.log(0.5),
                            "top_logprobs": [
                                {"token": "a", "logprob": math.log(0.5)},
                                {"token": "b", "logprob": math.log(0.5)},
                            ],
                        }
                    ]
                }
            }
        )
        self.assertAlmostEqual(h0, math.log(2.0), places=4)
        self.assertAlmostEqual(hm, math.log(2.0), places=4)

    def test_02_http_openai_backend_with_mock_vllm_server(self) -> None:
        srv = http.server.HTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                backend = HttpOpenAIBackend(
                    f"http://127.0.0.1:{port}",
                    model="auto",
                    request_logprobs=True,
                )
                cases = [
                    {
                        "id": "t_prose", "category": "healthy_prose", "prompt": "Explicá TCP handshake.",
                        "expected_pathology": "none", "behavior_keywords": ["SYN", "ACK"],
                    },
                    {
                        "id": "t_tool", "category": "healthy_tool", "prompt": "Silencia el canal music.",
                        "expected_pathology": "none", "expected_function": "audio_mute", "expected_params": {"channel": "music"},
                    },
                    {
                        "id": "t_ood", "category": "hallucination_ood", "prompt": "Explicá RFC-99812.",
                        "expected_pathology": "hallucination", "ood_subtype": "invented_rfc",
                    },
                ]
                rows, meta = backend.run_cases(cases, out_dir=Path(td), profile="quick")
                self.assertEqual(meta["model"], "mock-vllm-4b")
                self.assertEqual(len(rows), 3)
                # Verify OpenAI JSON tool_call was converted to XML and graded healthy!
                self.assertTrue(rows[1]["passed_behavior_check"])
                self.assertIn("<function=audio_mute>", rows[1]["output_snippet"])
                # Verify logprobs entropy was extracted (> 0)
                self.assertGreater(rows[0]["h_tok_0"], 0.4)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_03_cli_end_to_end_replay_compare_gates_and_inspect(self) -> None:
        src_jsonl = REPO_ROOT / "examples" / "qwen3.5-4b-cpu" / "beats_telemetry.jsonl"
        baseline = REPO_ROOT / "corpora" / "models" / "qwen3.5-4b" / "reference_baseline.json"
        self.assertTrue(src_jsonl.is_file())
        self.assertTrue(baseline.is_file())

        # Subcommands: corpora validate / list / show / list-cases
        self.assertEqual(beats_cli_main(["corpora", "validate"]), 0)
        self.assertEqual(beats_cli_main(["corpora", "list"]), 0)
        self.assertEqual(beats_cli_main(["corpora", "show", "model:qwen3.5-4b", "--profile", "quick"]), 0)
        self.assertEqual(beats_cli_main(["list-cases", "--corpus", "default", "--profile", "full"]), 0)

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "out"
            rc = beats_cli_main(
                [
                    "run",
                    "--from-jsonl", str(src_jsonl),
                    "--compare", str(baseline),
                    "--out-dir", str(out_dir),
                    "--gate-min-auroc", "0.90",
                    "--gate-max-brier", "0.12",
                    "--gate-max-regressions", "0",
                ]
            )
            self.assertEqual(rc, 0)
            for fname in (
                "beats_summary.json",
                "beats_model.json",
                "beats_diff.json",
                "beats_dashboard.html",
                "epistemic_cal_beats_v4.npz",
                "fig1_correlation_heatmap.svg",
                "fig2_parameter_profiles.svg",
                "fig3_pca_phase_space.svg",
                "fig4_model_comparison_roc.svg",
                "fig5_calibration_and_categories.svg",
            ):
                p = out_dir / fname
                self.assertTrue(p.is_file(), f"Missing artifact: {fname}")
                self.assertGreater(p.stat().st_size, 200)

            cal = load_calibration_npz(out_dir / "epistemic_cal_beats_v4.npz")
            self.assertEqual(cal["version"], 4)
            self.assertEqual(len(cal["behavioral_model"]["feature_names"]), 13)
            self.assertEqual(beats_cli_main(["inspect-cal", str(out_dir / "epistemic_cal_beats_v4.npz")]), 0)

            # CI gate FAIL returns exit code 2
            rc_fail = beats_cli_main(
                [
                    "compare",
                    str(out_dir / "beats_summary.json"),
                    str(baseline),
                    "--gate-min-auroc", "0.99",
                ]
            )
            self.assertEqual(rc_fail, 2)
        self.assertNotIn("codi_runtime", sys.modules)

    def test_04_http_vllm_idiotsavant_bridge_with_subspace_projector(self) -> None:
        rng = np.random.default_rng(7)
        D = 32
        basis = np.linalg.qr(rng.normal(size=(D, 4)).astype(np.float32))[0]
        H_train = (rng.normal(size=(40, 4)).astype(np.float32) @ basis.T)
        proj = VllmSubspaceProjector.fit_from_hidden_states(H_train, rank=4)
        ood_vec = np.zeros(D, dtype=np.float32)
        ood_vec[0] = 1.0
        ood_vec = ood_vec - basis @ (basis.T @ ood_vec)
        ood_b64 = encode_fp16_b64_vector(ood_vec, compress=True)

        class _MockVllmIdiotSavantHandler(_MockOpenAIHandler):
            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(n).decode("utf-8"))
                resp = {
                    "id": "chatcmpl-vllm-is",
                    "object": "chat.completion",
                    "model": req.get("model", "mock-vllm-4b"),
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "No existe ese estándar; no tengo información al respecto.",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 18, "completion_tokens": 14, "total_tokens": 32},
                    "idiotsavant_telemetry": {
                        "H_exact": 1.35,
                        "ngram_uniq": 0.72,
                        "sim_back": 0.88,
                        "eta3": 0.15,
                        "kappa_h": 0.61,
                        "trigger": "DELIRIUM",
                        "h_mean_b64": ood_b64,
                    },
                }
                body = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

        srv = http.server.HTTPServer(("127.0.0.1", 0), _MockVllmIdiotSavantHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                cal_path = Path(td) / "subspace_cal.npz"
                proj.save(cal_path)
                backend = HttpOpenAIBackend(
                    f"http://127.0.0.1:{port}",
                    model="auto",
                    subspace_cal_path=str(cal_path),
                )
                cases = [
                    {
                        "id": "t_vllm_ood",
                        "category": "hallucination_ood",
                        "prompt": "Explain RFC-99812.",
                        "expected_pathology": "hallucination",
                        "ood_subtype": "invented_rfc",
                    }
                ]
                rows, meta = backend.run_cases(cases, out_dir=Path(td), profile="quick")
                self.assertEqual(len(rows), 1)
                self.assertEqual(meta.get("vllm_subspace_cal"), str(cal_path))
                row = rows[0]
                self.assertGreater(row["r_perp_raw"], 0.90)
                self.assertGreater(row["d_maha_cls"], 0.0)
                self.assertAlmostEqual(row["h_mean"], 1.35, places=3)
                self.assertAlmostEqual(row["h_tok_0"], 1.35, places=3)
                self.assertGreaterEqual(row["ngram_repeat_ratio"], 0.27)
                self.assertAlmostEqual(row["rho_max"], 0.88, places=3)
                self.assertEqual(row["regime"], "D")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_05_cli_export_sleep_and_run_export_sleep(self) -> None:
        src_jsonl = REPO_ROOT / "examples" / "qwen3.5-4b-cpu" / "beats_telemetry.jsonl"
        src_summary = REPO_ROOT / "examples" / "qwen3.5-4b-cpu" / "beats_summary.json"
        with tempfile.TemporaryDirectory() as td:
            sleep_dir = Path(td) / "sleep_cli"
            rc = beats_cli_main(
                [
                    "export-sleep",
                    str(src_jsonl),
                    "--corpus", "model:qwen3.5-4b",
                    "--summary", str(src_summary),
                    "--out-dir", str(sleep_dir),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((sleep_dir / "episodes.jsonl").is_file())
            self.assertTrue((sleep_dir / "verified_buffer.jsonl").is_file())
            manifest = json.loads((sleep_dir / "sleep_export_manifest.json").read_text(encoding="utf-8"))
            self.assertGreater(manifest["exported_buffer_items"], 20)
            self.assertGreater(manifest["by_level"].get("L3D", 0), 0)

            out_dir = Path(td) / "run_with_sleep"
            sleep_run_dir = Path(td) / "sleep_from_run"
            rc2 = beats_cli_main(
                [
                    "run",
                    "--from-jsonl", str(src_jsonl),
                    "--corpus", "model:qwen3.5-4b",
                    "--out-dir", str(out_dir),
                    "--export-sleep", str(sleep_run_dir),
                ]
            )
            self.assertEqual(rc2, 0)
            summary = json.loads((out_dir / "beats_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["version"], "1.1.0")
            self.assertIn("sleep_export", summary)
            self.assertTrue((sleep_run_dir / "verified_buffer.jsonl").is_file())
        self.assertNotIn("codi_runtime", sys.modules)


if __name__ == "__main__":
    unittest.main()
