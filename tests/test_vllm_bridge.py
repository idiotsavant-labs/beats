"""Unit tests for the pure-NumPy vLLM-IdiotSavant geometric bridge."""
from __future__ import annotations

import base64
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

from beats.vllm_bridge import (
    VllmSubspaceProjector,
    compute_trajectory_stats,
    decode_fp16_b64_vector,
    encode_fp16_b64_vector,
    format_vllm_response_extension,
    load_vllm_epist_trace_jsonl,
    normalize_vllm_idiotsavant_telemetry,
)


class TestFp16Base64Codec(unittest.TestCase):
    def test_raw_roundtrip(self) -> None:
        rng = np.random.default_rng(7)
        vec = rng.normal(0.0, 1.5, size=(128,)).astype(np.float32)
        b64 = encode_fp16_b64_vector(vec, compress=False)
        decoded = decode_fp16_b64_vector(b64, compressed=False)
        self.assertEqual(decoded.dtype, np.float32)
        self.assertEqual(decoded.shape, (128,))
        np.testing.assert_allclose(decoded, vec.astype(np.float16).astype(np.float32), atol=1e-3)

    def test_zlib_roundtrip_explicit_and_autodetect(self) -> None:
        vec = np.linspace(-2.0, 2.0, 256, dtype=np.float32)
        b64_z = encode_fp16_b64_vector(vec, compress=True)
        raw_bytes = base64.b64decode(b64_z.encode("ascii"))
        self.assertEqual(raw_bytes[0], 0x78)

        dec_explicit = decode_fp16_b64_vector(b64_z, compressed=True)
        dec_auto = decode_fp16_b64_vector(b64_z, compressed=False)
        expected = vec.astype(np.float16).astype(np.float32)
        np.testing.assert_allclose(dec_explicit, expected, atol=1e-3)
        np.testing.assert_allclose(dec_auto, expected, atol=1e-3)

    def test_empty_and_invalid_lengths(self) -> None:
        empty = decode_fp16_b64_vector("")
        self.assertEqual(empty.shape, (0,))
        self.assertEqual(empty.dtype, np.float32)

        bad_b64 = base64.b64encode(b"\x01\x02\x03").decode("ascii")
        with self.assertRaises(ValueError):
            decode_fp16_b64_vector(bad_b64)

    def test_raw_vector_starting_with_0x78_is_not_corrupted(self) -> None:
        # Little-endian float16 with low byte 0x78 (0x3C78 is finite ~ 1.117)
        raw = bytes([0x78, 0x3C, 0x00, 0x3C, 0x00, 0x40])
        b64 = base64.b64encode(raw).decode("ascii")
        decoded = decode_fp16_b64_vector(b64, compressed=False)
        expected = np.frombuffer(raw, dtype="<f2").astype(np.float32)
        np.testing.assert_allclose(decoded, expected, atol=0.0)


class TestVllmSubspaceProjector(unittest.TestCase):
    def test_fit_and_project_id_vs_ood_and_trajectory(self) -> None:
        rng = np.random.default_rng(42)
        dim = 64
        # Build 2 in-distribution clusters living strictly inside the first 4 dims
        c0 = np.zeros(dim, dtype=np.float32)
        c0[:4] = np.array([1.0, 0.2, -0.1, 0.05], dtype=np.float32)
        c1 = np.zeros(dim, dtype=np.float32)
        c1[:4] = np.array([-0.2, 1.0, 0.15, -0.05], dtype=np.float32)

        h_c0 = c0[None, :] + np.pad(rng.normal(0.0, 0.04, size=(30, 4)), ((0, 0), (0, dim - 4)))
        h_c1 = c1[None, :] + np.pad(rng.normal(0.0, 0.04, size=(30, 4)), ((0, 0), (0, dim - 4)))
        H = np.vstack([h_c0, h_c1]).astype(np.float32)
        labels = [0] * 30 + [1] * 30

        proj = VllmSubspaceProjector.fit_from_hidden_states(H, labels, rank=8)
        self.assertEqual(proj.dialect, "codi")
        self.assertEqual(proj.hidden_dim, dim)
        self.assertIsNotNone(proj.U_r_raw)
        self.assertEqual(proj.U_r_raw.shape, (dim, 4))

        # ID vector near cluster 0
        h_id = c0.copy()
        h_id[:4] += np.array([0.01, -0.01, 0.005, 0.0], dtype=np.float32)
        # OOD vector orthogonal to the 4D ID subspace
        h_ood = np.zeros(dim, dtype=np.float32)
        h_ood[10:18] = 1.0

        # Smooth contracting trajectory vs oscillating loop trajectory
        t_smooth = [
            c0 + np.pad(np.array([0.0, 0.30, 0.0, 0.0]), (0, dim - 4)),
            c0 + np.pad(np.array([0.0, 0.15, 0.0, 0.0]), (0, dim - 4)),
            c0 + np.pad(np.array([0.0, 0.05, 0.0, 0.0]), (0, dim - 4)),
        ]
        t_osc = [
            np.eye(dim, dtype=np.float32)[0],
            np.eye(dim, dtype=np.float32)[1],
            np.eye(dim, dtype=np.float32)[0],
        ]

        res_id = proj.project(h_id, trajectory=t_smooth)
        res_ood = proj.project(h_ood, trajectory=t_osc)

        self.assertLess(res_id["r_perp_raw"], 1e-4)
        self.assertGreater(res_ood["r_perp_raw"], 0.99)
        self.assertLess(res_id["d_maha_cls"], 1.0)
        self.assertGreater(res_ood["d_maha_cls"], res_id["d_maha_cls"] + 2.0)

        # Oscillating trajectory has higher contraction ratio and 180-deg turn curvature (kappa ~ 2.0)
        self.assertLess(res_id["rho_max"], 0.8)
        self.assertGreater(res_ood["rho_max"], 0.95)
        self.assertGreater(res_ood["kappa_max"], 1.9)
        self.assertLess(res_id["kappa_max"], 0.2)

    def test_fixed_point_delta_floor_protection(self) -> None:
        v = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        # Tiny jitter below delta_floor=1e-3 should yield rho_max=0 and kappa_max=0
        traj = [
            v,
            v + np.array([1e-5, 0.0, 0.0, 0.0], dtype=np.float32),
            v + np.array([0.0, -1e-5, 0.0, 0.0], dtype=np.float32),
        ]
        _, rho_max, kappa_max = compute_trajectory_stats(traj, delta_floor=1e-3)
        self.assertEqual(rho_max, 0.0)
        self.assertEqual(kappa_max, 0.0)

    def test_load_synthetic_vllm_epist_cal_npz(self) -> None:
        dim = 32
        mu_think = np.zeros(dim, dtype=np.float32)
        mu_think[0] = 4.0
        cfg = {
            "model_name": "Qwen3.5-35B-Q4",
            "tau_h_delir": 1.35,
            "tau_sim_loop": 0.65,
            "sigma_centered": 2.0,
        }
        with tempfile.TemporaryDirectory() as tmp:
            cal_path = Path(tmp) / "epist_cal.npz"
            np.savez(
                cal_path,
                mu_think=mu_think,
                config_json=np.frombuffer(json.dumps(cfg).encode("utf-8"), dtype=np.uint8),
            )
            proj = VllmSubspaceProjector.load(cal_path)
            self.assertEqual(proj.dialect, "vllm_idiotsavant")
            self.assertEqual(proj.hidden_dim, dim)

            # Aligned with anisotropy cone near mu_think
            h_id = mu_think + np.array([0.5] + [0.0] * (dim - 1), dtype=np.float32)
            # Orthogonal displacement far from mu_think
            h_ood = mu_think + np.array([0.0, 6.0] + [0.0] * (dim - 2), dtype=np.float32)

            p_id = proj.project(h_id)
            p_ood = proj.project(h_ood)

            self.assertAlmostEqual(p_id["r_perp_raw"], 0.0, places=5)
            self.assertAlmostEqual(p_ood["r_perp_raw"], math.sqrt(2.0), places=5)
            self.assertAlmostEqual(p_id["d_maha_cls"], 0.25, places=5)
            self.assertAlmostEqual(p_ood["d_maha_cls"], 3.0, places=5)

    def test_load_vllm_epist_cal_with_optional_subspace_and_save_roundtrip(self) -> None:
        dim = 16
        mu_think = np.zeros(dim, dtype=np.float32)
        mu_think[0] = 2.0
        U_r_raw = np.eye(dim, 2, dtype=np.float32)
        cfg = {"model_name": "test-q4"}

        with tempfile.TemporaryDirectory() as tmp:
            cal_path = Path(tmp) / "epist_cal_sub.npz"
            np.savez(
                cal_path,
                mu_think=mu_think,
                U_r_raw=U_r_raw,
                config_json=np.frombuffer(json.dumps(cfg).encode("utf-8"), dtype=np.uint8),
            )
            proj = VllmSubspaceProjector.load(cal_path)
            self.assertEqual(proj.dialect, "vllm_idiotsavant")
            h_in = mu_think + np.array([0.0, 1.0] + [0.0] * (dim - 2), dtype=np.float32)
            h_out = mu_think + np.array([0.0, 0.0, 0.0, 3.0] + [0.0] * (dim - 4), dtype=np.float32)
            self.assertAlmostEqual(proj.project(h_in)["r_perp_raw"], 0.0, places=5)
            self.assertAlmostEqual(proj.project(h_out)["r_perp_raw"], 1.0, places=5)

            # Save/load round-trip on fitted projector
            rng = np.random.default_rng(123)
            fitted = VllmSubspaceProjector.fit_from_hidden_states(
                rng.normal(size=(20, dim)).astype(np.float32),
                labels=[0] * 10 + [1] * 10,
                rank=4,
            )
            saved_path = fitted.save(Path(tmp) / "fitted_cal.npz")
            reloaded = VllmSubspaceProjector.load(saved_path)
            probe = rng.normal(size=(dim,)).astype(np.float32)
            self.assertEqual(fitted.project(probe), reloaded.project(probe))

    def test_load_synthetic_codi_epistemic_cal_npz(self) -> None:
        dim, rank = 16, 4
        U_r_raw = np.eye(dim, rank, dtype=np.float32)
        U_r = U_r_raw.copy()
        mu_proj = np.array(
            [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
            dtype=np.float32,
        )
        inv_eigs = np.array([10.0, 10.0, 10.0, 10.0], dtype=np.float32)
        meta = {"version": 4, "classes": ["prose", "tool"], "calibrated": True}

        with tempfile.TemporaryDirectory() as tmp:
            cal_path = Path(tmp) / "epistemic_cal.npz"
            np.savez(
                cal_path,
                U_r_raw=U_r_raw,
                U_r=U_r,
                mu_proj=mu_proj,
                inv_eigs=inv_eigs,
                meta_json=np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8),
            )
            proj = VllmSubspaceProjector.load(cal_path)
            self.assertEqual(proj.dialect, "codi")
            self.assertEqual(proj.hidden_dim, dim)

            h_id = np.zeros(dim, dtype=np.float32)
            h_id[0] = 5.0
            h_ood = np.zeros(dim, dtype=np.float32)
            h_ood[12] = 5.0

            p_id = proj.project(h_id)
            p_ood = proj.project(h_ood)

            self.assertAlmostEqual(p_id["r_perp_raw"], 0.0, places=5)
            self.assertAlmostEqual(p_id["d_maha_cls"], 0.0, places=5)
            self.assertAlmostEqual(p_ood["r_perp_raw"], 1.0, places=5)
            self.assertAlmostEqual(p_ood["d_maha_cls"], math.sqrt(10.0), places=5)


class TestTelemetryNormalizationAndTrace(unittest.TestCase):
    def _make_projector(self, dim: int = 16) -> VllmSubspaceProjector:
        U = np.eye(dim, 4, dtype=np.float32)
        mu_proj = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        inv_eigs = np.ones(4, dtype=np.float32) * 4.0
        return VllmSubspaceProjector(
            dialect="codi",
            U_r_raw=U,
            U_r=U,
            mu_proj=mu_proj,
            inv_eigs=inv_eigs,
        )

    def test_normalize_end_to_end_openai_response_and_triggers(self) -> None:
        proj = self._make_projector(16)
        h_ood = np.zeros(16, dtype=np.float32)
        h_ood[8] = 2.0

        ext = format_vllm_response_extension(
            {
                "H_exact": 1.72,
                "h_exact_first": 1.15,
                "ngram_uniq": 0.42,
                "sim_back": 0.78,
                "eta3": 0.35,
                "kappa_h": 1.62,
                "delta_h": 0.41,
                "depth_rot": 0.28,
                "p_close": 0.004,
                "margin_close": -6.2,
                "dflash_acc": 0.61,
                "trigger": "DELIRIUM",
            },
            hidden_vec=h_ood,
            compress=True,
        )
        openai_resp = {
            "id": "chatcmpl-test",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}],
            **ext,
        }

        norm = normalize_vllm_idiotsavant_telemetry(openai_resp, projector=proj)
        self.assertAlmostEqual(norm["h_mean"], 1.72, places=5)
        self.assertAlmostEqual(norm["h_tok_0"], 1.15, places=5)
        self.assertAlmostEqual(norm["ngram_repeat_ratio"], 0.58, places=5)
        self.assertAlmostEqual(norm["kappa_max"], 1.62, places=5)
        self.assertAlmostEqual(norm["rho_max"], 0.78, places=5)  # max(1 - 0.35, 0.78)
        self.assertEqual(norm["regime"], "D")
        self.assertAlmostEqual(norm["r_perp_raw"], 1.0, places=4)
        self.assertAlmostEqual(norm["d_maha_cls"], 2.0, places=4)

        # Metadata preserved
        for meta_key in ("delta_h", "sim_back", "eta3", "depth_rot", "p_close", "margin_close", "dflash_acc", "trigger"):
            self.assertIn(meta_key, norm)

        # Verify LOOP -> D and CONVERGED -> B, and explicit canonical keys are NOT overwritten
        norm_loop = normalize_vllm_idiotsavant_telemetry({"trigger": "LOOP", "H_exact": 0.9})
        self.assertEqual(norm_loop["regime"], "D")
        self.assertAlmostEqual(norm_loop["h_tok_0"], 0.9, places=5)

        norm_conv = normalize_vllm_idiotsavant_telemetry(
            {
                "trigger": "CONVERGED",
                "H_exact": 0.3,
                "h_mean": 0.99,
                "regime": "C",
                "rho_max": 0.12,
                "sim_back": 0.91,
            }
        )
        self.assertEqual(norm_conv["regime"], "C")
        self.assertAlmostEqual(norm_conv["h_mean"], 0.99, places=5)
        self.assertAlmostEqual(norm_conv["rho_max"], 0.12, places=5)

        # Verify CONVERGED -> B when regime absent, and keyframes trajectory without projector
        v0 = np.eye(8, dtype=np.float32)[0]
        v1 = np.eye(8, dtype=np.float32)[1]
        v2 = np.eye(8, dtype=np.float32)[0]
        norm_kf = normalize_vllm_idiotsavant_telemetry(
            {
                "epist_think": {
                    "trigger": "CONVERGED",
                    "keyframes": [
                        {"h_mean_b64": encode_fp16_b64_vector(v0)},
                        {"h_mean_b64": encode_fp16_b64_vector(v1)},
                        {"h_mean_b64": encode_fp16_b64_vector(v2)},
                    ],
                }
            }
        )
        self.assertEqual(norm_kf["regime"], "B")
        self.assertGreater(norm_kf["rho_max"], 0.95)
        self.assertGreater(norm_kf["kappa_max"], 1.9)

    def test_load_vllm_epist_trace_jsonl_multi_keyframe(self) -> None:
        proj = self._make_projector(16)
        v0 = np.eye(16, dtype=np.float32)[0]
        v1 = np.eye(16, dtype=np.float32)[1]
        v2 = np.eye(16, dtype=np.float32)[0]  # Backtrack -> high curvature!
        v_ood = np.eye(16, dtype=np.float32)[11]

        lines = [
            {
                "tipo": "keyframe",
                "req_id": "req-loop",
                "kf": 0,
                "H_mean": 0.50,
                "delta_h": 0.60,
                "kappa_h": 0.30,
                "sim_back": 0.10,
                "eta3": 0.95,
                "ngram_uniq": 0.96,
                "p_close_max": 0.001,
                "margin_max": -7.5,
                "dflash_acc": 0.80,
                "trigger": "",
                "h_mean_b64": encode_fp16_b64_vector(v0),
            },
            {
                "tipo": "keyframe",
                "req_id": "req-loop",
                "kf": 1,
                "H_mean": 0.70,
                "delta_h": 0.50,
                "kappa_h": 1.10,
                "sim_back": 0.45,
                "eta3": 0.55,
                "ngram_uniq": 0.80,
                "p_close_max": 0.002,
                "margin_max": -6.0,
                "dflash_acc": 0.70,
                "trigger": "",
                "h_mean_b64": encode_fp16_b64_vector(v1),
            },
            {
                "tipo": "keyframe",
                "req_id": "req-loop",
                "kf": 2,
                "H_mean": 0.90,
                "delta_h": 0.40,
                "kappa_h": 1.80,
                "sim_back": 0.88,
                "eta3": 0.20,
                "ngram_uniq": 0.40,
                "p_close_max": 0.003,
                "margin_max": -5.5,
                "dflash_acc": 0.60,
                "trigger": "LOOP",
                "forced": True,
                "h_mean_b64": encode_fp16_b64_vector(v2),
            },
            {
                "tipo": "keyframe",
                "request_id": "req-ood",
                "kf": 0,
                "H_exact": 2.10,
                "ngram_uniq": 0.90,
                "trigger": "DELIRIUM",
                "h_mean_b64": encode_fp16_b64_vector(v_ood, compress=True),
            },
        ]

        with tempfile.TemporaryDirectory() as tmp:
            trace_path = Path(tmp) / "epist_trace.jsonl"
            trace_path.write_text(
                "\n".join(json.dumps(x) for x in lines) + "\n",
                encoding="utf-8",
            )
            rows = load_vllm_epist_trace_jsonl(trace_path, projector=proj)

        self.assertEqual(len(rows), 2)

        r_loop = rows[0]
        self.assertEqual(r_loop["req_id"], "req-loop")
        self.assertEqual(r_loop["n_keyframes"], 3)
        self.assertAlmostEqual(r_loop["h_tok_0"], 0.50, places=5)
        self.assertAlmostEqual(r_loop["h_mean"], 0.70, places=5)
        self.assertAlmostEqual(r_loop["ngram_repeat_ratio"], 0.60, places=5)
        self.assertEqual(r_loop["regime"], "D")
        self.assertAlmostEqual(r_loop["r_perp_raw"], 0.0, places=4)
        # 3-keyframe trajectory v0 -> v1 -> v0 yields exact curvature ~2.0 and rho_max ~1.0
        self.assertGreater(r_loop["kappa_max"], 1.9)
        self.assertGreater(r_loop["rho_max"], 0.95)

        r_ood = rows[1]
        self.assertEqual(r_ood["req_id"], "req-ood")
        self.assertEqual(r_ood["n_keyframes"], 1)
        self.assertAlmostEqual(r_ood["h_mean"], 2.10, places=5)
        self.assertEqual(r_ood["regime"], "D")
        self.assertAlmostEqual(r_ood["r_perp_raw"], 1.0, places=4)


class TestZeroHeavyDependencies(unittest.TestCase):
    def test_no_torch_vllm_or_codi_runtime_imported(self) -> None:
        self.assertNotIn("codi_runtime", sys.modules)
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("vllm", sys.modules)


if __name__ == "__main__":
    unittest.main()
