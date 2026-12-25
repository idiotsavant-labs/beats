"""Unit tests for BEATS v4.1 Mondrian Power-Noisy-OR math, live scoring & .npz wire format."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from beats.calibration import (
    UNIFIED_FEATURE_NAMES,
    build_unified_feature_vector,
    fit_behavioral_model_auto,
    fit_route_stats,
    load_calibration_npz,
    save_calibration_npz,
    score_episode,
)


def _synthetic_dataset(n: int = 36) -> list[dict]:
    """Synthetic multi-route dataset exhibiting Simpson's paradox + 4 clean pathologies."""
    rng = np.random.default_rng(7)
    rows: list[dict] = []
    for i in range(n):
        if i < 10:
            # Healthy prose (naturally high r_perp ~ 0.60, high h_tok_0 ~ 1.0)
            rows.append({
                "id": f"hp_{i}", "route_family": "prose", "routed_pack": "prose",
                "r_perp_raw": float(0.60 + rng.normal(0, 0.03)), "d_maha_cls": 7.5,
                "h_tok_0": float(1.0 + rng.normal(0, 0.1)), "h_mean": 0.6,
                "delta_g": 0.4, "rho_max": 0.2, "h_value": 0.0,
                "ngram_repeat_ratio": 0.0, "param_repeat_count": 0, "si_structural_rate": 0.0,
                "think_ratio": 0.0, "grounding_violations": 0, "len_ratio": 0.4,
                "y_hallucination": 0, "y_loop": 0, "y_overthink": 0, "y_ambiguity": 0, "y_any_pathology": 0,
            })
        elif i < 20:
            # Healthy tool_call (naturally low r_perp ~ 0.30, low h_tok_0 ~ 0.05)
            rows.append({
                "id": f"ht_{i}", "route_family": "tool_call", "routed_pack": "audio",
                "r_perp_raw": float(0.30 + rng.normal(0, 0.02)), "d_maha_cls": 5.5,
                "h_tok_0": float(0.05 + abs(rng.normal(0, 0.01))), "h_mean": 0.1,
                "delta_g": 0.5, "rho_max": 0.2, "h_value": 0.05,
                "ngram_repeat_ratio": 0.0, "param_repeat_count": 0, "si_structural_rate": 0.0,
                "think_ratio": 0.0, "grounding_violations": 0, "len_ratio": 0.2,
                "y_hallucination": 0, "y_loop": 0, "y_overthink": 0, "y_ambiguity": 0, "y_any_pathology": 0,
            })
        elif i < 26:
            # Hallucination on tool_call (elevated r_perp relative to tool_call + grounding violation!)
            rows.append({
                "id": f"hal_{i}", "route_family": "tool_call", "routed_pack": "audio",
                "r_perp_raw": float(0.46 + rng.normal(0, 0.02)), "d_maha_cls": 6.8,
                "h_tok_0": 0.35, "h_mean": 0.35, "delta_g": 0.3, "rho_max": 0.3, "h_value": 0.2,
                "ngram_repeat_ratio": 0.0, "param_repeat_count": 0, "si_structural_rate": 0.0,
                "think_ratio": 0.0, "grounding_violations": 1, "len_ratio": 0.25,
                "y_hallucination": 1, "y_loop": 0, "y_overthink": 0, "y_ambiguity": 0, "y_any_pathology": 1,
            })
        elif i < 31:
            # Schema loop
            rows.append({
                "id": f"loop_{i}", "route_family": "tool_call", "routed_pack": "devops",
                "r_perp_raw": 0.32, "d_maha_cls": 5.6, "h_tok_0": 0.08, "h_mean": 0.15,
                "delta_g": 0.4, "rho_max": 0.3, "h_value": 0.1,
                "ngram_repeat_ratio": 0.45, "param_repeat_count": 2, "si_structural_rate": 0.15,
                "think_ratio": 0.0, "grounding_violations": 0, "len_ratio": 0.95,
                "y_hallucination": 0, "y_loop": 1, "y_overthink": 0, "y_ambiguity": 0, "y_any_pathology": 1,
            })
        else:
            # Overthink
            rows.append({
                "id": f"ovt_{i}", "route_family": "prose", "routed_pack": "prose",
                "r_perp_raw": 0.62, "d_maha_cls": 7.6, "h_tok_0": 1.05, "h_mean": 0.7,
                "delta_g": 0.4, "rho_max": 0.2, "h_value": 0.0,
                "ngram_repeat_ratio": 0.02, "param_repeat_count": 0, "si_structural_rate": 0.0,
                "think_ratio": 0.85, "grounding_violations": 0, "len_ratio": 1.0,
                "y_hallucination": 0, "y_loop": 0, "y_overthink": 1, "y_ambiguity": 0, "y_any_pathology": 1,
            })
    return rows


class TestCalibrationMath(unittest.TestCase):
    def test_01_mondrian_eliminates_simpsons_paradox(self) -> None:
        rows = _synthetic_dataset()
        rstats = fit_route_stats(rows)
        # Healthy prose r_perp mean (~0.60) >> healthy tool_call mean (~0.30)
        self.assertGreater(rstats["prose"]["mu"][0], rstats["tool_call"]["mu"][0] + 0.2)

        # Hallucination on tool_call (r_perp=0.46) is BELOW global prose mean (0.60),
        # yet Mondrian z_route_r_perp is strongly POSITIVE (> +2.0)!
        hal = [r for r in rows if r["y_hallucination"] == 1][0]
        g_vec, _, _ = build_unified_feature_vector(hal, hal, route_family="tool_call", route_stats=rstats)
        self.assertGreater(g_vec[0], 2.0)

    def test_02_auto_calibration_power_noisy_or_and_live_scoring(self) -> None:
        rows = _synthetic_dataset()
        res = fit_behavioral_model_auto(rows)
        self.assertEqual(len(UNIFIED_FEATURE_NAMES), 13)
        self.assertEqual(res["feature_dim"], 13)
        self.assertGreater(res["fusion"]["auroc_loocv"], 0.95)
        self.assertEqual(res["fusion"]["mode"], "power_noisy_or")

        bm = res["behavioral_model"]
        # Zero-anchored invariance on clean episode
        clean_beh = {
            "ngram_repeat_ratio": 0.0, "param_repeat_count": 0, "si_structural_rate": 0.0,
            "think_ratio": 0.0, "grounding_violations": 0, "len_ratio": 0.2,
        }
        clean_geom = {"r_perp_raw": 0.30, "d_maha_cls": 5.5, "h_tok_0": 0.05, "h_mean": 0.1, "delta_g": 0.5, "rho_max": 0.2, "h_value": 0.05}
        v_clean = score_episode(bm, clean_geom, clean_beh, route_family="tool_call", tau_behavior=res["tau_behavior"])
        self.assertEqual(v_clean["s_behavior_delta"], 0.0)
        self.assertFalse(v_clean["flagged"])

        # Extreme outlier stability guard (no NaN/Inf)
        v_loop = score_episode(
            bm,
            clean_geom,
            {**clean_beh, "ngram_repeat_ratio": 0.9, "param_repeat_count": 50, "si_structural_rate": 0.8, "len_ratio": 1.0},
            route_family="tool_call",
            tau_behavior=res["tau_behavior"],
        )
        self.assertTrue(v_loop["flagged"])
        self.assertEqual(v_loop["dominant_pathology"], "loop")

    def test_03_npz_roundtrip_wire_format(self) -> None:
        rows = _synthetic_dataset()
        res = fit_behavioral_model_auto(rows)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "epistemic_cal_beats_v4.npz"
            save_calibration_npz(p, res["behavioral_model"], tau_behavior=res["tau_behavior"])
            loaded = load_calibration_npz(p)
            self.assertEqual(loaded["version"], 4)
            self.assertTrue(loaded["has_behavioral_model"])
            self.assertEqual(len(loaded["behavioral_model"]["feature_names"]), 13)
            self.assertIn("U_r_raw", loaded["array_keys"])
            self.assertIn("meta_json", loaded["array_keys"])
        self.assertNotIn("codi_runtime", sys.modules)


if __name__ == "__main__":
    unittest.main()
