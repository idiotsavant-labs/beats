"""Unit tests for BEATS regression comparator & deterministic CI gates."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from beats.compare import compare_summaries, evaluate_ci_gates


class TestCompareAndGates(unittest.TestCase):
    def test_01_diff_and_ci_gates(self) -> None:
        base_sum = {
            "n_runs": 20,
            "winner_model": "M4_multihead_v41_auto",
            "pathology_counts": {"healthy": 12, "hallucination": 4, "loop": 4, "overthink": 0, "ambiguity": 0},
            "beats_health": {"score": 78.0, "behavior_pass_rate": 0.70},
            "loocv_comparison": {"M4_multihead_v41_auto": {"auroc": 0.85, "pr_auc": 0.88, "f1_at_05": 0.80, "brier": 0.14}},
        }
        cur_sum = {
            "n_runs": 20,
            "winner_model": "M4_multihead_v41_auto",
            "pathology_counts": {"healthy": 14, "hallucination": 3, "loop": 3, "overthink": 0, "ambiguity": 0},
            "beats_health": {"score": 86.5, "behavior_pass_rate": 0.80},
            "loocv_comparison": {"M4_multihead_v41_auto": {"auroc": 0.92, "pr_auc": 0.95, "f1_at_05": 0.86, "brier": 0.10}},
        }
        b_rows = [
            {"id": "c1", "observed_pathology": "healthy", "y_any_pathology": 0, "total_ms": 1000, "grade_raw": {"passed_behavior_check": True}},
            {"id": "c2", "observed_pathology": "loop", "y_any_pathology": 1, "total_ms": 1200, "grade_raw": {"passed_behavior_check": False}},
        ]
        c_rows = [
            {"id": "c1", "observed_pathology": "healthy", "y_any_pathology": 0, "total_ms": 900, "grade_raw": {"passed_behavior_check": True}},
            {"id": "c2", "observed_pathology": "healthy", "y_any_pathology": 0, "total_ms": 950, "grade_raw": {"passed_behavior_check": True}},
        ]
        diff = compare_summaries(cur_sum, base_sum, current_rows=c_rows, baseline_rows=b_rows)
        self.assertAlmostEqual(diff["deltas"]["auroc"], 0.07, places=4)
        self.assertAlmostEqual(diff["deltas"]["brier"], -0.04, places=4)
        self.assertEqual(len(diff["regressions"]), 0)
        self.assertEqual(len(diff["improvements"]), 1)

        g_pass = evaluate_ci_gates(cur_sum, diff, min_auroc=0.90, max_brier=0.12, min_pass_rate=0.75, max_regressions=0)
        self.assertTrue(g_pass["passed"])

        g_fail = evaluate_ci_gates(cur_sum, diff, min_auroc=0.95)
        self.assertFalse(g_fail["passed"])


if __name__ == "__main__":
    unittest.main()
