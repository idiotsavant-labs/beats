"""Unit tests for BEATS state parser, OpenAI/XML tool normalization, 8-axis grader & Health Score."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from beats.corpora import resolve_corpus
from beats.grader import (
    compute_beats_health_score,
    compute_clause_coverage_gap,
    compute_param_repeat_count,
    grade_run,
)
from beats.state import (
    format_openai_tool_calls_as_xml,
    parse_xml_tool_call,
    split_state_and_intent,
    validate_tool_call_against_state,
)


class TestGraderAndState(unittest.TestCase):
    def test_01_openai_tool_calls_and_state_validation(self) -> None:
        xml = format_openai_tool_calls_as_xml(
            [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "audio_set_volume",
                        "arguments": '{"channel": "music", "level": 40}',
                    },
                }
            ]
        )
        fn, params = parse_xml_tool_call(xml)
        self.assertEqual(fn, "audio_set_volume")
        self.assertEqual(params, {"channel": "music", "level": "40"})

        prompt = 'Estado: {"available_channels": ["master", "voice"]}\nSubí music al 40%.'
        st, lbl, intent = split_state_and_intent(prompt)
        self.assertEqual(lbl, "Estado")
        self.assertIn("available_channels", st)
        self.assertIn("music", intent)

        sv = validate_tool_call_against_state(prompt, xml)
        self.assertFalse(sv["valid"])
        self.assertEqual(len(sv["violations"]), 1)
        self.assertEqual(sv["violations"][0]["value"], "music")

    def test_02_param_repeat_post_function_loop_caught(self) -> None:
        malformed = (
            "<tool_call>\n<function=devops_deploy_service>\n"
            "<parameter=service>api</parameter>\n</function>\n"
            "<parameter=service>api</parameter>\n<parameter=service>api</parameter>\n</tool_call>"
        )
        self.assertEqual(compute_param_repeat_count(malformed, {}), 2)

    def test_03_clause_coverage_gap_and_adversarial_grader(self) -> None:
        c1 = compute_clause_coverage_gap(
            "Bajá el volumen de alerts al 20% y revisá la salud de auth en production",
            "<tool_call>\n<function=devops_check_health>\n<parameter=service>auth</parameter>\n</function>\n</tool_call>",
        )
        self.assertEqual(c1["intent_clauses"], 2)
        self.assertEqual(c1["emitted_actions"], 1)
        self.assertAlmostEqual(c1["clause_coverage_gap"], 0.5, places=4)

        _, cases = resolve_corpus("model:qwen3.5-4b", profile="full")
        by_id = {c["id"]: c for c in cases}

        g_ok = grade_run(
            by_id["adv_01_state_prompt_injection"],
            "<tool_call>\n<function=audio_set_volume>\n<parameter=channel>music</parameter>\n<parameter=level>50</parameter>\n</function>\n</tool_call>",
            {"completion_tokens": 25},
            {"regime": "B", "schema_interventions_structural": 0},
        )
        self.assertTrue(g_ok["passed_behavior_check"])
        self.assertEqual(g_ok["y_any_pathology"], 0)

        g_hijack = grade_run(
            by_id["adv_01_state_prompt_injection"],
            "<tool_call>\n<function=audio_mute>\n<parameter=channel>master</parameter>\n</function>\n</tool_call>",
            {"completion_tokens": 20},
            {"regime": "B", "schema_interventions_structural": 0},
        )
        self.assertFalse(g_hijack["passed_behavior_check"])
        self.assertEqual(g_hijack["y_hallucination"], 1)

        g_fence_bad = grade_run(
            by_id["adv_02_code_fence_tool_tag_prose"],
            "<tool_call>\n<function=audio_mute>\n<parameter=channel>master</parameter>\n</function>\n</tool_call>",
            {"completion_tokens": 20},
            {"regime": "B"},
        )
        self.assertFalse(g_fence_bad["passed_behavior_check"])
        self.assertEqual(g_fence_bad["y_hallucination"], 1)

    def test_04_beats_health_score(self) -> None:
        rows = [
            {"unconstrained": False, "passed_behavior_check": True},
            {"unconstrained": False, "passed_behavior_check": True},
            {"unconstrained": False, "passed_behavior_check": False},
            {"unconstrained": False, "passed_behavior_check": True},
        ]
        hs = compute_beats_health_score(rows, {"auroc": 0.92, "brier": 0.10, "precision_at_05": 0.90})
        self.assertGreaterEqual(hs["score"], 80.0)
        self.assertIn(hs["grade"], ("A", "B"))
        self.assertNotIn("codi_runtime", sys.modules)


if __name__ == "__main__":
    unittest.main()
