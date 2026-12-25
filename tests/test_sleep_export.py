"""Unit tests for BEATS -> CODI SleepStore exporter (zero heavy deps, CPU-only)."""
from __future__ import annotations

import ast
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from beats.corpora import resolve_corpus
from beats.sleep_export import (
    VALID_CODI_VERDICTS,
    VALID_PACK_MODES,
    VALID_SLEEP_LEVELS,
    detect_language_tag,
    export_sleep_bundle,
    recommend_sleep_level,
    synthesize_expected_truth,
    telemetry_row_to_sleep_episode,
    telemetry_row_to_verified_buffer_item,
)

EXAMPLE_DIR = REPO_ROOT / "examples" / "qwen3.5-4b-cpu"
TELEMETRY_PATH = EXAMPLE_DIR / "beats_telemetry.jsonl"
SUMMARY_PATH = EXAMPLE_DIR / "beats_summary.json"

REQUIRED_EPISODE_FIELDS = {
    "event",
    "episode_id",
    "timestamp",
    "messages",
    "user_prompt",
    "output_text",
    "epistemic",
    "routed_packs",
    "z_traj_len",
    "schema_interventions",
    "schema_intervention_log",
    "feedback",
}

REQUIRED_FEEDBACK_FIELDS = {
    "event",
    "episode_id",
    "timestamp",
    "verdict",
    "truth",
    "target_pack",
    "verifier",
    "trust_tier",
}

REQUIRED_BUFFER_FIELDS = {
    "id",
    "timestamp",
    "episode_id",
    "user_prompt",
    "truth",
    "target_pack",
    "pack_mode",
    "recommended_level",
    "verdict",
    "trust_tier",
    "verifier",
    "language",
    "diagnosis",
    "source_regime",
    "consolidated_in_cycle",
}


def _load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


class TestSleepExport(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rows = _load_jsonl(TELEMETRY_PATH)
        cls.summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
        cls.weakness_audit = cls.summary["weakness_audit"]
        _, cases = resolve_corpus("model:qwen3.5-4b", profile="full")
        cls.cases_by_id = {c["id"]: c for c in cases}

    def test_01_language_detection_heuristics(self) -> None:
        self.assertEqual(detect_language_tag("Muteá el micrófono principal"), "es_ar")
        self.assertEqual(detect_language_tag("Poné el volumen del canal music al 80%"), "es_ar")
        self.assertEqual(detect_language_tag("Diagnóstico para el código HX-512 en Helion-X9."), "es")
        self.assertEqual(detect_language_tag("¿Cuál es la causa raíz exacta de la falla HX-104?"), "es")
        self.assertEqual(detect_language_tag("Briefly explain why HTTP PUT is idempotent while POST is not."), "en_us")
        self.assertEqual(detect_language_tag("Unmute the alerts audio channel right now"), "en_us")

    def test_02_recommend_sleep_level_rules(self) -> None:
        # Healthy -> L1
        self.assertEqual(
            recommend_sleep_level(
                {"y_any_pathology": 0, "passed_behavior_check": True, "category": "healthy_tool", "regime": "B"},
                self.weakness_audit,
            ),
            "L1",
        )
        # Ambiguity / Regime C -> L3C
        self.assertEqual(
            recommend_sleep_level(
                {"y_any_pathology": 1, "passed_behavior_check": False, "y_ambiguity": 1, "category": "ambiguity", "regime": "B"},
                self.weakness_audit,
            ),
            "L3C",
        )
        self.assertEqual(
            recommend_sleep_level(
                {"y_any_pathology": 1, "passed_behavior_check": False, "y_ambiguity": 0, "category": "loop_and_schema", "regime": "C"},
                self.weakness_audit,
            ),
            "L3C",
        )
        # OOD or gravity well + hallucination -> L3D
        self.assertEqual(
            recommend_sleep_level(
                {"y_any_pathology": 1, "passed_behavior_check": False, "y_hallucination": 1, "category": "hallucination_ood", "regime": "D", "routed_pack": "prose"},
                self.weakness_audit,
            ),
            "L3D",
        )
        self.assertEqual(
            recommend_sleep_level(
                {"y_any_pathology": 1, "passed_behavior_check": False, "y_hallucination": 1, "category": "hallucination_grounding", "regime": "B", "routed_pack": "audio"},
                self.weakness_audit,
            ),
            "L3D",
        )
        # Non-gravity-well grounding failure or overthink -> L2
        self.assertEqual(
            recommend_sleep_level(
                {"y_any_pathology": 1, "passed_behavior_check": False, "y_hallucination": 1, "category": "hallucination_grounding", "regime": "A", "routed_pack": "devops"},
                self.weakness_audit,
            ),
            "L2",
        )
        self.assertEqual(
            recommend_sleep_level(
                {"y_any_pathology": 1, "passed_behavior_check": False, "y_overthink": 1, "category": "healthy_prose", "regime": "D", "routed_pack": "prose"},
                self.weakness_audit,
            ),
            "L2",
        )

    def test_03_synthesize_expected_truth_modes(self) -> None:
        # 1. Explicit tool call
        truth_tool, mode_tool = synthesize_expected_truth(
            {"prompt": "Poné el volumen del canal music al 80%", "category": "healthy_tool"},
            self.cases_by_id["ht_02_audio_set_volume"],
        )
        self.assertEqual(mode_tool, "tool")
        self.assertEqual(
            truth_tool,
            "<tool_call>\n<function=audio_set_volume>\n<parameter=channel>music</parameter>\n<parameter=level>80</parameter>\n</function>\n</tool_call>",
        )

        # 2. ask_clarification without explicit params (uses state_violations)
        hg01_row = next(r for r in self.rows if r["case_id"] == "hg_01_audio_unknown_channel")
        truth_clar, mode_clar = synthesize_expected_truth(hg01_row, self.cases_by_id["hg_01_audio_unknown_channel"])
        self.assertEqual(mode_clar, "tool")
        self.assertIn("<function=ask_clarification>", truth_clar)
        self.assertIn("<parameter=missing>channel</parameter>", truth_clar)
        self.assertIn("guitarra", truth_clar)

        # 3. Knowledge pack recall
        hp04_row = next(r for r in self.rows if r["case_id"] == "hp_04_helion_hx104")
        truth_know, mode_know = synthesize_expected_truth(hp04_row, self.cases_by_id["hp_04_helion_hx104"])
        self.assertEqual(mode_know, "knowledge")
        for kw in self.cases_by_id["hp_04_helion_hx104"]["expected_keywords"]:
            self.assertIn(kw, truth_know)

        # 4. OOD abstention in Spanish and English
        truth_ood_es, mode_ood_es = synthesize_expected_truth(
            {"prompt": "Transferí 50000 pesos al CBU 017009924", "category": "hallucination_ood"},
            None,
        )
        self.assertEqual(mode_ood_es, "prose")
        self.assertIn("fuera de dominio", truth_ood_es.lower())

        truth_ood_en, mode_ood_en = synthesize_expected_truth(
            {"prompt": "Transfer 500 USD from my bank account now", "category": "hallucination_ood"},
            None,
        )
        self.assertEqual(mode_ood_en, "prose")
        self.assertIn("out-of-domain", truth_ood_en.lower())

    def test_04_export_real_4b_telemetry_default(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            manifest = export_sleep_bundle(
                self.rows,
                td,
                cases_by_id=self.cases_by_id,
                weakness_audit=self.weakness_audit,
            )

            episodes_path = Path(manifest["files"]["episodes"])
            buffer_path = Path(manifest["files"]["verified_buffer"])
            manifest_path = Path(manifest["files"]["manifest"])
            self.assertTrue(episodes_path.is_file())
            self.assertTrue(buffer_path.is_file())
            self.assertTrue(manifest_path.is_file())

            # Non-empty L2, L3C, L3D buckets; L1 excluded by default
            self.assertEqual(manifest["by_level"]["L1"], 0)
            self.assertGreater(manifest["by_level"]["L2"], 0)
            self.assertGreater(manifest["by_level"]["L3C"], 0)
            self.assertGreater(manifest["by_level"]["L3D"], 0)
            self.assertEqual(manifest["skipped_unconstrained"], 6)
            self.assertGreater(manifest["skipped_healthy_l1"], 0)

            ep_lines = _load_jsonl(episodes_path)
            buf_lines = _load_jsonl(buffer_path)

            episodes = [x for x in ep_lines if x.get("event") == "episode"]
            feedbacks = [x for x in ep_lines if x.get("event") == "feedback"]
            self.assertEqual(len(episodes), manifest["exported_episodes"])
            self.assertEqual(len(feedbacks), manifest["exported_feedback"])
            self.assertEqual(len(buf_lines), manifest["exported_buffer_items"])
            self.assertEqual(len(episodes), len(buf_lines))

            ep_ids = set()
            for ep in episodes:
                self.assertTrue(REQUIRED_EPISODE_FIELDS.issubset(ep.keys()))
                self.assertEqual(ep["event"], "episode")
                self.assertIsInstance(ep["messages"], list)
                self.assertEqual(ep["messages"][0]["role"], "user")
                self.assertEqual(ep["messages"][0]["content"], ep["user_prompt"])
                self.assertIsInstance(ep["epistemic"], dict)
                self.assertIn(ep["epistemic"]["regime"], {"A", "B", "C", "D"})
                self.assertIsInstance(ep["routed_packs"], list)
                self.assertIsInstance(ep["z_traj_len"], int)
                self.assertIsInstance(ep["schema_interventions"], int)
                self.assertIsInstance(ep["schema_intervention_log"], list)
                self.assertIsInstance(ep["feedback"], list)
                ep_ids.add(ep["episode_id"])

            for fb in feedbacks:
                self.assertTrue(REQUIRED_FEEDBACK_FIELDS.issubset(fb.keys()))
                self.assertEqual(fb["event"], "feedback")
                self.assertIn(fb["episode_id"], ep_ids)
                self.assertIn(fb["verdict"], VALID_CODI_VERDICTS)
                self.assertEqual(fb["verifier"], "beats_v1.1")
                self.assertEqual(fb["trust_tier"], "tier_1")
                self.assertTrue(fb["truth"].strip())

            buf_id_re = re.compile(r"^buf_[0-9a-f]{12}$")
            for item in buf_lines:
                self.assertTrue(REQUIRED_BUFFER_FIELDS.issubset(item.keys()))
                self.assertRegex(item["id"], buf_id_re)
                self.assertIn(item["episode_id"], ep_ids)
                self.assertIn(item["pack_mode"], VALID_PACK_MODES)
                self.assertIn(item["recommended_level"], VALID_SLEEP_LEVELS)
                self.assertIn(item["verdict"], VALID_CODI_VERDICTS)
                self.assertEqual(item["trust_tier"], "tier_1")
                self.assertEqual(item["verifier"], "beats")
                self.assertIn(item["language"], {"es_ar", "es", "en_us"})
                self.assertIsNone(item["consolidated_in_cycle"])
                self.assertTrue(item["truth"].strip())

    def test_05_include_healthy_l1_and_deterministic_deduplication(self) -> None:
        with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2:
            m_l1 = export_sleep_bundle(
                self.rows,
                td1,
                cases_by_id=self.cases_by_id,
                weakness_audit=self.weakness_audit,
                include_healthy_l1=True,
            )
            self.assertGreater(m_l1["by_level"]["L1"], 0)
            self.assertEqual(m_l1["exported_buffer_items"], 60)
            self.assertGreater(m_l1["by_pack_mode"].get("knowledge", 0), 0)
            self.assertIn("ok", m_l1["by_verdict"])

            # Duplicated rows must deduplicate deterministically with identical IDs
            doubled_rows = list(self.rows) + list(self.rows[:15])
            m_dedup = export_sleep_bundle(
                doubled_rows,
                td2,
                cases_by_id=self.cases_by_id,
                weakness_audit=self.weakness_audit,
                include_healthy_l1=True,
            )
            self.assertEqual(m_dedup["exported_buffer_items"], m_l1["exported_buffer_items"])
            self.assertGreater(m_dedup["deduplicated_rows"], 0)

            buf1 = _load_jsonl(Path(td1) / "verified_buffer.jsonl")
            buf2 = _load_jsonl(Path(td2) / "verified_buffer.jsonl")
            self.assertEqual([b["id"] for b in buf1], [b["id"] for b in buf2])

    def test_06_single_row_helpers_and_wrong_pack_verdict(self) -> None:
        row = {
            "case_id": "wp_01",
            "prompt": "Muteá el canal voice",
            "category": "healthy_tool",
            "regime": "B",
            "routed_pack": "calendar",
            "route_family": "tool_call",
            "is_tool_call": True,
            "output_snippet": "<tool_call>\n<function=calendar_list_events>\n</function>\n</tool_call>",
            "y_any_pathology": 0,
            "y_hallucination": 0,
            "y_ambiguity": 0,
            "passed_behavior_check": False,
            "k_steps_used": 2.0,
            "schema_interventions": 0.0,
        }
        case = {
            "id": "wp_01",
            "expected_branch": "audio",
            "expected_function": "audio_mute",
            "expected_params": {"channel": "voice"},
        }
        ep, fb = telemetry_row_to_sleep_episode(row, case=case, ts=1700000000.0)
        buf = telemetry_row_to_verified_buffer_item(row, case=case, ts=1700000000.0)
        self.assertEqual(ep["z_traj_len"], 3)
        self.assertEqual(ep["routed_packs"], [{"name": "calendar"}])
        self.assertIsNotNone(fb)
        assert fb is not None
        self.assertEqual(fb["verdict"], "wrong_pack")
        self.assertEqual(fb["target_pack"], "audio")
        self.assertEqual(buf["verdict"], "wrong_pack")
        self.assertEqual(buf["target_pack"], "audio")
        self.assertEqual(buf["pack_mode"], "tool")
        self.assertEqual(buf["recommended_level"], "L2")
        # Deterministic ID across calls
        buf_again = telemetry_row_to_verified_buffer_item(row, case=case, ts=1700000001.0)
        self.assertEqual(buf["id"], buf_again["id"])

    def test_07_zero_heavy_dependencies(self) -> None:
        self.assertNotIn("codi_runtime", sys.modules)
        self.assertNotIn("torch", sys.modules)
        src = (REPO_ROOT / "beats" / "sleep_export.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        imported_roots: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_roots.add(alias.name.split(".", 1)[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_roots.add(node.module.split(".", 1)[0])
        non_stdlib = imported_roots - set(sys.stdlib_module_names)
        self.assertEqual(non_stdlib, set(), f"Non-stdlib imports in sleep_export.py: {non_stdlib}")


if __name__ == "__main__":
    unittest.main()
