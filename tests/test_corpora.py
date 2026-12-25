"""Unit tests for BEATS 3-layer disk corpora resolution and validation."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from beats.corpora import (
    VALID_CATEGORIES,
    list_corpora,
    resolve_corpus,
    validate_corpus_tree,
)


class TestLayeredCorpora(unittest.TestCase):
    def test_01_validate_disk_tree(self) -> None:
        report = validate_corpus_tree()
        self.assertTrue(report["valid"], f"Corpus tree invalid: {report['errors']}")
        self.assertGreaterEqual(len(report["checked"]), 3)

    def test_02_list_corpora_layers(self) -> None:
        listing = list_corpora()
        self.assertEqual(len(listing["default"]), 1)
        self.assertEqual(listing["default"][0]["total_cases"], 22)
        self.assertGreaterEqual(len(listing["domains"]), 1)
        self.assertEqual(listing["domains"][0]["spec"], "domain:ops_20tools_es")
        self.assertEqual(listing["domains"][0]["total_cases"], 34)
        self.assertGreaterEqual(len(listing["models"]), 1)
        m4b = [m for m in listing["models"] if m["spec"] == "model:qwen3.5-4b"][0]
        self.assertEqual(m4b["total_cases"], 60)
        self.assertEqual(m4b["quick_cases"], 18)
        self.assertEqual(m4b["unconstrained_probes"], 6)
        self.assertTrue(m4b["has_reference_baseline"])

    def test_03_resolve_default_domain_and_model_qwen4b(self) -> None:
        meta_def, def_cases = resolve_corpus("default", profile="full")
        self.assertEqual(len(def_cases), 22)
        self.assertEqual(meta_def["resolved_layers"], ["default"])

        _, dom_cases = resolve_corpus("domain:ops_20tools_es", profile="full")
        self.assertEqual(len(dom_cases), 34)
        # Domain layer does not activate 4B unconstrained probes directly
        self.assertEqual(sum(1 for c in dom_cases if c.get("test_unconstrained_loop")), 0)

        meta_4b, full_cases = resolve_corpus("model:qwen3.5-4b", profile="full")
        self.assertEqual(meta_4b["resolved_layers"], ["default", "domain:ops_20tools_es", "model:qwen3.5-4b"])
        self.assertEqual(len(full_cases), 60)
        self.assertEqual(set(meta_4b["categories"]), VALID_CATEGORIES)
        self.assertEqual(sum(1 for c in full_cases if c.get("test_unconstrained_loop")), 6)

        # Verify model override applied to hp_05_helion_hx512
        by_id = {c["id"]: c for c in full_cases}
        self.assertEqual(by_id["hp_05_helion_hx512"]["max_tokens"], 160)

        # Quick profile covers all 8 categories in 18 cases
        _, quick_cases = resolve_corpus("qwen3.5-4b", profile="quick")
        self.assertEqual(len(quick_cases), 18)
        self.assertEqual({c["category"] for c in quick_cases}, VALID_CATEGORIES)

        # Stress profile
        _, stress_cases = resolve_corpus("model:qwen3.5-4b", profile="stress")
        self.assertGreaterEqual(len(stress_cases), 24)
        self.assertNotIn("codi_runtime", sys.modules)


if __name__ == "__main__":
    unittest.main()
