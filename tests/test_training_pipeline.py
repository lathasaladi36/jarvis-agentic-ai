"""Unit tests for the JARVIS LoRA data generation and evaluation pipeline."""

import json
import tempfile
import unittest
from pathlib import Path

from config import config
from jarvis.llm.client import LocalLoRAProvider
from training.evaluate_models import aggregate_scores, parse_react_output, score_prediction
from training.generate_training_data import generate_splits


class TestTrainingPipeline(unittest.TestCase):
    def test_generate_splits_disjoint_and_valid(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            summary = generate_splits(
                out_dir=Path(tmpdir),
                seed=42,
                pairs_per_scenario_train=4,
                pairs_per_scenario_val=2,
                pairs_per_scenario_test=2,
            )
            self.assertTrue(summary["leakage_verified"])
            self.assertEqual(summary["splits"]["train"]["count"], 40)
            self.assertEqual(summary["splits"]["val"]["count"], 20)
            self.assertEqual(summary["splits"]["test"]["count"], 20)

            test_path = Path(tmpdir) / "test.jsonl"
            with test_path.open("r", encoding="utf-8") as f:
                rows = [json.loads(line) for line in f if line.strip()]
            self.assertEqual(len(rows), 20)
            self.assertIn("eval_meta", rows[0])
            self.assertIn("messages", rows[0])
            self.assertIn("target", rows[0])

    def test_score_prediction_tool_call_and_dedup(self):
        tool_sample = {
            "scenario": "changed_deadline",
            "eval_meta": {
                "expected_kind": "tool_call",
                "expected_action": "list_announcements",
                "required_keywords": ["list_announcements"],
                "forbidden_keywords": [],
            },
        }
        good_tool_pred = (
            "Thought: Check instructor announcements for deadline changes.\n"
            "Action: list_announcements\n"
            "Action Input: {}"
        )
        bad_tool_pred = "Just study tonight for your quiz."

        s_good = score_prediction(tool_sample, good_tool_pred)
        s_bad = score_prediction(tool_sample, bad_tool_pred)
        self.assertTrue(s_good["format_valid"])
        self.assertTrue(s_good["action_match"])
        self.assertEqual(s_good["composite_score"], 100.0)
        self.assertFalse(s_bad["format_valid"])
        self.assertEqual(s_bad["composite_score"], 0.0)

        dedup_sample = {
            "scenario": "duplicate_deduplication",
            "eval_meta": {
                "expected_kind": "final_answer",
                "expected_action": "Final Answer",
                "required_keywords": ["duplicate", "CS401-A10", "CS401-A10-DUP", "3.0"],
                "forbidden_keywords": ["6.0"],
                "dedup_title": "Gradient Checkpointing Audit",
            },
        }
        good_dedup = (
            "Thought: Duplicate found.\n"
            "Final Answer: ### Study Plan\n"
            "**Alerts:** Duplicate CS401-A10 and CS401-A10-DUP.\n"
            "- [ ] Gradient Checkpointing Audit | CS401 | 3.0 hrs\n"
        )
        double_dedup = (
            "Final Answer: ### Study Plan\n"
            "- [ ] Gradient Checkpointing Audit | CS401 | 3.0 hrs\n"
            "- [ ] Gradient Checkpointing Audit | CS401 | 3.0 hrs\n"
            "Total: 6.0 hrs"
        )
        self.assertEqual(score_prediction(dedup_sample, good_dedup)["composite_score"], 100.0)
        self.assertFalse(score_prediction(dedup_sample, double_dedup)["dedup_ok"])
        self.assertLess(score_prediction(dedup_sample, double_dedup)["composite_score"], 100.0)

    def test_aggregate_scores_and_provider_config(self):
        parsed = parse_react_output("Thought: x\nAction: find_duplicates\nAction Input: {}")
        self.assertTrue(parsed["format_valid"])
        self.assertEqual(parsed["action"], "find_duplicates")

        summary = aggregate_scores([
            {"scenario": "s1", "format_valid": True, "action_match": True, "grounded": True, "composite_score": 100.0},
            {"scenario": "s1", "format_valid": False, "action_match": False, "grounded": False, "composite_score": 0.0},
        ])
        self.assertEqual(summary["overall"]["mean_composite_score"], 50.0)

        provider = LocalLoRAProvider(use_adapter=False)
        self.assertEqual(provider.base_model, config.LORA_BASE_MODEL)
        self.assertEqual(provider.adapter_dir, config.LORA_ADAPTER_PATH)


if __name__ == "__main__":
    unittest.main()
