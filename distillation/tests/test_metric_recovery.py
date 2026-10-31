"""Checks for rebuilding old Student test reports without model inference."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "results/metric_recovery/rebuild_test_report.py"
SPEC = importlib.util.spec_from_file_location("metric_recovery", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class MetricRecoveryTests(unittest.TestCase):
    def test_baseline_missing_rules_and_complete_counts(self):
        result = MODULE.baseline_prf(
            [1, -1, 0, None],
            [1, None, 1, None],
        )
        self.assertEqual(result["true_positive_count"], 1)
        self.assertAlmostEqual(result["precision_micro"], 1 / 2)
        self.assertAlmostEqual(result["recall_micro"], 1 / 3)
        self.assertEqual(result["excluded_missing_match_count"], 1)
        by_label = {item["label"]: item for item in result["per_class"]}
        r1 = by_label["R1 / 1"]
        self.assertEqual(
            {key: r1[key] for key in ["tp", "fp", "fn", "tn"]},
            {"tp": 1, "fp": 1, "fn": 0, "tn": 2},
        )
        self.assertEqual(sum(r1[key] for key in ["tp", "fp", "fn", "tn"]), 4)

    def test_semantic_and_numeric_parser(self):
        semantic = MODULE.parse_output(
            "appearance=R1 aroma=R2 palate=SAME taste=MISSING", "semantic"
        )
        numeric = MODULE.parse_output(
            "appearance=1 aroma=-1 palate=0 taste=null", "numeric"
        )
        self.assertEqual(semantic, numeric)
        self.assertEqual(semantic, {"appearance": 1, "aroma": -1, "palate": 0, "taste": None})
        self.assertTrue(all(value == MODULE.INVALID for value in MODULE.parse_output("bad", "semantic").values()))

    def test_embedded_gold_generates_standalone_html(self):
        payload = {
            "label_format": "semantic",
            "predictions": [
                "appearance=R1 aroma=R2 palate=SAME taste=MISSING",
                "appearance=R2 aroma=R2 palate=SAME taste=R1",
            ],
            "gold": [
                "appearance=R1 aroma=R2 palate=SAME taste=MISSING",
                "appearance=R1 aroma=MISSING palate=SAME taste=R1",
            ],
        }
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "test_predictions.json"
            output = Path(folder) / "report.html"
            source.write_text(json.dumps(payload), encoding="utf-8")
            self.assertEqual(MODULE.main([str(source), "--output", str(output)]), 0)
            report = output.read_text(encoding="utf-8")
            self.assertIn("TP / FP / FN / TN", report)
            self.assertIn("Macro-class F1", report)
            self.assertIn("Confusion matrix", report)


if __name__ == "__main__":
    unittest.main()
