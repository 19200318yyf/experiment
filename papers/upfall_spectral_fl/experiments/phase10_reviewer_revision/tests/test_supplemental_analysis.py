from __future__ import annotations

import sys
import unittest
from pathlib import Path


PHASE = Path(__file__).resolve().parents[1]
SCRIPTS = PHASE / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import aggregate_robustness_results as robustness_summary
import analyze_fall_detection_predictions as clinical_analysis


class SupplementalClinicalAnalysisTests(unittest.TestCase):
    def test_threshold_parser_sorts_and_rejects_duplicates(self) -> None:
        self.assertEqual(clinical_analysis.parse_thresholds("0.8,0.2,0.5"), (0.2, 0.5, 0.8))
        with self.assertRaises(ValueError):
            clinical_analysis.parse_thresholds("0.5,0.5")
        with self.assertRaises(ValueError):
            clinical_analysis.parse_thresholds("0,0.5")

    def test_fall_f2_weights_recall(self) -> None:
        value = clinical_analysis._fall_f2({"ppv": 80.0, "fall_recall": 50.0})
        self.assertAlmostEqual(value, 100.0 * 2.0 / 3.7)

    def test_expected_prediction_counts(self) -> None:
        self.assertEqual(clinical_analysis.expected_count("participating"), 5)
        self.assertEqual(clinical_analysis.expected_count("strict"), 25)
        self.assertEqual(clinical_analysis.expected_count("all"), 30)


class SupplementalRobustnessAggregationTests(unittest.TestCase):
    def test_summary_preserves_scope_task_and_condition(self) -> None:
        rows = [
            {
                "scope": "strict",
                "task": "binary",
                "condition": "clean",
                "accuracy": 90.0,
                "macro_f1": 89.0,
                "fall_recall": 88.0,
                "specificity": 92.0,
                "fall_f1": 87.0,
            },
            {
                "scope": "strict",
                "task": "binary",
                "condition": "clean",
                "accuracy": 92.0,
                "macro_f1": 91.0,
                "fall_recall": 90.0,
                "specificity": 94.0,
                "fall_f1": 89.0,
            },
        ]
        summary = robustness_summary.summarize(rows)
        self.assertEqual(len(summary), 1)
        self.assertEqual(summary[0]["runs"], 2)
        self.assertAlmostEqual(summary[0]["accuracy_mean"], 91.0)
        self.assertAlmostEqual(summary[0]["accuracy_std"], 2.0**0.5)


if __name__ == "__main__":
    unittest.main()
