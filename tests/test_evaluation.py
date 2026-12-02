"""Standard-library fixtures for D's independent evaluation interface."""

import copy
import csv
import importlib.util
import json
from pathlib import Path
import unittest
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("evaluation_statistics", ROOT / "evaluation/statistics.py")
statistics = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(statistics)


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = ROOT / "evaluation/fixtures/handcheck_predictions.csv"
        with cls.fixture.open(encoding="utf-8", newline="") as stream:
            cls.rows = list(csv.DictReader(stream))
        cls.expected = json.loads((ROOT / "evaluation/fixtures/handcheck_expected.json").read_text())

    def test_handcheck_accuracy_gap_and_delta_signs(self):
        result = statistics.summarize(copy.deepcopy(self.rows), formal=False)
        self.assertEqual(result["runs"], self.expected["runs"])
        self.assertEqual(result["paired_deltas"], self.expected["paired_deltas"])

    def test_fixture_cli_reader_preserves_schema(self):
        result = statistics.summarize(statistics.read_rows([self.fixture]), formal=False)
        self.assertEqual(result["mode"], "fixture")
        self.assertEqual(sum(sum(group.values()) for group in result["groups"].values()), 16)

    def assert_rejected(self, mutate, message):
        rows = copy.deepcopy(self.rows)
        mutate(rows)
        with self.assertRaisesRegex(statistics.EvaluationError, message):
            statistics.summarize(rows, formal=False)

    def test_duplicate_missing_and_run_mismatch_rejected(self):
        self.assert_rejected(lambda rows: rows.__setitem__(1, copy.deepcopy(rows[0])), "duplicate")
        self.assert_rejected(lambda rows: rows.pop(14), "IDs must cover")
        self.assert_rejected(lambda rows: rows[0].__setitem__("run_id", "cf-r18-base-s0"),
                             "IDs must cover|old/new prediction group missing|policy pair missing")

    def test_nonfinite_probability_and_argmax_rejected(self):
        self.assert_rejected(lambda rows: rows[0].__setitem__("p0", "nan"), "non-finite")
        self.assert_rejected(lambda rows: rows[0].__setitem__("pred_label", "1"), "argmax")

    def test_wrong_dataset_prefix_and_label_rejected(self):
        self.assert_rejected(lambda rows: rows[0].__setitem__("sample_id", "cifar10_1_v6:0"), "prefix")
        self.assert_rejected(lambda rows: rows[0].__setitem__("true_label", "10"), "outside")

    def test_formal_mode_rejects_small_fixture(self):
        with self.assertRaisesRegex(statistics.EvaluationError, "expected (10000|2000)"):
            statistics.summarize(copy.deepcopy(self.rows), formal=True)

    def test_labels_must_match_across_policies_even_if_balanced(self):
        rows = copy.deepcopy(self.rows)
        paired = [row for row in rows if row["run_id"] == "cf-cnn-jitter-s0"
                  and row["dataset"] == "cifar10_test"]
        paired[0]["true_label"], paired[1]["true_label"] = (
            paired[1]["true_label"], paired[0]["true_label"])
        with self.assertRaisesRegex(statistics.EvaluationError, "true labels differ"):
            statistics.summarize(rows, formal=False)

    def test_labels_must_match_across_seeds(self):
        rows = copy.deepcopy(self.rows)
        additional = copy.deepcopy(self.rows)
        for row in additional:
            row["run_id"] = row["run_id"].replace("-s0", "-s1")
        additional[0]["true_label"] = "9"
        with self.assertRaisesRegex(statistics.EvaluationError, "true labels differ"):
            statistics.summarize(rows + additional, formal=False)

    def test_input_order_does_not_change_statistics(self):
        rows = copy.deepcopy(self.rows)
        self.assertEqual(statistics.summarize(rows, formal=False),
                         statistics.summarize(list(reversed(rows)), formal=False))

    def test_unknown_dataset_is_validation_error_in_both_modes(self):
        for formal in (False, True):
            with self.subTest(formal=formal):
                rows = copy.deepcopy(self.rows)
                rows[0]["dataset"] = "cifar10_1_v4"
                with self.assertRaisesRegex(statistics.EvaluationError, "invalid dataset"):
                    statistics.summarize(rows, formal=formal)

    def test_cli_rejects_unknown_dataset_without_traceback(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.csv"
            rows = copy.deepcopy(self.rows)
            rows[0]["dataset"] = "cifar10_1_v4"
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=statistics.COLUMNS)
                writer.writeheader()
                writer.writerows(rows)
            result = subprocess.run(
                [sys.executable, "-B", str(ROOT / "evaluation/statistics.py"), str(path)],
                capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertIn("invalid dataset", result.stderr)
            self.assertNotIn("Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()
