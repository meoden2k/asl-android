"""Regression checks on synthetic scores; no ASL accuracy claims."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from ml import train_landmarks as subject
from ml.summarize_runs import aggregate


def scores(confidences):
    p = np.zeros((len(confidences), len(subject.LABELS)), dtype=np.float32)
    for i, confidence in enumerate(confidences):
        p[i] = (1. - confidence) / (len(subject.LABELS) - 1)
        p[i, 0] = confidence
    return p


class EvaluationTests(unittest.TestCase):
    def test_threshold_ignores_extra_no_hand_trials(self):
        rows = [{"label": "A"}, {"label": "A"},
                {"label": "__unknown__"}, {"label": "__unknown__"}]
        p, d = scores([.9, .6, .8, .7]), np.ones(4, dtype=bool)
        expected, _ = subject.choose_threshold(rows, p, d)
        augmented = rows + [{"label": "__no_hand__"}] * 100
        actual, _ = subject.choose_threshold(augmented,
            np.concatenate([p, np.zeros((100, 10), np.float32)]), np.r_[d, np.zeros(100, dtype=bool)])
        self.assertEqual(actual, expected)

    def test_breakdown_retains_missing_landmarks(self):
        rows = [{"label": "A", "signer_id": "P01", "condition": "plain"},
                {"label": "A", "signer_id": "P02", "condition": "dark"},
                {"label": "__unknown__", "signer_id": "P02", "condition": "dark"}]
        report = subject.grouped_report(rows, scores([.9, 0., .9]), np.array([True, False, True]), .5)
        self.assertEqual(report["known_accuracy_with_rejection"], .5)
        self.assertEqual(report["by_signer_id"]["P02"]["known_valid_feature_rate"], 0.)
        self.assertIsNone(report["by_condition"]["dark"]["classifier_macro_f1_detected_only"])
        self.assertEqual(report["unsupported_gesture_false_accept_rate"], 1.)

    def test_feature_invariant_to_translation_and_positive_scale(self):
        p = np.arange(63, dtype=np.float32).reshape(21, 3) / 100
        a = {"landmarks": p.tolist(), "width": 640, "height": 480}
        b = {**a, "landmarks": (p * 2 + [.2, .1, .3]).tolist()}
        np.testing.assert_allclose(subject.feature(a), subject.feature(b), atol=1e-6)

    def test_compare_ignores_trials_without_landmarks(self):
        a = scores([.9, .9])
        b = scores([.9, .1])
        report = subject.compare_probabilities(a, b, np.array([True, False]), .5)
        self.assertEqual(report["top1_agreement"], 1.)
        self.assertEqual(report["detected_trials"], 1)

    def test_evaluate_defaults_to_val_and_test_is_explicit(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            splits = {"train": ["P01"], "val": ["P02"], "test": ["P03"]}
            (root / "splits.json").write_text(json.dumps(splits))
            (root / "config.json").write_text(json.dumps({"splits": splits, "labels": subject.LABELS,
                "features": "normalized", "threshold": .5}))
            p = (np.arange(63).reshape(21, 3) / 100).tolist()
            rows = [{"trial_id": name, "session_id": "S1", "signer_id": name,
                     "label": "A", "condition": "plain", "width": 640, "height": 480, "landmarks": p}
                    for name in ["P01", "P02", "P03"]]
            (root / "data.jsonl").write_text("\n".join(map(json.dumps, rows)))
            base = ["train_landmarks.py", "evaluate", "--data", str(root / "data.jsonl"),
                    "--splits", str(root / "splits.json"), "--out", str(root)]
            for arguments, expected in [(base, "P02"), (base + ["--split", "test"], "P03")]:
                with patch("sys.argv", arguments), patch.object(subject, "make_predictor", return_value=lambda b: scores([.9] * len(b))), patch.object(subject, "model_digest", return_value="fake-digest"), contextlib.redirect_stdout(io.StringIO()) as output:
                    subject.main()
                self.assertEqual(set(json.loads(output.getvalue())["by_signer_id"]), {expected})

    def test_calibration_on_test_is_rejected(self):
        args = ["train_landmarks.py", "calibrate", "--data", "unused", "--splits", "unused",
                "--out", "unused", "--split", "test", "--report", "unused"]
        with patch("sys.argv", args), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                subject.main()

    def test_keras_comparison_on_test_is_rejected(self):
        args = ["train_landmarks.py", "evaluate", "--data", "unused", "--splits", "unused",
                "--out", "unused", "--split", "test", "--tflite", "unused", "--compare-keras"]
        with patch("sys.argv", args), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                subject.main()

    def test_threshold_requires_unsupported_gestures(self):
        with self.assertRaisesRegex(ValueError, "unsupported hand gestures"):
            subject.choose_threshold([{"label": "A"}, {"label": "__no_hand__"}],
                                     scores([.9, 0.]), np.array([True, False]))

    def test_aggregation_reports_three_seeds_separately_from_folds(self):
        with tempfile.TemporaryDirectory() as temp:
            paths = []
            for seed, value in [(42, .7), (43, .8), (44, .9)]:
                directory = Path(temp) / str(seed)
                directory.mkdir()
                (directory / "config.json").write_text(json.dumps({"kind": "linear", "features": "raw",
                    "seed": seed, "splits": {"train": ["P03", "P04"],
                    "val": ["P01", "P02"], "test": ["P07", "P08"]}}))
                (directory / "validation.json").write_text(json.dumps({"classifier_macro_f1_detected_only": value}))
                paths.append(directory)
            result = aggregate(paths)
            fold = result["folds"][0]
            self.assertEqual(fold["missing_expected_seeds"], [])
            self.assertAlmostEqual(fold["metrics_across_seeds"]["classifier_macro_f1_detected_only"]["mean"], .8)
            self.assertAlmostEqual(fold["metrics_across_seeds"]["classifier_macro_f1_detected_only"]["std"], .1)
            self.assertFalse(result["configurations"][0]["complete"])

    def test_confusion_matrix_has_ten_rows_and_rejection_column(self):
        rows = [{"label": "A"}, {"label": "B"}]
        report = subject.summarize(rows, scores([.9, .5]), np.ones(2, dtype=bool), .7)
        matrix = np.asarray(report["known_confusion_with_reject_column"])
        self.assertEqual(matrix.shape, (10, 11))
        self.assertEqual(matrix[0, 0], 1)
        self.assertEqual(matrix[1, 10], 1)
        self.assertEqual(report["confusion_column_labels"][-1], "__reject__")

    def test_landmark_presence_is_distinct_from_a_valid_feature_vector(self):
        row = {"label": "A", "landmarks": np.zeros((21, 3)).tolist(), "width": 640, "height": 480}
        self.assertIsNone(subject.feature(row, normalized=False))
        probabilities, detected = subject.trial_probabilities([row],
            lambda batch: self.fail("Degenerate features must not reach the predictor"), True)
        report = subject.summarize([row], probabilities, detected, .7)
        self.assertEqual(report["known_landmark_presence_rate"], 1.)
        self.assertEqual(report["known_valid_feature_rate"], 0.)
        self.assertEqual(report["known_accuracy_with_rejection"], 0.)

    def test_negative_rate_is_named_separately_from_unknown_gestures(self):
        rows = [{"label": "__unknown__"}, {"label": "__no_hand__"}]
        report = subject.summarize(rows, scores([.9, 0.]), np.array([True, False]), .7)
        self.assertEqual(report["negative_false_accept_rate"], .5)
        self.assertEqual(report["unsupported_gesture_false_accept_rate"], 1.)
        self.assertEqual(report["no_hand_false_accept_rate"], 0.)
        self.assertNotIn("unknown_false_accept_rate", report)

    def test_tied_threshold_objective_preserves_known_correct_rate(self):
        rows = [{"label": "A"}, {"label": "__unknown__"}]
        threshold, report = subject.choose_threshold(rows, scores([.6, .9]), np.ones(2, dtype=bool))
        self.assertLessEqual(threshold, .6)
        self.assertEqual(report["known_accuracy_with_rejection"], 1.)

    def test_dimensions_and_threshold_must_be_finite(self):
        p = (np.arange(63).reshape(21, 3) / 100).tolist()
        for value in [0, -1, float("nan"), float("inf")]:
            with self.subTest(width=value), self.assertRaises(ValueError):
                subject.feature({"landmarks": p, "width": value, "height": 480})
        for value in [-.1, 1.1, float("nan"), float("inf")]:
            with self.subTest(threshold=value), self.assertRaises(ValueError):
                subject.summarize([{"label": "A"}], scores([.9]), np.array([True]), value)

    def test_split_schema_rejects_duplicate_overlapping_and_extra_groups(self):
        valid = {"train": ["P01"], "val": ["P02"], "test": ["P03"]}
        self.assertEqual(len(subject.validate_splits(valid)), 3)
        invalid = [
            {**valid, "train": ["P01", "P01"]},
            {**valid, "val": ["P01"]},
            {**valid, "extra": ["P04"]},
            {**valid, "train": "P01"},
        ]
        for splits in invalid:
            with self.subTest(splits=splits), self.assertRaises(ValueError):
                subject.validate_splits(splits)

    def test_predictor_cannot_broadcast_scores_or_return_invalid_values(self):
        p = (np.arange(63).reshape(21, 3) / 100).tolist()
        rows = [{"landmarks": p, "width": 640, "height": 480}] * 2
        invalid = [scores([.9]), np.full((2, 10), np.nan), np.full((2, 10), 2.),
                   np.zeros((2, 10))]
        for values in invalid:
            with self.subTest(shape=values.shape), self.assertRaises(ValueError):
                subject.trial_probabilities(rows, lambda batch: values, True)

    def test_load_rows_requires_explicit_detection_result_and_condition(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "data.jsonl"
            row = {"trial_id": "t1", "session_id": "s1", "signer_id": "P01", "label": "A",
                   "landmarks": None, "condition": "plain", "width": 640, "height": 480}
            path.write_text(json.dumps(row))
            self.assertEqual(len(subject.load_rows(path)), 1)
            for missing in ["landmarks", "condition"]:
                path.write_text(json.dumps({k: v for k, v in row.items() if k != missing}))
                with self.subTest(missing=missing), self.assertRaises(ValueError):
                    subject.load_rows(path)

    def test_aggregation_rejects_different_development_pools(self):
        with tempfile.TemporaryDirectory() as temp:
            paths = []
            for seed, train in [(42, ["P03", "P04"]), (43, ["P03", "P05"])]:
                directory = Path(temp) / str(seed)
                directory.mkdir()
                (directory / "config.json").write_text(json.dumps({"kind": "linear", "features": "raw",
                    "seed": seed, "splits": {"train": train, "val": ["P01", "P02"],
                    "test": ["P07", "P08"]}}))
                (directory / "validation.json").write_text(json.dumps({"classifier_macro_f1_detected_only": .8}))
                paths.append(directory)
            with self.assertRaisesRegex(ValueError, "different development/test"):
                aggregate(paths)

    def test_three_folds_with_three_seeds_are_marked_complete(self):
        with tempfile.TemporaryDirectory() as temp:
            paths = []
            development = {"P01", "P02", "P03", "P04", "P05", "P06"}
            for fold, val in enumerate([["P01", "P02"], ["P03", "P04"], ["P05", "P06"]]):
                for seed in [42, 43, 44]:
                    directory = Path(temp) / f"{fold}_{seed}"
                    directory.mkdir()
                    splits = {"train": sorted(development - set(val)), "val": val, "test": ["P07", "P08"]}
                    (directory / "config.json").write_text(json.dumps({"kind": "linear", "features": "raw",
                        "seed": seed, "splits": splits}))
                    (directory / "validation.json").write_text(json.dumps({"classifier_macro_f1_detected_only": .8}))
                    paths.append(directory)
            self.assertTrue(aggregate(paths)["configurations"][0]["complete"])


if __name__ == "__main__":
    unittest.main()
