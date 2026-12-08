import unittest

from eval.metrics import classification_metrics


class ClassificationMetricsTests(unittest.TestCase):
    def test_computes_accuracy_and_per_class_metrics(self):
        result = classification_metrics(
            ["spoiled", "spoiled", "safe", "safe"],
            ["spoiled", "safe", "safe", "safe"],
        )
        self.assertEqual(result["accuracy"], 0.75)
        self.assertEqual(result["per_class"]["spoiled"]["precision"], 1.0)
        self.assertEqual(result["per_class"]["spoiled"]["recall"], 0.5)
        self.assertEqual(result["per_class"]["safe"]["support"], 2)
        self.assertEqual(result["confusion_matrix"]["spoiled"]["safe"], 1)

    def test_rejects_empty_or_mismatched_labels(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            classification_metrics([], [])
        with self.assertRaisesRegex(ValueError, "counts must match"):
            classification_metrics(["safe"], [])

    def test_rejects_empty_label_values(self):
        with self.assertRaisesRegex(ValueError, "non-empty"):
            classification_metrics(["safe"], [""])


if __name__ == "__main__":
    unittest.main()
