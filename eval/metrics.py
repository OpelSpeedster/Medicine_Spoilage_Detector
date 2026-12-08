"""Compute classification metrics from expert-labeled prediction CSV files."""

import argparse
import csv
import json
from pathlib import Path


def classification_metrics(y_true: list[str], y_pred: list[str]) -> dict:
    """Return accuracy, per-class precision/recall/F1, and confusion matrix."""
    if not y_true:
        raise ValueError("The evaluation set is empty.")
    if len(y_true) != len(y_pred):
        raise ValueError("Ground-truth and prediction counts must match.")
    if any(not label for label in y_true + y_pred):
        raise ValueError("Labels must be non-empty strings.")

    labels = sorted(set(y_true) | set(y_pred))
    confusion = {actual: {predicted: 0 for predicted in labels} for actual in labels}
    for actual, predicted in zip(y_true, y_pred):
        confusion[actual][predicted] += 1

    per_class = {}
    for label in labels:
        tp = confusion[label][label]
        fp = sum(confusion[actual][label] for actual in labels if actual != label)
        fn = sum(confusion[label][predicted] for predicted in labels if predicted != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": sum(confusion[label].values()),
        }

    total = len(y_true)
    return {
        "evaluated": True,
        "n": total,
        "accuracy": round(sum(confusion[label][label] for label in labels) / total, 4),
        "per_class": per_class,
        "confusion_matrix": confusion,
    }


def evaluate_csv(path: str | Path) -> dict:
    """Evaluate a CSV with `true_label` and `predicted_label` columns."""
    with open(path, newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        required = {"true_label", "predicted_label"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("CSV must contain true_label and predicted_label columns.")
        rows = list(reader)
    return classification_metrics(
        [row["true_label"].strip() for row in rows],
        [row["predicted_label"].strip() for row in rows],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", help="CSV of expert labels and model predictions")
    args = parser.parse_args()
    try:
        results = evaluate_csv(args.csv)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
