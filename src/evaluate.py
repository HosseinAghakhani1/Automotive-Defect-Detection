import argparse
import pickle
import json

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from .anomaly_detector import AnomalyDetector
from .train import load_images


def evaluate(dataset_path, model_path):

    detector = AnomalyDetector()

    with open(model_path, "rb") as file:
        model = pickle.load(file)

    detector.memory_bank = model["memory_bank"]
    detector.threshold = model["threshold"]

    detector.knn.fit(detector.memory_bank)

    test_path = Path(dataset_path) / "test"

    y_true = []
    y_pred = []
    y_scores = []

    for folder in sorted(test_path.iterdir()):

        if not folder.is_dir():
            continue

        label = 0 if folder.name == "good" else 1

        for image in load_images(folder):

            result = detector.predict(image)

            y_true.append(label)
            y_pred.append(int(result["defective"]))
            y_scores.append(result["anomaly_score"])

            print(image.name, result["status"])

    if set(y_true) != {0, 1}:
        raise ValueError(
            "Test data must contain normal and defective images"
        )

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    metrics = {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "precision": float(
            precision_score(
                y_true, y_pred, zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_true, y_pred, zero_division=0
            )
        ),
        "f1_score": float(
            f1_score(
                y_true, y_pred, zero_division=0
            )
        ),
        "roc_auc": float(
            roc_auc_score(y_true, y_scores)
        ),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
        "total_images": len(y_true)
    }

    print(json.dumps(metrics, indent=4))

    output = Path("reports/metrics.json")

    output.parent.mkdir(
        parents=True, exist_ok=True
    )

    output.write_text(
        json.dumps(metrics, indent=4),
        encoding="utf-8"
    )

    return metrics


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset", required=True
    )

    parser.add_argument(
        "--model",
        default="models/detector.pkl"
    )

    args = parser.parse_args()

    evaluate(args.dataset, args.model)

