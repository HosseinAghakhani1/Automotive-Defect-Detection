import argparse
import pickle
import random

from pathlib import Path
from .anomaly_detector import AnomalyDetector


def load_images(directory):

    directory = Path(directory)

    extensions = {
        ".jpg", ".jpeg", ".png", ".bmp"
    }

    return sorted([
        path for path in directory.rglob("*")
        if path.suffix.lower() in extensions
    ])


def train_model(dataset_path, output_path):

    train_path = Path(dataset_path) / "train" / "good"

    images = load_images(train_path)

    if len(images) < 10:
        raise ValueError(
            "At least 10 normal images are required"
        )

    random.Random(42).shuffle(images)

    split = int(len(images) * 0.8)

    training_images = images[:split]
    validation_images = images[split:]

    print("Training images:", len(training_images))
    print("Validation images:", len(validation_images))

    detector = AnomalyDetector(
        max_patches=10000
    )

    print("Building feature memory bank...")

    detector.fit(training_images)

    print("Calibrating anomaly threshold...")

    threshold = detector.calibrate(
        validation_images
    )

    output = Path(output_path)

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(output, "wb") as file:

        pickle.dump({
            "memory_bank": detector.memory_bank,
            "threshold": detector.threshold
        }, file)

    print("Training completed")
    print("Anomaly threshold:", threshold)
    print("Model saved:", output)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        required=True
    )

    parser.add_argument(
        "--output",
        default="models/detector.pkl"
    )

    args = parser.parse_args()

    train_model(
        args.dataset,
        args.output
    )

