import argparse

from . import train
from .anomaly_detector_v2 import AnomalyDetector


def create_detector(max_patches=30000):
    return AnomalyDetector(max_patches=30000)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset", required=True
    )

    parser.add_argument(
        "--output",
        default="models/detector_v2.pkl"
    )

    args = parser.parse_args()

    train.AnomalyDetector = create_detector

    train.train_model(
        args.dataset,
        args.output
    )


if name == "__main__":
    main()

