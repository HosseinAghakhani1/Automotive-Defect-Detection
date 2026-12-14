import argparse
from pathlib import Path
from . import evaluate
from .anomaly_detector_v2 import AnomalyDetector


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--dataset', required=True
    )

    parser.add_argument(
        '--model',
        default='models/detector_v2.pkl'
    )

    args = parser.parse_args()

    evaluate.AnomalyDetector = AnomalyDetector

    evaluate.evaluate(args.dataset, args.model)

    Path('reports/metrics.json').replace(
        'reports/metrics_v2.json'
    )


if __name__ == '__main__':
    main()

