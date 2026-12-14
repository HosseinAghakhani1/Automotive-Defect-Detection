import numpy as np
import torch
import cv2

from sklearn.neighbors import NearestNeighbors
from .feature_extractor import FeatureExtractor


class AnomalyDetector:

    def __init__(self, max_patches=10000):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "cpu"
        )

        self.extractor = FeatureExtractor().to(
            self.device
        )

        self.max_patches = max_patches
        self.memory_bank = None
        self.threshold = None

        self.knn = NearestNeighbors(
            n_neighbors=1,
            metric="euclidean",
            n_jobs=-1
        )

    def extract_patches(self, image):

        features = self.extractor.extract(image)

        _, channels, height, width = features.shape

        patches = features.permute(
            0, 2, 3, 1
        ).reshape(-1, channels)

        return (
            patches.cpu().numpy(),
            height,
            width
        )

    def fit(self, normal_images):

        all_patches = []

        for image in normal_images:

            patches, _,  = self.extract_patches(
                image
            )

            all_patches.append(patches)

        if not all_patches:
            raise ValueError("No training images")

        memory = np.concatenate(
            all_patches, axis=0
        )

        if len(memory) > self.max_patches:

            rng = np.random.default_rng(42)

            indices = rng.choice(
                len(memory),
                self.max_patches,
                replace=False
            )

            memory = memory[indices]

        self.memory_bank = memory
        self.knn.fit(self.memory_bank)
        self.threshold = None

        return self

    def anomaly_map(self, image):

        if self.memory_bank is None:
            raise RuntimeError("Model is not fitted")

        patches, height, width = (
            self.extract_patches(image)
        )

        distances, _ = self.knn.kneighbors(
            patches
        )

        heatmap = distances.reshape(
            height, width
        )

        score = float(np.max(heatmap))

        heatmap = cv2.resize(
            heatmap,
            (256, 256),
            interpolation=cv2.INTER_LINEAR
        )

        return score, heatmap

    def calibrate(self, validation_images):

        scores = [
            self.anomaly_map(image)[0]
            for image in validation_images
        ]

        if not scores:
            raise ValueError("No validation images")

        self.threshold = float(
            np.percentile(scores, 99)
        )

        return self.threshold

    def predict(self, image):

        if self.threshold is None:
            raise RuntimeError(
                "Calibrate the model first"
            )

        score, heatmap = self.anomaly_map(image)

        defective = score > self.threshold

        return {
            "status": "FAIL" if defective else "PASS",
            "defective": bool(defective),
            "anomaly_score": score,
            "threshold": self.threshold,
            "heatmap": heatmap
        }

