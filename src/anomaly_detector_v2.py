import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from .anomaly_detector import AnomalyDetector as BaseDetector
from .feature_extractor_v2 import FeatureExtractor


class AnomalyDetector(BaseDetector):
    def __init__(self, max_patches=30000):
        self.device = torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu'
        )
        self.extractor = FeatureExtractor().to(self.device)
        self.max_patches = max_patches
        self.memory_bank = None
        self.threshold = None
        self.knn = NearestNeighbors(
            n_neighbors=1,
            metric='euclidean',
            n_jobs=2
        )

    def calibrate(self, validation_images):
        scores = [
            self.anomaly_map(image)[0]
            for image in validation_images
        ]

        if not scores:
            raise ValueError('No validation images')

        self.threshold = float(
            np.percentile(scores, 95)
        )

        return self.threshold

