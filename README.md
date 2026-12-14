# Automotive Defect Detection

A portfolio prototype for visual anomaly detection on the MVTec AD screw category. It uses ImageNet-pretrained WideResNet50-2 features and patch-level nearest-neighbor distances, inspired by PatchCore.

## Results

320 normal training images; 160 test images (119 defective, 41 normal).

| Metric | Initial model | LOO-calibrated model |
|---|---:|---:|
| Accuracy | 82.50% | 90.00% |
| Recall | 76.47% | 92.44% |
| Precision | 100% | 94.02% |
| Specificity | 100% | 82.93% |
| AUROC | 96.37% | 96.37% |
| F1 | 86.67% | 93.22% |

Final confusion matrix: TP=110, TN=34, FP=7, FN=9.

## Method

Resize to 256x256, extract layer2 and layer3 features, apply local average pooling, interpolate and concatenate features, and reduce to 512 dimensions. Store 1024 patches per normal image. Score an image by the maximum Euclidean distance to its nearest normal patch. Calibrate using leave-one-image-out normal scores with alpha=0.05 (rank 305 of 320).

## Reproduce

Run `screw_patchknn.yml` with Quick test disabled. Then run the LOO calibration workflow with the full run ID, artifact name `screw-results`, k=1, aggregation=max, and max_images=0.

The reported benchmark uses the same test set inspected during development; it is not independent validation. LOO calibration is approximate, not an exact split-conformal guarantee. This is a research prototype, not a production-qualified inspection system.

## Demo
![Application Demo](./demo.png)

Download the original `screw-results` artifact and extract `model.npz` beside `app.py`. Download the calibration artifact and extract `loo_results.json` beside it. Install dependencies from `requirements-demo.txt`, then run `streamlit run app.py`. The demo uses the exact saved calibration threshold rather than the rounded log value. Internet access is needed for pretrained weights on first use.

## References and data

- MVTec AD: https://www.mvtec.com/company/research/datasets/mvtec-ad
- PatchCore: https://arxiv.org/abs/2106.08265

Respect the dataset's non-commercial license; do not redistribute dataset images or trained artifacts without checking applicable terms.
