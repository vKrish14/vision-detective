# Prediction stability evaluation

Generated from real CPU inference on 100 distinct STL-10 images (600 image-transformation comparisons at medium severity) using MobileNetV3 Small with TorchVision ImageNet weights.

Overall top-1 stability: **52.0%** (312/600 transformed images retained the original top-1 class).

Mean transformed-image forward-pass time: **0.0068 seconds**.

| Transformation | Comparisons | Top-1 stability | Mean inference (s) |
|---|---:|---:|---:|
| Blur | 100 | 24.0% | 0.0067 |
| Brightness | 100 | 82.0% | 0.0068 |
| Contrast | 100 | 91.0% | 0.0067 |
| Crop | 100 | 55.0% | 0.0067 |
| Noise | 100 | 21.0% | 0.0068 |
| Rotation | 100 | 39.0% | 0.0069 |

![Measured top-1 stability by transformation](stability_by_transformation.png)

These are **stability measurements, not classification accuracy**. STL-10 labels are not verified ImageNet labels. A stable prediction can still be wrong. Inference time measures only the CPU model forward pass, excluding preprocessing, dataset access, and model loading.
