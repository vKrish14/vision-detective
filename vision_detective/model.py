"""Genuine ImageNet inference using TorchVision MobileNetV3 Small weights."""
from __future__ import annotations
import time
import math
from functools import lru_cache
from PIL import Image


@lru_cache(maxsize=1)
def _load_model():
    import torch
    from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
    weights = MobileNet_V3_Small_Weights.DEFAULT
    model = mobilenet_v3_small(weights=weights).to("cpu").eval()
    return model, weights.transforms(), weights.meta["categories"], torch


def predict(image: Image.Image, top_k: int = 5):
    """Return top-k ImageNet predictions and useful confidence diagnostics."""
    model, preprocess, labels, torch = _load_model()
    tensor = preprocess(image.convert("RGB")).unsqueeze(0)
    started = time.perf_counter()
    with torch.inference_mode():
        probs = model(tensor).softmax(dim=1)[0]
    elapsed = time.perf_counter() - started
    values, indices = probs.topk(min(top_k, probs.numel()))
    items = [{"label": labels[int(i)], "confidence": float(v)} for v, i in zip(values, indices)]
    entropy = -(probs * probs.clamp_min(1e-12).log()).sum()
    normalized_entropy = float(entropy / math.log(probs.numel()))
    return {
        "top1": items[0], "topk": items, "inference_seconds": elapsed,
        "margin": float(values[0] - values[1]) if len(items) > 1 else 0.0,
        "entropy": float(entropy), "normalized_entropy": normalized_entropy,
    }
