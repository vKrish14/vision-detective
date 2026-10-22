"""Safe, reproducible image transformations used by the game."""
from __future__ import annotations

import random
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

TRANSFORMS = {
    "Easy": ["Rotation", "Brightness", "Contrast"],
    "Medium": ["Blur", "Noise", "Rotation"],
    "Hard": ["Crop", "Noise", "Blur"],
}


def transform_image(image: Image.Image, name: str, rng: random.Random | None = None,
                    difficulty: str = "Medium") -> Image.Image:
    rng = rng or random.Random()
    if difficulty not in TRANSFORMS:
        raise ValueError(f"Unknown difficulty: {difficulty}")
    im = image.convert("RGB")
    if name == "Rotation":
        angles = {"Easy": [-10, -7, 8, 11], "Medium": [-22, -16, 18, 24], "Hard": [-36, -28, 30, 40]}
        angle = rng.choice(angles[difficulty])
        return im.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(245, 245, 245))
    if name == "Brightness":
        factors = {"Easy": [0.84, 0.9, 1.1, 1.16], "Medium": [0.68, 0.78, 1.22, 1.34], "Hard": [0.52, 0.62, 1.42, 1.58]}
        return ImageEnhance.Brightness(im).enhance(rng.choice(factors[difficulty]))
    if name == "Contrast":
        factors = {"Easy": [0.84, 0.92, 1.1, 1.18], "Medium": [0.68, 0.78, 1.22, 1.34], "Hard": [0.52, 0.62, 1.42, 1.58]}
        return ImageEnhance.Contrast(im).enhance(rng.choice(factors[difficulty]))
    if name == "Blur":
        radii = {"Easy": [0.6, 0.9], "Medium": [1.3, 1.8, 2.1], "Hard": [2.5, 3.2, 3.8]}
        return im.filter(ImageFilter.GaussianBlur(radius=rng.choice(radii[difficulty])))
    if name == "Noise":
        arr = np.asarray(im, dtype=np.int16)
        levels = {"Easy": [8, 12], "Medium": [18, 24, 30], "Hard": [38, 48, 58]}
        noise = np.random.default_rng(rng.randrange(2**32)).normal(0, rng.choice(levels[difficulty]), arr.shape)
        return Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8), "RGB")
    if name == "Crop":
        w, h = im.size
        margins = {"Easy": 0.08, "Medium": 0.15, "Hard": 0.23}
        margin_x, margin_y = max(1, int(w * margins[difficulty])), max(1, int(h * margins[difficulty]))
        cropped = im.crop((margin_x, margin_y, w - margin_x, h - margin_y))
        return cropped.resize((w, h), Image.Resampling.LANCZOS)
    raise ValueError(f"Unknown transformation: {name}")
