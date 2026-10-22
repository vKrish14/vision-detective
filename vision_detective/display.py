"""Presentation-only image sizing for the Streamlit interface."""
from __future__ import annotations

from PIL import Image


def prepare_display(image: Image.Image, max_edge: int = 480) -> Image.Image:
    """Scale an image for viewing while preserving its aspect ratio.

    Keep the original image separate for inference. Lanczos is used for
    display scaling without sharpening artifacts or changing aspect ratio.
    """
    if max_edge < 1:
        raise ValueError("max_edge must be positive")
    result = image.convert("RGB")
    width, height = result.size
    if width < 1 or height < 1:
        raise ValueError("image dimensions must be positive")
    largest = max(width, height)
    if largest != max_edge:
        scale = max_edge / largest
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        result = result.resize(size, Image.Resampling.LANCZOS)
    return result
