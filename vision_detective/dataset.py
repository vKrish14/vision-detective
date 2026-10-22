"""Small, cached STL-10 subset grouped by category for same-class puzzles."""
from __future__ import annotations

from collections import defaultdict
from io import BytesIO
from pathlib import Path
import random

from PIL import Image

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
SUBSET_URL = "https://huggingface.co/datasets/Chiranjeev007/STL-10_Subset/resolve/main/data/test-00000-of-00001.parquet"
CLASSES = ["airplane", "bird", "car", "cat", "deer", "dog", "horse", "monkey", "ship", "truck"]


def load_image_pool(root: str | Path = DATA_DIR, download: bool = True):
    """Load 1,000 balanced 96×96 STL-10 images, downloading a ~18 MB Parquet once."""
    root = Path(root)
    parquet = root / "stl10-test.parquet"
    root.mkdir(parents=True, exist_ok=True)
    if not parquet.exists():
        if not download:
            raise FileNotFoundError(f"STL-10 subset is missing: {parquet}")
        try:
            import requests
            response = requests.get(SUBSET_URL, timeout=(15, 90))
            response.raise_for_status()
            temporary = parquet.with_suffix(".parquet.part")
            temporary.write_bytes(response.content)
            temporary.replace(parquet)
        except Exception as exc:
            raise RuntimeError(f"Could not download the small STL-10 subset: {exc}") from exc
    try:
        import pyarrow.parquet as pq
        rows = pq.read_table(parquet, columns=["image", "label"]).to_pylist()
        groups = defaultdict(list)
        for row in rows:
            label = int(row["label"])
            with Image.open(BytesIO(row["image"]["bytes"])) as image:
                groups[CLASSES[label]].append(image.convert("RGB"))
    except Exception as exc:
        raise RuntimeError(f"Could not read STL-10 subset: {exc}") from exc
    if set(groups) != set(CLASSES) or any(len(groups[name]) < 9 for name in CLASSES):
        raise RuntimeError("STL-10 subset is incomplete; remove data/raw/stl10-test.parquet and retry")
    return dict(groups)


def make_puzzle(pool, difficulty="Easy", tile_count=9, seed=None):
    from .augment import TRANSFORMS, transform_image
    from .game import Puzzle
    rng = random.Random(seed)
    eligible = [name for name, images in pool.items() if len(images) >= tile_count]
    if not eligible:
        raise ValueError(f"No category has enough images for a {tile_count}-tile puzzle")
    category = rng.choice(eligible)
    chosen = rng.sample(pool[category], tile_count)
    index = rng.randrange(tile_count)
    original = chosen[index]
    operation = rng.choice(TRANSFORMS[difficulty])
    changed = transform_image(original, operation, rng, difficulty)
    chosen[index] = changed
    puzzle = Puzzle(chosen, [category] * tile_count, index, original, changed, operation)
    puzzle.validate()
    return puzzle
