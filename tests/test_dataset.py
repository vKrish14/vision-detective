from PIL import Image

from vision_detective.dataset import make_puzzle


def test_puzzle_uses_same_category_and_is_seeded():
    pool = {
        "cat": [Image.new("RGB", (32, 32), (i, 10, 20)) for i in range(12)],
        "dog": [Image.new("RGB", (32, 32), (20, i, 10)) for i in range(12)],
    }
    first = make_puzzle(pool, "Medium", tile_count=6, seed=44)
    second = make_puzzle(pool, "Medium", tile_count=6, seed=44)
    assert len(first.tiles) == 6
    assert len(set(first.labels)) == 1
    assert first.altered_index == second.altered_index
    assert first.transformation == second.transformation
    assert [tile.tobytes() for tile in first.tiles] == [tile.tobytes() for tile in second.tiles]
