from PIL import Image
import pytest

from vision_detective.augment import TRANSFORMS, transform_image
from vision_detective.game import Puzzle, fresh_stats, record_answer, score_round


@pytest.mark.parametrize("difficulty,multiplier", [("Easy", 1), ("Medium", 1.2), ("Hard", 1.5)])
def test_correct_score_uses_multiplier(difficulty, multiplier):
    assert score_round(True, 0, difficulty, 0) == round(150 * multiplier)


def test_wrong_answer_gets_zero():
    assert score_round(False, 2, "Hard", 10) == 0


def test_time_and_streak_bonus_are_bounded():
    assert score_round(True, 1000, "Easy", 100) == 125
    assert score_round(True, -10, "Easy", 0) == 150


def test_invalid_difficulty_rejected():
    with pytest.raises(ValueError):
        score_round(True, 1, "Impossible", 0)


def test_stats_update_streak_and_best():
    stats = record_answer(fresh_stats(), True, 150)
    stats = record_answer(stats, True, 155)
    stats = record_answer(stats, False, 0)
    assert (stats["score"], stats["best_score"], stats["streak"]) == (305, 305, 0)
    assert stats["longest_streak"] == 2 and stats["correct"] == 2 and stats["rounds"] == 3


@pytest.mark.parametrize("difficulty", list(TRANSFORMS))
def test_each_transform_produces_valid_rgb_image(difficulty):
    im = Image.new("RGB", (64, 64), (80, 120, 180))
    for name in TRANSFORMS[difficulty]:
        result = transform_image(im, name)
        assert result.mode == "RGB" and result.size == im.size


def test_puzzle_validates_ground_truth_bounds():
    im = Image.new("RGB", (32, 32))
    Puzzle([im, im], ["dog", "dog"], 1, im, im, "Blur").validate()
    with pytest.raises(ValueError):
        Puzzle([im], ["dog"], 2, im, im, "Blur").validate()
