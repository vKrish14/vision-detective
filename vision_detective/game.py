"""Pure game logic, kept independent of Streamlit for easy verification."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

DIFFICULTY_MULTIPLIERS = {"Easy": 1.0, "Medium": 1.2, "Hard": 1.5}


def score_round(correct: bool, elapsed_seconds: float, difficulty: str,
                streak_before: int, time_limit: int = 30) -> int:
    """Score = (100 for correct + up to 50 time + up to 25 streak) × difficulty.

    Streak bonus is 5 points per prior consecutive correct answer, capped at 25.
    The multiplier applies to all earned points; incorrect answers earn zero.
    """
    if difficulty not in DIFFICULTY_MULTIPLIERS:
        raise ValueError(f"Unknown difficulty: {difficulty}")
    if not correct:
        return 0
    time_bonus = max(0, min(50, round(50 * (1 - elapsed_seconds / time_limit))))
    streak_bonus = min(25, max(0, streak_before) * 5)
    return int(round((100 + time_bonus + streak_bonus) * DIFFICULTY_MULTIPLIERS[difficulty]))


def fresh_stats() -> dict[str, Any]:
    return {"score": 0, "best_score": 0, "streak": 0, "longest_streak": 0,
            "rounds": 0, "correct": 0, "answered": 0}


def record_answer(stats: dict[str, Any], correct: bool, points: int) -> dict[str, Any]:
    """Return an updated stats mapping (does not mutate the caller's mapping)."""
    result = dict(stats)
    result["rounds"] += 1
    result["answered"] += 1
    result["score"] += points
    result["best_score"] = max(result["best_score"], result["score"])
    result["streak"] = result["streak"] + 1 if correct else 0
    result["longest_streak"] = max(result["longest_streak"], result["streak"])
    result["correct"] += int(correct)
    return result


@dataclass
class Puzzle:
    tiles: list[Any]
    labels: list[str]
    altered_index: int
    original: Any
    transformed: Any
    transformation: str

    def validate(self) -> None:
        if not self.tiles or len(self.tiles) != len(self.labels):
            raise ValueError("Puzzle needs matching, non-empty tile and label lists")
        if not 0 <= self.altered_index < len(self.tiles):
            raise ValueError("Altered tile index is outside the tile list")

