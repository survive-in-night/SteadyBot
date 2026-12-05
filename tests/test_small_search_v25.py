import unittest
from dataclasses import dataclass

from steadybot.application.tuning.optimizer import (
    SmallSearch,
)


@dataclass(frozen=True)
class Result:
    score: float
    feasible: bool


class SmallSearchV25Tests(unittest.TestCase):
    def test_lowest_failed_candidate_is_selected_when_all_fail(self):
        candidates = [
            ("bad first", 1),
            ("better second", 2),
            ("middle third", 3),
        ]

        scores = {
            1: Result(
                score=115.0,
                feasible=False,
            ),
            2: Result(
                score=110.0,
                feasible=False,
            ),
            3: Result(
                score=112.0,
                feasible=False,
            ),
        }

        selected, result = SmallSearch.choose(
            label="unit",
            candidates=candidates,
            evaluate=lambda candidate:
                scores[candidate],
        )

        self.assertEqual(
            selected,
            2,
        )
        self.assertEqual(
            result.score,
            110.0,
        )

    def test_pass_always_beats_fail(self):
        candidates = [
            ("low fail", 1),
            ("pass", 2),
        ]

        scores = {
            1: Result(
                score=1.0,
                feasible=False,
            ),
            2: Result(
                score=50.0,
                feasible=True,
            ),
        }

        selected, _ = SmallSearch.choose(
            label="unit",
            candidates=candidates,
            evaluate=lambda candidate:
                scores[candidate],
        )

        self.assertEqual(
            selected,
            2,
        )


if __name__ == "__main__":
    unittest.main()
