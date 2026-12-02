"""Tests for the 2024 E2 initiation-mode matrix."""

from __future__ import annotations

import unittest

from tools.generate_2024_initiation_cases import VARIANTS, detonation_points
from tools.generate_grooved_mm_ale_case import CASES, build_deck_for_case


E2 = next(case for case in CASES if case.paper_id == "E2")


class InitiationCasesTest(unittest.TestCase):
    def test_modes_have_expected_quarter_detonation_cards(self) -> None:
        counts = {
            mode: len(detonation_points(mode, 1.0))
            for mode in ("I", "II", "III", "IV", "V")
        }
        self.assertEqual(counts["I"], 1)
        self.assertEqual(counts["II"], 1)
        self.assertEqual(counts["III"], 1)
        self.assertEqual(counts["IV"], 2)
        self.assertGreater(counts["V"], 20)

    def test_four_point_detonation_cards_are_written(self) -> None:
        deck, _ = build_deck_for_case(
            E2,
            detonation_points=detonation_points("IV", 1.0),
        )
        detonation = deck.get("INITIAL_DETONATION")
        self.assertIsNotNone(detonation)
        self.assertEqual(len(detonation.data_cards), 2)
        for card in detonation.data_cards:
            values = card.render().split()
            self.assertEqual(values[0], "5")

    def test_variant_matrix_is_complete(self) -> None:
        self.assertEqual([variant.mode for variant in VARIANTS],
                         ["I", "II", "III", "IV", "V"])


if __name__ == "__main__":
    unittest.main()
