"""Tests for the complete 2024 geometry/initiation matrix."""

from __future__ import annotations

import unittest

from tools.generate_2024_full_matrix import (
    MODES,
    detonation_points,
    matrix_case_id,
)
from tools.generate_grooved_mm_ale_case import CASES


class FullMatrixTest(unittest.TestCase):
    def test_remaining_matrix_has_four_geometries_and_five_modes(self) -> None:
        cases = [case for case in CASES if case.paper_id != "E2"]
        self.assertEqual([case.paper_id for case in cases], ["E1", "E3", "E4", "C1"])
        self.assertEqual([mode.mode for mode in MODES], ["I", "II", "III", "IV", "V"])
        self.assertEqual(len(cases) * len(MODES), 20)

    def test_mode_detonation_counts_follow_quarter_symmetry(self) -> None:
        case = next(case for case in CASES if case.paper_id == "E3")
        counts = {
            mode.mode: len(detonation_points(mode.mode, 1.0, case))
            for mode in MODES
        }
        self.assertEqual(counts["I"], 1)
        self.assertEqual(counts["II"], 1)
        self.assertEqual(counts["III"], 1)
        self.assertEqual(counts["IV"], 2)
        self.assertGreater(counts["V"], 20)

    def test_generated_ids_are_unique(self) -> None:
        identifiers = {
            matrix_case_id(case.paper_id, mode.mode)
            for case in CASES
            if case.paper_id != "E2"
            for mode in MODES
        }
        self.assertEqual(len(identifiers), 20)
        self.assertIn("CAL24-E1-II-minor-double", identifiers)
        self.assertIn("CAL24-C1-V-face", identifiers)


if __name__ == "__main__":
    unittest.main()
