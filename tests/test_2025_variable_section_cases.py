"""Tests for the 2025 variable-section screening matrix."""

from __future__ import annotations

import unittest

from tools.generate_2025_variable_section_cases import (
    CASES,
    build_case_deck,
    case_masses,
)


class VariableSectionCasesTest(unittest.TestCase):
    def test_case_matrix_matches_paper_bottom_sections(self) -> None:
        self.assertEqual(
            {
                case.case_id: (
                    case.long_to_short_ratio,
                    case.semi_major,
                    case.semi_minor,
                )
                for case in CASES
            },
            {
                "TR25-R12": (1.2, 43.20, 36.00),
                "TR25-R13": (1.3, 44.96, 34.59),
                "TR25-R14": (1.4, 46.66, 33.33),
            },
        )

    def test_mass_audit_exposes_paper_geometry_gap(self) -> None:
        rows = [case_masses(case) for case in CASES]
        self.assertTrue(all(2950.0 < row["shell_mass_g"] < 3100.0 for row in rows))
        self.assertTrue(all(700.0 < row["charge_mass_g"] < 850.0 for row in rows))
        self.assertTrue(
            all(row["charge_mass_g"] < 1450.0 for row in rows)
        )

    def test_generated_deck_is_fem_mm_ale(self) -> None:
        deck = build_case_deck(
            CASES[0],
            structure_size=4.0,
            ale_size=4.0,
            end_time=0.03,
        )
        names = [name.upper() for name in deck.iter_keyword_names()]
        self.assertFalse(any("SPH" in name for name in names))
        self.assertFalse(any(name.startswith("ALE_STRUCTURED_") for name in names))
        self.assertEqual(
            sum(name == "CONSTRAINED_LAGRANGE_IN_SOLID" for name in names),
            1,
        )
        self.assertEqual(
            sum(name == "CONTACT_ERODING_SINGLE_SURFACE" for name in names),
            1,
        )
        rendered = deck.dumps()
        self.assertIn("mat-30CrMnSi2A", rendered)
        self.assertIn("6487", rendered)
        self.assertIn("25420", rendered)


if __name__ == "__main__":
    unittest.main()
