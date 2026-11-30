"""Tests for the grooved E1 MM-ALE calibration deck."""

from __future__ import annotations

import unittest

from tools.generate_grooved_mm_ale_case import build_deck_for_case


class GroovedMmAleCaseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.deck, cls.shell = build_deck_for_case()

    def test_deck_uses_mm_ale_and_no_sph_or_sale(self) -> None:
        names = [name.upper() for name in self.deck.iter_keyword_names()]
        self.assertFalse(any("SPH" in name for name in names))
        self.assertFalse(any(name.startswith("ALE_STRUCTURED_") for name in names))
        self.assertIn("ALE_MULTI-MATERIAL_GROUP", names)
        self.assertEqual(
            sum(name == "CONSTRAINED_LAGRANGE_IN_SOLID" for name in names), 4
        )
        self.assertEqual(sum(name == "BOUNDARY_SPC_SET" for name in names), 2)
        self.assertNotIn("BOUNDARY_SPC_SYMMETRY_PLANE", names)

    def test_body_and_ligament_have_separate_materials(self) -> None:
        rendered = self.deck.dumps()
        self.assertIn("mat-45steel-fragment-body", rendered)
        self.assertIn("mat-45steel-groove-ligament", rendered)
        self.assertIn("mat-45steel-ligament-bulk", rendered)
        self.assertIn("mat-45steel-end-cap", rendered)
        self.assertIn("groove-ligament", rendered)
        self.assertIn("ligament-bulk", rendered)
        self.assertIn("end-caps", rendered)
        parts = self.deck.parts()
        self.assertEqual(parts[2]["mid"], 3)
        self.assertEqual(parts[3]["mid"], 4)
        self.assertEqual(parts[5]["mid"], 2)
        self.assertEqual(parts[6]["mid"], 5)
        self.assertEqual(parts[7]["mid"], 6)

    def test_detonation_targets_explosive_part(self) -> None:
        detonation = self.deck.get("INITIAL_DETONATION")
        self.assertIsNotNone(detonation)
        values = detonation.data_cards[0].render().split()
        self.assertEqual(values[0], "5")
        self.assertEqual(values[3], "1.0")

    def test_grooved_shell_keeps_positive_volume(self) -> None:
        self.assertGreater(self.shell.solid_volume, 0.0)
        self.assertEqual({pid for _, pid, _ in self.shell.solids}, {2, 3, 6, 7})


if __name__ == "__main__":
    unittest.main()
