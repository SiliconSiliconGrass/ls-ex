"""Tests for the first 2023/2024 FEM + S-ALE calibration group."""

from __future__ import annotations

import unittest

from ls_ex import elliptical_frustum_shell_mesh
from tools.generate_fem_ale_calibration import (
    CAP_THICKNESS,
    CASES,
    CAVITY_LENGTH,
    build_case_deck,
    case_metrics,
)


class FemAleCalibrationTest(unittest.TestCase):
    def test_independent_cap_thickness_controls_height(self) -> None:
        mesh = elliptical_frustum_shell_mesh(
            40.0,
            30.0,
            20.0,
            1.0,
            2.0,
            cap_thickness=3.5,
            element_size=1.0,
        )
        z_values = [point[2] for point in mesh.nodes.values()]
        self.assertAlmostEqual(min(z_values), -3.5)
        self.assertAlmostEqual(max(z_values), 23.5)

    def test_calibration_masses_are_controlled(self) -> None:
        for case in CASES:
            with self.subTest(case=case.case_id):
                metrics = case_metrics(case)
                self.assertAlmostEqual(
                    metrics["overall_length_mm"],
                    CAVITY_LENGTH + 2.0 * CAP_THICKNESS,
                )
                self.assertLess(abs(metrics["shell_error_pct"]), 0.5)
                self.assertLess(abs(metrics["charge_error_pct"]), 3.0)

    def test_deck_is_fem_mm_ale_without_sph_or_sale(self) -> None:
        deck = build_case_deck(CASES[0])
        names = {name.upper() for name in deck.iter_keyword_names()}
        self.assertFalse(any("SPH" in name for name in names))
        self.assertFalse(any(name.startswith("ALE_STRUCTURED_") for name in names))
        self.assertIn("ALE_MULTI-MATERIAL_GROUP", names)
        self.assertIn("CONSTRAINED_LAGRANGE_IN_SOLID", names)
        self.assertIn("MAT_HIGH_EXPLOSIVE_BURN_TITLE", names)
        self.assertIn("EOS_JWL_TITLE", names)
        self.assertIn("MAT_PLASTIC_KINEMATIC_TITLE", names)
        rendered = deck.dumps()
        self.assertIn("542000", rendered)
        self.assertIn("7980", rendered)
        control_ale = deck.get("CONTROL_ALE")
        self.assertIsNotNone(control_ale)
        self.assertEqual(control_ale.data_cards[0].render().split()[0], "-1")
        detonation = deck.get("INITIAL_DETONATION")
        self.assertIsNotNone(detonation)
        detonation_values = detonation.data_cards[0].render().split()
        self.assertEqual(detonation_values[0], "5")
        self.assertEqual(detonation_values[3], "1.0")
        self.assertEqual(detonation_values[-1], "0")
        self.assertNotIn("*SECTION_SPH", rendered)
        self.assertNotIn("*CONTROL_SPH", rendered)
        self.assertNotIn("*ALE_STRUCTURED_FSI", rendered)

    def test_structure_size_and_failure_strain_are_configurable(self) -> None:
        metrics = case_metrics(
            CASES[0], structure_size=1.0, failure_strain=0.25
        )
        self.assertEqual(metrics["structure_mesh_mm"], 1.0)
        self.assertEqual(metrics["failure_strain"], 0.25)
        rendered = build_case_deck(
            CASES[0], structure_size=1.0, failure_strain=0.25
        ).dumps()
        self.assertIn("structure_mesh=1", rendered)
        self.assertIn("FS=0.25", rendered)


if __name__ == "__main__":
    unittest.main()
