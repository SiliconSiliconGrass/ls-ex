"""Tests for the 2024 full-matrix report helpers."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from tools.summarize_2024_full_matrix import (
    expand_fragment_metrics,
    final_glstat_energy,
    fragment_column_velocity_rows,
)


class FullMatrixSummaryTest(unittest.TestCase):
    def test_fragment_columns_average_across_axial_rings(self) -> None:
        rows = [
            {
                "paper_case": "E2",
                "mode": "I",
                "circumferential_index_quarter": 1,
                "symmetry_copy": "Q1",
                "azimuth0_deg": 4.0,
                "radial_speed_mps": 100.0,
                "speed_mps": 110.0,
            },
            {
                "paper_case": "E2",
                "mode": "I",
                "circumferential_index_quarter": 1,
                "symmetry_copy": "Q1",
                "azimuth0_deg": 5.0,
                "radial_speed_mps": 140.0,
                "speed_mps": 150.0,
            },
            {
                "paper_case": "E2",
                "mode": "I",
                "circumferential_index_quarter": 2,
                "symmetry_copy": "Q1",
                "azimuth0_deg": 15.0,
                "radial_speed_mps": 120.0,
                "speed_mps": 130.0,
            },
        ]
        result = fragment_column_velocity_rows(rows)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["axial_ring_sample_count"], 2)
        self.assertAlmostEqual(result[0]["radial_speed_mean_mps"], 120.0)
        self.assertAlmostEqual(result[0]["radial_speed_max_mps"], 140.0)

    def test_final_energy_parser_uses_last_glstat_record(self) -> None:
        text = "\n".join(
            [
                " kinetic energy.................   1.00000E+08",
                " total energy...................   1.20000E+08",
                " total energy / initial energy..   5.00000E-01",
                " kinetic energy.................   2.00000E+08",
                " total energy...................   2.40000E+08",
                " total energy / initial energy..   6.00000E-01",
            ]
        )
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "glstat"
            path.write_text(text, encoding="utf-8")
            kinetic, initial = final_glstat_energy(path)
        self.assertEqual(kinetic, 2.0e8)
        self.assertEqual(initial, 4.0e8)

    def test_fragment_expansion_creates_four_symmetry_copies(self) -> None:
        text = "\n".join(
            [
                "time_us,fragment_id,element_count,x0_mm,y0_mm,z0_mm,azimuth0_deg,x_mm,y_mm,z_mm,vx_mps,vy_mps,vz_mps,speed_mps",
                "150,1,64,20,10,2.15,26.565,120,40,50,100,50,10,112.249",
            ]
        )
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "connected_fragments.csv"
            path.write_text(text, encoding="utf-8")
            rows = expand_fragment_metrics(
                "case", "E2", "I", path, groove_count=36
            )
        self.assertEqual(len(rows), 4)
        self.assertEqual(
            {row["symmetry_copy"] for row in rows},
            {"Q1", "Q2", "Q3", "Q4"},
        )
        self.assertTrue(all(row["ring_index"] == 1 for row in rows))
        self.assertTrue(all(0.0 <= row["angle_to_radial_normal_deg"] <= 180.0 for row in rows))


if __name__ == "__main__":
    unittest.main()
