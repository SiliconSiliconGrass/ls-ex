"""Tests for the 2024 initiation-mode summary helpers."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from tools.summarize_2024_initiation_study import (
    directional_fragment_rows,
    CAVITY_LENGTH,
    RING_COUNT,
    angular_profile,
    radial_velocity,
    ring_edges,
    ring_profile,
    trend_checks,
)
from tools.postprocess_elliptical_results import FrameData


class InitiationSummaryTest(unittest.TestCase):
    def test_ring_edges_cover_the_cavity(self) -> None:
        edges = ring_edges()
        self.assertEqual(len(edges), RING_COUNT + 1)
        self.assertAlmostEqual(float(edges[0]), 0.0)
        self.assertAlmostEqual(float(edges[-1]), CAVITY_LENGTH)
        self.assertTrue((edges[1:] > edges[:-1]).all())

    def test_directional_fragment_rows_select_final_shell_sector(self) -> None:
        text = "\n".join(
            [
                "time_us,fragment_id,z0_mm,azimuth0_deg,speed_mps",
                "100,1,10,4.5,1000",
                "150,2,20,4.5,1500",
                "150,3,30,40.0,1600",
                "150,4,40,25.0,1700",
                "150,5,-5,4.5,1800",
                "150,6,95,4.5,1900",
            ]
        )
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "connected.csv"
            path.write_text(text, encoding="utf-8")
            rows = directional_fragment_rows(path, 0.0)
        self.assertEqual([row["fragment_id"] for row in rows], [2])
        self.assertAlmostEqual(rows[0]["speed_mps"], 1500.0)

    def test_trend_checks_report_expected_ordering(self) -> None:
        rows = []
        for mode, mean_speed in zip(
            ("I", "II", "III", "IV", "V"),
            (1500.0, 1520.0, 1530.0, 1550.0, 1580.0),
            strict=True,
        ):
            rows.append(
                {
                    "mode": mode,
                    "speed_0_mps": 1450.0,
                    "speed_90_mps": mean_speed,
                    "radial_mean_mps": mean_speed,
                    "maximum_section_radial_mean_mps": mean_speed + 20.0,
                    "near_ignition_long_axis_radial_mps": (
                        1525.0 if mode == "II" else 1500.0
                    ),
                    "maximum_section_distance_from_nondetonation_end_mm": (
                        0.25 * CAVITY_LENGTH
                    ),
                }
            )
        checks = trend_checks(rows)
        self.assertTrue(all(checks.values()))

    def test_angular_profile_separates_radial_and_total_speed(self) -> None:
        frame = FrameData(
            time_ms=0.15,
            entity_ids=np.arange(3),
            initial_positions=np.array(
                [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [8.0, 6.0, 0.0]]
            ),
            positions=np.zeros((3, 3)),
            velocities=np.array(
                [[10.0, 0.0, 10.0], [0.0, 20.0, 0.0], [6.0, 8.0, 0.0]]
            ),
            speeds=np.array([np.sqrt(200.0), 20.0, 10.0]),
            valid=np.ones(3, dtype=bool),
            azimuth0_deg=np.array([0.0, 90.0, 36.86989765]),
            polar_deg=np.zeros(3),
        )
        rows = {row["angle_deg"]: row for row in angular_profile(frame)}
        self.assertAlmostEqual(rows[0.0]["radial_speed_mps"], 10.0)
        self.assertAlmostEqual(rows[90.0]["radial_speed_mps"], 20.0)
        self.assertGreater(rows[0.0]["total_speed_mps"], 10.0)

    def test_ring_profile_distinguishes_radial_and_axial_velocity(self) -> None:
        edges = ring_edges()
        z0 = np.array([edges[0] + 0.5, edges[1] + 0.5])
        frame = FrameData(
            time_ms=0.15,
            entity_ids=np.arange(2),
            initial_positions=np.array(
                [[10.0, 0.0, z0[0]], [10.0, 0.0, z0[1]]]
            ),
            positions=np.zeros((2, 3)),
            velocities=np.array([[30.0, 0.0, 40.0], [100.0, 0.0, -50.0]]),
            speeds=np.array([50.0, np.hypot(100.0, 50.0)]),
            valid=np.ones(2, dtype=bool),
            azimuth0_deg=np.array([0.0, 0.0]),
            polar_deg=np.zeros(2),
        )
        self.assertTrue(
            np.allclose(radial_velocity(frame), np.array([30.0, 100.0]))
        )
        rows = ring_profile(frame)
        self.assertEqual(rows[0]["count"], 1)
        self.assertAlmostEqual(rows[0]["radial_mean_mps"], 30.0)
        self.assertAlmostEqual(rows[0]["axial_mean_mps"], 40.0)
        self.assertEqual(rows[1]["count"], 1)
        self.assertEqual(sum(row["count"] for row in rows), 2)


if __name__ == "__main__":
    unittest.main()
