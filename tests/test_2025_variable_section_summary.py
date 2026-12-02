"""Tests for the 2025 variable-section summary helpers."""

from __future__ import annotations

import unittest

import numpy as np

from tools.postprocess_elliptical_results import FrameData
from tools.summarize_2025_variable_section_study import (
    PAPER_POINTS,
    angular_section,
    maximum_axial_angular_speed,
    radial_velocity,
)


def frame() -> FrameData:
    initial = np.array(
        [
            [40.0, 0.0, 10.0],
            [30.0, 30.0, 40.0],
            [0.0, 40.0, 70.0],
        ]
    )
    velocities = np.array(
        [
            [10.0, 0.0, 2.0],
            [20.0, 20.0, 3.0],
            [0.0, 30.0, 4.0],
        ]
    )
    return FrameData(
        time_ms=0.15,
        entity_ids=np.arange(3),
        initial_positions=initial,
        positions=np.zeros((3, 3)),
        velocities=velocities,
        speeds=np.linalg.norm(velocities, axis=1),
        valid=np.ones(3, dtype=bool),
        azimuth0_deg=np.array([0.0, 45.0, 90.0]),
        polar_deg=np.zeros(3),
    )


class VariableSectionSummaryTest(unittest.TestCase):
    def test_paper_points_cover_all_cases(self) -> None:
        self.assertEqual(set(PAPER_POINTS), {"TR25-R12", "TR25-R13", "TR25-R14"})
        self.assertTrue(all(len(points) == 5 for points in PAPER_POINTS.values()))

    def test_radial_velocity_projection(self) -> None:
        self.assertTrue(
            np.allclose(radial_velocity(frame()), np.array([10.0, 28.284271, 30.0]))
        )

    def test_section_and_maximum_keep_angular_identity(self) -> None:
        current = frame()
        section = angular_section(current, 40.0, z_half_width_mm=20.0)
        maximum = maximum_axial_angular_speed(current)
        self.assertEqual([row["angle_deg"] for row in section], [0.0, 22.5, 45.0, 67.5, 90.0])
        self.assertEqual([row["angle_deg"] for row in maximum], [0.0, 22.5, 45.0, 67.5, 90.0])


if __name__ == "__main__":
    unittest.main()
