"""Tests for the grooved elliptical fragment-ring mesh generator."""

from __future__ import annotations

import unittest
from math import atan2, degrees, hypot

from ls_ex import grooved_elliptical_shell_mesh, hex_volume


class GroovedEllipticalShellTest(unittest.TestCase):
    def test_small_mesh_has_positive_hexes_and_expected_extent(self) -> None:
        mesh = grooved_elliptical_shell_mesh(
            20.0,
            12.0,
            ring_count=2,
            ring_height=5.0,
            thickness=3.0,
            groove_count=8,
            groove_width=0.3,
            residual_thickness=1.0,
            element_size=1.5,
        )
        volumes = [
            hex_volume([mesh.nodes[nid] for nid in corners])
            for _, _, corners in mesh.solids
        ]
        self.assertTrue(volumes)
        self.assertGreater(min(volumes), 0.0)
        self.assertGreater(mesh.solid_volume, 0.0)
        z_values = [point[2] for point in mesh.nodes.values()]
        self.assertAlmostEqual(min(z_values), 0.0)
        self.assertAlmostEqual(max(z_values), 10.0)

    def test_rings_have_separate_nodes_at_interface(self) -> None:
        mesh = grooved_elliptical_shell_mesh(
            20.0,
            12.0,
            ring_count=2,
            ring_height=5.0,
            thickness=3.0,
            groove_count=8,
            residual_thickness=1.0,
            element_size=1.5,
        )
        interface_nodes = [
            nid for nid, point in mesh.nodes.items()
            if abs(point[2] - 5.0) < 1.0e-9
        ]
        self.assertGreater(len(interface_nodes), 0)
        # The top of ring one and bottom of ring two are coincident but are
        # represented by separate node IDs so the rings can separate.
        by_xy: dict[tuple[float, float], list[int]] = {}
        for nid in interface_nodes:
            x, y, _ = mesh.nodes[nid]
            by_xy.setdefault((round(x, 9), round(y, 9)), []).append(nid)
        self.assertTrue(any(len(ids) == 2 for ids in by_xy.values()))

    def test_quarter_model_keeps_one_symmetry_sector(self) -> None:
        kwargs = dict(
            major_axis=20.0,
            minor_axis=12.0,
            ring_count=2,
            ring_height=5.0,
            thickness=3.0,
            groove_count=8,
            groove_width=0.3,
            residual_thickness=1.0,
            element_size=1.5,
        )
        full = grooved_elliptical_shell_mesh(**kwargs, symmetry="full")
        quarter = grooved_elliptical_shell_mesh(**kwargs, symmetry="quarter")
        self.assertAlmostEqual(
            quarter.solid_volume / full.solid_volume, 0.25, delta=0.02
        )
        for _, _, corners in quarter.solids:
            center_x = sum(quarter.nodes[nid][0] for nid in corners) / 8.0
            center_y = sum(quarter.nodes[nid][1] for nid in corners) / 8.0
            self.assertGreater(center_x, 0.0)
            self.assertGreater(center_y, 0.0)

    def test_grooves_are_open_on_inner_surface(self) -> None:
        mesh = grooved_elliptical_shell_mesh(
            20.0,
            20.0,
            ring_count=1,
            ring_height=2.0,
            thickness=3.0,
            groove_count=8,
            groove_width=0.3,
            residual_thickness=1.0,
            element_size=1.0,
        )
        fragment_angles = []
        ligament_angles = []
        for _, _, corners in mesh.solids:
            points = [mesh.nodes[nid] for nid in corners]
            x = sum(point[0] for point in points) / 8.0
            y = sum(point[1] for point in points) / 8.0
            radius = hypot(x, y)
            angle = abs(degrees(atan2(y, x)))
            if 10.3 < radius < 11.7:
                fragment_angles.append(angle)
            elif 12.3 < radius < 12.7:
                ligament_angles.append(angle)
        self.assertGreater(min(fragment_angles), 2.0)
        self.assertLess(min(ligament_angles), 0.1)


if __name__ == "__main__":
    unittest.main()
