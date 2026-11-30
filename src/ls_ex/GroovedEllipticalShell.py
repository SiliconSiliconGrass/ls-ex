"""Generate grooved elliptical fragment-ring shells as hexahedral meshes.

The geometry represents the controlled-fragmentation casing used by the 2023
experiment: longitudinal grooves are cut from the inner surface to a continuous
outer ligament, and the casing is divided axially into stacked fragment rings.
"""

from __future__ import annotations

from bisect import bisect_right
from math import cos, hypot, pi, sin
from typing import Sequence

from .EllipticFrustum import _keep_symmetry_sector, _lerp, _offset_point, _positive
from .KeywordGenerator import Mesh, Vec3, as_vec3


def _groove_angles(
    a: float,
    b: float,
    thickness: float,
    groove_count: int,
    groove_width: float,
    element_size: float,
) -> tuple[list[float], list[bool]]:
    """Return angular nodes and material intervals for equal inner-arc slots."""
    fine = max(8192, groove_count * 128)
    step = 2.0 * pi / fine
    points = [(a * cos(index * step), b * sin(index * step))
              for index in range(fine + 1)]
    cumulative = [0.0]
    for first, second in zip(points, points[1:]):
        cumulative.append(
            cumulative[-1] + hypot(second[0] - first[0], second[1] - first[1])
        )
    perimeter = cumulative[-1]

    def theta_at(arc: float) -> float:
        arc %= perimeter
        index = min(fine - 1, bisect_right(cumulative, arc) - 1)
        segment = cumulative[index + 1] - cumulative[index]
        fraction = 0.0 if segment <= 0.0 else (arc - cumulative[index]) / segment
        return (index + fraction) * step

    pitch = perimeter / groove_count
    if not 0.0 < groove_width < pitch:
        raise ValueError(
            f"groove_width must be in (0, {pitch:.6g}), got {groove_width:g}"
        )
    half_width = 0.5 * groove_width
    arc_nodes: list[float] = []
    material_intervals: list[bool] = []
    for index in range(groove_count):
        center = index * pitch
        start = center + half_width
        stop = center + pitch - half_width
        cells = max(1, round((stop - start) / element_size))
        for cell in range(cells + 1):
            arc_nodes.append(start + (stop - start) * cell / cells)
        material_intervals.extend([True] * cells)
        material_intervals.append(False)
    return [theta_at(arc) for arc in arc_nodes], material_intervals


def _truncate_mesh(mesh: Mesh, symmetry: str) -> Mesh:
    if symmetry == "full":
        return mesh
    kept_solids: list[tuple[int, tuple[int, ...]]] = []
    used_nodes: set[int] = set()
    for _, pid, corners in mesh.solids:
        center_x = sum(mesh.nodes[nid][0] for nid in corners) / len(corners)
        center_y = sum(mesh.nodes[nid][1] for nid in corners) / len(corners)
        if _keep_symmetry_sector(center_x, center_y, symmetry):
            kept_solids.append((pid, corners))
            used_nodes.update(corners)
    remap = {
        old_nid: new_nid
        for new_nid, old_nid in enumerate(sorted(used_nodes), 1)
    }
    nodes = {
        remap[old_nid]: mesh.nodes[old_nid]
        for old_nid in sorted(used_nodes)
    }
    solids = [
        (new_eid, pid, tuple(remap[nid] for nid in corners))
        for new_eid, (pid, corners) in enumerate(kept_solids, 1)
    ]
    return Mesh(
        nodes=nodes,
        solids=solids,
        pid=mesh.pid,
        description=f"{mesh.description} symmetry={symmetry}",
    )


def grooved_elliptical_shell_mesh(
    major_axis: float,
    minor_axis: float,
    ring_count: int,
    ring_height: float,
    thickness: float,
    groove_count: int,
    *,
    groove_width: float = 0.3,
    residual_thickness: float = 1.5,
    element_size: float = 1.0,
    origin: object = (0.0, 0.0, 0.0),
    pid: int = 1,
    fragment_pid: int | None = None,
    ligament_pid: int | None = None,
    groove_root_pid: int | None = None,
    symmetry: str = "full",
) -> Mesh:
    """Build a full or quarter grooved elliptical fragment-ring shell.

    ``major_axis`` and ``minor_axis`` are full inner-cavity axes. Grooves are
    spaced uniformly by inner-cavity arc length. Separate inner fragment bodies
    occupy the wall except for an outer continuous ligament of
    ``residual_thickness``.
    """
    major_axis = _positive(major_axis, "major_axis")
    minor_axis = _positive(minor_axis, "minor_axis")
    ring_height = _positive(ring_height, "ring_height")
    thickness = _positive(thickness, "thickness")
    groove_count = int(groove_count)
    ring_count = int(ring_count)
    if groove_count < 4:
        raise ValueError("groove_count must be at least 4")
    if ring_count < 1:
        raise ValueError("ring_count must be at least 1")
    groove_width = _positive(groove_width, "groove_width")
    residual_thickness = _positive(residual_thickness, "residual_thickness")
    if residual_thickness >= thickness:
        raise ValueError("residual_thickness must be smaller than thickness")
    element_size = _positive(element_size, "element_size")
    if symmetry not in {"full", "half-long", "half-short", "quarter"}:
        raise ValueError("symmetry must be full, half-long, half-short, or quarter")
    fragment_pid = pid if fragment_pid is None else int(fragment_pid)
    ligament_pid = pid if ligament_pid is None else int(ligament_pid)
    groove_root_pid = (
        ligament_pid if groove_root_pid is None else int(groove_root_pid)
    )

    semi_major, semi_minor = 0.5 * major_axis, 0.5 * minor_axis
    angles, material_intervals = _groove_angles(
        semi_major,
        semi_minor,
        thickness,
        groove_count,
        groove_width,
        element_size,
    )
    node_count = len(angles)
    fragment_cells = max(1, round(
        (thickness - residual_thickness) / element_size
    ))
    ligament_cells = max(1, round(residual_thickness / element_size))
    fragment_fraction = (thickness - residual_thickness) / thickness
    radial_fractions = [
        fragment_fraction * index / fragment_cells
        for index in range(fragment_cells + 1)
    ]
    radial_fractions.extend(
        fragment_fraction
        + (1.0 - fragment_fraction) * index / ligament_cells
        for index in range(1, ligament_cells + 1)
    )
    ring_cells = max(1, round(ring_height / element_size))

    nodes: dict[int, Vec3] = {}
    solids: list[tuple[int, int, tuple[int, ...]]] = []
    next_node = 1
    next_element = 1

    def add_node(point: tuple[float, float, float]) -> int:
        nonlocal next_node
        nid = next_node
        next_node += 1
        nodes[nid] = point
        return nid

    for ring in range(ring_count):
        layer_ids: list[list[list[int]]] = []
        z_start = ring * ring_height
        for z_index in range(ring_cells + 1):
            z = z_start + ring_height * z_index / ring_cells
            layer: list[list[int]] = []
            for fraction in radial_fractions:
                row = []
                for theta in angles:
                    inner = (semi_major * cos(theta), semi_minor * sin(theta))
                    outer = _offset_point(
                        semi_major, semi_minor, theta, thickness
                    )
                    x, y = _lerp(inner, outer, fraction)
                    row.append(add_node((x, y, z)))
                layer.append(row)
            layer_ids.append(layer)

        for k in range(ring_cells):
            bottom, top = layer_ids[k], layer_ids[k + 1]
            for radial in range(len(radial_fractions) - 1):
                is_outer_ligament = radial >= fragment_cells
                for angular in range(node_count):
                    if not is_outer_ligament and not material_intervals[angular]:
                        continue
                    following = (angular + 1) % node_count
                    corners = (
                        bottom[radial][angular],
                        bottom[radial + 1][angular],
                        bottom[radial + 1][following],
                        bottom[radial][following],
                        top[radial][angular],
                        top[radial + 1][angular],
                        top[radial + 1][following],
                        top[radial][following],
                    )
                    if is_outer_ligament:
                        solid_pid = (
                            ligament_pid
                            if material_intervals[angular]
                            else groove_root_pid
                        )
                    else:
                        solid_pid = fragment_pid
                    solids.append((next_element, solid_pid, corners))
                    next_element += 1

    shift = as_vec3(origin, "origin")
    if shift != (0.0, 0.0, 0.0):
        nodes = {
            nid: (x + shift[0], y + shift[1], z + shift[2])
            for nid, (x, y, z) in nodes.items()
        }
    mesh = Mesh(
        nodes=nodes,
        solids=solids,
        pid=fragment_pid,
        description=(
            f"grooved elliptical shell major={major_axis} minor={minor_axis} "
            f"rings={ring_count}x{ring_height} thickness={thickness} "
            f"grooves={groove_count} groove_width={groove_width} "
            f"residual={residual_thickness} h={element_size} "
            f"symmetry={symmetry}"
        ),
    )
    return _truncate_mesh(mesh, symmetry)
