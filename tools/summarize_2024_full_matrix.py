"""Build the complete 2024 geometry/initiation study and fragment database."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from lasso.dyna import Binout  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from generate_2024_full_matrix import matrix_case_id  # noqa: E402
from generate_grooved_mm_ale_case import (  # noqa: E402
    CAVITY_LENGTH,
    CASES,
    RING_COUNT,
    RING_HEIGHT,
)
from postprocess_elliptical_results import (  # noqa: E402
    FrameData,
    analyze_case,
    configure_matplotlib,
    frame_statistics,
    read_no_sph_activity,
    write_case_outputs,
)
from summarize_fem_ale_calibration import PAPER_POINTS  # noqa: E402


DEFAULT_MATRIX_ROOT = Path(
    r"D:\MyStuff\Research\sim-playground\fem-ale-2024-full-matrix-1203"
)
DEFAULT_E2_ROOT = Path(
    r"D:\MyStuff\Research\sim-playground\fem-ale-2024-E2-initiation-1201"
)
DEFAULT_CENTER_SOURCE = Path(
    r"D:\MyStuff\Research\sim-playground\fem-ale-grooved-2023-1130-v3"
    r"\CAL23-E2-G"
)
TIMES_US = (0.0, 8.0, 10.0, 16.5, 20.0, 40.0, 60.0, 100.0, 150.0)
ANGLES_DEG = (0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0)
SIDE_PART_IDS = (2, 3, 7)
CAP_PART_ID = 6
MODES = ("I", "II", "III", "IV", "V")
MODE_LABELS = {
    "I": "端面中心单点",
    "II": "短轴中点对称双点",
    "III": "长轴中点对称双点",
    "IV": "长短轴中点四点",
    "V": "端面同时起爆",
}
COLORS = ("#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2")


@dataclass(frozen=True)
class Run:
    paper_case: str
    mode: str
    case_id: str
    source_dir: Path
    output_dir: Path


def build_runs(matrix_root: Path, e2_root: Path, center_source: Path) -> list[Run]:
    runs = []
    e2_names = {
        "I": "CAL24-E2-I-center",
        "II": "CAL24-E2-II-minor-double",
        "III": "CAL24-E2-III-major-double",
        "IV": "CAL24-E2-IV-four",
        "V": "CAL24-E2-V-face",
    }
    for mode in MODES:
        identifier = e2_names[mode]
        source = (
            center_source
            if mode == "I"
            else e2_root / identifier
        )
        runs.append(Run("E2", mode, identifier, source, Path(identifier)))
    for case in CASES:
        if case.paper_id == "E2":
            continue
        for mode in MODES:
            identifier = matrix_case_id(case.paper_id, mode)
            runs.append(
                Run(
                    case.paper_id,
                    mode,
                    identifier,
                    matrix_root / identifier,
                    Path(identifier),
                )
            )
    return runs


def solver_status(case_dir: Path) -> tuple[bool, float]:
    text = (case_dir / "lsrun.out.txt").read_text(
        encoding="utf-8", errors="replace"
    )
    normal = bool(
        re.search(
            r"N\s+o\s+r\s+m\s+a\s+l\s+t\s+e\s+r\s+m\s+i\s+n\s+a\s+t\s+i\s+o\s+n",
            text,
        )
    )
    match = re.search(r"Elapsed time\s+(\d+(?:\.\d+)?)\s+seconds", text)
    return normal, float(match.group(1)) if match else float("nan")


def final_frame(result) -> FrameData:
    frames = [frame for frame in result.frames if frame.valid_count]
    if not frames:
        raise ValueError(f"{result.case_name}: no valid frame")
    return frames[-1]


def radial_velocity(frame: FrameData) -> np.ndarray:
    positions = frame.initial_positions[frame.valid]
    velocity = frame.velocities[frame.valid]
    radius = np.hypot(positions[:, 0], positions[:, 1])
    radial = np.zeros_like(radius)
    usable = radius > 1.0e-12
    radial[usable] = (
        positions[usable, 0] * velocity[usable, 0]
        + positions[usable, 1] * velocity[usable, 1]
    ) / radius[usable]
    return radial


def maximum_section_angles(
    frame: FrameData,
) -> tuple[float, float, list[dict[str, float | int]]]:
    if frame.connected is None:
        return float("nan"), float("nan"), []
    initial = frame.connected.initial_positions
    velocity = frame.connected.velocities
    speed = frame.connected.speeds
    azimuth = frame.connected.azimuth0_deg
    radius = np.hypot(initial[:, 0], initial[:, 1])
    radial = (initial[:, 0] * velocity[:, 0] + initial[:, 1] * velocity[:, 1]) / radius
    edges = np.linspace(0.0, CAVITY_LENGTH, RING_COUNT + 1)
    means = []
    for index in range(RING_COUNT):
        selected = (initial[:, 2] >= edges[index]) & (
            initial[:, 2] <= edges[index + 1]
            if index == RING_COUNT - 1
            else initial[:, 2] < edges[index + 1]
        )
        if np.any(selected):
            means.append((float(np.mean(radial[selected])), index))
    if not means:
        return float("nan"), float("nan"), []
    _, ring_index = max(means)
    selected_ring = (initial[:, 2] >= edges[ring_index]) & (
        initial[:, 2] <= edges[ring_index + 1]
        if ring_index == RING_COUNT - 1
        else initial[:, 2] < edges[ring_index + 1]
    )
    rows = []
    for angle in ANGLES_DEG:
        selected = selected_ring & (np.abs(azimuth - angle) <= 7.5)
        rows.append(
            {
                "angle_deg": angle,
                "radial_speed_mps": (
                    float(np.median(radial[selected]))
                    if np.any(selected)
                    else float("nan")
                ),
                "total_speed_mps": (
                    float(np.median(speed[selected]))
                    if np.any(selected)
                    else float("nan")
                ),
                "sample_count": int(np.count_nonzero(selected)),
            }
        )
    return (
        float((edges[ring_index] + edges[ring_index + 1]) / 2.0),
        float(np.mean(radial[selected_ring])),
        rows,
    )


def directional_axial_rows(frame: FrameData, target_angle: float) -> list[dict]:
    if frame.connected is None:
        return []
    initial = frame.connected.initial_positions
    azimuth = frame.connected.azimuth0_deg
    speed = frame.connected.speeds
    selected = (
        (initial[:, 2] >= 0.0)
        & (initial[:, 2] <= CAVITY_LENGTH)
        & (np.abs(azimuth - target_angle) <= 8.0)
    )
    rows = [
        {
            "angle_deg": target_angle,
            "z0_mm": float(initial[index, 2]),
            "azimuth0_deg": float(azimuth[index]),
            "speed_mps": float(speed[index]),
        }
        for index in np.flatnonzero(selected)
    ]
    return sorted(rows, key=lambda row: float(row["z0_mm"]))


def count_cap_activity(d3plot: Path) -> tuple[int, int]:
    counts = read_no_sph_activity(d3plot, (CAP_PART_ID,))
    return int(counts[0]), int(counts[-1])


def final_glstat_energy(path: Path) -> tuple[float, float]:
    text = path.read_text(encoding="utf-8", errors="replace")
    kinetic = re.findall(
        r"^\s*kinetic energy\.+\s+([0-9.E+-]+)",
        text,
        flags=re.MULTILINE,
    )
    ratio = re.findall(
        r"^\s*total energy / initial energy\.+\s+([0-9.E+-]+)",
        text,
        flags=re.MULTILINE,
    )
    total = re.findall(
        r"^\s*total energy\.+\s+([0-9.E+-]+)",
        text,
        flags=re.MULTILINE,
    )
    if not kinetic or not ratio or not total:
        return float("nan"), float("nan")
    final_kinetic = float(kinetic[-1])
    final_total = float(total[-1])
    initial = final_total / float(ratio[-1])
    return final_kinetic, initial


def energy_metrics(case_dir: Path) -> dict[str, float]:
    total_kinetic, initial = final_glstat_energy(case_dir / "glstat")
    binout = Binout(str(case_dir / "binout0000"))
    ids = np.asarray(binout.read("matsum", "ids"), dtype=int)
    kinetic = np.asarray(binout.read("matsum", "kinetic_energy"), dtype=float)[-1]
    by_id = dict(zip(ids.tolist(), kinetic.tolist(), strict=True))
    shell = sum(by_id.get(part_id, 0.0) for part_id in SIDE_PART_IDS)
    cap = by_id.get(CAP_PART_ID, 0.0)
    products = max(total_kinetic - shell - cap, 0.0)
    other = max(initial - total_kinetic, 0.0)
    scale = 100.0 / initial if initial > 0.0 else float("nan")
    return {
        "initial_energy_mj": initial,
        "total_kinetic_energy_mj": total_kinetic,
        "shell_kinetic_energy_mj": shell,
        "cap_kinetic_energy_mj": cap,
        "product_kinetic_energy_mj": products,
        "other_energy_mj": other,
        "shell_energy_pct": shell * scale,
        "cap_energy_pct": cap * scale,
        "product_energy_pct": products * scale,
        "other_energy_pct": other * scale,
    }


def collect_run(run: Run, report_root: Path) -> tuple[dict, list, list, list, list]:
    output_dir = report_root / "cases" / run.case_id
    result = analyze_case(
        case_name=run.case_id,
        kind="no-sph",
        mirror_symmetry=True,
        d3plot=run.source_dir / "d3plot",
        output_dir=output_dir,
        target_times_us=TIMES_US,
        speed_max=6000.0,
        structural_part_ids=SIDE_PART_IDS,
    )
    write_case_outputs(result, TIMES_US)
    final = final_frame(result)
    metadata = json.loads((run.source_dir / "case.json").read_text(encoding="utf-8"))
    normal, elapsed = solver_status(run.source_dir)
    initial_count = int(result.activity_counts[0])
    final_count = int(result.activity_counts[-1])
    max_z, max_section_radial_mean, angle_rows = maximum_section_angles(final)
    major = directional_axial_rows(final, 0.0)
    minor = directional_axial_rows(final, 90.0)
    cap_initial, cap_final = count_cap_activity(run.source_dir / "d3plot")
    stats = frame_statistics(final)
    radial = radial_velocity(final)
    summary = {
        "paper_case": run.paper_case,
        "mode": run.mode,
        "case": run.case_id,
        "description": MODE_LABELS[run.mode],
        "short_long_ratio": metadata["semi_minor_mm"] / metadata["semi_major_mm"],
        "semi_major_mm": metadata["semi_major_mm"],
        "semi_minor_mm": metadata["semi_minor_mm"],
        "thickness_mm": metadata["thickness_mm"],
        "groove_count": metadata["groove_count"],
        "maximum_section_z_mm": max_z,
        "maximum_section_radial_mean_mps": max_section_radial_mean,
        "radial_mean_mps": float(np.mean(radial)),
        "radial_speed_0_mps": angle_rows[0]["radial_speed_mps"],
        "radial_speed_90_mps": angle_rows[-1]["radial_speed_mps"],
        "delta_speed_0_90_pct": (
            100.0
            * (
                float(angle_rows[-1]["radial_speed_mps"])
                / float(angle_rows[0]["radial_speed_mps"])
                - 1.0
            )
        ),
        "connected_fragments_quarter": int(stats["connected_fragment_count"] or 0),
        "equiv_fragments_full": int(stats["connected_fragment_count"] or 0) * 4,
        "active_fraction": final_count / initial_count if initial_count else float("nan"),
        "cap_active_fraction": cap_final / cap_initial if cap_initial else float("nan"),
        **stats,
        "solver_normal": normal,
        "solver_elapsed_s": elapsed,
        **energy_metrics(run.source_dir),
    }
    angle_details = [
        {
            "paper_case": run.paper_case,
            "mode": run.mode,
            "case": run.case_id,
            "short_long_ratio": summary["short_long_ratio"],
            "maximum_section_z_mm": max_z,
            **row,
        }
        for row in angle_rows
    ]
    axial_details = [
        {
            "paper_case": run.paper_case,
            "mode": run.mode,
            "case": run.case_id,
            **row,
        }
        for row in (*major, *minor)
    ]
    time_rows = []
    for frame in result.frames:
        connected = frame.connected
        if connected is None or not len(connected.speeds):
            continue
        initial = connected.initial_positions
        velocity = connected.velocities
        radius = np.hypot(initial[:, 0], initial[:, 1])
        vr = (
            initial[:, 0] * velocity[:, 0]
            + initial[:, 1] * velocity[:, 1]
        ) / radius
        time_rows.append(
            {
                "paper_case": run.paper_case,
                "mode": run.mode,
                "case": run.case_id,
                "time_us": frame.time_ms * 1000.0,
                "fragment_count": len(connected.speeds),
                "speed_median_mps": float(np.median(connected.speeds)),
                "radial_speed_mean_mps": float(np.mean(vr)),
            }
        )
    return summary, angle_details, axial_details, time_rows, minor


def write_csv(path: Path, rows: Sequence[dict], fields: Sequence[str] | None = None) -> None:
    names = list(fields or rows[0])
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=names)
        writer.writeheader()
        writer.writerows({name: row.get(name, "") for name in names} for row in rows)


def expand_fragment_metrics(
    case: str,
    paper_case: str,
    mode: str,
    connected_csv: Path,
    groove_count: int,
) -> list[dict]:
    with connected_csv.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        return []
    final_time = max(float(row["time_us"]) for row in rows)
    rows = [
        row
        for row in rows
        if abs(float(row["time_us"]) - final_time) < 1e-9
        and 0.0 <= float(row["z0_mm"]) <= CAVITY_LENGTH
    ]
    by_ring: dict[int, list[dict]] = {}
    for row in rows:
        ring = min(
            RING_COUNT,
            max(1, int(float(row["z0_mm"]) // RING_HEIGHT) + 1),
        )
        by_ring.setdefault(ring, []).append(row)
    output = []
    quarter_fragments = groove_count // 4
    for ring, ring_rows in sorted(by_ring.items()):
        ring_rows.sort(key=lambda row: float(row["azimuth0_deg"]))
        sector_count = len(ring_rows)
        for sector, row in enumerate(ring_rows, 1):
            if sector_count != quarter_fragments:
                # Still retain the actual quarter-map rank when a ring lost a fragment.
                sector_count = max(sector_count, sector)
            x0 = float(row["x0_mm"])
            y0 = float(row["y0_mm"])
            z0 = float(row["z0_mm"])
            vx = float(row["vx_mps"])
            vy = float(row["vy_mps"])
            vz = float(row["vz_mps"])
            radius = math.hypot(x0, y0)
            if radius <= 1.0e-12:
                continue
            nx, ny = x0 / radius, y0 / radius
            radial_speed = vx * nx + vy * ny
            tangential_speed = vx * (-ny) + vy * nx
            speed = math.sqrt(vx * vx + vy * vy + vz * vz)
            normal_angle = math.degrees(math.acos(np.clip(radial_speed / speed, -1.0, 1.0)))
            velocity_azimuth = math.degrees(math.atan2(vy, vx)) % 360.0
            velocity_polar = math.degrees(
                math.acos(np.clip(vz / speed, -1.0, 1.0))
            )
            copies = (
                ("Q1", 1.0, 1.0, sector),
                ("Q2", -1.0, 1.0, 2 * quarter_fragments - sector + 1),
                ("Q3", -1.0, -1.0, 2 * quarter_fragments + sector),
                ("Q4", 1.0, -1.0, 4 * quarter_fragments - sector + 1),
            )
            for copy, sx, sy, full_index in copies:
                output.append(
                    {
                        "paper_case": paper_case,
                        "mode": mode,
                        "case": case,
                        "ring_index": ring,
                        "circumferential_index_quarter": sector,
                        "circumferential_index_full": full_index,
                        "fragment_uid_full": f"R{ring:02d}_C{full_index:02d}",
                        "symmetry_copy": copy,
                        "quarter_fragment_id": int(row["fragment_id"]),
                        "element_count": int(row["element_count"]),
                        "x0_mm": sx * x0,
                        "y0_mm": sy * y0,
                        "z0_mm": z0,
                        "r0_mm": radius,
                        "azimuth0_deg": math.degrees(
                            math.atan2(sy * y0, sx * x0)
                        ) % 360.0,
                        "normal_x": sx * nx,
                        "normal_y": sy * ny,
                        "normal_z": 0.0,
                        "x_mm": sx * float(row["x_mm"]),
                        "y_mm": sy * float(row["y_mm"]),
                        "z_mm": float(row["z_mm"]),
                        "vx_mps": sx * vx,
                        "vy_mps": sy * vy,
                        "vz_mps": vz,
                        "speed_mps": speed,
                        "radial_speed_mps": radial_speed,
                        "tangential_speed_mps": sy * tangential_speed,
                        "axial_speed_mps": vz,
                        "velocity_azimuth_deg": velocity_azimuth,
                        "velocity_polar_from_z_deg": velocity_polar,
                        "angle_to_radial_normal_deg": normal_angle,
                    }
                )
    return output


def fragment_column_velocity_rows(
    fragment_rows: Sequence[dict],
) -> list[dict]:
    quarter_rows = [
        row for row in fragment_rows if row["symmetry_copy"] == "Q1"
    ]
    grouped: dict[tuple[str, str, int], list[dict]] = {}
    for row in quarter_rows:
        key = (
            str(row["paper_case"]),
            str(row["mode"]),
            int(row["circumferential_index_quarter"]),
        )
        grouped.setdefault(key, []).append(row)
    output = []
    for (paper_case, mode, column), rows in sorted(grouped.items()):
        radial = np.asarray(
            [float(row["radial_speed_mps"]) for row in rows],
            dtype=float,
        )
        total = np.asarray(
            [float(row["speed_mps"]) for row in rows],
            dtype=float,
        )
        azimuth = np.asarray(
            [float(row["azimuth0_deg"]) for row in rows],
            dtype=float,
        )
        output.append(
            {
                "paper_case": paper_case,
                "mode": mode,
                "column_index_quarter": column,
                "mean_initial_azimuth_deg": float(np.mean(azimuth)),
                "axial_ring_sample_count": len(rows),
                "radial_speed_mean_mps": float(np.mean(radial)),
                "radial_speed_median_mps": float(np.median(radial)),
                "radial_speed_max_mps": float(np.max(radial)),
                "total_speed_mean_mps": float(np.mean(total)),
                "total_speed_max_mps": float(np.max(total)),
            }
        )
    return output


def plot_fragment_column_velocity(rows: Sequence[dict], path: Path) -> None:
    paper_ids = [case.paper_id for case in CASES]
    fig, axes = plt.subplots(2, 3, figsize=(13.0, 8.5), constrained_layout=True)
    for axis, paper_id in zip(axes.flat, paper_ids, strict=False):
        for color, mode in zip(COLORS, MODES, strict=True):
            selected = [
                row for row in rows
                if row["paper_case"] == paper_id and row["mode"] == mode
            ]
            axis.plot(
                [row["mean_initial_azimuth_deg"] for row in selected],
                [row["radial_speed_max_mps"] for row in selected],
                "o-",
                color=color,
                ms=3,
                lw=1.2,
                label=mode,
            )
        axis.set_title(paper_id)
        axis.set_xlabel("初始方位角 θ / °")
        axis.set_ylabel("破片列最大径向速度 / (m s$^{-1}$)")
        axis.grid(color="0.9")
    axes.flat[-1].axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(handles, labels, loc="center", frameon=False)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_initiation_modes(path: Path) -> None:
    case = next(case for case in CASES if case.paper_id == "E2")
    from generate_2024_full_matrix import detonation_points

    fig, axes = plt.subplots(1, 5, figsize=(14.0, 3.5), constrained_layout=True)
    theta = np.linspace(0.0, 2.0 * np.pi, 500)
    for axis, mode in zip(axes, MODES, strict=True):
        axis.plot(
            case.semi_major * np.cos(theta),
            case.semi_minor * np.sin(theta),
            color="0.35",
        )
        points = detonation_points(mode, 1.0, case)
        axis.scatter(
            [point[0] for point in points],
            [point[1] for point in points],
            s=24,
            color="#e45756",
            zorder=3,
        )
        axis.axhline(0, color="0.85", lw=0.7)
        axis.axvline(0, color="0.85", lw=0.7)
        axis.set_aspect("equal")
        axis.set_title(f"{mode}：{MODE_LABELS[mode]}", fontsize=9)
        axis.set_xlim(-1.08 * case.semi_major, 1.08 * case.semi_major)
        axis.set_ylim(-1.08 * case.semi_minor, 1.08 * case.semi_minor)
        axis.set_xlabel("x / mm")
    axes[0].set_ylabel("y / mm")
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_expansion_snapshots(case_dir: Path, path: Path) -> None:
    point_csv = case_dir / "fragment_points.csv"
    with point_csv.open(encoding="utf-8", newline="") as stream:
        all_rows = list(csv.DictReader(stream))
    times = sorted({float(row["time_us"]) for row in all_rows})
    targets = (0.0, 16.5, 40.0)
    selected_times = [
        min(times, key=lambda value: abs(value - target))
        for target in targets
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.0), constrained_layout=True)
    for axis, selected_time in zip(axes, selected_times, strict=True):
        rows = [
            row for row in all_rows
            if abs(float(row["time_us"]) - selected_time) < 1e-9
            and row["valid"] == "True"
        ]
        x = np.asarray([float(row["x_mm"]) for row in rows])
        y = np.asarray([float(row["y_mm"]) for row in rows])
        speed = np.asarray([float(row["speed_mps"]) for row in rows])
        xx = np.concatenate((x, -x, x, -x))
        yy = np.concatenate((y, y, -y, -y))
        ss = np.tile(speed, 4)
        axis.scatter(xx, yy, c=ss, cmap="jet", s=2.5, vmin=0.0, vmax=2000.0)
        axis.set_aspect("equal")
        axis.set_title(f"t = {selected_time:.1f} μs")
        axis.set_xlabel("x / mm")
        axis.set_ylabel("y / mm")
        axis.grid(color="0.92")
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_center_validation(rows: Sequence[dict], path: Path) -> None:
    paper_ids = [case.paper_id for case in CASES]
    paper_key = {case.paper_id: case.case_id for case in CASES}
    fig, axes = plt.subplots(2, 3, figsize=(12.6, 8.0), constrained_layout=True)
    for axis, paper_id in zip(axes.flat, paper_ids, strict=False):
        simulated = sorted(
            (
                row for row in rows
                if row["paper_case"] == paper_id and row["mode"] == "I"
            ),
            key=lambda row: row["angle_deg"],
        )
        points = PAPER_POINTS[paper_key[paper_id]]
        paper_angles = np.asarray([point[0] for point in points])
        paper_speeds = np.asarray([point[1] for point in points])
        sim_angles = np.asarray([row["angle_deg"] for row in simulated])
        sim_speeds = np.asarray(
            [row["radial_speed_mps"] for row in simulated]
        )
        axis.plot(
            sim_angles,
            sim_speeds,
            "o-",
            color="#4c78a8",
            label="FEM + MM-ALE",
        )
        axis.scatter(
            paper_angles,
            paper_speeds,
            marker="s",
            color="#e45756",
            label="2023 experiment",
            zorder=3,
        )
        interpolated = np.interp(paper_angles, sim_angles, sim_speeds)
        errors = 100.0 * (interpolated / paper_speeds - 1.0)
        axis.set_title(
            f"{paper_id} (μ={CASES[paper_ids.index(paper_id)].semi_minor / CASES[paper_ids.index(paper_id)].semi_major:.2f})"
        )
        axis.text(
            0.03,
            0.04,
            f"mean |error|={np.mean(np.abs(errors)):.1f}%",
            transform=axis.transAxes,
            fontsize=8,
        )
        axis.set_xticks(np.arange(0.0, 91.0, 15.0))
        axis.set_xlabel("初始方位角 θ / °")
        axis.set_ylabel("径向速度 / (m s$^{-1}$)")
        axis.grid(color="0.9")
    axes.flat[-1].axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(handles, labels, loc="center", frameon=False)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_ratio_delta(rows: Sequence[dict], path: Path) -> None:
    ratios = {case.paper_id: case.semi_minor / case.semi_major for case in CASES}
    fig, axis = plt.subplots(figsize=(8.4, 5.2), constrained_layout=True)
    for color, mode in zip(COLORS, MODES, strict=True):
        selected = sorted(
            (row for row in rows if row["mode"] == mode),
            key=lambda row: ratios[row["paper_case"]],
        )
        axis.plot(
            [ratios[row["paper_case"]] for row in selected],
            [row["delta_speed_0_90_pct"] for row in selected],
            "o-",
            color=color,
            label=mode,
        )
    axis.axhline(0.0, color="0.5", lw=0.8)
    axis.set_xlabel("短/长轴比 μ")
    axis.set_ylabel("Δv/v0（90°相对0°） / %")
    axis.grid(color="0.9")
    axis.legend(frameon=False, ncol=2)
    axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_max_section_summary(rows: Sequence[dict], path: Path) -> None:
    paper_ids = [case.paper_id for case in CASES]
    ratios = {case.paper_id: case.semi_minor / case.semi_major for case in CASES}
    fig, axis = plt.subplots(figsize=(8.4, 5.2), constrained_layout=True)
    for color, mode in zip(COLORS, MODES, strict=True):
        selected = sorted(
            (row for row in rows if row["mode"] == mode),
            key=lambda row: ratios[row["paper_case"]],
        )
        axis.plot(
            [ratios[row["paper_case"]] for row in selected],
            [row["maximum_section_radial_mean_mps"] for row in selected],
            "o-",
            color=color,
            label=mode,
        )
    axis.set_xlabel("短/长轴比 μ")
    axis.set_ylabel("最大速度截面平均径向速度 / (m s$^{-1}$)")
    axis.set_title("不同截面与起爆方式的最大速度截面平均径向速度")
    axis.grid(color="0.9")
    axis.legend(frameon=False, ncol=2)
    axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def fragment_distribution_rows(fragment_rows: Sequence[dict]) -> list[dict]:
    quarter = [row for row in fragment_rows if row["symmetry_copy"] == "Q1"]
    output = []
    edges = np.arange(0.0, 90.0 + 15.0, 15.0)
    for paper_id in [case.paper_id for case in CASES]:
        for mode in MODES:
            selected = [
                row for row in quarter
                if row["paper_case"] == paper_id and row["mode"] == mode
            ]
            angles = np.asarray([row["azimuth0_deg"] for row in selected])
            for index in range(len(edges) - 1):
                count = int(np.count_nonzero(
                    (angles >= edges[index]) & (angles < edges[index + 1])
                ))
                output.append(
                    {
                        "paper_case": paper_id,
                        "mode": mode,
                        "angle_start_deg": edges[index],
                        "angle_end_deg": edges[index + 1],
                        "quarter_fragment_count": count,
                        "full_equivalent_count": count * 4,
                    }
                )
    return output


def plot_fragment_distribution(rows: Sequence[dict], path: Path) -> None:
    paper_ids = [case.paper_id for case in CASES]
    matrix = np.zeros((len(paper_ids) * len(MODES), 6), dtype=float)
    labels = []
    for paper_index, paper_id in enumerate(paper_ids):
        for mode_index, mode in enumerate(MODES):
            row_index = paper_index * len(MODES) + mode_index
            labels.append(f"{paper_id}-{mode}")
            selected = [
                row for row in rows
                if row["paper_case"] == paper_id and row["mode"] == mode
            ]
            matrix[row_index] = [
                row["full_equivalent_count"] for row in selected
            ]
    fig, axis = plt.subplots(figsize=(8.4, 10.0), constrained_layout=True)
    image = axis.imshow(matrix, aspect="auto", cmap="YlGnBu")
    axis.set_xticks(
        np.arange(6),
        ["0–15", "15–30", "30–45", "45–60", "60–75", "75–90"],
    )
    axis.set_yticks(np.arange(len(labels)), labels, fontsize=7)
    axis.set_xlabel("初始方位角区间 / °")
    axis.set_title("150 μs 刻槽破片全周等效数量分布")
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                f"{int(matrix[row, column])}",
                ha="center",
                va="center",
                fontsize=6,
            )
    fig.colorbar(image, ax=axis, label="破片数量")
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_axial_matrix(rows: Sequence[dict], target_angle: float, path: Path) -> None:
    paper_ids = [case.paper_id for case in CASES]
    fig, axes = plt.subplots(2, 3, figsize=(13.0, 8.5), constrained_layout=True)
    for axis, paper_id in zip(axes.flat, paper_ids, strict=False):
        for color, mode in zip(COLORS, MODES, strict=True):
            selected = sorted(
                (
                    row for row in rows
                    if row["paper_case"] == paper_id
                    and row["mode"] == mode
                    and row["angle_deg"] == target_angle
                ),
                key=lambda row: row["z0_mm"],
            )
            axis.plot(
                [row["z0_mm"] for row in selected],
                [row["speed_mps"] for row in selected],
                "o-",
                color=color,
                ms=3,
                lw=1.2,
                label=mode,
            )
        axis.set_title(paper_id)
        axis.set_xlabel(r"初始轴向位置 $z_0$ / mm")
        axis.set_ylabel("破片总速度 / (m s$^{-1}$)")
        axis.grid(color="0.9")
    axes.flat[-1].axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(handles, labels, loc="center", frameon=False)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_energy_allocation(rows: Sequence[dict], path: Path) -> None:
    paper_ids = [case.paper_id for case in CASES]
    fig, axes = plt.subplots(1, 5, figsize=(15.0, 5.2), constrained_layout=True)
    categories = (
        ("shell_energy_pct", "壳体", "#4c78a8"),
        ("cap_energy_pct", "端盖", "#f58518"),
        ("product_energy_pct", "爆轰产物", "#54a24b"),
        ("other_energy_pct", "其他", "#b8b8b8"),
    )
    for axis, mode in zip(axes, MODES, strict=True):
        selected = [
            next(row for row in rows if row["paper_case"] == paper_id and row["mode"] == mode)
            for paper_id in paper_ids
        ]
        bottom = np.zeros(len(paper_ids))
        for field, label, color in categories:
            values = np.asarray(
                [float(row[field]) for row in selected],
                dtype=float,
            )
            axis.bar(
                np.arange(len(paper_ids)),
                values,
                bottom=bottom,
                color=color,
                label=label,
            )
            bottom += values
        axis.set_xticks(np.arange(len(paper_ids)), paper_ids)
        axis.set_ylim(0.0, 100.0)
        axis.set_title(f"{mode}：{MODE_LABELS[mode]}", fontsize=9)
        axis.set_ylabel("初始能量占比 / %")
        axis.grid(axis="y", color="0.9")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.05),
        ncol=4,
        frameon=False,
    )
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_ale_sensitivity(path: Path) -> None:
    angles = np.asarray([0.0, 22.5, 45.0, 67.5, 90.0])
    speeds = {
        "2.0 mm": np.asarray([1333.6, 1475.7, 1582.2, 1636.3, 1583.1]),
        "1.5 mm": np.asarray([1314.6, 1442.5, 1503.9, 1596.3, 1431.8]),
        "1.0 mm": np.asarray([1131.3, 1267.7, 1320.8, 1374.8, 1198.7]),
    }
    fig, axis = plt.subplots(figsize=(7.8, 4.8), constrained_layout=True)
    for color, (label, values) in zip(COLORS, speeds.items(), strict=False):
        axis.plot(angles, values, "o-", color=color, label=label)
    axis.set_xlabel("初始方位角 θ / °")
    axis.set_ylabel("速度 / (m s$^{-1}$)")
    axis.set_title("E1 ALE网格敏感性（本项目数据）")
    axis.set_xticks(angles)
    axis.grid(color="0.9")
    axis.legend(frameon=False)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_time_curves(rows: Sequence[dict], path: Path) -> None:
    fig, axis = plt.subplots(figsize=(8.4, 5.2), constrained_layout=True)
    for color, mode in zip(COLORS, MODES, strict=True):
        selected = [
            row for row in rows
            if row["paper_case"] == "E2" and row["mode"] == mode
        ]
        axis.plot(
            [row["time_us"] for row in selected],
            [row["speed_median_mps"] for row in selected],
            "o-",
            color=color,
            label=mode,
        )
    axis.set_xlabel("时间 / μs")
    axis.set_ylabel("连通破片速度中位数 / (m s$^{-1}$)")
    axis.grid(color="0.9")
    axis.legend(frameon=False, ncol=2)
    axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_readme(rows: Sequence[dict], path: Path) -> None:
    lines = [
        "# 2024 椭圆截面战斗部完整起爆矩阵",
        "",
        "本报告覆盖 E1、E2、E3、E4、C1 五种短长轴比与 I–V 五种起爆方式，共25组。"
        "全部为 1/4 FEM + MM-ALE、1 mm 结构网格、2 mm ALE、8 MPI、150 μs。",
        "",
        "## 汇总数据",
        "",
        "| 截面 | 方式 | Δv(0°→90°) | 最大速度截面径向平均速度 | 壳碎片* | 端盖存活率 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['paper_case']} | {row['mode']} | "
            f"{row['delta_speed_0_90_pct']:+.1f}% | "
            f"{row['maximum_section_radial_mean_mps']:.1f} | "
            f"{row['equiv_fragments_full']} | "
            f"{row['cap_active_fraction']:.1%} |"
        )
    lines.extend(
        [
            "",
            "\\* 壳体连通块数按1/4模型识别后乘4。",
            "",
            "## 论文图重绘",
            "",
            "| 论文内容 | 本报告对应图 | 说明 |",
            "| --- | --- | --- |",
            "| 网格敏感性 | `fig02_ale_sensitivity.png` | 论文为 SPH 粒子尺寸；本项目为 ALE 尺寸 |",
            "| 仿真—实验速度对照 | `fig03_center_validation.png` | 中心起爆，对应2023试验测点 |",
            "| 起爆方式布置 | `fig04_initiation_modes.png` | 由本批 deck 的起爆点重绘 |",
            "| 壳体膨胀过程 | `fig05_expansion_snapshots.png` | E2中心起爆，速度场替代论文压力场 |",
            "| 径向速度分布 | `fig06_radial_velocity_matrix.png` | 五截面×五方式 |",
            "| 最大速度截面平均速度 | `fig08_max_section_mean_speed.png` | 五截面×五方式 |",
            "| 轴向速度分布 | `fig10/f11_*` | 短轴/长轴方向 |",
            "| 椭圆度对Δv影响 | `fig13_delta_vs_ratio.png` | 五方式 |",
            "| E2加速过程 | `fig14_e2_acceleration.png` | 连通破片速度中位数随时间的演化 |",
            "| 破片角分布 | `fig15_fragment_distribution.png` | 150 μs，全周等效数量 |",
            "| 能量分配 | `fig16_energy_allocation.png` | 由 glstat 与 matsum 重构，存在口径差异 |",
            "",
            "### 附图：中心起爆仿真与2023实验对照",
            "",
            "![中心起爆实验验证](fig03_center_validation.png)",
            "",
            "### 附图：ALE网格敏感性",
            "",
            "![ALE网格敏感性](fig02_ale_sensitivity.png)",
            "",
            "### 附图：五种起爆方式",
            "",
            "![起爆方式布置](fig04_initiation_modes.png)",
            "",
            "### 附图：E2壳体膨胀过程",
            "",
            "![壳体膨胀过程](fig05_expansion_snapshots.png)",
            "",
            "### 附图1：各周向破片列的最大径向速度分布",
            "",
            "每个数据点对应一个周向破片列：对该列20个轴向碎片环中的连通破片径向速度取最大值，"
            "再以该列碎片质心的平均初始方位角为横坐标。因此每条曲线的点数等于该截面的"
            "1/4模型刻槽列数：E1为11、E2/E3为9、E4/C1为8。",
            "",
            "![各破片列最大径向速度分布](fig06_radial_velocity_matrix.png)",
            "",
            "### 附图2：不同截面与起爆方式的最大速度截面平均速度",
            "",
            "先对20个轴向碎片环分别计算连通破片的平均径向速度，选出平均径向速度最大的"
            "轴向截面，再统计该截面上的破片径向平均速度。",
            "",
            "![最大速度截面平均径向速度](fig08_max_section_mean_speed.png)",
            "",
            "### 附图：椭圆度对长短轴速度差的影响",
            "",
            "![椭圆度对速度差影响](fig13_delta_vs_ratio.png)",
            "",
            "### 附图3：长轴方向轴向速度分布",
            "",
            "![长轴轴向分布](fig11_major_axis_axial_speed.png)",
            "",
            "### 附图4：短轴方向轴向速度分布",
            "",
            "![短轴轴向分布](fig10_minor_axis_axial_speed.png)",
            "",
            "### 附图5：E2 破片速度加速过程",
            "",
            "![速度加速过程](fig14_e2_acceleration.png)",
            "",
            "### 附图：150 μs刻槽破片角分布",
            "",
            "![破片角分布](fig15_fragment_distribution.png)",
            "",
            "### 附图：能量分配",
            "",
            "![能量分配](fig16_energy_allocation.png)",
            "",
            "## 刻槽破片明细",
            "",
            "`grooved_fragment_metrics.csv` 按 1/4 模型识别刻槽破片，并按 x/y 两个对称面展开为完整全周。"
            "字段包含：轴向环序数、1/4 周向序数、全周序数、初始坐标和极坐标、最终位置、"
            "最终速度矢量、速度大小、方位角、极角、径向/切向/轴向速度，以及速度与局部径向法向的夹角。",
            "",
            "## 解释边界",
            "",
            "- 当前采用 2023 几何、45钢等效 Plastic-Kinematic 和按 PART 指定 FS；不是论文完整的 J-C+Mott/SPH 方法。",
            "- ALE 2 mm 尚未网格无关。",
            "- 最大速度截面速度使用连通破片质心统计；角向曲线按 15° 目标角、±7.5° 扇区抽样。",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix-root", type=Path, default=DEFAULT_MATRIX_ROOT)
    parser.add_argument("--e2-root", type=Path, default=DEFAULT_E2_ROOT)
    parser.add_argument("--center-source", type=Path, default=DEFAULT_CENTER_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_MATRIX_ROOT / "study-report")
    args = parser.parse_args(argv)
    matrix_root = args.matrix_root.resolve()
    e2_root = args.e2_root.resolve()
    center_source = args.center_source.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()
    runs = build_runs(matrix_root, e2_root, center_source)
    summaries = []
    angles = []
    axial = []
    history = []
    fragment_rows = []
    by_paper = {case.paper_id: case for case in CASES}
    for run in runs:
        print(f"processing {run.case_id}", flush=True)
        summary, angle_rows, axial_rows, time_rows, _ = collect_run(run, output)
        summaries.append(summary)
        angles.extend(angle_rows)
        axial.extend(axial_rows)
        history.extend(time_rows)
        fragment_rows.extend(
            expand_fragment_metrics(
                run.case_id,
                run.paper_case,
                run.mode,
                output / "cases" / run.case_id / "connected_fragments.csv",
                by_paper[run.paper_case].groove_count,
            )
        )
    write_csv(output / "matrix_summary.csv", summaries)
    write_csv(output / "radial_velocity_matrix.csv", angles)
    write_csv(output / "axial_velocity_matrix.csv", axial)
    write_csv(output / "velocity_history.csv", history)
    write_csv(output / "grooved_fragment_metrics.csv", fragment_rows)
    column_velocity = fragment_column_velocity_rows(fragment_rows)
    write_csv(
        output / "fragment_column_velocity.csv",
        column_velocity,
    )
    plot_fragment_column_velocity(
        column_velocity,
        output / "fig06_radial_velocity_matrix.png",
    )
    plot_center_validation(angles, output / "fig03_center_validation.png")
    plot_initiation_modes(output / "fig04_initiation_modes.png")
    plot_expansion_snapshots(
        output / "cases" / "CAL24-E2-I-center",
        output / "fig05_expansion_snapshots.png",
    )
    plot_max_section_summary(summaries, output / "fig08_max_section_mean_speed.png")
    plot_ratio_delta(summaries, output / "fig13_delta_vs_ratio.png")
    plot_axial_matrix(axial, 0.0, output / "fig11_major_axis_axial_speed.png")
    plot_axial_matrix(axial, 90.0, output / "fig10_minor_axis_axial_speed.png")
    plot_time_curves(history, output / "fig14_e2_acceleration.png")
    distribution = fragment_distribution_rows(fragment_rows)
    write_csv(output / "fragment_angular_distribution.csv", distribution)
    plot_fragment_distribution(
        distribution, output / "fig15_fragment_distribution.png"
    )
    plot_energy_allocation(
        summaries, output / "fig16_energy_allocation.png"
    )
    plot_ale_sensitivity(output / "fig02_ale_sensitivity.png")
    write_readme(summaries, output / "README.md")
    print(f"wrote 2024 full-matrix report to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
