"""Build the five-mode E2 initiation study report.

The report keeps the structure and material model fixed and changes only the
LS-DYNA ``*INITIAL_DETONATION`` locations.  It combines mode I, which was run
as the center-initiated E2 calibration case, with modes II--V generated from
the 2024 initiation matrix.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from generate_2024_initiation_cases import VARIANTS  # noqa: E402
from generate_grooved_mm_ale_case import (  # noqa: E402
    CAVITY_LENGTH,
    CASES,
    RING_HEIGHT,
    RING_COUNT,
)
from postprocess_elliptical_results import (  # noqa: E402
    FrameData,
    analyze_case,
    configure_matplotlib,
    frame_statistics,
    write_case_outputs,
)


DEFAULT_ROOT = Path(
    r"D:\MyStuff\Research\sim-playground\fem-ale-2024-E2-initiation-1201"
)
DEFAULT_CENTER_CASE = Path(
    r"D:\MyStuff\Research\sim-playground\fem-ale-grooved-2023-1130-v3\CAL23-E2-G"
)
TIMES_US = (0.0, 8.0, 10.0, 20.0, 40.0, 60.0, 100.0, 130.0, 150.0)
ANGLES_DEG = (0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0)
SHELL_PART_IDS = (2, 3, 7)
CAP_PART_ID = 6
SHELL_DENSITY_G_MM3 = 7.85e-3
E2 = next(case for case in CASES if case.paper_id == "E2")

MODE_LABELS = {
    "I": "端面中心单点",
    "II": "短轴中点对称双点",
    "III": "长轴中点对称双点",
    "IV": "长短轴中点四点",
    "V": "端面同时起爆",
}


@dataclass(frozen=True)
class RunSpec:
    mode: str
    case_id: str
    case_dir: Path


def run_specs(root: Path, center_case: Path) -> list[RunSpec]:
    """Resolve all five runs, reusing the 2023 E2 center-point result."""
    specs: list[RunSpec] = []
    for variant in VARIANTS:
        case_dir = center_case if variant.mode == "I" else root / variant.case_id
        specs.append(RunSpec(variant.mode, variant.case_id, case_dir))
    return specs


def solver_status(case_dir: Path) -> tuple[bool, float]:
    log = case_dir / "lsrun.out.txt"
    if not log.is_file():
        return False, float("nan")
    text = log.read_text(encoding="utf-8", errors="replace")
    normal = bool(
        re.search(
            r"N\s+o\s+r\s+m\s+a\s+l\s+t\s+e\s+r\s+m\s+i\s+n\s+a\s+t\s+i\s+o\s+n",
            text,
        )
    )
    elapsed_match = re.search(r"Elapsed time\s+(\d+(?:\.\d+)?)\s+seconds", text)
    elapsed = float(elapsed_match.group(1)) if elapsed_match else float("nan")
    return normal, elapsed


def final_frame(result) -> FrameData:
    usable = [frame for frame in result.frames if frame.valid_count]
    if not usable:
        raise ValueError(f"{result.case_name}: no valid post-processing frame")
    return usable[-1]


def radial_velocity(frame: FrameData) -> np.ndarray:
    """Return the outward radial component for every valid shell element."""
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


def ring_edges() -> np.ndarray:
    return np.linspace(0.0, CAVITY_LENGTH, RING_COUNT + 1)


def ring_profile(frame: FrameData) -> list[dict[str, float | int]]:
    """Summarize each controlled-fragment ring by its initial axial position."""
    valid = frame.valid
    z0 = frame.initial_positions[valid, 2]
    radial = radial_velocity(frame)
    axial = frame.velocities[valid, 2]
    speed = frame.speeds[valid]
    edges = ring_edges()
    rows: list[dict[str, float | int]] = []
    for index in range(RING_COUNT):
        selected = (z0 >= edges[index]) & (
            z0 < edges[index + 1] if index < RING_COUNT - 1 else z0 <= edges[index + 1]
        )
        count = int(np.count_nonzero(selected))
        rows.append(
            {
                "ring": index + 1,
                "z_start_mm": float(edges[index]),
                "z_end_mm": float(edges[index + 1]),
                "z_center_mm": float((edges[index] + edges[index + 1]) / 2.0),
                "distance_from_nondetonation_end_mm": float(
                    CAVITY_LENGTH - (edges[index] + edges[index + 1]) / 2.0
                ),
                "count": count,
                "radial_mean_mps": (
                    float(np.mean(radial[selected])) if count else float("nan")
                ),
                "radial_median_mps": (
                    float(np.median(radial[selected])) if count else float("nan")
                ),
                "axial_mean_mps": (
                    float(np.mean(axial[selected])) if count else float("nan")
                ),
                "speed_mean_mps": (
                    float(np.mean(speed[selected])) if count else float("nan")
                ),
            }
        )
    return rows


def angular_profile(frame: FrameData) -> list[dict[str, float | int]]:
    angles = frame.azimuth0_deg[frame.valid]
    radial = radial_velocity(frame)
    total = frame.speeds[frame.valid]
    rows = []
    for angle in ANGLES_DEG:
        difference = np.abs(angles - angle)
        selected = difference <= 5.0
        if not np.any(selected):
            selected = difference <= 7.5
        if not np.any(selected):
            selected = difference <= 10.0
        rows.append(
            {
                "angle_deg": angle,
                "radial_speed_mps": (
                    float(np.median(radial[selected]))
                    if np.any(selected)
                    else float("nan")
                ),
                "total_speed_mps": (
                    float(np.median(total[selected]))
                    if np.any(selected)
                    else float("nan")
                ),
                "sample_count": int(np.count_nonzero(selected)),
            }
        )
    return rows


def connected_size_percentiles(frame: FrameData) -> tuple[float, float, float, float]:
    if frame.connected is None or not len(frame.connected.element_counts):
        return (float("nan"),) * 4
    counts = frame.connected.element_counts.astype(float)
    return tuple(float(value) for value in np.quantile(counts, [0.0, 0.5, 0.95, 1.0]))


def make_cap_metrics(case_dir: Path, output_dir: Path) -> dict[str, float | int]:
    result = analyze_case(
        case_name=f"{case_dir.name} end caps",
        kind="no-sph",
        mirror_symmetry=True,
        d3plot=case_dir / "d3plot",
        output_dir=output_dir,
        target_times_us=(0.0, 150.0),
        speed_max=6000.0,
        structural_part_ids=(CAP_PART_ID,),
    )
    initial = result.frames[0].active_count
    final = final_frame(result)
    initial_connected = (
        len(result.frames[0].connected.element_counts)
        if result.frames[0].connected is not None
        else 0
    )
    final_connected = (
        len(final.connected.element_counts) if final.connected is not None else 0
    )
    return {
        "cap_initial_elements": initial,
        "cap_active_elements": final.active_count,
        "cap_active_fraction": final.active_count / initial if initial else float("nan"),
        "cap_connected_fragments_quarter": final_connected,
        "cap_fragment_increase": max(final_connected - initial_connected, 0),
        "cap_speed_mean_mps": float(np.mean(final.speeds[final.valid])),
        "cap_speed_median_mps": float(np.median(final.speeds[final.valid])),
    }


def collect_run(
    spec: RunSpec,
    report_root: Path,
    *,
    include_caps: bool,
) -> tuple[dict, list[dict], list[dict], list[dict]]:
    output_dir = report_root / "cases" / spec.case_id
    result = analyze_case(
        case_name=spec.case_id,
        kind="no-sph",
        mirror_symmetry=True,
        d3plot=spec.case_dir / "d3plot",
        output_dir=output_dir,
        target_times_us=TIMES_US,
        speed_max=6000.0,
        structural_part_ids=SHELL_PART_IDS,
    )
    write_case_outputs(result, TIMES_US)
    frame = final_frame(result)
    stats = frame_statistics(frame)
    radial = radial_velocity(frame)
    rings = ring_profile(frame)
    angles = angular_profile(frame)
    near_ignition_long_axis = (
        (frame.initial_positions[frame.valid, 2] <= 0.25 * CAVITY_LENGTH)
        & (frame.azimuth0_deg[frame.valid] <= 20.0)
    )
    valid_rings = [row for row in rings if int(row["count"]) > 0]
    maximum_ring = max(valid_rings, key=lambda row: float(row["radial_mean_mps"]))
    p0, p50, p95, pmax = connected_size_percentiles(frame)
    normal, elapsed = solver_status(spec.case_dir)
    initial_count = int(result.activity_counts[0])
    final_count = int(result.activity_counts[-1])
    metadata = json.loads((spec.case_dir / "case.json").read_text(encoding="utf-8"))
    detonation_points = metadata.get("detonation_points", [(0.0, 0.0, 1.0)])
    predicted_full = E2.groove_count * RING_COUNT
    connected_quarter = int(stats["connected_fragment_count"] or 0)
    cap = (
        make_cap_metrics(
            spec.case_dir,
            report_root / "cases" / spec.case_id / "end-caps",
        )
        if include_caps
        else {
            "cap_initial_elements": 0,
            "cap_active_elements": 0,
            "cap_active_fraction": float("nan"),
            "cap_connected_fragments_quarter": 0,
            "cap_fragment_increase": 0,
            "cap_speed_mean_mps": float("nan"),
            "cap_speed_median_mps": float("nan"),
        }
    )
    summary = {
        "mode": spec.mode,
        "mode_label": MODE_LABELS[spec.mode],
        "case": spec.case_id,
        "source_case_dir": str(spec.case_dir.resolve()),
        "detonation_card_count_quarter": metadata.get(
            "detonation_card_count", len(detonation_points)
        ),
        "detonation_points_quarter": "; ".join(
            f"({x:g},{y:g},{z:g})"
            for x, y, z in detonation_points
        ),
        "semi_major_mm": E2.semi_major,
        "semi_minor_mm": E2.semi_minor,
        "thickness_mm": E2.thickness,
        "groove_count": E2.groove_count,
        "ring_count": RING_COUNT,
        "structure_mesh_mm": metadata["structure_mesh_mm"],
        "mm_ale_mesh_mm": metadata["mm_ale_mesh_mm"],
        "cap_fs": metadata.get("cap_fs", metadata.get("end_cap_fs")),
        "ligament_fs": metadata["ligament_fs"],
        "predicted_fragments_full": predicted_full,
        "connected_fragments_quarter": connected_quarter,
        "equivalent_fragments_full": connected_quarter * 4,
        "initial_shell_elements": initial_count,
        "active_shell_elements": final_count,
        "active_fraction": final_count / initial_count if initial_count else float("nan"),
        "connected_size_p0_elements": p0,
        "connected_size_p50_elements": p50,
        "connected_size_p95_elements": p95,
        "connected_size_pmax_elements": pmax,
        "radial_mean_mps": float(np.mean(radial)),
        "radial_median_mps": float(np.median(radial)),
        "near_ignition_long_axis_radial_mps": (
            float(np.mean(radial[near_ignition_long_axis]))
            if np.any(near_ignition_long_axis)
            else float("nan")
        ),
        "speed_0_mps": angles[0]["radial_speed_mps"],
        "speed_45_mps": angles[3]["radial_speed_mps"],
        "speed_90_mps": angles[-1]["radial_speed_mps"],
        "delta_speed_0_90_mps": (
            float(angles[-1]["radial_speed_mps"])
            - float(angles[0]["radial_speed_mps"])
        ),
        "speed_increase_0_90_pct": (
            100.0
            * (
                float(angles[-1]["radial_speed_mps"])
                / float(angles[0]["radial_speed_mps"])
                - 1.0
            )
        ),
        "maximum_section_z_mm": float(maximum_ring["z_center_mm"]),
        "maximum_section_distance_from_nondetonation_end_mm": float(
            maximum_ring["distance_from_nondetonation_end_mm"]
        ),
        "maximum_section_radial_mean_mps": float(
            maximum_ring["radial_mean_mps"]
        ),
        **cap,
        "solver_normal": normal,
        "solver_elapsed_s": elapsed,
        **stats,
    }
    angular_rows = [{"mode": spec.mode, "case": spec.case_id, **row} for row in angles]
    ring_rows = [{"mode": spec.mode, "case": spec.case_id, **row} for row in rings]
    return summary, angular_rows, ring_rows, rings


def write_csv(path: Path, rows: Sequence[dict], fields: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def directional_fragment_rows(
    connected_fragments_csv: Path,
    target_angle_deg: float,
    *,
    angular_tolerance_deg: float = 8.0,
) -> list[dict[str, float | int]]:
    """Read final connected fragments nearest to a long- or short-axis sector."""
    with connected_fragments_csv.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        return []
    final_time = max(float(row["time_us"]) for row in rows)
    selected = [
        row
        for row in rows
        if abs(float(row["time_us"]) - final_time) < 1e-9
        and 0.0 <= float(row["z0_mm"]) <= CAVITY_LENGTH
        and abs(float(row["azimuth0_deg"]) - target_angle_deg)
        <= angular_tolerance_deg
    ]
    return sorted(
        (
            {
                "z0_mm": float(row["z0_mm"]),
                "azimuth0_deg": float(row["azimuth0_deg"]),
                "speed_mps": float(row["speed_mps"]),
                "fragment_id": int(row["fragment_id"]),
            }
            for row in selected
        ),
        key=lambda row: float(row["z0_mm"]),
    )


def plot_directional_axial_profiles(
    report_root: Path,
    specs: Sequence[RunSpec],
    target_angle_deg: float,
    output_path: Path,
    *,
    y_limits: tuple[float, float],
) -> None:
    colors = ("#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2")
    fig, axis = plt.subplots(figsize=(9.2, 5.3), constrained_layout=True)
    for color, spec in zip(colors, specs, strict=True):
        fragment_csv = (
            report_root / "cases" / spec.case_id / "connected_fragments.csv"
        )
        rows = directional_fragment_rows(fragment_csv, target_angle_deg)
        axis.plot(
            [float(row["z0_mm"]) for row in rows],
            [float(row["speed_mps"]) for row in rows],
            "o-",
            color=color,
            linewidth=1.6,
            markersize=4.5,
            label=f"{spec.mode}：{MODE_LABELS[spec.mode]}",
        )
    axis.set_xlim(0.0, CAVITY_LENGTH)
    axis.set_ylim(*y_limits)
    axis.set_xticks(np.arange(0.0, CAVITY_LENGTH + 0.1, 10.0))
    axis.set_xlabel(r"破片初始轴向位置 $z_0$ / mm")
    axis.set_ylabel(r"破片总速度 $|\mathbf{v}|$ / (m s$^{-1}$)")
    axis.set_title(
        f"初始方位角 {target_angle_deg:g}°方向的轴向速度分布"
        "（150 μs）"
    )
    axis.grid(color="0.9", linewidth=0.6)
    axis.legend(frameon=False, fontsize=8, ncol=2)
    axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def trend_checks(rows: Sequence[dict]) -> dict[str, bool]:
    by_mode = {row["mode"]: row for row in rows}
    radial_increase = all(
        row["speed_90_mps"] > row["speed_0_mps"] for row in rows
    )
    face_peak_is_max = all(
        by_mode["V"]["maximum_section_radial_mean_mps"]
        >= by_mode[mode]["maximum_section_radial_mean_mps"]
        for mode in ("I", "II", "III", "IV")
    )
    center_peak_is_min = all(
        by_mode["I"]["maximum_section_radial_mean_mps"]
        <= by_mode[mode]["maximum_section_radial_mean_mps"]
        for mode in ("II", "III", "IV", "V")
    )
    point_count_increases_peak_section = (
        max(
            by_mode["II"]["maximum_section_radial_mean_mps"],
            by_mode["III"]["maximum_section_radial_mean_mps"],
        )
        > by_mode["I"]["maximum_section_radial_mean_mps"]
        and by_mode["IV"]["maximum_section_radial_mean_mps"]
        > max(
            by_mode["II"]["maximum_section_radial_mean_mps"],
            by_mode["III"]["maximum_section_radial_mean_mps"],
        )
        and by_mode["V"]["maximum_section_radial_mean_mps"]
        > by_mode["IV"]["maximum_section_radial_mean_mps"]
    )
    short_axis_point_boosts_long_axis_near_ignition = (
        by_mode["II"]["near_ignition_long_axis_radial_mps"]
        > by_mode["III"]["near_ignition_long_axis_radial_mps"]
    )
    axial_peak_near_quarter = all(
        abs(
            row["maximum_section_distance_from_nondetonation_end_mm"]
            / CAVITY_LENGTH
            - 0.25
        )
        <= 0.15
        for row in rows
    )
    return {
        "all_modes_minor_above_major": radial_increase,
        "face_has_highest_peak_section_speed": face_peak_is_max,
        "center_has_lowest_peak_section_speed": center_peak_is_min,
        "point_count_increases_peak_section_speed": (
            point_count_increases_peak_section
        ),
        "short_axis_point_boosts_long_axis_near_ignition": (
            short_axis_point_boosts_long_axis_near_ignition
        ),
        "maximum_section_near_quarter_from_nondetonation_end": axial_peak_near_quarter,
    }


def plot_comparison(
    summaries: Sequence[dict],
    angular_rows: Sequence[dict],
    ring_rows: Sequence[dict],
    path: Path,
) -> None:
    colors = ("#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2")
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 9.0), constrained_layout=True)
    for color, summary in zip(colors, summaries, strict=True):
        mode = summary["mode"]
        angles = [row for row in angular_rows if row["mode"] == mode]
        rings = [row for row in ring_rows if row["mode"] == mode]
        axes[0, 0].plot(
            [row["angle_deg"] for row in angles],
            [row["radial_speed_mps"] for row in angles],
            "o-",
            color=color,
            label=f"{mode}: {MODE_LABELS[mode]}",
        )
        axes[0, 1].plot(
            [row["z_center_mm"] for row in rings],
            [row["radial_mean_mps"] for row in rings],
            "o-",
            color=color,
            label=mode,
            markersize=3.5,
            linewidth=1.4,
        )
    axes[0, 0].set_xlabel("初始径向方位角 θ / °")
    axes[0, 0].set_ylabel("径向速度 / (m s$^{-1}$)")
    axes[0, 0].set_xlim(0.0, 90.0)
    axes[0, 0].set_xticks(ANGLES_DEG)
    axes[0, 0].set_title("最终时刻（150 μs）方位角速度")
    axes[0, 0].grid(color="0.9")
    axes[0, 0].legend(frameon=False, fontsize=7.5)

    axes[0, 1].set_xlabel(r"初始轴向位置 $z_0$ / mm")
    axes[0, 1].set_ylabel("各破片环平均径向速度 / (m s$^{-1}$)")
    axes[0, 1].set_title("沿轴速度分布")
    axes[0, 1].grid(color="0.9")
    axes[0, 1].legend(frameon=False, ncol=5)

    positions = np.arange(len(summaries))
    axes[1, 0].bar(
        positions - 0.18,
        [row["radial_mean_mps"] for row in summaries],
        width=0.36,
        color="#4c78a8",
        label="全部破片单元平均",
    )
    axes[1, 0].bar(
        positions + 0.18,
        [row["maximum_section_radial_mean_mps"] for row in summaries],
        width=0.36,
        color="#e45756",
        label="最大速度截面",
    )
    axes[1, 0].set_xticks(positions, [row["mode"] for row in summaries])
    axes[1, 0].set_ylabel("径向速度 / (m s$^{-1}$)")
    axes[1, 0].set_title("平均径向速度")
    axes[1, 0].grid(axis="y", color="0.9")
    axes[1, 0].legend(frameon=False)

    axes[1, 1].bar(
        positions - 0.18,
        [row["equivalent_fragments_full"] for row in summaries],
        width=0.36,
        color="#54a24b",
        label="壳连通块（全周等效）",
    )
    axes[1, 1].bar(
        positions + 0.18,
        [
            float(row["cap_connected_fragments_quarter"]) * 4
            for row in summaries
        ],
        width=0.36,
        color="#f58518",
        label="端盖连通块（全周等效）",
    )
    axes[1, 1].set_xticks(positions, [row["mode"] for row in summaries])
    axes[1, 1].set_ylabel("连通块数量")
    axes[1, 1].set_title("壳体和端盖破碎统计")
    axes[1, 1].grid(axis="y", color="0.9")
    axes[1, 1].legend(frameon=False)

    for axis in axes.flat:
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_case_note(
    summary: dict,
    angles: Sequence[dict],
    rings: Sequence[dict],
    path: Path,
) -> None:
    angle_lookup = {float(row["angle_deg"]): row for row in angles}
    maximum_ring = max(rings, key=lambda row: float(row["radial_mean_mps"]))
    lines = [
        f"# {summary['mode']}：{summary['mode_label']}",
        "",
        f"源算例：`{summary['source_case_dir']}`",
        "",
        "## 工况与求解",
        "",
        f"- 半长轴/半短轴：{summary['semi_major_mm']:.2f} / "
        f"{summary['semi_minor_mm']:.2f} mm",
        f"- 周向刻槽数：{summary['groove_count']}；碎片环数：{summary['ring_count']}",
        f"- 1/4 模型起爆卡数：{summary['detonation_card_count_quarter']}",
        f"- 1/4 模型起爆点：`{summary['detonation_points_quarter']}`",
        f"- 结构网格/MM-ALE：{summary['structure_mesh_mm']:g} / "
        f"{summary['mm_ale_mesh_mm']:g} mm；"
        f"端盖/弱韧带 FS：{summary['cap_fs']:g} / {summary['ligament_fs']:g}",
        f"- 正常终止：{'是' if summary['solver_normal'] else '否'}；"
        f"求解时间：{summary['solver_elapsed_s'] / 60.0:.1f} min",
        "",
        "## 关键结果",
        "",
        "| 项目 | 数值 |",
        "| --- | ---: |",
        f"| 0°径向速度 | {summary['speed_0_mps']:.1f} m/s |",
        f"| 45°径向速度 | {summary['speed_45_mps']:.1f} m/s |",
        f"| 90°径向速度 | {summary['speed_90_mps']:.1f} m/s |",
        f"| 90°相对 0°增幅 | {summary['speed_increase_0_90_pct']:.1f}% |",
        f"| 平均径向速度 | {summary['radial_mean_mps']:.1f} m/s |",
        f"| 最大速度截面 | z0={maximum_ring['z_center_mm']:.1f} mm，"
        f"{maximum_ring['radial_mean_mps']:.1f} m/s |",
        f"| 连通破片（全周等效） | "
        f"{summary['equivalent_fragments_full']} / "
        f"{summary['predicted_fragments_full']} |",
        f"| 壳体剩余单元比例 | {summary['active_fraction']:.1%} |",
        f"| 端盖存活率 | {summary['cap_active_fraction']:.1%} |",
        "",
        "方位角数据：",
        "",
        "| 方位角/° | 径向速度/(m/s) | 样本数 |",
        "| ---: | ---: | ---: |",
    ]
    for angle in ANGLES_DEG:
        row = angle_lookup[angle]
        lines.append(
            f"| {angle:.0f} | {row['radial_speed_mps']:.1f} | "
            f"{row['sample_count']} |"
        )
    lines.extend(
        [
            "",
            "## 图件",
            "",
            "![径向破片场](axial_fragment_field.png)",
            "",
            "![方位角分布](azimuth_distribution_final.png)",
            "",
            "![轴向速度分布](axial_speed_profile_final.png)",
            "",
            "详细逐帧 CSV、连通破片和速度分箱位于本目录。",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def write_readme(
    summaries: Sequence[dict],
    checks: dict[str, bool],
    path: Path,
) -> None:
    lines = [
        "# 2024 E2 五种起爆方式 FEM + MM-ALE 对照",
        "",
        "固定 E2 刻槽椭圆战斗部几何、45 钢材料、B 炸药、1 mm 结构网格、"
        "2 mm MM-ALE、FS 和耦合参数，仅改变起爆位置。",
        "",
        "## 关键数据",
        "",
        "| 方式 | 工况 | v0/(m/s) | v45/(m/s) | v90/(m/s) | "
        "平均径向速度 | 最大截面 | 壳碎片* | 端盖存活率 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summaries:
        lines.append(
            f"| {row['mode']} | {row['mode_label']} | "
            f"{row['speed_0_mps']:.1f} | {row['speed_45_mps']:.1f} | "
            f"{row['speed_90_mps']:.1f} | {row['radial_mean_mps']:.1f} | "
            f"{row['maximum_section_radial_mean_mps']:.1f} | "
            f"{row['equivalent_fragments_full']} | "
            f"{row['cap_active_fraction']:.1%} |"
        )
    lines.extend(
        [
            "",
            "\\* 壳体连通块数按 1/4 模型识别后乘 4；理论值为 "
            f"{summaries[0]['predicted_fragments_full']}。",
            "",
            "## 定性趋势检查",
            "",
            f"- 五种方式均由长轴附近向短轴附近增速："
            f"{'通过' if checks['all_modes_minor_above_major'] else '未通过'}；",
            f"- 按最大速度截面，端面同时起爆最高："
            f"{'通过' if checks['face_has_highest_peak_section_speed'] else '未通过'}；",
            f"- 按最大速度截面，中心单点起爆最低："
            f"{'通过' if checks['center_has_lowest_peak_section_speed'] else '未通过'}；",
            f"- 起爆点数增加提高最大速度截面速度："
            f"{'通过' if checks['point_count_increases_peak_section_speed'] else '未通过'}；",
            f"- 短轴起爆点提高起爆端附近长轴速度："
            f"{'通过' if checks['short_axis_point_boosts_long_axis_near_ignition'] else '未通过'}；",
            f"- 最大速度截面接近非起爆端 1/4 轴向位置："
            f"{'通过' if checks['maximum_section_near_quarter_from_nondetonation_end'] else '未通过'}；",
            "",
            "这些检查用于判断趋势是否与 2024 论文一致。论文未提供与 2023 "
            "同等级的逐点速度表，因此这里不把逐点数值误差作为主判据。",
            "",
            "补充口径：若对全部 20 个破片环的存活壳单元直接做简单算术平均，"
            "II–V 的平均值接近，四点与端面起爆没有表现出排序优势。这个量混合了"
            "不同轴向截面和槽底残留单元，不宜替代论文中的最大速度截面或动能分配"
            "指标。总表中同时保留 `radial_mean_mps` 与该补充诊断。",
            "",
            "## 数据与图",
            "",
            "- `key_results.csv`：五方式总表；",
            "- `angular_velocity.csv`：0°、15°、…、90°径向速度；",
            "- `axial_ring_velocity.csv`：20 个破片环的径向和轴向速度；",
            "- `initiation_comparison.png`：四联对比图；",
            "- `cases/<工况>/`：单工况逐帧场图、速度分箱和连通破片数据。",
            "",
            "![关键对比](initiation_comparison.png)",
            "",
            "## 长轴与短轴方向的轴向速度分布",
            "",
            "下面两张图使用 150 μs 的连通破片结果，横坐标为破片初始轴向位置，"
            "纵坐标为破片总速度。由于周向刻槽分块后破片质心不一定恰好落在轴线上，"
            "这里分别选取最靠近长轴（初始方位角约 4.50°）和短轴"
            "（初始方位角约 83.39°）的一列破片；每个工况均有 20 个碎片环数据点。",
            "",
            "### 长轴方向",
            "",
            "![长轴方向轴向速度](long_axis_axial_speed.png)",
            "",
            "### 短轴方向",
            "",
            "![短轴方向轴向速度](short_axis_axial_speed.png)",
            "",
            "## 解释边界",
            "",
            "- 当前使用 2023 实验几何和 2024 起爆方式定义，不等同于论文完整 CAD；",
            "- ALE 2 mm 是方法对照基线，但前期 E1 收敛检查显示 1.0 mm "
            "结果低 14%–24%，尚未达到网格无关；",
            "- 端盖连通块包含有限破碎后的存活单元，不等同于回收破片全貌；",
            "- 方位角总表使用速度矢量在初始径向上的投影中位数；"
            "`angular_velocity.csv` 同时保留总速度中位数和样本数。",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--center-case", type=Path, default=DEFAULT_CENTER_CASE)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_ROOT / "study-report",
    )
    parser.add_argument(
        "--skip-caps",
        action="store_true",
        help="skip the separate cap-only d3plot pass",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    center_case = args.center_case.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()

    summaries = []
    angular_rows = []
    ring_rows = []
    for spec in run_specs(root, center_case):
        summary, angles, rings, rings_for_note = collect_run(
            spec,
            output,
            include_caps=not args.skip_caps,
        )
        summaries.append(summary)
        angular_rows.extend(angles)
        ring_rows.extend(rings)
        write_case_note(
            summary,
            angles,
            rings_for_note,
            output / "cases" / spec.case_id / "README.md",
        )
        print(f"summarized mode {spec.mode}: {spec.case_id}")

    write_csv(output / "key_results.csv", summaries, list(summaries[0]))
    write_csv(
        output / "angular_velocity.csv",
        angular_rows,
        list(angular_rows[0]),
    )
    write_csv(
        output / "axial_ring_velocity.csv",
        ring_rows,
        list(ring_rows[0]),
    )
    checks = trend_checks(summaries)
    (output / "trend_checks.json").write_text(
        json.dumps(checks, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    plot_comparison(
        summaries,
        angular_rows,
        ring_rows,
        output / "initiation_comparison.png",
    )
    specs = run_specs(root, center_case)
    plot_directional_axial_profiles(
        output,
        specs,
        0.0,
        output / "long_axis_axial_speed.png",
        y_limits=(1000.0, 1800.0),
    )
    plot_directional_axial_profiles(
        output,
        specs,
        90.0,
        output / "short_axis_axial_speed.png",
        y_limits=(1000.0, 1800.0),
    )
    write_readme(summaries, checks, output / "README.md")
    print(f"wrote initiation study report to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
