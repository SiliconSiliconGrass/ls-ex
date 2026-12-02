"""Summarize the 2025 elliptical variable-section screening study."""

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

from generate_2025_variable_section_cases import (  # noqa: E402
    CASES,
    HEIGHT,
    PAPER_CHARGE_MASS_G,
    case_masses,
)
from postprocess_elliptical_results import (  # noqa: E402
    FrameData,
    analyze_case,
    configure_matplotlib,
    frame_statistics,
    write_case_outputs,
)


DEFAULT_ROOT = Path(
    r"D:\MyStuff\Research\sim-playground\fem-ale-2025-variable-section-1201"
)
TIMES_US = (0.0, 10.0, 20.0, 40.0, 60.0, 80.0, 100.0, 120.0, 150.0)
ANGLES_DEG = (0.0, 22.5, 45.0, 67.5, 90.0)
PAPER_POINTS = {
    "TR25-R12": (
        (0.0, 1008.8),
        (22.5, 1045.7),
        (45.0, 1083.9),
        (67.5, 1111.2),
        (90.0, 1159.8),
    ),
    "TR25-R13": (
        (0.0, 1069.5),
        (22.5, 1089.5),
        (45.0, 1124.0),
        (67.5, 1156.1),
        (90.0, 1239.8),
    ),
    "TR25-R14": (
        (0.0, 1068.1),
        (22.5, 1121.9),
        (45.0, 1166.0),
        (67.5, 1213.6),
        (90.0, 1267.8),
    ),
}


@dataclass(frozen=True)
class Run:
    case_id: str
    case_dir: Path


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
    usable = [frame for frame in result.frames if frame.valid_count]
    if not usable:
        raise ValueError(f"{result.case_name}: no valid frame")
    return usable[-1]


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


def angular_section(
    frame: FrameData,
    z_center_mm: float,
    *,
    z_half_width_mm: float = 5.0,
) -> list[dict[str, float | int]]:
    valid = frame.valid
    z0 = frame.initial_positions[valid, 2]
    azimuth = frame.azimuth0_deg[valid]
    speed = frame.speeds[valid]
    radial = radial_velocity(frame)
    z_selected = np.abs(z0 - z_center_mm) <= z_half_width_mm
    rows: list[dict[str, float | int]] = []
    for angle in ANGLES_DEG:
        selected = z_selected & (np.abs(azimuth - angle) <= 5.0)
        if not np.any(selected):
            selected = z_selected & (np.abs(azimuth - angle) <= 7.5)
        rows.append(
            {
                "angle_deg": angle,
                "speed_mps": (
                    float(np.median(speed[selected]))
                    if np.any(selected)
                    else float("nan")
                ),
                "radial_speed_mps": (
                    float(np.median(radial[selected]))
                    if np.any(selected)
                    else float("nan")
                ),
                "sample_count": int(np.count_nonzero(selected)),
            }
        )
    return rows


def maximum_axial_angular_speed(
    frame: FrameData,
) -> list[dict[str, float | int]]:
    valid = frame.valid
    z0 = frame.initial_positions[valid, 2]
    azimuth = frame.azimuth0_deg[valid]
    speed = frame.speeds[valid]
    shell = (z0 >= 0.0) & (z0 <= HEIGHT)
    edges = np.linspace(0.0, HEIGHT, 11)
    rows: list[dict[str, float | int]] = []
    for angle in ANGLES_DEG:
        candidates = []
        angular = shell & (np.abs(azimuth - angle) <= 5.0)
        for low, high in zip(edges[:-1], edges[1:], strict=True):
            selected = angular & (z0 >= low) & (z0 < high)
            if np.count_nonzero(selected) >= 3:
                candidates.append(
                    (
                        float(np.median(speed[selected])),
                        float((low + high) / 2.0),
                        int(np.count_nonzero(selected)),
                    )
                )
        best = max(candidates, default=(float("nan"), float("nan"), 0))
        rows.append(
            {
                "angle_deg": angle,
                "speed_mps": best[0],
                "z_peak_mm": best[1],
                "sample_count": best[2],
            }
        )
    return rows


def region_fragments(frame: FrameData, region: str) -> int:
    if frame.connected is None:
        return 0
    z0 = frame.initial_positions[frame.valid, 2]
    if region == "side":
        selected = (z0 >= 0.0) & (z0 <= HEIGHT)
    elif region == "cap":
        selected = (z0 < 0.0) | (z0 > HEIGHT)
    else:
        raise ValueError(f"unknown region: {region}")
    if not np.any(selected):
        return 0
    ids = frame.connected.fragment_ids[selected]
    return int(len(np.unique(ids)))


def collect_run(run: Run, report_root: Path) -> tuple[dict, list[dict], list[dict]]:
    case = next(case for case in CASES if case.case_id == run.case_id)
    output_dir = report_root / "cases" / run.case_id
    result = analyze_case(
        case_name=run.case_id,
        kind="no-sph",
        mirror_symmetry=True,
        d3plot=run.case_dir / "d3plot",
        output_dir=output_dir,
        target_times_us=TIMES_US,
        speed_max=6000.0,
        structural_part_ids=(2,),
    )
    write_case_outputs(result, TIMES_US)
    initial = result.frames[0]
    final = final_frame(result)
    barycenter_z = float(np.mean(initial.initial_positions[:, 2]))
    section_rows = angular_section(final, barycenter_z)
    maximum_rows = maximum_axial_angular_speed(final)
    stats = frame_statistics(final)
    normal, elapsed = solver_status(run.case_dir)
    metadata = json.loads((run.case_dir / "case.json").read_text(encoding="utf-8"))
    paper = PAPER_POINTS[run.case_id]
    paper_by_angle = dict(paper)
    errors = [
        100.0
        * (
            float(row["speed_mps"]) / paper_by_angle[float(row["angle_deg"])]
            - 1.0
        )
        for row in section_rows
    ]
    initial_side = int(np.count_nonzero(
        (initial.initial_positions[:, 2] >= 0.0)
        & (initial.initial_positions[:, 2] <= HEIGHT)
    ))
    initial_cap = int(initial.active_count - initial_side)
    final_side = int(np.count_nonzero(
        (final.initial_positions[:, 2] >= 0.0)
        & (final.initial_positions[:, 2] <= HEIGHT)
    ))
    final_cap = int(final.active_count - final_side)
    paper_delta_pct = 100.0 * (paper[-1][1] / paper[0][1] - 1.0)
    summary = {
        "case": run.case_id,
        "long_to_short_ratio": case.long_to_short_ratio,
        "semi_major_mm": case.semi_major,
        "semi_minor_mm": case.semi_minor,
        "height_mm": HEIGHT,
        "thickness_mm": metadata["thickness_mm"],
        "predicted_charge_mass_g": metadata["charge_mass_g"],
        "paper_charge_mass_g": PAPER_CHARGE_MASS_G,
        "predicted_shell_mass_g": metadata["shell_mass_g"],
        "structure_mesh_mm": metadata["structure_mesh_mm"],
        "mm_ale_mesh_mm": metadata["mm_ale_mesh_mm"],
        "failure_strain": metadata["failure_strain"],
        "barycenter_section_z_mm": barycenter_z,
        "paper_speed_0_mps": paper[0][1],
        "paper_speed_90_mps": paper[-1][1],
        "paper_delta_0_90_pct": paper_delta_pct,
        "sim_speed_0_mps": section_rows[0]["speed_mps"],
        "sim_speed_90_mps": section_rows[-1]["speed_mps"],
        "sim_delta_0_90_pct": (
            100.0
            * (float(section_rows[-1]["speed_mps"]) / float(section_rows[0]["speed_mps"]) - 1.0)
        ),
        "mean_abs_speed_error_pct": float(np.mean(np.abs(errors))),
        "max_abs_speed_error_pct": float(np.max(np.abs(errors))),
        "max_axial_speed_0_mps": maximum_rows[0]["speed_mps"],
        "max_axial_speed_90_mps": maximum_rows[-1]["speed_mps"],
        "max_axial_z_0_mm": maximum_rows[0]["z_peak_mm"],
        "max_axial_z_90_mm": maximum_rows[-1]["z_peak_mm"],
        "initial_shell_elements": initial_side,
        "active_shell_elements": final_side,
        "initial_cap_elements": initial_cap,
        "active_cap_elements": final_cap,
        "active_shell_fraction": final_side / initial_side if initial_side else float("nan"),
        "active_cap_fraction": final_cap / initial_cap if initial_cap else float("nan"),
        "side_connected_fragments_quarter": region_fragments(final, "side"),
        "cap_connected_fragments_quarter": region_fragments(final, "cap"),
        **stats,
        "solver_normal": normal,
        "solver_elapsed_s": elapsed,
        "paper_geometry_complete": metadata["paper_geometry_complete"],
    }
    section_detail = [
        {
            "case": run.case_id,
            "paper_speed_mps": paper_by_angle[float(row["angle_deg"])],
            **row,
        }
        for row in section_rows
    ]
    maximum_detail = [{"case": run.case_id, **row} for row in maximum_rows]
    return summary, section_detail, maximum_detail


def write_csv(path: Path, rows: Sequence[dict], fields: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row.get(field, "") for field in fields} for row in rows)


def plot_study(
    summaries: Sequence[dict],
    sections: Sequence[dict],
    maxima: Sequence[dict],
    path: Path,
) -> None:
    colors = ("#4c78a8", "#f58518", "#e45756")
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.2), constrained_layout=True)
    for color, summary in zip(colors, summaries, strict=True):
        case_id = summary["case"]
        section = [row for row in sections if row["case"] == case_id]
        maximum = [row for row in maxima if row["case"] == case_id]
        axes[0, 0].plot(
            [row["angle_deg"] for row in section],
            [row["speed_mps"] for row in section],
            "o-",
            color=color,
            label=case_id,
        )
        axes[0, 0].plot(
            [row["angle_deg"] for row in section],
            [row["paper_speed_mps"] for row in section],
            "--",
            color=color,
            alpha=0.45,
        )
        axes[0, 1].plot(
            [row["angle_deg"] for row in maximum],
            [row["z_peak_mm"] for row in maximum],
            "o-",
            color=color,
            label=case_id,
        )
    axes[0, 0].set_xlabel("径向方位角 θ / °")
    axes[0, 0].set_ylabel("破损区域速度中位数 / (m s$^{-1}$)")
    axes[0, 0].set_title("重心截面：实线为仿真，虚线为论文试验")
    axes[0, 0].set_xticks(ANGLES_DEG)
    axes[0, 0].grid(color="0.9")
    axes[0, 0].legend(frameon=False)

    axes[0, 1].set_xlabel("径向方位角 θ / °")
    axes[0, 1].set_ylabel(r"轴向速度峰值位置 $z_0$ / mm")
    axes[0, 1].set_title("各方位角的轴向速度峰值位置")
    axes[0, 1].set_xticks(ANGLES_DEG)
    axes[0, 1].grid(color="0.9")
    axes[0, 1].legend(frameon=False)

    positions = np.arange(len(summaries))
    axes[1, 0].bar(
        positions - 0.18,
        [row["sim_delta_0_90_pct"] for row in summaries],
        width=0.36,
        color="#4c78a8",
        label="当前仿真",
    )
    axes[1, 0].bar(
        positions + 0.18,
        [row["paper_delta_0_90_pct"] for row in summaries],
        width=0.36,
        color="#f58518",
        label="论文试验",
    )
    axes[1, 0].set_xticks(positions, [row["case"] for row in summaries])
    axes[1, 0].set_ylabel("90°相对0°速度差 / %")
    axes[1, 0].set_title("长短轴速度差")
    axes[1, 0].grid(axis="y", color="0.9")
    axes[1, 0].legend(frameon=False)

    axes[1, 1].bar(
        positions - 0.18,
        [row["mean_abs_speed_error_pct"] for row in summaries],
        width=0.36,
        color="#4c78a8",
        label="平均绝对误差",
    )
    axes[1, 1].bar(
        positions + 0.18,
        [row["max_abs_speed_error_pct"] for row in summaries],
        width=0.36,
        color="#e45756",
        label="最大绝对误差",
    )
    axes[1, 1].set_xticks(positions, [row["case"] for row in summaries])
    axes[1, 1].set_ylabel("相对误差 / %")
    axes[1, 1].set_title("与论文测点比较")
    axes[1, 1].grid(axis="y", color="0.9")
    axes[1, 1].legend(frameon=False)

    for axis in axes.flat:
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_case_report(
    summary: dict,
    section: Sequence[dict],
    maximum: Sequence[dict],
    path: Path,
) -> None:
    lookup = {float(row["angle_deg"]): row for row in section}
    lines = [
        f"# {summary['case']} 椭圆变截面 screening 结果",
        "",
        "## 模型",
        "",
        f"- 底部长/短半轴：{summary['semi_major_mm']:.2f} / "
        f"{summary['semi_minor_mm']:.2f} mm；长/短轴比 "
        f"{summary['long_to_short_ratio']:.2f}",
        f"- 等壁厚：{summary['thickness_mm']:.2f} mm；等效腔高："
        f"{summary['height_mm']:.2f} mm",
        f"- 1/4 FEM + MM-ALE；结构/ALE 网格："
        f"{summary['structure_mesh_mm']:g} / {summary['mm_ale_mesh_mm']:g} mm",
        f"- 预测装药质量：{summary['predicted_charge_mass_g']:.1f} g；"
        f"论文名义值：{summary['paper_charge_mass_g']:.1f} g",
        f"- 预测壳体质量：{summary['predicted_shell_mass_g']:.1f} g",
        f"- 正常终止：{'是' if summary['solver_normal'] else '否'}；"
        f"求解时间：{summary['solver_elapsed_s'] / 60.0:.1f} min",
        "",
        "## 与论文测点比较",
        "",
        "| 方位角/° | 论文/(m/s) | 仿真/(m/s) | 误差 |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for angle, (_, paper_speed) in zip(ANGLES_DEG, PAPER_POINTS[summary["case"]], strict=True):
        row = lookup[angle]
        error = 100.0 * (float(row["speed_mps"]) / paper_speed - 1.0)
        lines.append(
            f"| {angle:g} | {paper_speed:.1f} | "
            f"{float(row['speed_mps']):.1f} | {error:+.1f}% |"
        )
    lines.extend(
        [
            "",
            f"- 论文 90°相对 0°速度差：{summary['paper_delta_0_90_pct']:.1f}%",
            f"- 当前仿真速度差：{summary['sim_delta_0_90_pct']:.1f}%",
            f"- 平均绝对误差：{summary['mean_abs_speed_error_pct']:.1f}%",
            f"- 最大绝对误差：{summary['max_abs_speed_error_pct']:.1f}%",
            "",
            "## 碎片与端盖",
            "",
            f"- 侧壳剩余单元比例：{summary['active_shell_fraction']:.1%}",
            f"- 端盖剩余单元比例：{summary['active_cap_fraction']:.1%}",
            f"- 1/4 侧壳连通块：{summary['side_connected_fragments_quarter']}",
            f"- 1/4 端盖连通块：{summary['cap_connected_fragments_quarter']}",
            "",
            "## 图件",
            "",
            "![轴向破片场](axial_fragment_field.png)",
            "",
            "![径向破片场](radial_fragment_field.png)",
            "",
            "![方位角分布](azimuth_distribution_final.png)",
            "",
            "![轴向速度分布](axial_speed_profile_final.png)",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def write_readme(summaries: Sequence[dict], path: Path) -> None:
    lines = [
        "# 2025 椭圆变截面 FEM + MM-ALE 迁移验证",
        "",
        "本批为三组 screening 算例，使用论文 R12/R13/R14 的底部截面、"
        "30CrMnSi2A 和含铝炸药参数。由于论文没有给出 l1/l2 数值及非线性头形，"
        "当前用 100 mm 线性变截面代替。",
        "",
        "## 关键汇总",
        "",
        "| 工况 | 仿真Δv | 论文Δv | 平均绝对速度误差 | 壳剩余 | 端盖剩余 | 用时 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summaries:
        lines.append(
            f"| {row['case']} | {row['sim_delta_0_90_pct']:.1f}% | "
            f"{row['paper_delta_0_90_pct']:.1f}% | "
            f"{row['mean_abs_speed_error_pct']:.1f}% | "
            f"{row['active_shell_fraction']:.1%} | "
            f"{row['active_cap_fraction']:.1%} | "
            f"{row['solver_elapsed_s'] / 60.0:.1f} min |"
        )
    lines.extend(
        [
            "",
            "![关键结果](variable_section_comparison.png)",
            "",
            "## 重要限制",
            "",
            "- 论文没有给出 l1/l2 长度和 l2 非线性曲线；当前仅用线性台体 screening；",
            f"- 当前截面和 9.6 mm 壁厚预测壳体质量约 3.0 kg，但在 100 mm "
            f"线性腔体中预测装药仅约 0.78 kg，论文名义值为 1.45 kg；",
            "- 因此绝对速度目前偏低，R12 约低 20%–25%，不能作为精确复现；",
            "- 本批用于比较 R12/R13/R14 的横向趋势和速度差方向；",
            "- 参考论文数值模型为 SPH 壳 + S-ALE；本项目按要求使用 FEM + MM-ALE。",
            "",
            "## 数据文件",
            "",
            "- `key_results.csv`：三工况汇总；",
            "- `barycenter_velocity.csv`：重心截面速度与论文对比；",
            "- `maximum_axial_velocity.csv`：各方位角轴向速度峰值及位置；",
            "- `cases/<工况>/`：逐帧破片场、速度统计和连通碎片数据。",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_ROOT / "study-report")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()
    summaries = []
    sections = []
    maxima = []
    for case in CASES:
        run = Run(case.case_id, root / case.case_id)
        summary, section, maximum = collect_run(run, output)
        summaries.append(summary)
        sections.extend(section)
        maxima.extend(maximum)
        write_case_report(
            summary,
            section,
            maximum,
            output / "cases" / case.case_id / "study_README.md",
        )
        print(f"summarized {case.case_id}")
    write_csv(output / "key_results.csv", summaries, list(summaries[0]))
    write_csv(output / "barycenter_velocity.csv", sections, list(sections[0]))
    write_csv(
        output / "maximum_axial_velocity.csv",
        maxima,
        list(maxima[0]),
    )
    plot_study(
        summaries,
        sections,
        maxima,
        output / "variable_section_comparison.png",
    )
    write_readme(summaries, output / "README.md")
    print(f"wrote 2025 study report to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
