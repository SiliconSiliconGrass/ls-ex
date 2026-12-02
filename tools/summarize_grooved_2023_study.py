"""Build per-case cap reports and a combined 2023 grooved-shell study summary."""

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

from generate_grooved_mm_ale_case import (  # noqa: E402
    CASES,
    GROOVE_WIDTH,
    LIGAMENT_FS,
    RESIDUAL_THICKNESS,
    RING_COUNT,
    RING_HEIGHT,
    STRUCTURE_SIZE,
    GroovedCase,
    grooved_elliptical_shell_mesh,
)
from ls_ex import hex_volume  # noqa: E402
from postprocess_elliptical_results import (  # noqa: E402
    analyze_case,
    configure_matplotlib,
    write_case_outputs,
)
from summarize_fem_ale_calibration import PAPER_POINTS  # noqa: E402


DEFAULT_E1_ROOT = Path(
    r"D:\MyStuff\Research\sim-playground\fem-ale-grooved-E1-1130-v3-capfs12"
)
DEFAULT_OTHER_ROOT = Path(
    r"D:\MyStuff\Research\sim-playground\fem-ale-grooved-2023-1130-v3"
)
TIMES_US = (0.0, 8.0, 10.0, 20.0, 40.0, 60.0, 100.0, 130.0, 150.0)
SHELL_DENSITY = 7.85e-3


@dataclass(frozen=True)
class CaseRun:
    grooved: GroovedCase
    root: Path

    @property
    def case_dir(self) -> Path:
        return self.root / self.grooved.case_id

    @property
    def reports_dir(self) -> Path:
        return self.root / "reports"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def solver_status(case_dir: Path) -> tuple[bool, float]:
    text = (case_dir / "lsrun.out.txt").read_text(encoding="utf-8", errors="replace")
    normal = bool(re.search(r"N\s+o\s+r\s+m\s+a\s+l\s+t\s+e\s+r\s+m\s+i\s+n\s+a\s+t\s+i\s+o\s+n", text))
    elapsed_match = re.search(r"Elapsed time\s+(\d+(?:\.\d+)?)\s+seconds", text)
    elapsed = float(elapsed_match.group(1)) if elapsed_match else float("nan")
    return normal, elapsed


def side_mass_per_fragment(case: GroovedCase) -> tuple[float, float]:
    side = grooved_elliptical_shell_mesh(
        2.0 * case.semi_major,
        2.0 * case.semi_minor,
        ring_count=RING_COUNT,
        ring_height=RING_HEIGHT,
        thickness=case.thickness,
        groove_count=case.groove_count,
        groove_width=GROOVE_WIDTH,
        residual_thickness=RESIDUAL_THICKNESS,
        element_size=STRUCTURE_SIZE,
        pid=2,
        fragment_pid=2,
        ligament_pid=7,
        groove_root_pid=3,
        symmetry="quarter",
    )
    body_volume = sum(
        hex_volume([side.nodes[nid] for nid in corners])
        for _, pid, corners in side.solids
        if pid in (2, 7)
    )
    full_mass = 4.0 * body_volume * SHELL_DENSITY
    fragments = case.groove_count * RING_COUNT
    return full_mass, full_mass / fragments


def make_cap_report(run: CaseRun) -> dict[str, float | int]:
    output = run.reports_dir / "end-caps" / run.grooved.case_id
    result = analyze_case(
        case_name=f"{run.grooved.case_id} end caps",
        kind="no-sph",
        mirror_symmetry=True,
        d3plot=run.case_dir / "d3plot",
        output_dir=output,
        target_times_us=TIMES_US,
        speed_max=6000.0,
        structural_part_ids=(6,),
    )
    write_case_outputs(result, TIMES_US)
    initial = result.frames[0].active_count
    final = result.frames[-1]
    return {
        "cap_initial_elements": initial,
        "cap_active_elements": final.active_count,
        "cap_active_fraction": (
            final.active_count / initial if initial else float("nan")
        ),
        "cap_connected_fragments_quarter": (
            len(final.connected.element_counts)
            if final.connected is not None else 0
        ),
        "cap_speed_median_mps": float(np.median(final.speeds[final.valid])),
    }


def collect_case(run: CaseRun) -> tuple[dict, list[dict], dict]:
    case = run.grooved
    summary = next(
        row for row in read_csv(run.reports_dir / "calibration_summary.csv")
        if row["case"] == case.case_id
    )
    axis = [
        row for row in read_csv(run.reports_dir / "axis_velocity.csv")
        if row["case"] == case.case_id
    ]
    angles = [
        row for row in read_csv(run.reports_dir / "angle_comparison.csv")
        if row["case"] == case.case_id
    ]
    metadata = json.loads((run.case_dir / "case.json").read_text(encoding="utf-8"))
    normal, elapsed = solver_status(run.case_dir)
    cap = make_cap_report(run)
    full_mass, per_fragment = side_mass_per_fragment(case)
    predicted_fragments = case.groove_count * RING_COUNT
    quarter_fragments = int(summary["connected_fragment_count"])
    axis_by_angle = {float(row["angle_deg"]): float(row["velocity_mps"]) for row in axis}
    errors = [float(row["relative_error_pct"]) for row in angles]
    paper_long = float(angles[0]["paper_velocity_mps"])
    paper_short = float(angles[-1]["paper_velocity_mps"])
    sim_long = float(angles[0]["simulated_velocity_mps"])
    sim_short = float(angles[-1]["simulated_velocity_mps"])
    row = {
        "paper_case": case.paper_id,
        "case": case.case_id,
        "short_long_ratio": case.semi_minor / case.semi_major,
        "semi_major_mm": case.semi_major,
        "semi_minor_mm": case.semi_minor,
        "shell_thickness_mm": case.thickness,
        "groove_count": case.groove_count,
        "ring_count": RING_COUNT,
        "predicted_fragments_full": predicted_fragments,
        "connected_fragments_quarter": quarter_fragments,
        "equivalent_fragments_full": quarter_fragments * 4,
        "active_shell_fraction": float(summary["active_fraction"]),
        "fragment_mass_total_g": full_mass,
        "fragment_mass_mean_g": per_fragment,
        "speed_0_mps": axis_by_angle[0.0],
        "speed_45_mps": axis_by_angle[45.0],
        "speed_90_mps": axis_by_angle[90.0],
        "delta_speed_0_90_mps": axis_by_angle[90.0] - axis_by_angle[0.0],
        "paper_long_velocity_mps": paper_long,
        "paper_short_velocity_mps": paper_short,
        "sim_long_velocity_mps": sim_long,
        "sim_short_velocity_mps": sim_short,
        "delta_speed_paper_mps": paper_short - paper_long,
        "min_speed_error_pct": min(errors),
        "max_speed_error_pct": max(errors),
        "max_abs_speed_error_pct": max(abs(value) for value in errors),
        "mean_abs_speed_error_pct": float(np.mean(np.abs(errors))),
        **cap,
        "solver_normal": normal,
        "solver_elapsed_s": elapsed,
        **{f"metadata_{key}": value for key, value in metadata.items()
           if key in {"nodes_quarter", "solids_quarter", "shell_volume_mm3_quarter",
                      "end_cap_fs", "ligament_fs"}},
    }
    detail = [{"paper_case": case.paper_id, **item} for item in angles]
    return row, detail, metadata


def write_csv(path: Path, rows: Sequence[dict], fields: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot_summary(rows: Sequence[dict], path: Path) -> None:
    ratios = np.asarray([row["short_long_ratio"] for row in rows])
    v0 = np.asarray([row["speed_0_mps"] for row in rows])
    v45 = np.asarray([row["speed_45_mps"] for row in rows])
    v90 = np.asarray([row["speed_90_mps"] for row in rows])
    min_error = np.asarray([row["min_speed_error_pct"] for row in rows])
    max_error = np.asarray([row["max_speed_error_pct"] for row in rows])
    labels = [row["paper_case"] for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    axes[0].plot(ratios, v0, "o-", label="0° (major)")
    axes[0].plot(ratios, v45, "s-", label="45°")
    axes[0].plot(ratios, v90, "^-", label="90° (minor)")
    for ratio, value, label in zip(ratios, v90, labels, strict=True):
        axes[0].annotate(label, (ratio, value), xytext=(4, 5),
                         textcoords="offset points", fontsize=8)
    axes[0].set_xlabel("short/long axis ratio μ")
    axes[0].set_ylabel("velocity / (m/s)")
    axes[0].set_title("Simulated radial fragment velocity")
    axes[0].grid(color="0.9")
    axes[0].legend(frameon=False)
    positions = np.arange(len(rows))
    axes[1].vlines(positions, min_error, max_error, color="#1f77b4", linewidth=2)
    axes[1].scatter(positions, min_error, marker="_", s=180)
    axes[1].scatter(positions, max_error, marker="_", s=180)
    axes[1].axhline(0, color="0.4", linewidth=1)
    axes[1].set_xticks(np.arange(len(rows)), labels)
    axes[1].set_ylim(-20, 20)
    axes[1].set_ylabel("relative speed error / %")
    axes[1].set_title("Error range at paper measurement angles")
    axes[1].grid(color="0.9")
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_readme(rows: Sequence[dict], path: Path) -> None:
    lines = [
        "# 2023 椭圆截面刻槽战斗部五组仿真汇总",
        "",
        "统一设置：FEM + MM-ALE、8 MPI、1 mm 结构网格、2 mm ALE；",
        "主体 FS=0、槽底韧带 FS=0.15、韧带主体 FS=0、端盖 FS=1.2。",
        "",
        "## 关键结果",
        "",
        "| 工况 | μ | 槽数 | 理论破片* | 仿真破片* | 平均单块质量/g | v0/(m/s) | v90/(m/s) | Δv/(m/s) | 最大速度误差 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['paper_case']} | {row['short_long_ratio']:.2f} | "
            f"{row['groove_count']} | {row['predicted_fragments_full']} | "
            f"{row['equivalent_fragments_full']} | {row['fragment_mass_mean_g']:.3f} | "
            f"{row['speed_0_mps']:.1f} | {row['speed_90_mps']:.1f} | "
            f"{row['delta_speed_0_90_mps']:.1f} | "
            f"{row['max_abs_speed_error_pct']:.1f}% |"
        )
    lines.extend([
        "",
        "\\* 理论破片数为 `周向槽数 × 20`；仿真破片数由四分之一连通块数乘 4 得到。",
        "",
        "## 破片和端盖",
        "",
        "| 工况 | 存活壳体比例 | 端盖存活率 | 端盖连通块（1/4） | 求解时间 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for row in rows:
        minutes = row["solver_elapsed_s"] / 60.0
        lines.append(
            f"| {row['paper_case']} | {row['active_shell_fraction']:.1%} | "
            f"{row['cap_active_fraction']:.1%} | "
            f"{row['cap_connected_fragments_quarter']} | {minutes:.1f} min |"
        )
    lines.extend([
        "",
        "说明：壳体存活比例包含破片主体和外侧韧带主体，槽底弱韧带在早期断裂是预期行为。",
        "",
        "![关键结果](key_summary.png)",
        "",
        "详细单工况报告位于各运行目录的 `reports/<case>/README.md`。",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e1-root", type=Path, default=DEFAULT_E1_ROOT)
    parser.add_argument("--other-root", type=Path, default=DEFAULT_OTHER_ROOT)
    parser.add_argument("--output", type=Path, default=(
        ROOT / "outputs" / "grooved-2023-study"
    ))
    args = parser.parse_args(argv)
    by_paper_id = {case.paper_id: case for case in CASES}
    runs = [
        CaseRun(by_paper_id["E1"], args.e1_root.resolve()),
        *[
            CaseRun(by_paper_id[paper_id], args.other_root.resolve())
            for paper_id in ("E2", "E3", "E4", "C1")
        ],
    ]
    configure_matplotlib()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    angle_rows = []
    for run in runs:
        row, details, _ = collect_case(run)
        rows.append(row)
        angle_rows.extend(details)
    fields = list(rows[0])
    write_csv(output / "key_results.csv", rows, fields)
    write_csv(output / "all_paper_angle_errors.csv", angle_rows, list(angle_rows[0]))
    plot_summary(rows, output / "key_summary.png")
    write_readme(rows, output / "README.md")
    print(f"wrote combined report to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
