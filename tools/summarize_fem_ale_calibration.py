"""Summarize the smooth-shell 2023/2024 FEM + MM-ALE calibration group."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

TOOLS_ROOT = Path(__file__).resolve().parent
if str(TOOLS_ROOT) not in sys.path:
    sys.path.insert(0, str(TOOLS_ROOT))

from postprocess_elliptical_results import (  # noqa: E402
    FrameData,
    analyze_case,
    configure_matplotlib,
    frame_statistics,
    write_case_outputs,
)


CASE_NAMES = (
    "CAL23-E1-S", "CAL23-E3-S", "CAL23-C1-S",
    "CAL23-E1-G", "CAL23-E2-G", "CAL23-E3-G",
    "CAL23-E4-G", "CAL23-C1-G",
)
TIMES_US = (0.0, 8.0, 10.0, 20.0, 40.0, 60.0, 100.0, 130.0, 150.0)
SUMMARY_TIME_US = 150.0

# Approximate point readings from the 2023 experiment.  E1's 34.61 degree point
# is the midpoint of the reported 30.89/38.33 degree ambiguity.
PAPER_POINTS = {
    "CAL23-E1-S": ((3.01, 1194.0), (8.69, 1311.0), (19.25, 1471.0),
                   (34.61, 1538.0), (82.88, 1594.0)),
    "CAL23-E3-S": ((4.32, 1329.0), (21.70, 1361.0), (40.07, 1434.0),
                   (60.74, 1471.0), (83.97, 1493.0)),
    "CAL23-C1-S": ((5.63, 1389.0), (16.88, 1439.0), (50.63, 1384.0),
                   (73.13, 1404.0), (84.38, 1441.0)),
    "CAL23-E1-G": ((3.01, 1194.0), (8.69, 1311.0), (19.25, 1471.0),
                   (34.61, 1538.0), (82.88, 1594.0)),
    "CAL23-E2-G": ((3.99, 1286.0), (27.71, 1444.0), (53.09, 1493.0),
                   (83.01, 1515.0)),
    "CAL23-E3-G": ((4.32, 1329.0), (21.70, 1361.0), (40.07, 1434.0),
                   (60.74, 1471.0), (83.97, 1493.0)),
    "CAL23-E4-G": ((5.24, 1351.0), (15.75, 1370.0), (26.39, 1394.0),
                   (48.43, 1423.0), (71.81, 1465.0), (83.91, 1465.0)),
    "CAL23-C1-G": ((5.63, 1389.0), (16.88, 1439.0), (50.63, 1384.0),
                   (73.13, 1404.0), (84.38, 1441.0)),
}


def angle_velocity(
    frame: FrameData,
    target_deg: float,
    tolerance_deg: float = 5.0,
) -> tuple[float, int]:
    valid = frame.valid
    angles = frame.azimuth0_deg[valid]
    speeds = frame.speeds[valid]
    difference = np.abs(angles - target_deg)
    selected = difference <= tolerance_deg
    for tolerance in (tolerance_deg, 7.5, 10.0, 15.0):
        selected = difference <= tolerance
        if np.count_nonzero(selected) > 0:
            return float(np.median(speeds[selected])), int(np.count_nonzero(selected))
    return float("nan"), 0


def summary_row(case: str, result, paper_points) -> tuple[dict, list[dict]]:
    target_index = min(
        range(len(result.frames)),
        key=lambda index: abs(
            result.frames[index].time_ms * 1000.0 - SUMMARY_TIME_US
        ),
    )
    frame = result.frames[target_index]
    stats = frame_statistics(frame)
    initial_count = int(result.activity_counts[0])
    summary = {
        "case": case,
        "paper_mode": (
            "grooved controlled-fragment shell"
            if case.endswith("-G")
            else "smooth equivalent shell"
        ),
        "time_us": frame.time_ms * 1000.0,
        "initial_shell_elements": initial_count,
        "active_shell_elements": int(result.activity_counts[-1]),
        "active_fraction": (
            float(result.activity_counts[-1] / initial_count)
            if initial_count else float("nan")
        ),
        **stats,
    }

    angle_rows = []
    for paper_angle, paper_velocity in paper_points:
        simulated, sample_count = angle_velocity(frame, paper_angle)
        angle_rows.append({
            "case": case,
            "paper_angle_deg": paper_angle,
            "paper_velocity_mps": paper_velocity,
            "simulated_velocity_mps": simulated,
            "relative_error_pct": (
                100.0 * (simulated / paper_velocity - 1.0)
                if np.isfinite(simulated) and paper_velocity else float("nan")
            ),
            "sample_count": sample_count,
        })

    axis_rows = []
    for angle in (0.0, 22.5, 45.0, 67.5, 90.0):
        simulated, sample_count = angle_velocity(frame, angle)
        axis_rows.append({
            "case": case,
            "angle_deg": angle,
            "velocity_mps": simulated,
            "sample_count": sample_count,
        })
    return summary | {"axis_rows": axis_rows}, angle_rows


def write_csv(path: Path, rows: Sequence[dict], fields: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(r"D:\MyStuff\Research\sim-playground\fem-ale-calibration-1130"),
    )
    parser.add_argument(
        "--cases",
        default=",".join(CASE_NAMES),
        help="comma-separated case directory names",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()

    selected_cases = tuple(
        case.strip() for case in args.cases.split(",") if case.strip()
    )
    unknown = sorted(set(selected_cases) - set(CASE_NAMES))
    if unknown:
        parser.error(f"unknown calibration cases: {unknown}")

    summaries = []
    paper_rows = []
    axis_rows = []
    for case in selected_cases:
        case_dir = root / case
        d3plot = case_dir / "d3plot"
        result = analyze_case(
            case_name=case,
            kind="no-sph",
            mirror_symmetry=True,
            d3plot=d3plot,
            output_dir=reports / case,
            target_times_us=TIMES_US,
            speed_max=6000.0,
            structural_part_ids=(
                (2, 3, 7) if case.endswith("-G") else (2,)
            ),
        )
        write_case_outputs(result, TIMES_US)
        summary, points = summary_row(case, result, PAPER_POINTS[case])
        axis_rows.extend(summary.pop("axis_rows"))
        summaries.append(summary)
        paper_rows.extend(points)

    summary_fields = [
        "case", "paper_mode", "time_us", "initial_shell_elements",
        "active_shell_elements", "active_fraction", "valid_count",
        "filtered_count", "connected_fragment_count", "speed_min_mps",
        "speed_p05_mps", "speed_median_mps", "speed_mean_mps",
        "speed_p95_mps", "speed_max_mps",
    ]
    write_csv(reports / "calibration_summary.csv", summaries, summary_fields)
    write_csv(
        reports / "angle_comparison.csv",
        paper_rows,
        (
            "case", "paper_angle_deg", "paper_velocity_mps",
            "simulated_velocity_mps", "relative_error_pct", "sample_count",
        ),
    )
    write_csv(
        reports / "axis_velocity.csv",
        axis_rows,
        ("case", "angle_deg", "velocity_mps", "sample_count"),
    )

    lines = [
        "# 第一组 FEM + MM-ALE 校准结果",
        "",
        "本报告比较光滑等效壳与 2023 实验测点。光滑壳保持实验装药质量、",
        "壳体质量、97 mm 总长、3.5 mm 端盖和中心起爆；暂不包含刻槽和内衬。",
        "",
        "| 工况 | 时间/μs | 活动比例 | 连通簇 | 中位速度/(m/s) | 95%速度/(m/s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summaries:
        lines.append(
            f"| {row['case']} | {row['time_us']:.1f} | "
            f"{row['active_fraction']:.3f} | {row['connected_fragment_count']} | "
            f"{row['speed_median_mps']:.1f} | {row['speed_p95_mps']:.1f} |"
        )
    lines.extend([
        "",
        "## 文件",
        "",
        "- `calibration_summary.csv`：150 μs 汇总；",
        "- `angle_comparison.csv`：论文测点角度上的仿真速度；",
        "- `axis_velocity.csv`：0°、22.5°、45°、67.5°、90°速度；",
        "- 每个工况子目录包含速度场、轴向分布、连通破片和速度分位图。",
        "",
        "这是快速筛查结果。正式结论需要完成 1.0 mm ALE 与结构网格收敛验证。",
        "",
    ])
    (reports / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote reports to {reports}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
