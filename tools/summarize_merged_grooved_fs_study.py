"""Summarize the merged grooved E2 side-shell FS sweep."""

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

from generate_grooved_mm_ale_case import CAVITY_LENGTH  # noqa: E402
from postprocess_elliptical_results import (  # noqa: E402
    FrameData,
    analyze_case,
    configure_matplotlib,
    frame_statistics,
    write_case_outputs,
)


DEFAULT_ROOT = Path(
    r"D:\MyStuff\Research\sim-playground\fem-ale-grooved-merged-fs-1202"
)
TIMES_US = (0.0, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0, 55.0, 60.0)
TARGET_ANGLES = (0.0, 22.5, 45.0, 67.5, 90.0)


@dataclass(frozen=True)
class Run:
    fs: float
    case_id: str
    case_dir: Path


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
    match = re.search(r"Elapsed time\s+(\d+(?:\.\d+)?)\s+seconds", text)
    return normal, float(match.group(1)) if match else float("nan")


def final_frame(result) -> FrameData:
    usable = [frame for frame in result.frames if frame.valid_count]
    if not usable:
        raise ValueError(f"{result.case_name}: no valid frame")
    return usable[-1]


def side_mask(frame: FrameData) -> np.ndarray:
    z0 = frame.initial_positions[:, 2]
    return (z0 >= 0.0) & (z0 <= CAVITY_LENGTH)


def cap_mask(frame: FrameData) -> np.ndarray:
    z0 = frame.initial_positions[:, 2]
    return (z0 < 0.0) | (z0 > CAVITY_LENGTH)


def region_fragment_counts(frame: FrameData) -> tuple[int, int]:
    if frame.connected is None:
        return 0, 0
    z0 = frame.initial_positions[frame.valid, 2]
    side = (z0 >= 0.0) & (z0 <= CAVITY_LENGTH)
    cap = ~side
    ids = frame.connected.fragment_ids
    side_count = len(np.unique(ids[side])) if np.any(side) else 0
    cap_count = len(np.unique(ids[cap])) if np.any(cap) else 0
    return int(side_count), int(cap_count)


def maximum_axial_speed(
    frame: FrameData,
    target_angle: float,
) -> tuple[float, float]:
    valid = frame.valid
    z0 = frame.initial_positions[valid, 2]
    angle = frame.azimuth0_deg[valid]
    speed = frame.speeds[valid]
    shell = (z0 >= 0.0) & (z0 <= CAVITY_LENGTH)
    angular = shell & (np.abs(angle - target_angle) <= 5.0)
    edges = np.linspace(0.0, CAVITY_LENGTH, 11)
    candidates = []
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        selected = angular & (z0 >= low) & (z0 < high)
        if np.count_nonzero(selected) >= 3:
            candidates.append(
                (
                    float(np.median(speed[selected])),
                    float((low + high) / 2.0),
                )
            )
    return max(candidates, default=(float("nan"), float("nan")))


def classify(active_fraction: float, fragments: int) -> str:
    if active_fraction < 0.65 or fragments == 0:
        return "over-eroded"
    if fragments < 20:
        return "underfragmented"
    if active_fraction < 0.75:
        return "erosion-heavy"
    if active_fraction <= 0.95 and 150 <= fragments <= 220:
        return "candidate"
    return "review"


def collect_run(run: Run, report_root: Path) -> dict:
    output_dir = report_root / "cases" / run.case_id
    result = analyze_case(
        case_name=run.case_id,
        kind="no-sph",
        mirror_symmetry=True,
        d3plot=run.case_dir / "d3plot",
        output_dir=output_dir,
        target_times_us=TIMES_US,
        speed_max=6000.0,
        structural_part_ids=(2, 6),
    )
    write_case_outputs(result, TIMES_US)
    initial = result.frames[0]
    final = final_frame(result)
    initial_side_count = int(np.count_nonzero(side_mask(initial)))
    initial_cap_count = int(np.count_nonzero(cap_mask(initial)))
    final_side_count = int(np.count_nonzero(side_mask(final)))
    final_cap_count = int(np.count_nonzero(cap_mask(final)))
    side_fragments, cap_fragments = region_fragment_counts(final)
    speed_0, z_0 = maximum_axial_speed(final, 0.0)
    speed_90, z_90 = maximum_axial_speed(final, 90.0)
    normal, elapsed = solver_status(run.case_dir)
    metadata = json.loads((run.case_dir / "case.json").read_text(encoding="utf-8"))
    active_fraction = (
        final_side_count / initial_side_count if initial_side_count else float("nan")
    )
    fragment_counts = (
        final.connected.element_counts
        if final.connected is not None
        else np.empty(0, dtype=int)
    )
    return {
        "case": run.case_id,
        "shell_fs": run.fs,
        "cap_fs": metadata["cap_fs"],
        "end_time_us": final.time_ms * 1000.0,
        "structure_mesh_mm": metadata["structure_mesh_mm"],
        "mm_ale_mesh_mm": metadata["mm_ale_mesh_mm"],
        "initial_side_elements": initial_side_count,
        "active_side_elements": final_side_count,
        "active_side_fraction": active_fraction,
        "initial_cap_elements": initial_cap_count,
        "active_cap_elements": final_cap_count,
        "active_cap_fraction": (
            final_cap_count / initial_cap_count if initial_cap_count else float("nan")
        ),
        "side_fragments_quarter": side_fragments,
        "side_fragments_full_equivalent": side_fragments * 4,
        "cap_fragments_quarter": cap_fragments,
        "fragment_element_p50": (
            float(np.median(fragment_counts)) if fragment_counts.size else float("nan")
        ),
        "fragment_element_p95": (
            float(np.quantile(fragment_counts, 0.95))
            if fragment_counts.size else float("nan")
        ),
        "maximum_axial_speed_0_mps": speed_0,
        "maximum_axial_speed_90_mps": speed_90,
        "maximum_axial_z_0_mm": z_0,
        "maximum_axial_z_90_mm": z_90,
        "delta_0_90_pct": 100.0 * (speed_90 / speed_0 - 1.0),
        "classification": classify(active_fraction, side_fragments),
        **frame_statistics(final),
        "solver_normal": normal,
        "solver_elapsed_s": elapsed,
    }


def write_csv(path: Path, rows: Sequence[dict]) -> None:
    fields = list(rows[0])
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot_results(rows: Sequence[dict], path: Path) -> None:
    fs = np.array([row["shell_fs"] for row in rows])
    active = np.array([row["active_side_fraction"] for row in rows])
    fragments = np.array([row["side_fragments_quarter"] for row in rows])
    v0 = np.array([row["maximum_axial_speed_0_mps"] for row in rows])
    v90 = np.array([row["maximum_axial_speed_90_mps"] for row in rows])
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), constrained_layout=True)
    axes[0, 0].plot(fs, active, "o-", color="#4c78a8")
    axes[0, 0].axhspan(0.75, 0.95, color="#54a24b", alpha=0.12)
    axes[0, 0].set_xlabel("统一侧壳 FS")
    axes[0, 0].set_ylabel("侧壳剩余单元比例")
    axes[0, 0].set_title("质量保持")
    axes[0, 0].grid(color="0.9")

    axes[0, 1].plot(fs, fragments, "o-", color="#f58518")
    axes[0, 1].axhspan(150, 220, color="#54a24b", alpha=0.12)
    axes[0, 1].set_xlabel("统一侧壳 FS")
    axes[0, 1].set_ylabel("1/4 侧壳连通块数")
    axes[0, 1].set_title("破碎数量")
    axes[0, 1].grid(color="0.9")

    axes[1, 0].plot(fs, v0, "o-", label="0°长轴", color="#4c78a8")
    axes[1, 0].plot(fs, v90, "s-", label="90°短轴", color="#e45756")
    axes[1, 0].set_xlabel("统一侧壳 FS")
    axes[1, 0].set_ylabel("轴向最大截面速度 / (m s$^{-1}$)")
    axes[1, 0].set_title("速度")
    axes[1, 0].grid(color="0.9")
    axes[1, 0].legend(frameon=False)

    positions = np.arange(len(rows))
    colors = [
        "#54a24b" if row["classification"] == "candidate" else "#b8b8b8"
        for row in rows
    ]
    axes[1, 1].bar(
        positions,
        [row["active_side_fraction"] for row in rows],
        color=colors,
    )
    axes[1, 1].set_xticks(positions, [f"{row['shell_fs']:g}" for row in rows])
    axes[1, 1].set_xlabel("统一侧壳 FS")
    axes[1, 1].set_ylabel("侧壳剩余单元比例")
    axes[1, 1].set_title("候选判定")
    axes[1, 1].grid(axis="y", color="0.9")
    for axis in axes.flat:
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_readme(rows: Sequence[dict], path: Path) -> None:
    lines = [
        "# 合并侧壳 PART 的 FS 扫描",
        "",
        "侧壳 PID 2、3、7 已合并为一个 PID 2，使用统一 FS；端盖 PID 6 保持独立。"
        "几何、1 mm 结构网格、2 mm MM-ALE、炸药和 8 MPI 与基准 E2 相同。",
        "",
        "## 结果",
        "",
        "| FS | 壳剩余 | 1/4 壳碎片 | 端盖剩余 | v0 | v90 | 判定 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['shell_fs']:g} | {row['active_side_fraction']:.1%} | "
            f"{row['side_fragments_quarter']} | "
            f"{row['active_cap_fraction']:.1%} | "
            f"{row['maximum_axial_speed_0_mps']:.1f} | "
            f"{row['maximum_axial_speed_90_mps']:.1f} | "
            f"{row['classification']} |"
        )
    lines.extend(
        [
            "",
            "候选区间暂定为：侧壳剩余比例 75%–95%、1/4 模型连通块数 150–220。"
            "该判据只用于筛选，最终还要检查破片形状、端盖行为和速度方向。",
            "",
            "![FS扫描](merged_fs_comparison.png)",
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
    runs = []
    for case_dir in sorted(root.glob("MERGED-E2-FS*")):
        metadata_path = case_dir / "case.json"
        if not metadata_path.is_file():
            continue
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        runs.append(Run(float(metadata["shell_fs"]), case_dir.name, case_dir))
    if not runs:
        raise FileNotFoundError(f"no merged FS cases under {root}")
    rows = [collect_run(run, output) for run in sorted(runs, key=lambda run: run.fs)]
    write_csv(output / "key_results.csv", rows)
    plot_results(rows, output / "merged_fs_comparison.png")
    write_readme(rows, output / "README.md")
    print(f"wrote merged FS report to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
