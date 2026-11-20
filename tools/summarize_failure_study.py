"""Summarize the quarter no-SPH failure-strain study.

The study only changes the ``fs`` value in ``*MAT_PLASTIC_KINEMATIC``.
This script reads each d3plot, extracts the same selected states, and writes a
compact study summary without duplicating the large per-case point clouds.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Sequence

import numpy as np

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

TOOLS_ROOT = Path(__file__).resolve().parent
if str(TOOLS_ROOT) not in sys.path:
    sys.path.insert(0, str(TOOLS_ROOT))

from postprocess_elliptical_results import (  # noqa: E402
    analyze_case,
    configure_matplotlib,
    frame_statistics,
)


DEFAULT_ROOT = Path(
    r"D:\MyStuff\Research\sim-playground\failure-study-1112"
)
DEFAULT_TIMES_US = (0.0, 8.0, 10.0, 20.0, 40.0, 60.0, 100.0, 150.0)
SUMMARY_TIME_US = 150.0


def parse_case(case_dir: Path) -> tuple[str, float] | None:
    metadata = case_dir / "case.json"
    if metadata.is_file():
        data = json.loads(metadata.read_text(encoding="utf-8"))
        return str(data["section"]), float(data["failure_strain_fs"])
    match = re.match(r"(circle|ellipse)_fs(\d+)$", case_dir.name)
    if match:
        return match.group(1), int(match.group(2)) / 1000.0
    return None


def fragment_element_stats(frame) -> dict[str, float | int]:
    if frame.connected is None or frame.connected.element_counts.size == 0:
        return {
            "fragment_element_mean": np.nan,
            "fragment_element_median": np.nan,
            "fragment_element_p95": np.nan,
            "fragment_element_max": np.nan,
        }
    counts = np.asarray(frame.connected.element_counts, dtype=float)
    return {
        "fragment_element_mean": float(counts.mean()),
        "fragment_element_median": float(np.median(counts)),
        "fragment_element_p95": float(np.quantile(counts, 0.95)),
        "fragment_element_max": int(counts.max()),
    }


def analyze_case_dir(
    case_dir: Path,
    section: str,
    strain: float,
    times_us: Sequence[float],
    scratch: Path,
) -> dict[str, object]:
    d3plot = case_dir / "d3plot"
    if not d3plot.is_file():
        raise FileNotFoundError(d3plot)
    output_dir = scratch / case_dir.name
    result = analyze_case(
        case_name=f"{section} FS={strain:g}",
        kind="no-sph",
        mirror_symmetry=True,
        d3plot=d3plot,
        output_dir=output_dir,
        target_times_us=times_us,
        speed_max=6000.0,
    )
    initial = result.frames[0].active_count
    frames = []
    for frame in result.frames:
        stats = frame_statistics(frame)
        stats.update(fragment_element_stats(frame))
        stats["active_fraction"] = (
            frame.active_count / initial if initial else float("nan")
        )
        frames.append(stats)
    target_index = min(
        range(len(result.frames)),
        key=lambda index: abs(result.frames[index].time_ms * 1000.0 - SUMMARY_TIME_US),
    )
    target = frames[target_index]
    return {
        "section": section,
        "failure_strain_fs": strain,
        "case_dir": str(case_dir.resolve()),
        "d3plot": str(d3plot.resolve()),
        "state_count": len(result.all_times_ms),
        "time_end_us": float(result.all_times_ms[-1]) * 1000.0,
        "initial_active_count": initial,
        "summary_time_us": float(result.frames[target_index].time_ms) * 1000.0,
        "summary": target,
        "frames": frames,
    }


def write_csv(summaries: Sequence[dict[str, object]], path: Path) -> None:
    fields = [
        "section",
        "failure_strain_fs",
        "summary_time_us",
        "initial_active_count",
        "active_count",
        "active_fraction",
        "valid_count",
        "connected_fragment_count",
        "fragment_element_mean",
        "fragment_element_median",
        "fragment_element_p95",
        "fragment_element_max",
        "speed_mean_mps",
        "speed_median_mps",
        "speed_p95_mps",
        "speed_max_mps",
        "time_end_us",
        "case_dir",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for summary in summaries:
            row = {
                "section": summary["section"],
                "failure_strain_fs": summary["failure_strain_fs"],
                "summary_time_us": summary["summary_time_us"],
                "initial_active_count": summary["initial_active_count"],
                "time_end_us": summary["time_end_us"],
                "case_dir": summary["case_dir"],
            }
            row.update(summary["summary"])
            writer.writerow({key: row.get(key, "") for key in fields})


def write_frames_csv(summaries: Sequence[dict[str, object]], path: Path) -> None:
    fields = [
        "section",
        "failure_strain_fs",
        "time_us",
        "active_count",
        "active_fraction",
        "valid_count",
        "connected_fragment_count",
        "fragment_element_mean",
        "fragment_element_median",
        "fragment_element_p95",
        "fragment_element_max",
        "speed_mean_mps",
        "speed_median_mps",
        "speed_p95_mps",
        "speed_max_mps",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for summary in summaries:
            for frame in summary["frames"]:
                row = {
                    "section": summary["section"],
                    "failure_strain_fs": summary["failure_strain_fs"],
                }
                row.update(frame)
                writer.writerow({key: row.get(key, "") for key in fields})


def plot_summary(summaries: Sequence[dict[str, object]], path: Path) -> None:
    styles = {
        "circle": ("圆截面", "#d1495b", "o"),
        "ellipse": ("椭圆截面", "#1f77b4", "s"),
    }
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    panels = (
        ("active_fraction", "活动实体比例", 100.0, "%"),
        ("connected_fragment_count", "连通破片簇数量", 1.0, ""),
        ("fragment_element_p95", "连通簇单元数 p95", 1.0, "单元"),
        ("speed_median_mps", "中位速度", 1.0, "m/s"),
        ("speed_p95_mps", "95% 分位速度", 1.0, "m/s"),
        ("speed_max_mps", "最大有效速度", 1.0, "m/s"),
    )
    for axis, (key, title, scale, unit) in zip(axes.flat, panels, strict=True):
        for section, (label, color, marker) in styles.items():
            rows = sorted(
                (item for item in summaries if item["section"] == section),
                key=lambda item: item["failure_strain_fs"],
            )
            if not rows:
                continue
            x = np.array([item["failure_strain_fs"] for item in rows])
            y = np.array([item["summary"][key] * scale for item in rows], dtype=float)
            axis.plot(x, y, marker=marker, color=color, linewidth=1.6, label=label)
        axis.set_xlabel("失效应变 FS")
        axis.set_ylabel(unit or title)
        axis.set_title(title)
        axis.grid(color="0.9", linewidth=0.5)
        axis.legend(frameon=False, fontsize=8)
    fig.suptitle("圆/椭圆截面 1/4 模型：失效应变参数研究（150 μs）")
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def fmt(value: object, digits: int = 1) -> str:
    if value is None:
        return "—"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    if isinstance(value, (float, np.floating)):
        if np.isnan(value):
            return "—"
        return f"{value:.{digits}f}"
    return str(value)


def write_readme(summaries: Sequence[dict[str, object]], path: Path) -> None:
    lines = [
        "# 失效应变参数研究（1/4 no-sph）",
        "",
        "圆截面与椭圆截面 1/4 模型，no-sph，8 MPI，壳体采用 1.5 mm² 过渡环网格、",
        "中心方形缩放 0.85。只改变 `*MAT_PLASTIC_KINEMATIC` 的 `FS`。",
        "",
        "FS 取值为 0.05、0.10、0.15、0.20、0.25、0.30。FS=0.05/0.10 的算例跑到 0.2 ms，",
        "FS=0.15–0.30 按 0.15 ms 结束；本篇统一取 150 μs 的数据对比。",
        "",
        "## 150 μs 汇总",
        "",
        "| 截面 | FS | 活动实体 | 活动比例 | 连通簇 | 簇单元 p95 | 平均速度 | 中位速度 | 95% 速度 | 最大速度 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for section in ("circle", "ellipse"):
        rows = sorted(
            (item for item in summaries if item["section"] == section),
            key=lambda item: item["failure_strain_fs"],
        )
        for item in rows:
            frame = item["summary"]
            lines.append(
                "| {section} | {fs:g} | {active} | {frac:.1f}% | {clusters} | {fragp95:.0f} | "
                "{mean:.1f} | {median:.1f} | {p95:.1f} | {maxv:.1f} |".format(
                    section="圆" if section == "circle" else "椭圆",
                    fs=item["failure_strain_fs"],
                    active=frame["active_count"],
                    frac=frame["active_fraction"] * 100.0,
                    clusters=frame["connected_fragment_count"],
                    fragp95=frame["fragment_element_p95"],
                    mean=frame["speed_mean_mps"],
                    median=frame["speed_median_mps"],
                    p95=frame["speed_p95_mps"],
                    maxv=frame["speed_max_mps"],
                )
            )
    lines.extend(
        [
            "",
            "![失效应变研究汇总](failure_study_summary.png)",
            "",
            "## 主要趋势",
            "",
            "- 随着 FS 从 0.05 增大到 0.30，活动实体比例单调增加：圆截面 23.8%→47.1%，",
            "  椭圆截面 22.6%→44.0%。FS 越大，单元越晚被删除，保留的连续壳体越多。",
            "- 中位速度从约 750 m/s 上升到约 810 m/s，FS≈0.20 以后基本进入平台。",
            "- 95% 分位速度在 FS≈0.10 达到峰值（圆 1036 m/s、椭圆 1010 m/s），",
            "  随后下降到 FS=0.25–0.30 的约 942–976 m/s；高 FS 削弱了高速碎片尾部。",
            "- 连通簇数量不是单调的；但高 FS 下“簇单元数 p95”明显增大",
            "  （圆 96→287、椭圆 96→251），说明失效较晚时会保留更大的连通块。",
            "- 圆截面的活动比例和中位/95% 速度总体略高于椭圆；最大速度随机性较大，",
            "  不适合用单帧最大值判断趋势。",
            "- 若目标是获得较充分的破碎，同时避免 FS 过小导致过早删除，",
            "  FS≈0.15–0.20 是较平衡的区间；FS=0.25–0.30 会保留较大的未断裂块。",
            "",
            "## 数据文件",
            "",
            "- [`failure_study_summary.csv`](failure_study_summary.csv)：150 μs 汇总指标。",
            "- [`failure_study_frames.csv`](failure_study_frames.csv)：0–150 μs 抽样帧指标。",
            "- 各算例的完整 d3plot 和 LS-DYNA 输出保留在 `../<case>/` 下。",
            "",
            "## 说明",
            "",
            "- 活动实体是存活壳体单元，不是物理破片数；连通簇按共享节点识别。",
            "- 圆/椭圆初始单元数不同，活动实体绝对值受网格数量影响，活动比例更可比。",
            "- 速度统计使用有效速度（有限且 ≤6000 m/s）。",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--times-us", default=",".join(f"{value:g}" for value in DEFAULT_TIMES_US))
    args = parser.parse_args(argv)
    times = tuple(float(value.strip()) for value in args.times_us.split(",") if value.strip())
    configure_matplotlib()
    reports = args.root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    case_dirs = []
    for case_dir in sorted(args.root.iterdir()):
        if not case_dir.is_dir() or case_dir.name == "reports":
            continue
        parsed = parse_case(case_dir)
        if parsed is None:
            continue
        case_dirs.append((case_dir, parsed[0], parsed[1]))
    print(f"found {len(case_dirs)} cases")
    summaries = []
    with TemporaryDirectory(prefix="ls-ex-failure-summary-") as temporary:
        scratch = Path(temporary)
        for case_dir, section, strain in case_dirs:
            print(f"reading {case_dir.name} ...", flush=True)
            summaries.append(
                analyze_case_dir(case_dir, section, strain, times, scratch)
            )
    write_csv(summaries, reports / "failure_study_summary.csv")
    write_frames_csv(summaries, reports / "failure_study_frames.csv")
    plot_summary(summaries, reports / "failure_study_summary.png")
    write_readme(summaries, reports / "README.md")
    (reports / "failure_study_summary.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"wrote {reports}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
