"""Diagnose the azimuthal uniformity of the circular-section model.

The post-processing report counts surviving shell solid elements as field
samples.  This script makes dedicated 100/150/200 us radial plots with the
correct absolute-position reconstruction and splits the 150 us azimuth
statistics into side wall and end caps.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from lasso.dyna import ArrayType, D3plot  # noqa: E402

from postprocess_elliptical_results import (  # noqa: E402
    DISPLAY_SPEED_MAX,
    configure_matplotlib,
    nearest_state_indexes,
    read_all_times,
)


INPUT = Path(
    r"D:\MyStuff\Research\sim-playground\elliptical20261030"
    r"\circle-no-sph-full\d3plot"
)
OUTPUT = (
    ROOT
    / "outputs"
    / "elliptical20261030"
    / "circle-no-sph-full"
    / "diagnostics"
)
AZIMUTH_BIN_SIZE = 15.0


def read_shell_frames(
    d3plot: Path,
    times_us: Sequence[float],
) -> list[dict[str, np.ndarray | float]]:
    all_times = read_all_times(d3plot)
    state_indexes = nearest_state_indexes(all_times, times_us)
    reader = D3plot(
        str(d3plot),
        state_filter=set(state_indexes),
        buffered_reading=True,
        state_array_filter=[
            ArrayType.global_timesteps,
            ArrayType.element_solid_is_alive,
            ArrayType.node_displacement,
            ArrayType.node_velocity,
        ],
    )
    arrays = reader.arrays
    times = np.asarray(arrays[ArrayType.global_timesteps], dtype=float)
    coordinates = np.asarray(arrays[ArrayType.node_coordinates], dtype=float)
    # In this lasso/version, node_displacement already stores absolute
    # per-state node positions (see postprocess_elliptical_results.py).
    current_positions = np.asarray(
        arrays[ArrayType.node_displacement], dtype=float
    )
    velocity = np.asarray(arrays[ArrayType.node_velocity], dtype=float)
    alive = np.asarray(arrays[ArrayType.element_solid_is_alive], dtype=float)
    element_nodes = np.asarray(
        arrays[ArrayType.element_solid_node_indexes], dtype=np.int64
    )
    part_indexes = np.asarray(arrays[ArrayType.element_solid_part_indexes])
    part_ids = np.asarray(arrays[ArrayType.part_ids], dtype=np.int64)
    shell_part_index = int(np.flatnonzero(part_ids == 2)[0])
    shell_elements = np.flatnonzero(part_indexes == shell_part_index)

    frames: list[dict[str, np.ndarray | float]] = []
    for frame_index, time in enumerate(times):
        active_mask = alive[frame_index, shell_elements] > 0.5
        active_elements = shell_elements[active_mask]
        active_nodes = element_nodes[active_elements]
        initial = coordinates[active_nodes].mean(axis=1)
        positions = current_positions[frame_index, active_nodes].mean(axis=1)
        velocities = velocity[frame_index, active_nodes].mean(axis=1)
        frames.append(
            {
                "time_ms": float(time),
                "initial": initial,
                "positions": positions,
                "positions_old_buggy": initial + positions,
                "speeds": np.linalg.norm(velocities, axis=1),
            }
        )
    return frames


def region_masks(initial: np.ndarray) -> dict[str, np.ndarray]:
    z = initial[:, 2]
    return {
        "all": np.ones(len(z), dtype=bool),
        "sidewall": (z > 1.0e-6) & (z < 100.0 - 1.0e-6),
        "bottom_cap": z <= 1.0e-6,
        "top_cap": z >= 100.0 - 1.0e-6,
    }


def plot_multi_time_radial(
    frames: Sequence[dict[str, np.ndarray | float]],
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(
        1, len(frames), figsize=(5.4 * len(frames), 5.2), constrained_layout=True
    )
    norm = Normalize(vmin=0.0, vmax=DISPLAY_SPEED_MAX, clip=True)
    scatter = None
    for axis, frame in zip(np.atleast_1d(axes), frames, strict=True):
        initial = np.asarray(frame["initial"])
        positions = np.asarray(frame["positions"])
        speeds = np.asarray(frame["speeds"])
        mask = region_masks(initial)["all"]
        scatter = axis.scatter(
            positions[mask, 0],
            positions[mask, 1],
            c=speeds[mask],
            cmap="jet",
            norm=norm,
            s=5.0,
            linewidths=0,
            rasterized=True,
        )
        axis.set_xlim(-220.0, 220.0)
        axis.set_ylim(-220.0, 220.0)
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlabel("x / mm")
        axis.set_ylabel("y / mm")
        axis.grid(color="0.9", linewidth=0.5)
        axis.set_title(f"t = {float(frame['time_ms']) * 1000.0:.1f} μs")
    if scatter is not None:
        colorbar = fig.colorbar(
            scatter,
            ax=np.atleast_1d(axes),
            orientation="horizontal",
            shrink=0.58,
            pad=0.04,
            extend="max",
        )
        colorbar.set_label(r"速度 $|v|$ / (m s$^{-1}$)")
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_region_radial(
    frame: dict[str, np.ndarray | float],
    output_path: Path,
) -> None:
    initial = np.asarray(frame["initial"])
    positions = np.asarray(frame["positions"])
    speeds = np.asarray(frame["speeds"])
    masks = region_masks(initial)
    panels = (
        ("全部壳单元", masks["all"]),
        ("侧壁 (0 < z0 < 100)", masks["sidewall"]),
        ("端盖 (z0 ≤ 0 或 z0 ≥ 100)", masks["bottom_cap"] | masks["top_cap"]),
    )
    norm = Normalize(vmin=0.0, vmax=DISPLAY_SPEED_MAX, clip=True)
    fig, axes = plt.subplots(
        1, 3, figsize=(15.6, 5.2), constrained_layout=True
    )
    scatter = None
    for axis, (title, mask) in zip(axes, panels, strict=True):
        scatter = axis.scatter(
            positions[mask, 0],
            positions[mask, 1],
            c=speeds[mask],
            cmap="jet",
            norm=norm,
            s=5.0,
            linewidths=0,
            rasterized=True,
        )
        axis.set_xlim(-220.0, 220.0)
        axis.set_ylim(-220.0, 220.0)
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlabel("x / mm")
        axis.set_ylabel("y / mm")
        axis.grid(color="0.9", linewidth=0.5)
        axis.set_title(f"{title}  n={int(mask.sum())}")
    if scatter is not None:
        colorbar = fig.colorbar(
            scatter,
            ax=axes,
            orientation="horizontal",
            shrink=0.58,
            pad=0.04,
            extend="max",
        )
        colorbar.set_label(r"速度 $|v|$ / (m s$^{-1}$)")
    fig.suptitle(
        f"圆截面全模型径向破片场：t = {float(frame['time_ms']) * 1000.0:.1f} μs",
        fontsize=12,
    )
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def azimuth_statistics(
    frame: dict[str, np.ndarray | float],
    masks: dict[str, np.ndarray],
) -> list[dict[str, float | int | str]]:
    initial = np.asarray(frame["initial"])
    speeds = np.asarray(frame["speeds"])
    azimuth = np.degrees(np.arctan2(initial[:, 1], initial[:, 0])) % 360.0
    edges = np.arange(0.0, 360.0 + AZIMUTH_BIN_SIZE, AZIMUTH_BIN_SIZE)
    indices = np.clip(np.digitize(azimuth, edges) - 1, 0, len(edges) - 2)
    rows: list[dict[str, float | int | str]] = []
    for region, mask in masks.items():
        counts = np.bincount(indices[mask], minlength=len(edges) - 1)
        for index, count in enumerate(counts):
            values = speeds[mask & (indices == index)]
            rows.append(
                {
                    "region": region,
                    "time_us": float(frame["time_ms"]) * 1000.0,
                    "angle_start_deg": float(edges[index]),
                    "angle_end_deg": float(edges[index + 1]),
                    "angle_center_deg": float((edges[index] + edges[index + 1]) / 2.0),
                    "count": int(count),
                    "fraction": float(count / max(1, int(mask.sum()))),
                    "speed_mean_mps": float(values.mean()) if values.size else np.nan,
                    "speed_median_mps": float(np.median(values)) if values.size else np.nan,
                    "speed_p95_mps": float(np.quantile(values, 0.95)) if values.size else np.nan,
                }
            )
    return rows


def plot_azimuth(
    rows: Sequence[dict[str, float | int | str]],
    output_path: Path,
) -> None:
    regions = [("all", "全部壳单元"), ("sidewall", "侧壁"), ("bottom_cap", "底端盖"), ("top_cap", "顶端盖")]
    colors = {"all": "0.15", "sidewall": "#1f77b4", "bottom_cap": "#d1495b", "top_cap": "#2a9d8f"}
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.0), constrained_layout=True)
    for region, label in regions:
        selected = [row for row in rows if row["region"] == region]
        if not selected:
            continue
        center = np.array([row["angle_center_deg"] for row in selected])
        count = np.array([row["count"] for row in selected], dtype=float)
        mean = np.array([row["speed_mean_mps"] for row in selected], dtype=float)
        median = np.array([row["speed_median_mps"] for row in selected], dtype=float)
        axes[0, 0].plot(center, count, "o-", color=colors[region], label=label, linewidth=1.4)
        axes[0, 1].plot(center, count / count.mean(), "o-", color=colors[region], label=label, linewidth=1.4)
        axes[1, 0].plot(center, mean, "o-", color=colors[region], label=label, linewidth=1.4)
        axes[1, 1].plot(center, median, "o-", color=colors[region], label=label, linewidth=1.4)
    axes[0, 0].set_ylabel("数量 / 15°")
    axes[0, 1].set_ylabel("数量 / 该区域平均值")
    axes[1, 0].set_ylabel(r"平均速度 / (m s$^{-1}$)")
    axes[1, 1].set_ylabel(r"中位速度 / (m s$^{-1}$)")
    for axis in axes.flat:
        axis.set_xlim(0.0, 360.0)
        axis.set_xticks(np.arange(0.0, 361.0, 45.0))
        axis.set_xlabel("初始方位角 θ / °")
        axis.grid(color="0.9", linewidth=0.5)
        axis.legend(frameon=False, fontsize=8)
    fig.suptitle("圆截面全模型 150 μs 周向统计", fontsize=12)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_old_vs_fixed(
    frame: dict[str, np.ndarray | float],
    output_path: Path,
) -> None:
    speeds = np.asarray(frame["speeds"])
    norm = Normalize(vmin=0.0, vmax=DISPLAY_SPEED_MAX, clip=True)
    panels = (
        ("旧口径：初始坐标 + 位置数组", np.asarray(frame["positions_old_buggy"])),
        ("修正：位置数组直接作为当前坐标", np.asarray(frame["positions"])),
    )
    fig, axes = plt.subplots(
        1, 2, figsize=(10.8, 5.2), constrained_layout=True
    )
    scatter = None
    for axis, (title, positions) in zip(axes, panels, strict=True):
        scatter = axis.scatter(
            positions[:, 0],
            positions[:, 1],
            c=speeds,
            cmap="jet",
            norm=norm,
            s=5.0,
            linewidths=0,
            rasterized=True,
        )
        axis.set_xlim(-220.0, 220.0)
        axis.set_ylim(-220.0, 220.0)
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlabel("x / mm")
        axis.set_ylabel("y / mm")
        axis.grid(color="0.9", linewidth=0.5)
        axis.set_title(title)
    if scatter is not None:
        colorbar = fig.colorbar(
            scatter,
            ax=axes,
            orientation="horizontal",
            shrink=0.58,
            pad=0.04,
            extend="max",
        )
        colorbar.set_label(r"速度 $|v|$ / (m s$^{-1}$)")
    fig.suptitle(
        f"圆截面全模型坐标口径对比：t = {float(frame['time_ms']) * 1000.0:.1f} μs",
        fontsize=12,
    )
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_rows(rows: Sequence[dict[str, float | int | str]], path: Path) -> None:
    fields = [
        "region",
        "time_us",
        "angle_start_deg",
        "angle_end_deg",
        "angle_center_deg",
        "count",
        "fraction",
        "speed_mean_mps",
        "speed_median_mps",
        "speed_p95_mps",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--d3plot", type=Path, default=INPUT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    configure_matplotlib()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    frames = read_shell_frames(args.d3plot, (100.0, 150.0, 200.0))
    for frame in frames:
        print(
            f"t={float(frame['time_ms']) * 1000:.2f} us "
            f"n={len(np.asarray(frame['positions']))}"
        )
    plot_multi_time_radial(frames, args.output_dir / "radial_100_150_200us.png")
    frame_150 = frames[1]
    plot_old_vs_fixed(
        frame_150, args.output_dir / "radial_150us_old_vs_fixed.png"
    )
    plot_region_radial(frame_150, args.output_dir / "radial_150us_by_region.png")
    rows = azimuth_statistics(frame_150, region_masks(np.asarray(frame_150["initial"])))
    write_rows(rows, args.output_dir / "azimuth_150us_by_region.csv")
    plot_azimuth(rows, args.output_dir / "azimuth_150us_by_region.png")
    print(f"wrote diagnostics to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
