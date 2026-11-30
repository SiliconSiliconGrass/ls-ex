"""Generate an inspectable grooved E1 fragment-ring shell keyword file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402

from ls_ex import (
    assess_hex_mesh_quality,
    build_keyword_file,
    grooved_elliptical_shell_mesh,
    hex_volume,
)


ROOT = Path(__file__).resolve().parents[1]


def write_preview(mesh, path: Path) -> None:
    ring_cells = 4
    target_z = 0.5 * 4.3 / ring_cells
    faces = []
    for _, _, corners in mesh.solids:
        center_z = sum(mesh.nodes[nid][2] for nid in corners) / 8.0
        if abs(center_z - target_z) < 1.0e-8:
            faces.append([
                (mesh.nodes[nid][0], mesh.nodes[nid][1])
                for nid in corners[:4]
            ])
    figure, axis = plt.subplots(figsize=(12.0, 6.2), constrained_layout=True)
    collection = PolyCollection(
        faces,
        facecolors="#7fa8b8",
        edgecolors="white",
        linewidths=0.25,
    )
    axis.add_collection(collection)
    xs = [point[0] for face in faces for point in face]
    ys = [point[1] for face in faces for point in face]
    axis.set_xlim(min(xs) - 3.0, max(xs) + 3.0)
    axis.set_ylim(min(ys) - 3.0, max(ys) + 3.0)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("x / mm")
    axis.set_ylabel("y / mm")
    axis.set_title(
        "CAL23-E1-G first fragment-ring cross-section\n"
        "44 inner grooves, width 0.3 mm, outer ligament 1.5 mm"
    )
    axis.grid(color="0.9", linewidth=0.5)
    figure.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=(
        ROOT / "outputs" / "grooved-fragment-ring-sample" /
        "CAL23-E1-G-full.k"
    ))
    parser.add_argument("--element-size", type=float, default=1.0)
    args = parser.parse_args(argv)

    mesh = grooved_elliptical_shell_mesh(
        major_axis=71.16,
        minor_axis=28.46,
        ring_count=20,
        ring_height=4.3,
        thickness=3.763,
        groove_count=44,
        groove_width=0.3,
        residual_thickness=1.5,
        element_size=args.element_size,
        pid=1,
        symmetry="full",
    )
    negative = sum(
        hex_volume([mesh.nodes[nid] for nid in corners]) <= 0.0
        for _, _, corners in mesh.solids
    )
    quality = assess_hex_mesh_quality(mesh, target_size=args.element_size)
    deck = build_keyword_file(
        mesh,
        title="CAL23-E1-G grooved fragment-ring shell sample",
    )
    deck.header.extend([
        "$# sample only: grooved shell geometry, no explosive/ALE domain",
        "$# 2023 E1: a=35.58 mm b=14.23 mm d=3.763 mm",
        "$# 20 rings x 4.3 mm, 44 longitudinal grooves, width 0.3 mm",
        "$# inner grooves, continuous outer ligament thickness 1.5 mm",
        f"$# mesh={len(mesh.nodes)} nodes, {len(mesh.solids)} solids",
    ])
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    deck.write(output)
    preview = output.with_name("CAL23-E1-G-cross-section.png")
    write_preview(mesh, preview)
    summary = {
        "output": str(output),
        "preview": str(preview),
        "nodes": len(mesh.nodes),
        "solids": len(mesh.solids),
        "volume_mm3": mesh.solid_volume,
        "negative_volume_solids": negative,
        "groove_count": 44,
        "ring_count": 20,
        "ring_height_mm": 4.3,
        "groove_width_mm": 0.3,
        "residual_thickness_mm": 1.5,
        "element_size_mm": args.element_size,
        "quality": {
            "passed": quality.passed,
            "scaled_jacobian_min": quality.scaled_jacobian.minimum,
            "skewness_max": quality.skewness.maximum,
            "aspect_ratio_max": quality.aspect_ratio.maximum,
        },
    }
    (output.parent / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output.parent / "README.md").write_text(
        "# CAL23-E1-G 刻槽破片环样例\n\n"
        "本样例只包含刻槽侧壳，不包含炸药、ALE 空气域或两端端盖，用于检查"
        "槽数、槽宽、残余韧带、环数和网格连接关系。\n\n"
        "- 内腔半长轴：35.58 mm；\n"
        "- 内腔半短轴：14.23 mm；\n"
        "- 壳体厚度：3.763 mm；\n"
        "- 20 个破片环，每环高 4.3 mm；\n"
        "- 每环 44 条纵向刻槽；\n"
        "- 槽宽：0.3 mm；\n"
        "- 刻槽后连续外韧带厚度：1.5 mm；\n"
        "- 结构网格：1.0 mm。\n\n"
        "`CAL23-E1-G-cross-section.png` 是第一个破片环的横截面预览。"
        "白色间隙是内表面刻槽，外侧连续环带是残余韧带。\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if negative:
        raise SystemExit(f"{negative} negative-volume elements")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
