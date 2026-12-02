"""Generate E2 quarter-model initiation variants from the 2024 paper."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from generate_grooved_mm_ale_case import (  # noqa: E402
    ALE_SIZE,
    CAP_FS,
    CASES,
    END_TIME,
    LIGAMENT_FS,
    MPI_PROCESSES,
    SOLVER_BAT,
    STRUCTURE_SIZE,
    build_deck_for_case,
)


E2 = next(case for case in CASES if case.paper_id == "E2")


@dataclass(frozen=True)
class InitiationVariant:
    mode: str
    case_id: str
    description: str


VARIANTS = (
    InitiationVariant("I", "CAL24-E2-I-center", "end-face center single point"),
    InitiationVariant("II", "CAL24-E2-II-minor-double",
                      "minor-axis midpoint symmetric double point"),
    InitiationVariant("III", "CAL24-E2-III-major-double",
                      "major-axis midpoint symmetric double point"),
    InitiationVariant("IV", "CAL24-E2-IV-four",
                      "minor and major-axis midpoint four point"),
    InitiationVariant("V", "CAL24-E2-V-face", "simultaneous end-face initiation"),
)


def detonation_points(mode: str, z: float) -> list[tuple[float, float, float]]:
    if mode == "I":
        return [(0.0, 0.0, z)]
    if mode == "II":
        return [(0.0, 0.5 * E2.semi_minor, z)]
    if mode == "III":
        return [(0.5 * E2.semi_major, 0.0, z)]
    if mode == "IV":
        return [
            (0.0, 0.5 * E2.semi_minor, z),
            (0.5 * E2.semi_major, 0.0, z),
        ]
    if mode == "V":
        spacing = 0.5 * ALE_SIZE
        points = []
        x = spacing
        while x < E2.semi_major:
            y = spacing
            while y < E2.semi_minor:
                if (x / E2.semi_major) ** 2 + (y / E2.semi_minor) ** 2 < 1.0:
                    points.append((x, y, z))
                y += ALE_SIZE
            x += ALE_SIZE
        return [(0.0, 0.0, z), *points]
    raise ValueError(f"unknown initiation mode: {mode}")


def write_summary(output_root: Path, rows: Sequence[dict]) -> None:
    columns = [
        "mode", "case", "description", "detonation_card_count",
        "semi_major_mm", "semi_minor_mm", "thickness_mm",
        "groove_count", "nodes_quarter", "solids_quarter",
        "structure_mesh_mm", "mm_ale_mesh_mm", "cap_fs",
        "ligament_fs", "endtim_ms", "mpi_processes",
    ]
    with (output_root / "case_summary.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in columns})


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(r"D:\MyStuff\Research\sim-playground\fem-ale-2024-E2-initiation-1201"),
    )
    parser.add_argument(
        "--modes",
        default="I,II,III,IV,V",
        help="comma-separated initiation modes from I to V",
    )
    args = parser.parse_args(argv)
    requested = [item.strip() for item in args.modes.split(",") if item.strip()]
    by_mode = {variant.mode: variant for variant in VARIANTS}
    unknown = sorted(set(requested) - set(by_mode))
    if unknown:
        parser.error(f"unknown initiation modes: {unknown}")
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for mode in requested:
        variant = by_mode[mode]
        points = detonation_points(mode, 0.5 * ALE_SIZE)
        deck, shell = build_deck_for_case(
            E2,
            CAP_FS,
            ale_size=ALE_SIZE,
            detonation_points=points,
        )
        case_dir = output_root / variant.case_id
        case_dir.mkdir(parents=True, exist_ok=True)
        geometry_name = "geometry_quarter.k"
        entry, geometry = deck.split_geometry(geometry_name)
        entry.write(case_dir / "model.k")
        geometry.write(case_dir / geometry_name)
        (case_dir / "lsruncommand.bat").write_text(SOLVER_BAT, encoding="utf-8")
        metadata = {
            "mode": mode,
            "case": variant.case_id,
            "description": variant.description,
            "detonation_card_count": len(points),
            "detonation_points": points,
            "semi_major_mm": E2.semi_major,
            "semi_minor_mm": E2.semi_minor,
            "thickness_mm": E2.thickness,
            "groove_count": E2.groove_count,
            "nodes_quarter": len(shell.nodes),
            "solids_quarter": len(shell.solids),
            "structure_mesh_mm": STRUCTURE_SIZE,
            "mm_ale_mesh_mm": ALE_SIZE,
            "cap_fs": CAP_FS,
            "ligament_fs": LIGAMENT_FS,
            "endtim_ms": END_TIME,
            "mpi_processes": MPI_PROCESSES,
            "configuration": asdict(E2),
        }
        (case_dir / "case.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        rows.append(metadata)
        print(json.dumps(metadata, ensure_ascii=False, indent=2))
    write_summary(output_root, rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
