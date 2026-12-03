"""Generate the remaining 2024 geometry x initiation simulation matrix."""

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
    CASE_BY_ID,
    END_TIME,
    LIGAMENT_FS,
    MPI_PROCESSES,
    SOLVER_BAT,
    STRUCTURE_SIZE,
    GroovedCase,
    build_deck_for_case,
)


@dataclass(frozen=True)
class InitiationMode:
    mode: str
    slug: str
    description: str


MODES = (
    InitiationMode("I", "center", "end-face center single point"),
    InitiationMode("II", "minor-double", "minor-axis midpoint symmetric double point"),
    InitiationMode("III", "major-double", "major-axis midpoint symmetric double point"),
    InitiationMode("IV", "four", "minor and major-axis midpoint four point"),
    InitiationMode("V", "face", "simultaneous end-face initiation"),
)
MODE_BY_ID = {mode.mode: mode for mode in MODES}
CASE_BY_PAPER_ID = {case.paper_id: case for case in CASES}


def matrix_case_id(paper_id: str, mode: str) -> str:
    variant = MODE_BY_ID[mode]
    return f"CAL24-{paper_id}-{mode}-{variant.slug}"


def detonation_points(
    mode: str,
    z: float,
    case: GroovedCase,
) -> list[tuple[float, float, float]]:
    if mode == "I":
        return [(0.0, 0.0, z)]
    if mode == "II":
        return [(0.0, 0.5 * case.semi_minor, z)]
    if mode == "III":
        return [(0.5 * case.semi_major, 0.0, z)]
    if mode == "IV":
        return [
            (0.0, 0.5 * case.semi_minor, z),
            (0.5 * case.semi_major, 0.0, z),
        ]
    if mode == "V":
        spacing = 0.5 * ALE_SIZE
        points = []
        x = spacing
        while x < case.semi_major:
            y = spacing
            while y < case.semi_minor:
                if (
                    (x / case.semi_major) ** 2
                    + (y / case.semi_minor) ** 2
                    < 1.0
                ):
                    points.append((x, y, z))
                y += ALE_SIZE
            x += ALE_SIZE
        return [(0.0, 0.0, z), *points]
    raise ValueError(f"unknown initiation mode: {mode}")


def write_summary(output_root: Path, rows: Sequence[dict]) -> None:
    columns = [
        "paper_case",
        "mode",
        "case",
        "description",
        "detonation_card_count",
        "semi_major_mm",
        "semi_minor_mm",
        "short_long_ratio",
        "thickness_mm",
        "groove_count",
        "nodes_quarter",
        "solids_quarter",
        "structure_mesh_mm",
        "mm_ale_mesh_mm",
        "cap_fs",
        "ligament_fs",
        "endtim_ms",
        "mpi_processes",
    ]
    with (output_root / "case_summary.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(
            {name: row.get(name, "") for name in columns}
            for row in rows
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(
            r"D:\MyStuff\Research\sim-playground"
            r"\fem-ale-2024-full-matrix-1203"
        ),
    )
    parser.add_argument(
        "--paper-cases",
        default="E1,E3,E4,C1",
        help="comma-separated paper cross-section IDs",
    )
    parser.add_argument(
        "--modes",
        default="I,II,III,IV,V",
        help="comma-separated initiation modes",
    )
    args = parser.parse_args(argv)
    paper_ids = [
        token.strip() for token in args.paper_cases.split(",") if token.strip()
    ]
    mode_ids = [
        token.strip() for token in args.modes.split(",") if token.strip()
    ]
    unknown_cases = sorted(set(paper_ids) - set(CASE_BY_PAPER_ID))
    unknown_modes = sorted(set(mode_ids) - set(MODE_BY_ID))
    if unknown_cases:
        parser.error(f"unknown paper cases: {unknown_cases}")
    if unknown_modes:
        parser.error(f"unknown initiation modes: {unknown_modes}")

    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for paper_id in paper_ids:
        case = CASE_BY_PAPER_ID[paper_id]
        for mode_id in mode_ids:
            mode = MODE_BY_ID[mode_id]
            identifier = matrix_case_id(paper_id, mode_id)
            points = detonation_points(mode_id, 0.5 * ALE_SIZE, case)
            deck, shell = build_deck_for_case(
                case,
                CAP_FS,
                ale_size=ALE_SIZE,
                detonation_points=points,
            )
            case_dir = output_root / identifier
            case_dir.mkdir(parents=True, exist_ok=True)
            geometry_name = "geometry_quarter.k"
            entry, geometry = deck.split_geometry(geometry_name)
            entry.write(case_dir / "model.k")
            geometry.write(case_dir / geometry_name)
            (case_dir / "lsruncommand.bat").write_text(SOLVER_BAT, encoding="utf-8")
            metadata = {
                "paper_case": paper_id,
                "mode": mode_id,
                "case": identifier,
                "description": mode.description,
                "detonation_card_count": len(points),
                "detonation_points": points,
                "semi_major_mm": case.semi_major,
                "semi_minor_mm": case.semi_minor,
                "short_long_ratio": case.semi_minor / case.semi_major,
                "thickness_mm": case.thickness,
                "groove_count": case.groove_count,
                "nodes_quarter": len(shell.nodes),
                "solids_quarter": len(shell.solids),
                "structure_mesh_mm": STRUCTURE_SIZE,
                "mm_ale_mesh_mm": ALE_SIZE,
                "cap_fs": CAP_FS,
                "ligament_fs": LIGAMENT_FS,
                "endtim_ms": END_TIME,
                "mpi_processes": MPI_PROCESSES,
                "configuration": asdict(case),
            }
            (case_dir / "case.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            rows.append(metadata)
            print(
                f"{identifier}: {len(shell.solids)} quarter solids, "
                f"{len(points)} detonation cards",
                flush=True,
            )
    write_summary(output_root, rows)
    print(f"wrote {len(rows)} cases under {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
