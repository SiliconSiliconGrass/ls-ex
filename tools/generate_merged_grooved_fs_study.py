"""Generate a fixed-geometry FS sweep with a merged grooved side shell."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from generate_grooved_mm_ale_case import (  # noqa: E402
    ALE_SIZE,
    CAP_FS,
    CASES,
    SOLVER_BAT,
    STRUCTURE_SIZE,
    build_deck_for_case,
)


E2 = next(case for case in CASES if case.paper_id == "E2")
DEFAULT_FS_VALUES = (0.15, 0.25, 0.40, 0.60)
DEFAULT_END_TIME = 0.06


def case_id(fs: float) -> str:
    return f"MERGED-E2-FS{round(100 * fs):03d}"


def write_summary(output_root: Path, rows: Sequence[dict]) -> None:
    fields = [
        "case",
        "paper_case",
        "merged_shell",
        "shell_fs",
        "cap_fs",
        "end_time_ms",
        "structure_mesh_mm",
        "mm_ale_mesh_mm",
        "nodes_quarter",
        "solids_quarter",
        "mpi_processes",
    ]
    with (output_root / "case_summary.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(
            r"D:\MyStuff\Research\sim-playground"
            r"\fem-ale-grooved-merged-fs-1202"
        ),
    )
    parser.add_argument(
        "--fs-values",
        default=",".join(f"{value:g}" for value in DEFAULT_FS_VALUES),
        help="comma-separated uniform side-shell failure strains",
    )
    parser.add_argument("--end-time", type=float, default=DEFAULT_END_TIME)
    parser.add_argument("--ale-size", type=float, default=ALE_SIZE)
    args = parser.parse_args(argv)
    fs_values = tuple(
        float(token.strip())
        for token in args.fs_values.split(",")
        if token.strip()
    )
    if not fs_values:
        parser.error("at least one FS value is required")
    if any(not 0.0 < value <= 10.0 for value in fs_values):
        parser.error("FS values must be in (0, 10]")
    if args.end_time <= 0.0 or args.ale_size <= 0.0:
        parser.error("end time and ALE size must be positive")
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for fs in fs_values:
        identifier = case_id(fs)
        deck, shell = build_deck_for_case(
            E2,
            cap_fs=CAP_FS,
            ale_size=args.ale_size,
            merge_side_shell=True,
            shell_fs=fs,
            end_time=args.end_time,
        )
        case_dir = output_root / identifier
        case_dir.mkdir(parents=True, exist_ok=True)
        geometry_name = "geometry_quarter.k"
        entry, geometry = deck.split_geometry(geometry_name)
        entry.write(case_dir / "model.k")
        geometry.write(case_dir / geometry_name)
        (case_dir / "lsruncommand.bat").write_text(SOLVER_BAT, encoding="utf-8")
        metadata = {
            "case": identifier,
            "paper_case": E2.paper_id,
            "merged_shell": True,
            "shell_fs": fs,
            "cap_fs": CAP_FS,
            "end_time_ms": args.end_time,
            "structure_mesh_mm": STRUCTURE_SIZE,
            "mm_ale_mesh_mm": args.ale_size,
            "nodes_quarter": len(shell.nodes),
            "solids_quarter": len(shell.solids),
            "mpi_processes": 8,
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
