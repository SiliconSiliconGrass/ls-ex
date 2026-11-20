"""Generate a no-SPH quarter-model failure-strain (FS) study.

Each case keeps the same geometry, mesh, ALE domain, and control cards as the
base quarter deck; only the ``fs`` field of ``*MAT_PLASTIC_KINEMATIC`` is
changed.  The base geometry is copied next to every entry deck because the
include is relative.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Sequence


DEFAULT_STRAINS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
SOLVER_BAT = (
    'call "D:\\App\\ANSYS Inc\\v252\\ansys\\bin\\winx64\\lsprepost413\\LS-Run'
    '\\lsdynaintelvar.bat" && mpiexec -localonly -np 8 '
    '"D:\\App\\ANSYS Inc\\v252\\ansys\\bin\\winx64\\lsdyna_mpp_dp_impi.exe" '
    'i=paper_no-sph_quarter.k memory=166m > lsrun.out.txt 2>&1\n'
)


def label(value: float) -> str:
    return f"fs{round(value * 1000):03d}"


def replace_failure_strain(lines: list[str], value: float) -> list[str]:
    """Replace the ``fs`` card in the first MAT_PLASTIC_KINEMATIC block."""
    result = list(lines)
    start = None
    for index, line in enumerate(result):
        if line.strip().upper().startswith("*MAT_PLASTIC_KINEMATIC"):
            start = index
            break
    if start is None:
        raise ValueError("base deck has no *MAT_PLASTIC_KINEMATIC block")
    end = len(result)
    for index in range(start + 1, len(result)):
        if result[index].startswith("*"):
            end = index
            break
    for index in range(start, end - 1):
        header = result[index].strip()
        if header.startswith("$#") and "fs" in header and "vp" in header:
            result[index + 1] = (
                f"{0.0:10.1f}{0.0:10.1f}{value:10.3f}{0.0:10.1f}"
            )
            return result
    raise ValueError("could not find the MAT_PLASTIC_KINEMATIC fs/vp card")


def write_case(
    output_root: Path,
    section: str,
    base_deck: Path,
    base_geometry: Path,
    strain: float,
    *,
    overwrite: bool,
) -> Path:
    case_dir = output_root / f"{section}_{label(strain)}"
    if case_dir.exists() and not overwrite:
        print(f"skip existing {case_dir}")
        return case_dir
    case_dir.mkdir(parents=True, exist_ok=True)
    lines = base_deck.read_text(encoding="utf-8", errors="replace").splitlines()
    lines = replace_failure_strain(lines, strain)
    header = f"$# failure study: {section} quarter no-sph, FS={strain:g}"
    lines.insert(0, header)
    (case_dir / "paper_no-sph_quarter.k").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    shutil.copy2(base_geometry, case_dir / "geometry_quarter.k")
    (case_dir / "lsruncommand.bat").write_text(SOLVER_BAT, encoding="utf-8")
    (case_dir / "case.json").write_text(
        json.dumps(
            {
                "section": section,
                "failure_strain_fs": strain,
                "base_deck": str(base_deck.resolve()),
                "base_geometry": str(base_geometry.resolve()),
                "model": "quarter no-sph",
                "mpi_processes": 8,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"wrote {case_dir}")
    return case_dir


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate quarter no-SPH failure-strain variants"
    )
    parser.add_argument("--circle-base", type=Path, required=True)
    parser.add_argument("--circle-geometry", type=Path, required=True)
    parser.add_argument("--ellipse-base", type=Path, required=True)
    parser.add_argument("--ellipse-geometry", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--failure-strain",
        type=float,
        action="append",
        help="failure strain value; repeat for several values",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    strains = tuple(args.failure_strain or DEFAULT_STRAINS)
    args.output_root.mkdir(parents=True, exist_ok=True)
    for section, deck, geometry in (
        ("circle", args.circle_base, args.circle_geometry),
        ("ellipse", args.ellipse_base, args.ellipse_geometry),
    ):
        for strain in strains:
            write_case(
                args.output_root,
                section,
                deck,
                geometry,
                strain,
                overwrite=args.overwrite,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
