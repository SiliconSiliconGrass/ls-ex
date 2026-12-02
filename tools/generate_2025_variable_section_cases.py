"""Generate the 2025 elliptical variable-section FEM + MM-ALE screening cases.

The three cases use the bottom cross-section dimensions from Zhang et al.
(2025), a 3.4 degree linear taper, 30CrMnSi2A properties, and the paper's
aluminized-explosive JWL parameters.  The paper does not give numerical
``l1``/``l2`` values, so this first screening model uses the repository's
100 mm linear-frustum approximation with the paper's 9.6 mm wall thickness.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
sys.path.insert(0, str(ROOT / "tools"))

from build_elliptic_frustum_blast import (  # noqa: E402
    build_deck,
    taper_ratio,
)
from convert_to_general_ale import convert  # noqa: E402
from generate_fem_ale_calibration import (  # noqa: E402
    _assert_mm_ale,
    _assert_no_sph,
    _contact_eroding,
    _remove_keyword,
    _replace_keyword,
    _structural_part_set,
)
from generate_grooved_mm_ale_case import SOLVER_BAT  # noqa: E402
from ls_ex import EllipticFrustum, KeywordFile, hex_volume  # noqa: E402


@dataclass(frozen=True)
class VariableSectionCase:
    case_id: str
    long_to_short_ratio: float
    semi_major: float
    semi_minor: float


CASES = (
    VariableSectionCase("TR25-R12", 1.2, 43.20, 36.00),
    VariableSectionCase("TR25-R13", 1.3, 44.96, 34.59),
    VariableSectionCase("TR25-R14", 1.4, 46.66, 33.33),
)
CASE_BY_ID = {case.case_id: case for case in CASES}

HEIGHT = 100.0
THICKNESS = 9.6
CONE_ANGLE = 90.0 - 3.4
STRUCTURE_SIZE = 2.0
ALE_SIZE = 2.0
AIR_MARGIN = 40.0
END_TIME = 0.15
MPI_PROCESSES = 8
FAILURE_STRAIN = 0.20
SHELL_DENSITY = 0.00783
EXPLOSIVE_DENSITY = 0.001823
PAPER_CHARGE_MASS_G = 1450.0


def case_taper(case: VariableSectionCase) -> float:
    return taper_ratio(case.semi_major, HEIGHT, CONE_ANGLE)


def case_masses(case: VariableSectionCase) -> dict[str, float]:
    ratio = case_taper(case)
    charge_volume = (
        math.pi
        * case.semi_major
        * case.semi_minor
        * HEIGHT
        * (1.0 + ratio + ratio * ratio)
        / 3.0
    )
    shell_volume = EllipticFrustum.analytic_shell_volume(
        2.0 * case.semi_major,
        2.0 * case.semi_minor,
        HEIGHT,
        ratio,
        THICKNESS,
    )
    charge_mass = charge_volume * EXPLOSIVE_DENSITY
    shell_mass = shell_volume * SHELL_DENSITY
    return {
        "small_to_large_ratio": ratio,
        "charge_volume_mm3": charge_volume,
        "charge_mass_g": charge_mass,
        "shell_volume_mm3": shell_volume,
        "shell_mass_g": shell_mass,
        "total_mass_g": charge_mass + shell_mass,
    }


def build_case_deck(
    case: VariableSectionCase,
    *,
    structure_size: float = STRUCTURE_SIZE,
    ale_size: float = ALE_SIZE,
    end_time: float = END_TIME,
    failure_strain: float = FAILURE_STRAIN,
) -> KeywordFile:
    ratio = case_taper(case)
    source_deck = build_deck(
        major_semi=case.semi_major,
        minor_semi=case.semi_minor,
        height=HEIGHT,
        thickness=THICKNESS,
        cap_thickness=THICKNESS,
        cone_angle=CONE_ANGLE,
        element_size=structure_size,
        ale_size=ale_size,
        endtim=end_time,
        air_margin=AIR_MARGIN,
        fill="cavity",
        symmetry="quarter",
        section_label=f"{case.case_id} variable-section screening",
    )
    _replace_keyword(
        source_deck,
        "MAT_PLASTIC_KINEMATIC_TITLE",
        _shell_material(failure_strain),
    )
    with TemporaryDirectory(prefix=f"ls-ex-{case.case_id}-") as temporary:
        scratch = Path(temporary)
        source = scratch / "sale-source.k"
        converted = scratch / "mm-ale.k"
        source_deck.write(source)
        convert(
            source,
            converted,
            symmetry="quarter",
            detonation_z=0.5 * ale_size,
            major_semi=case.semi_major,
            minor_semi=case.semi_minor,
            height=HEIGHT,
            thickness=THICKNESS,
            cap_thickness=THICKNESS,
            small_ratio=ratio,
            air_margin=AIR_MARGIN,
            ale_size=ale_size,
        )
        deck = KeywordFile.load(converted)
    _remove_keyword(deck, "ALE_COUPLING_NODAL_PENALTY")
    _remove_keyword(deck, "CONTACT_ERODING_SINGLE_SURFACE")
    _insert_before_end_guard(deck)
    _assert_no_sph(deck)
    _assert_mm_ale(deck)
    masses = case_masses(case)
    deck.header.extend(
        [
            "$# paper: Zhang Lu et al., 2025, elliptical variable-section warhead",
            "$# model: quarter FEM shell + explicit MM-ALE; no SPH or S-ALE",
            f"$# cross-section: {case.semi_major:g} x {case.semi_minor:g} mm",
            f"$# long/short ratio={case.long_to_short_ratio:g}; "
            f"linear taper={ratio:.9f}; "
            f"half-angle={90.0 - CONE_ANGLE:g} deg",
            f"$# H={HEIGHT:g}; wall={THICKNESS:g}; "
            f"structure_mesh={structure_size:g}; ale_mesh={ale_size:g}",
            f"$# predicted charge mass={masses['charge_mass_g']:.3f} g; "
            f"paper states {PAPER_CHARGE_MASS_G:g} g",
            f"$# predicted shell mass={masses['shell_mass_g']:.3f} g",
            "$# l1/l2 and nonlinear nose CAD are missing from the paper; "
            "100 mm linear frustum is a screening approximation",
            f"$# failure strain FS={failure_strain:g}; end time={end_time:g} ms",
        ]
    )
    return deck


def _shell_material(failure_strain: float) -> object:
    from generate_fem_ale_calibration import _card, _header, _word

    return _word(
        "MAT_PLASTIC_KINEMATIC_TITLE",
        [
            _card("mat-30CrMnSi2A", width=80, kinds=["s"]),
            _header(["mid", "ro", "e", "pr", "sigy", "etan", "beta"]),
            _card(
                3,
                0.00783,
                201000.0,
                0.33,
                1650.0,
                300.0,
                0.0,
                kinds=["i"] + ["f"] * 6,
            ),
            _header(["src", "srp", "fs", "vp"]),
            _card(0.0, 0.0, failure_strain, 0.0, kinds=["f"] * 4),
        ],
    )


def _insert_before_end_guard(deck: KeywordFile) -> None:
    """Insert the structural set/contact exactly once before *END."""
    from generate_fem_ale_calibration import _insert_before

    _insert_before(deck, "END", _structural_part_set())
    _insert_before(deck, "END", _contact_eroding())


def write_case_summary(output_root: Path, rows: Sequence[dict]) -> None:
    fields = [
        "case",
        "long_to_short_ratio",
        "semi_major_mm",
        "semi_minor_mm",
        "small_to_large_ratio",
        "height_mm",
        "thickness_mm",
        "predicted_charge_mass_g",
        "paper_charge_mass_g",
        "predicted_shell_mass_g",
        "predicted_total_mass_g",
        "structure_mesh_mm",
        "mm_ale_mesh_mm",
        "failure_strain",
        "end_time_ms",
        "mpi_processes",
        "paper_geometry_complete",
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
            r"\fem-ale-2025-variable-section-1201"
        ),
    )
    parser.add_argument(
        "--cases",
        default=",".join(case.case_id for case in CASES),
        help="comma-separated cases R12,R13,R14 or full IDs",
    )
    parser.add_argument("--element-size", type=float, default=STRUCTURE_SIZE)
    parser.add_argument("--ale-size", type=float, default=ALE_SIZE)
    parser.add_argument("--end-time", type=float, default=END_TIME)
    parser.add_argument("--failure-strain", type=float, default=FAILURE_STRAIN)
    args = parser.parse_args(argv)
    if min(args.element_size, args.ale_size, args.end_time) <= 0.0:
        parser.error("mesh sizes and end time must be positive")
    if not 0.0 < args.failure_strain <= 10.0:
        parser.error("failure strain must be in (0, 10]")
    aliases = {f"R{case.long_to_short_ratio * 10:g}": case for case in CASES}
    selected = []
    for token in (item.strip() for item in args.cases.split(",")):
        case = CASE_BY_ID.get(token) or aliases.get(token)
        if case is None:
            parser.error(f"unknown 2025 case: {token}")
        selected.append(case)
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    rows = []
    for case in selected:
        deck = build_case_deck(
            case,
            structure_size=args.element_size,
            ale_size=args.ale_size,
            end_time=args.end_time,
            failure_strain=args.failure_strain,
        )
        case_dir = output_root / case.case_id
        case_dir.mkdir(parents=True, exist_ok=True)
        geometry_name = "geometry_quarter.k"
        entry, geometry = deck.split_geometry(geometry_name)
        entry.write(case_dir / "model.k")
        geometry.write(case_dir / geometry_name)
        (case_dir / "lsruncommand.bat").write_text(SOLVER_BAT, encoding="utf-8")
        masses = case_masses(case)
        metadata = {
            **asdict(case),
            "case": case.case_id,
            **masses,
            "height_mm": HEIGHT,
            "thickness_mm": THICKNESS,
            "cone_half_angle_deg": 90.0 - CONE_ANGLE,
            "detonation": "large-end face center",
            "symmetry": "quarter",
            "structure_mesh_mm": args.element_size,
            "mm_ale_mesh_mm": args.ale_size,
            "failure_strain": args.failure_strain,
            "end_time_ms": args.end_time,
            "mpi_processes": MPI_PROCESSES,
            "paper_charge_mass_g": PAPER_CHARGE_MASS_G,
            "paper_geometry_complete": False,
            "geometry_note": (
                "l1/l2 and nonlinear nose CAD are not numerically specified; "
                "100 mm linear frustum used for screening"
            ),
        }
        (case_dir / "case.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        rows.append(metadata)
        print(json.dumps(metadata, ensure_ascii=False, indent=2))
    write_case_summary(output_root, rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
