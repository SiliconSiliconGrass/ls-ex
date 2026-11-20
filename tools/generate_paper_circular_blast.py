"""Export circular-section counterparts of the four paper symmetry models.

The circular model keeps the same cavity volume as the elliptic baseline:
the large-end radius is the equal-area radius
``R0 = sqrt(a0 * b0)`` and the taper ratio ``k`` is unchanged.  Height,
wall thickness, element size, air margin, materials, and blast settings are
the same as in :mod:`generate_paper_elliptic_blast`.

Because ``R0`` is smaller than the ellipse semi-major axis, holding ``k``
fixed makes the effective wall/end-face cone angle slightly larger
(about 86.9 deg instead of 86.6 deg).  This is the geometric consequence of
turning the elliptic section into an equal-area circle while preserving the
cavity volume and axial taper.

With ``--target-cell-area`` (default 1.5 mm^2) the cap is built as a uniform
central square, a Coons transition ring to an intermediate ellipse, and an
equal-area radial outer annulus.  This keeps cap skewness at the legacy level
while reducing the cap cell-area spread.  Negative values keep the legacy mesh.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
sys.path.insert(0, str(ROOT / "tools"))

from ls_ex import split_geometry_include  # noqa: E402
from build_elliptic_frustum_blast import build_deck, taper_ratio  # noqa: E402
from convert_to_general_ale import convert  # noqa: E402
from generate_blast_grid_study import append_before_end, sph_words  # noqa: E402
from make_no_sph_general_ale import remove_sph  # noqa: E402
from stabilize_sph_case import stabilize  # noqa: E402


SYMMETRIES = ("full", "half-long", "half-short", "quarter")

# Paper / elliptic baseline parameters (unchanged except the cross-section).
ELLIPSE_A0 = 43.2
ELLIPSE_B0 = 36.0
HEIGHT = 100.0
THICKNESS = 8.0
CONE_ANGLE = 86.6
ELEMENT_SIZE = 2.0
AIR_MARGIN = 40.0
ORIGINAL_TAPER = taper_ratio(ELLIPSE_A0, HEIGHT, CONE_ANGLE)
EQUAL_AREA_RADIUS = math.sqrt(ELLIPSE_A0 * ELLIPSE_B0)


def circle_cone_angle(radius: float, small_ratio: float) -> float:
    """Cone angle that yields ``small_ratio`` for a circular frustum."""
    return math.degrees(math.atan(HEIGHT / (radius * (1.0 - small_ratio))))


def build_case(
    output_dir: Path,
    scratch_dir: Path,
    symmetry: str,
    radius: float,
    small_ratio: float,
    target_cell_area: float | None,
    cap_core_scale: float,
) -> tuple[Path, Path]:
    """Build one circular SPH model, its no-SPH counterpart, and geometry."""
    suffix = symmetry
    cone = circle_cone_angle(radius, small_ratio)
    deck = build_deck(
        major_semi=radius,
        minor_semi=radius,
        height=HEIGHT,
        thickness=THICKNESS,
        cone_angle=cone,
        element_size=ELEMENT_SIZE,
        air_margin=AIR_MARGIN,
        fill="cylinder",
        symmetry=symmetry,
        section_label="circular frustum",
        target_cell_area=target_cell_area,
        cap_core_scale=cap_core_scale,
    )
    append_before_end(deck, sph_words(symmetry))
    deck.header.extend([
        "$# paper: Zhang Lu et al., 2025, elliptic variable-section warhead",
        "$# units: mm-g-ms; pressure=MPa; shell=30CrMnSi2A",
        "$# paper-table-unit-fix: sigma0=1650 MPa (the printed GPa header is invalid)",
        "$# paper-table-unit-fix: D_CJ=6487 mm/ms (1 m/s = 1 mm/ms)",
        "$# detonation: explosive large-end face center (0,0,0)",
        "$# cross-section: CIRCLE (equal-area replacement of ellipse)",
        f"$# ellipse baseline: a0={ELLIPSE_A0:g} b0={ELLIPSE_B0:g} "
        f"area={math.pi * ELLIPSE_A0 * ELLIPSE_B0:.6f} mm^2",
        f"$# circle radius R0={radius:.9f} mm; area={math.pi * radius * radius:.6f} mm^2",
        f"$# taper k={small_ratio:.9f} kept from ellipse; "
        f"effective cone={cone:.6f} deg; H={HEIGHT:g} t={THICKNESS:g} "
        f"mesh={ELEMENT_SIZE:g}",
        f"$# target cross-section cell area={target_cell_area} mm^2",
        f"$# cap core scale={cap_core_scale:g}",
    ])

    source = scratch_dir / f"sph_{suffix}_sale.k"
    stabilized = scratch_dir / f"sph_{suffix}_stabilized.k"
    sph_combined = scratch_dir / f"sph_{suffix}_general_ale.k"
    no_sph_combined = scratch_dir / f"no_sph_{suffix}_general_ale.k"
    deck.write(source)

    stabilize(
        source=source,
        output=stabilized,
        d3plot_dt=0.002,
        failure_frequency=100,
        coupling_start=0.0,
        coupling_pfac=0.1,
        coupling_frcmin=0.5,
        solid_dtmin=0.1,
        failure_strain=0.2,
        preserve_ale=False,
        contact_part_set=True,
        mpp_compatible=True,
        minimal_mpp=False,
    )
    convert(
        stabilized,
        sph_combined,
        symmetry=symmetry,
        major_semi=radius,
        minor_semi=radius,
        height=HEIGHT,
        thickness=THICKNESS,
        small_ratio=small_ratio,
        air_margin=AIR_MARGIN,
        ale_size=ELEMENT_SIZE,
    )
    remove_sph(sph_combined, no_sph_combined)

    geometry_name = f"geometry_{suffix}.k"
    geometry_path = output_dir / geometry_name
    sph_entry = output_dir / f"paper_sph_{suffix}.k"
    no_sph_entry = output_dir / f"paper_no-sph_{suffix}.k"
    split_geometry_include(
        sph_combined,
        geometry_path,
        sph_entry,
        include_name=geometry_name,
    )
    split_geometry_include(
        no_sph_combined,
        geometry_path,
        no_sph_entry,
        include_name=geometry_name,
        write_geometry=False,
    )
    return sph_entry, no_sph_entry


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="generate_paper_circular_blast",
        description=(
            "Generate circular-section SPH/no-SPH full, half, and quarter "
            "decks with the same cavity volume as the elliptic baseline"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / "paper-circular-blast",
    )
    parser.add_argument(
        "--radius",
        type=float,
        default=EQUAL_AREA_RADIUS,
        help=(
            "large-end inner radius; default is the equal-area radius "
            "sqrt(a0*b0) of the elliptic baseline"
        ),
    )
    parser.add_argument(
        "--taper",
        type=float,
        default=ORIGINAL_TAPER,
        help="small-end/large-end ratio k; default keeps the elliptic k",
    )
    parser.add_argument(
        "--target-cell-area",
        type=float,
        default=1.5,
        help=(
            "target cross-section cell area in mm^2 for the area-uniform cap/"
            "wall mesh; use a negative value to keep the legacy mesh"
        ),
    )
    parser.add_argument(
        "--cap-core-scale",
        type=float,
        default=0.85,
        help=(
            "scale of the central square relative to the target-area size; "
            "0.85 reduces the corner aspect ratio at a small area-CV cost"
        ),
    )
    parser.add_argument(
        "--symmetry",
        choices=SYMMETRIES,
        action="append",
        help="restrict the export to one or more symmetry variants",
    )
    args = parser.parse_args(argv)

    if args.radius <= 0 or not 0 < args.taper <= 1:
        parser.error("--radius must be positive and --taper must be in (0, 1]")
    if args.cap_core_scale <= 0:
        parser.error("--cap-core-scale must be positive")

    target_cell_area = None if args.target_cell_area < 0 else args.target_cell_area

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    requested = tuple(args.symmetry or SYMMETRIES)
    print(
        f"circle R0={args.radius:.9f} mm (equal-area default {EQUAL_AREA_RADIUS:.9f}), "
        f"k={args.taper:.9f}, cone={circle_cone_angle(args.radius, args.taper):.6f} deg, "
        f"target cell area={target_cell_area if target_cell_area is not None else 'legacy'} mm^2, "
        f"cap core scale={args.cap_core_scale:g}",
        flush=True,
    )
    with TemporaryDirectory(prefix="ls-ex-paper-circle-") as temporary:
        scratch = Path(temporary)
        for symmetry in requested:
            print(f"[{symmetry}] building circular SPH deck", flush=True)
            sph_entry, no_sph_entry = build_case(
                output_dir, scratch, symmetry, args.radius, args.taper,
                target_cell_area, args.cap_core_scale,
            )
            print(f"  wrote {sph_entry}", flush=True)
            print(f"  wrote {no_sph_entry}", flush=True)
            print(f"  shared include {output_dir / f'geometry_{symmetry}.k'}",
                  flush=True)
    print(f"exported {2 * len(requested)} entry decks to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
