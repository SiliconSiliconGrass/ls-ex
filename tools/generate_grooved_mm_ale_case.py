"""Build one grooved E1 FEM + MM-ALE calibration case."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
sys.path.insert(0, str(ROOT / "tools"))

from build_elliptic_frustum_blast import build_deck  # noqa: E402
from convert_to_general_ale import convert  # noqa: E402
from generate_fem_ale_calibration import (  # noqa: E402
    _assert_mm_ale,
    _assert_no_sph,
    _card,
    _contact_eroding,
    _explosive_block,
    _header,
    _insert_before,
    _jwl_block,
    _remove_keyword,
    _replace_keyword,
    _structural_part_set,
    _word,
)
from ls_ex import (  # noqa: E402
    KeywordFile,
    Mesh,
    elliptical_frustum_shell_mesh,
    grooved_elliptical_shell_mesh,
)


@dataclass(frozen=True)
class GroovedCase:
    case_id: str
    paper_id: str
    semi_major: float
    semi_minor: float
    thickness: float
    groove_count: int


CASES = (
    GroovedCase("CAL23-E1-G", "E1", 35.58, 14.23, 3.763, 44),
    GroovedCase("CAL23-E2-G", "E2", 30.34, 16.69, 3.956, 36),
    GroovedCase("CAL23-E3-G", "E3", 26.89, 18.82, 4.053, 36),
    GroovedCase("CAL23-E4-G", "E4", 24.40, 20.74, 4.096, 32),
    GroovedCase("CAL23-C1-G", "C1", 22.50, 22.50, 4.108, 32),
)
CASE_BY_ID = {case.case_id: case for case in CASES}
E1 = CASE_BY_ID["CAL23-E1-G"]

RING_HEIGHT = 4.3
RING_COUNT = 20
GROOVE_WIDTH = 0.3
RESIDUAL_THICKNESS = 1.5
CAP_THICKNESS = 3.5
CAVITY_LENGTH = RING_COUNT * RING_HEIGHT
STRUCTURE_SIZE = 1.0
ALE_SIZE = 2.0
AIR_MARGIN = 40.0
END_TIME = 0.15
MPI_PROCESSES = 8
LIGAMENT_FS = 0.15
CAP_FS = 1.2

SOLVER_BAT = (
    'call "D:\\App\\ANSYS Inc\\v252\\ansys\\bin\\winx64\\lsprepost413\\LS-Run'
    '\\lsdynaintelvar.bat" && mpiexec -localonly -np 8 '
    '"D:\\App\\ANSYS Inc\\v252\\ansys\\bin\\winx64\\lsdyna_mpp_dp_impi.exe" '
    "i=model.k memory=200m > lsrun.out.txt 2>&1\n"
)


def merge_meshes(meshes: Sequence[Mesh]) -> Mesh:
    nodes = {}
    solids = []
    next_nid = 1
    next_eid = 1
    for mesh in meshes:
        remap = {}
        for old_nid in sorted(mesh.nodes):
            remap[old_nid] = next_nid
            nodes[next_nid] = mesh.nodes[old_nid]
            next_nid += 1
        for _, pid, corners in mesh.solids:
            solids.append((
                next_eid,
                pid,
                tuple(remap[nid] for nid in corners),
            ))
            next_eid += 1
    return Mesh(
        nodes=nodes,
        solids=solids,
        pid=2,
        description="grooved E1 side shell and steel end caps",
    )


def remap_mesh_parts(mesh: Mesh, mapping: dict[int, int]) -> Mesh:
    """Return a mesh with selected element-part IDs remapped."""
    remapped = [
        (eid, mapping.get(pid, pid), corners)
        for eid, pid, corners in mesh.solids
    ]
    represented = {pid for _, pid, _ in remapped}
    if len(represented) != 1:
        raise ValueError(f"remapped mesh must contain one PID, got {represented}")
    return Mesh(
        nodes=dict(mesh.nodes),
        solids=remapped,
        pid=next(iter(represented)),
        description=f"{mesh.description}; merged PID {sorted(represented)}",
    )


def cap_mesh(grooved_case: GroovedCase) -> Mesh:
    smooth = elliptical_frustum_shell_mesh(
        2.0 * grooved_case.semi_major,
        2.0 * grooved_case.semi_minor,
        CAVITY_LENGTH,
        1.0,
        grooved_case.thickness,
        cap_thickness=CAP_THICKNESS,
        element_size=STRUCTURE_SIZE,
        pid=6,
        symmetry="quarter",
    )
    cap_solids = []
    used_nodes = set()
    for _, pid, corners in smooth.solids:
        center_z = sum(smooth.nodes[nid][2] for nid in corners) / 8.0
        if center_z < 0.0 or center_z > CAVITY_LENGTH:
            cap_solids.append((pid, corners))
            used_nodes.update(corners)
    remap = {
        old_nid: new_nid
        for new_nid, old_nid in enumerate(sorted(used_nodes), 1)
    }
    return Mesh(
        nodes={
            remap[old_nid]: smooth.nodes[old_nid]
            for old_nid in sorted(used_nodes)
        },
        solids=[
            (eid, pid, tuple(remap[nid] for nid in corners))
            for eid, (pid, corners) in enumerate(cap_solids, 1)
        ],
        pid=6,
        description="45 steel end caps",
    )


def body_material(failure_strain: float = 0.0) -> object:
    return _word("MAT_PLASTIC_KINEMATIC_TITLE", [
        _card(
            "mat-45steel-fragment-body" if failure_strain == 0.0
            else "mat-45steel-merged-shell",
            width=80,
            kinds=["s"],
        ),
        _header(["mid", "ro", "e", "pr", "sigy", "etan", "beta"]),
        _card(3, 7.85e-3, 210000.0, 0.30, 507.0, 320.0, 0.0,
              kinds=["i"] + ["f"] * 6),
        _header(["src", "srp", "fs", "vp"]),
        _card(0.0, 0.0, failure_strain, 0.0, kinds=["f"] * 4),
    ])


def ligament_material() -> object:
    return _word("MAT_PLASTIC_KINEMATIC_TITLE", [
        _card("mat-45steel-groove-ligament", width=80, kinds=["s"]),
        _header(["mid", "ro", "e", "pr", "sigy", "etan", "beta"]),
        _card(4, 7.85e-3, 210000.0, 0.30, 507.0, 320.0, 0.0,
              kinds=["i"] + ["f"] * 6),
        _header(["src", "srp", "fs", "vp"]),
        _card(0.0, 0.0, LIGAMENT_FS, 0.0, kinds=["f"] * 4),
    ])


def cap_material(cap_fs: float) -> object:
    return _word("MAT_PLASTIC_KINEMATIC_TITLE", [
        _card("mat-45steel-end-cap", width=80, kinds=["s"]),
        _header(["mid", "ro", "e", "pr", "sigy", "etan", "beta"]),
        _card(5, 7.85e-3, 210000.0, 0.30, 507.0, 320.0, 0.0,
              kinds=["i"] + ["f"] * 6),
        _header(["src", "srp", "fs", "vp"]),
        _card(0.0, 0.0, cap_fs, 0.0, kinds=["f"] * 4),
    ])


def ligament_bulk_material() -> object:
    return _word("MAT_PLASTIC_KINEMATIC_TITLE", [
        _card("mat-45steel-ligament-bulk", width=80, kinds=["s"]),
        _header(["mid", "ro", "e", "pr", "sigy", "etan", "beta"]),
        _card(6, 7.85e-3, 210000.0, 0.30, 507.0, 320.0, 0.0,
              kinds=["i"] + ["f"] * 6),
        _header(["src", "srp", "fs", "vp"]),
        _card(0.0, 0.0, 0.0, 0.0, kinds=["f"] * 4),
    ])


def ligament_part() -> object:
    return _word("PART", [
        _card("groove-ligament", width=80, kinds=["s"]),
        _header(["pid", "secid", "mid", "eosid", "hgid", "grav", "adpopt", "tmid"]),
        _card(3, 1, 4, 0, 0, 0, 0, 0, kinds=["i"] * 8),
    ])


def ligament_bulk_part() -> object:
    return _word("PART", [
        _card("ligament-bulk", width=80, kinds=["s"]),
        _header(["pid", "secid", "mid", "eosid", "hgid", "grav", "adpopt", "tmid"]),
        _card(7, 1, 6, 0, 0, 0, 0, 0, kinds=["i"] * 8),
    ])


def cap_part() -> object:
    return _word("PART", [
        _card("end-caps", width=80, kinds=["s"]),
        _header(["pid", "secid", "mid", "eosid", "hgid", "grav", "adpopt", "tmid"]),
        _card(6, 1, 5, 0, 0, 0, 0, 0, kinds=["i"] * 8),
    ])


def node_set(set_id: int, title: str, node_ids: Sequence[int]) -> object:
    cards = [
        _card(title, width=80, kinds=["s"]),
        _header(["sid"]),
        _card(set_id, kinds=["i"]),
        _header(["nid1", "nid2", "nid3", "nid4", "nid5", "nid6", "nid7", "nid8"]),
    ]
    for index in range(0, len(node_ids), 8):
        values = list(node_ids[index:index + 8])
        values.extend([0] * (8 - len(values)))
        cards.append(_card(*values, kinds=["i"] * 8))
    return _word("SET_NODE_LIST_TITLE", cards)


def boundary_set(set_id: int, dofx: int, dofy: int) -> object:
    return _word("BOUNDARY_SPC_SET", [
        _header([
            "nsid", "cid", "dofx", "dofy", "dofz",
            "dofrx", "dofry", "dofrz",
        ]),
        _card(
            set_id, 0, dofx, dofy, 0, 0, 0, 0,
            kinds=["i"] * 8,
        ),
    ])


def structural_set(part_ids: Sequence[int] = (2, 3, 6, 7)) -> object:
    padded = list(part_ids[:8]) + [0] * (8 - min(len(part_ids), 8))
    return _word("SET_PART_LIST_TITLE", [
        _card("part-structural", width=80, kinds=["s"]),
        _header(["sid"]),
        _card(1, kinds=["i"]),
        _header(["pid1", "pid2", "pid3", "pid4", "pid5", "pid6", "pid7", "pid8"]),
        _card(*padded, kinds=["i"] * 8),
    ])


def part_coupling(part_id: int) -> object:
    return _word("CONSTRAINED_LAGRANGE_IN_SOLID", [
        _header([
            "lstrsid", "alesid", "lstrstyp", "alestyp",
            "nquad", "ctype", "direc", "mcoup",
        ]),
        _card(part_id, 100, 1, 0, 2, 5, 2, 0, kinds=["i"] * 8),
        _header([
            "start", "end", "pfac", "fric", "frcmin",
            "norm", "normtyp", "damp",
        ]),
        _card(0.0, 1.0e10, 0.1, 0.0, 0.5, 0, 0, 0.0,
              kinds=["f", "f", "f", "f", "f", "i", "i", "f"]),
        _header([
            "k", "hmin", "hmax", "ileak", "pleak",
            "lcidpor", "nvent", "iblock",
        ]),
        _card(0.0, 0.0, 0.0, 2, 0.1, 0, 0, 0,
              kinds=["f", "f", "f", "i", "f", "i", "i", "i"]),
    ])


def build_deck_for_case(
    grooved_case: GroovedCase = E1,
    cap_fs: float = CAP_FS,
    ale_size: float = ALE_SIZE,
    detonation_points: Sequence[tuple[float, float, float]] | None = None,
    merge_side_shell: bool = False,
    shell_fs: float = LIGAMENT_FS,
    end_time: float = END_TIME,
) -> tuple[KeywordFile, Mesh]:
    side = grooved_elliptical_shell_mesh(
        2.0 * grooved_case.semi_major,
        2.0 * grooved_case.semi_minor,
        ring_count=RING_COUNT,
        ring_height=RING_HEIGHT,
        thickness=grooved_case.thickness,
        groove_count=grooved_case.groove_count,
        groove_width=GROOVE_WIDTH,
        residual_thickness=RESIDUAL_THICKNESS,
        element_size=STRUCTURE_SIZE,
        pid=2,
        fragment_pid=2,
        ligament_pid=7,
        groove_root_pid=3,
        symmetry="quarter",
    )
    if merge_side_shell:
        side = remap_mesh_parts(side, {2: 2, 3: 2, 7: 2})
    caps = cap_mesh(grooved_case)
    shell = merge_meshes((side, caps))
    source_deck = build_deck(
        major_semi=grooved_case.semi_major,
        minor_semi=grooved_case.semi_minor,
        height=CAVITY_LENGTH,
        thickness=grooved_case.thickness,
        cap_thickness=CAP_THICKNESS,
        cone_angle=90.0,
        element_size=STRUCTURE_SIZE,
        ale_size=ale_size,
        endtim=end_time,
        air_margin=AIR_MARGIN,
        fill="cavity",
        symmetry="quarter",
        section_label=f"{grooved_case.case_id} grooved fragment rings",
        shell_mesh=shell,
    )
    _replace_keyword(source_deck, "MAT_HIGH_EXPLOSIVE_BURN_TITLE", _explosive_block())
    _replace_keyword(source_deck, "EOS_JWL_TITLE", _jwl_block())
    _replace_keyword(
        source_deck,
        "MAT_PLASTIC_KINEMATIC_TITLE",
        body_material(shell_fs if merge_side_shell else 0.0),
    )
    if not merge_side_shell:
        _insert_before(source_deck, "EOS_LINEAR_POLYNOMIAL_TITLE", ligament_material())
        _insert_before(source_deck, "EOS_LINEAR_POLYNOMIAL_TITLE", ligament_bulk_material())
    _insert_before(source_deck, "EOS_LINEAR_POLYNOMIAL_TITLE", cap_material(cap_fs))
    if not merge_side_shell:
        _insert_before(source_deck, "CONTACT_ERODING_SINGLE_SURFACE", ligament_part())
        _insert_before(source_deck, "CONTACT_ERODING_SINGLE_SURFACE", ligament_bulk_part())
    _insert_before(source_deck, "CONTACT_ERODING_SINGLE_SURFACE", cap_part())
    with TemporaryDirectory(prefix="ls-ex-grooved-e1-") as temporary:
        scratch = Path(temporary)
        source = scratch / "sale-source.k"
        converted = scratch / "mm-ale.k"
        source_deck.write(source)
        convert(
            source,
            converted,
            symmetry="quarter",
            detonation_z=0.5 * ALE_SIZE,
            major_semi=grooved_case.semi_major,
            minor_semi=grooved_case.semi_minor,
            height=CAVITY_LENGTH,
            thickness=grooved_case.thickness,
            cap_thickness=CAP_THICKNESS,
            small_ratio=1.0,
            air_margin=AIR_MARGIN,
            ale_size=ale_size,
        )
        deck = KeywordFile.load(converted)
    _remove_keyword(deck, "ALE_COUPLING_NODAL_PENALTY")
    _remove_keyword(deck, "BOUNDARY_SPC_SYMMETRY_PLANE")
    _insert_before(
        deck,
        "CONTACT_ERODING_SINGLE_SURFACE",
        structural_set((2, 6) if merge_side_shell else (2, 3, 6, 7)),
    )
    _replace_keyword(deck, "CONTACT_ERODING_SINGLE_SURFACE", _contact_eroding())
    x_nodes = sorted(
        nid for nid, point in shell.nodes.items() if abs(point[0]) < 1.0e-9
    )
    y_nodes = sorted(
        nid for nid, point in shell.nodes.items() if abs(point[1]) < 1.0e-9
    )
    _insert_before(deck, "SET_PART_LIST_TITLE", node_set(1001, "sym-x", x_nodes))
    _insert_before(deck, "SET_PART_LIST_TITLE", node_set(1002, "sym-y", y_nodes))
    _insert_before(deck, "SET_PART_LIST_TITLE", boundary_set(1001, 1, 0))
    _insert_before(deck, "SET_PART_LIST_TITLE", boundary_set(1002, 0, 1))
    # Couple the secondary structural parts separately from the body.
    if not merge_side_shell:
        _insert_before(deck, "SET_PART_LIST_TITLE", part_coupling(3))
    _insert_before(deck, "SET_PART_LIST_TITLE", part_coupling(6))
    if not merge_side_shell:
        _insert_before(deck, "SET_PART_LIST_TITLE", part_coupling(7))
    if detonation_points is not None:
        if not detonation_points:
            raise ValueError("detonation_points must not be empty")
        detonation = _word("INITIAL_DETONATION", [
            _header(["ipid", "x", "y", "z", "tl", "-", "mmgset"]),
            *[
                _card(
                    5, x, y, z, 0.0, "", 0,
                    kinds=["i", "f", "f", "f", "f", "s", "i"],
                )
                for x, y, z in detonation_points
            ],
        ])
        _replace_keyword(deck, "INITIAL_DETONATION", detonation)
    _assert_no_sph(deck)
    _assert_mm_ale(deck)
    deck.header.extend([
        f"$# {grooved_case.case_id}: inner longitudinal grooves and 20 fragment rings",
        f"$# groove_count={grooved_case.groove_count} width={GROOVE_WIDTH:g} "
        f"residual_ligament={RESIDUAL_THICKNESS:g}",
        (
            f"$# merged side-shell FS={shell_fs:g}, cap FS={cap_fs:g}"
            if merge_side_shell
            else f"$# body FS=0, groove-root FS={LIGAMENT_FS:g}, "
            f"ligament bulk FS=0, cap FS={cap_fs:g}"
        ),
        f"$# structure_mesh={STRUCTURE_SIZE:g}; mm_ale_mesh={ale_size:g}",
    ])
    return deck, shell


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(r"D:\MyStuff\Research\sim-playground\fem-ale-grooved-2023-1130-v3"),
    )
    parser.add_argument(
        "--cases",
        default=",".join(case.paper_id for case in CASES),
        help="comma-separated paper case IDs: E1,E2,E3,E4,C1",
    )
    parser.add_argument("--cap-fs", type=float, default=CAP_FS)
    parser.add_argument("--ale-size", type=float, default=ALE_SIZE)
    args = parser.parse_args(argv)
    if not 0 < args.cap_fs <= 10:
        parser.error("--cap-fs must be in (0, 10]")
    if args.ale_size <= 0:
        parser.error("--ale-size must be positive")
    output_root = args.output_root.resolve()
    selected_ids = [item.strip() for item in args.cases.split(",") if item.strip()]
    paper_ids = [case.paper_id for case in CASES]
    unknown = sorted(set(selected_ids) - set(paper_ids))
    if unknown:
        parser.error(f"unknown cases: {unknown}")
    by_paper_id = {case.paper_id: case for case in CASES}
    for paper_id in selected_ids:
        grooved_case = by_paper_id[paper_id]
        case_dir = output_root / grooved_case.case_id
        case_dir.mkdir(parents=True, exist_ok=True)
        deck, shell = build_deck_for_case(
            grooved_case, args.cap_fs, ale_size=args.ale_size
        )
        geometry_name = "geometry_quarter.k"
        entry, geometry = deck.split_geometry(geometry_name)
        entry.write(case_dir / "model.k")
        geometry.write(case_dir / geometry_name)
        (case_dir / "lsruncommand.bat").write_text(SOLVER_BAT, encoding="utf-8")
        metadata = {
            "case": grooved_case.case_id,
            "paper_case": grooved_case.paper_id,
            "semi_major_mm": grooved_case.semi_major,
            "semi_minor_mm": grooved_case.semi_minor,
            "thickness_mm": grooved_case.thickness,
            "ring_count": RING_COUNT,
            "ring_height_mm": RING_HEIGHT,
            "groove_count": grooved_case.groove_count,
            "groove_width_mm": GROOVE_WIDTH,
            "residual_ligament_mm": RESIDUAL_THICKNESS,
            "structure_mesh_mm": STRUCTURE_SIZE,
            "mm_ale_mesh_mm": args.ale_size,
            "body_fs": 0.0,
            "ligament_fs": LIGAMENT_FS,
            "end_cap_fs": args.cap_fs,
            "nodes_quarter": len(shell.nodes),
            "solids_quarter": len(shell.solids),
            "shell_volume_mm3_quarter": shell.solid_volume,
            "mpi_processes": MPI_PROCESSES,
        }
        (case_dir / "case.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(metadata, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
