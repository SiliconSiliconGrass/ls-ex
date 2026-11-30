"""Build one grooved E1 FEM + MM-ALE calibration case."""

from __future__ import annotations

import argparse
import json
import sys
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


CASE_ID = "CAL23-E1-G"
SEMI_MAJOR = 35.58
SEMI_MINOR = 14.23
THICKNESS = 3.763
RING_HEIGHT = 4.3
RING_COUNT = 20
GROOVE_COUNT = 44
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


def cap_mesh() -> Mesh:
    smooth = elliptical_frustum_shell_mesh(
        2.0 * SEMI_MAJOR,
        2.0 * SEMI_MINOR,
        CAVITY_LENGTH,
        1.0,
        THICKNESS,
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


def body_material() -> object:
    return _word("MAT_PLASTIC_KINEMATIC_TITLE", [
        _card("mat-45steel-fragment-body", width=80, kinds=["s"]),
        _header(["mid", "ro", "e", "pr", "sigy", "etan", "beta"]),
        _card(3, 7.85e-3, 210000.0, 0.30, 507.0, 320.0, 0.0,
              kinds=["i"] + ["f"] * 6),
        _header(["src", "srp", "fs", "vp"]),
        _card(0.0, 0.0, 0.0, 0.0, kinds=["f"] * 4),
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


def structural_set() -> object:
    return _word("SET_PART_LIST_TITLE", [
        _card("part-structural", width=80, kinds=["s"]),
        _header(["sid"]),
        _card(1, kinds=["i"]),
        _header(["pid1", "pid2", "pid3", "pid4", "pid5", "pid6", "pid7", "pid8"]),
        _card(2, 3, 6, 7, 0, 0, 0, 0, kinds=["i"] * 8),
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


def build_deck_for_case(cap_fs: float = CAP_FS) -> tuple[KeywordFile, Mesh]:
    side = grooved_elliptical_shell_mesh(
        2.0 * SEMI_MAJOR,
        2.0 * SEMI_MINOR,
        ring_count=RING_COUNT,
        ring_height=RING_HEIGHT,
        thickness=THICKNESS,
        groove_count=GROOVE_COUNT,
        groove_width=GROOVE_WIDTH,
        residual_thickness=RESIDUAL_THICKNESS,
        element_size=STRUCTURE_SIZE,
        pid=2,
        fragment_pid=2,
        ligament_pid=7,
        groove_root_pid=3,
        symmetry="quarter",
    )
    caps = cap_mesh()
    shell = merge_meshes((side, caps))
    source_deck = build_deck(
        major_semi=SEMI_MAJOR,
        minor_semi=SEMI_MINOR,
        height=CAVITY_LENGTH,
        thickness=THICKNESS,
        cap_thickness=CAP_THICKNESS,
        cone_angle=90.0,
        element_size=STRUCTURE_SIZE,
        ale_size=ALE_SIZE,
        endtim=END_TIME,
        air_margin=AIR_MARGIN,
        fill="cavity",
        symmetry="quarter",
        section_label=f"{CASE_ID} grooved fragment rings",
        shell_mesh=shell,
    )
    _replace_keyword(source_deck, "MAT_HIGH_EXPLOSIVE_BURN_TITLE", _explosive_block())
    _replace_keyword(source_deck, "EOS_JWL_TITLE", _jwl_block())
    _replace_keyword(source_deck, "MAT_PLASTIC_KINEMATIC_TITLE", body_material())
    _insert_before(source_deck, "EOS_LINEAR_POLYNOMIAL_TITLE", ligament_material())
    _insert_before(source_deck, "EOS_LINEAR_POLYNOMIAL_TITLE", ligament_bulk_material())
    _insert_before(source_deck, "EOS_LINEAR_POLYNOMIAL_TITLE", cap_material(cap_fs))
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
            major_semi=SEMI_MAJOR,
            minor_semi=SEMI_MINOR,
            height=CAVITY_LENGTH,
            thickness=THICKNESS,
            cap_thickness=CAP_THICKNESS,
            small_ratio=1.0,
            air_margin=AIR_MARGIN,
            ale_size=ALE_SIZE,
        )
        deck = KeywordFile.load(converted)
    _remove_keyword(deck, "ALE_COUPLING_NODAL_PENALTY")
    _remove_keyword(deck, "BOUNDARY_SPC_SYMMETRY_PLANE")
    _insert_before(deck, "CONTACT_ERODING_SINGLE_SURFACE", structural_set())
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
    _insert_before(deck, "SET_PART_LIST_TITLE", part_coupling(3))
    _insert_before(deck, "SET_PART_LIST_TITLE", part_coupling(6))
    _insert_before(deck, "SET_PART_LIST_TITLE", part_coupling(7))
    _assert_no_sph(deck)
    _assert_mm_ale(deck)
    deck.header.extend([
        "$# CAL23-E1-G: inner longitudinal grooves and 20 fragment rings",
        f"$# groove_count={GROOVE_COUNT} width={GROOVE_WIDTH:g} "
        f"residual_ligament={RESIDUAL_THICKNESS:g}",
        f"$# body FS=0, groove-root FS={LIGAMENT_FS:g}, "
        f"ligament bulk FS=0, cap FS={cap_fs:g}",
        f"$# structure_mesh={STRUCTURE_SIZE:g}; mm_ale_mesh={ALE_SIZE:g}",
    ])
    return deck, shell


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(r"D:\MyStuff\Research\sim-playground\fem-ale-grooved-E1-1130-v3-capfs12"),
    )
    parser.add_argument("--cap-fs", type=float, default=CAP_FS)
    args = parser.parse_args(argv)
    if not 0 < args.cap_fs <= 10:
        parser.error("--cap-fs must be in (0, 10]")
    output_root = args.output_root.resolve()
    case_dir = output_root / CASE_ID
    case_dir.mkdir(parents=True, exist_ok=True)
    deck, shell = build_deck_for_case(args.cap_fs)
    geometry_name = "geometry_quarter.k"
    entry, geometry = deck.split_geometry(geometry_name)
    entry.write(case_dir / "model.k")
    geometry.write(case_dir / geometry_name)
    (case_dir / "lsruncommand.bat").write_text(SOLVER_BAT, encoding="utf-8")
    metadata = {
        "case": CASE_ID,
        "semi_major_mm": SEMI_MAJOR,
        "semi_minor_mm": SEMI_MINOR,
        "thickness_mm": THICKNESS,
        "ring_count": RING_COUNT,
        "ring_height_mm": RING_HEIGHT,
        "groove_count": GROOVE_COUNT,
        "groove_width_mm": GROOVE_WIDTH,
        "residual_ligament_mm": RESIDUAL_THICKNESS,
        "structure_mesh_mm": STRUCTURE_SIZE,
        "mm_ale_mesh_mm": ALE_SIZE,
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
