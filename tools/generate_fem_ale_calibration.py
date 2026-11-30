"""Generate the first FEM + MM-ALE calibration group from the 2023 experiment.

The first group uses smooth equivalent shells for E1, E3, and C1.  It keeps
the experimental charge mass, overall length, side-wall thickness, 3.5 mm end
caps, quarter symmetry, and centre initiation.  Grooves and the PEEK liner are
deliberately omitted so this pass isolates blast loading and velocity response.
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
TOOLS_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "examples"))
sys.path.insert(0, str(TOOLS_ROOT))

from build_elliptic_frustum_blast import build_deck  # noqa: E402
from ls_ex import KCard, KWord, KeywordFile, elliptical_frustum_shell_mesh  # noqa: E402
from ls_ex.EllipticFrustum import ellipse_area, offset_ellipse_area  # noqa: E402
from convert_to_general_ale import convert  # noqa: E402


@dataclass(frozen=True)
class CalibrationCase:
    case_id: str
    semi_major: float
    semi_minor: float
    paper_side_thickness: float
    target_shell_mass_g: float
    target_charge_mass_g: float
    ratio: float


CASES = (
    CalibrationCase("CAL23-E1-S", 35.58, 14.23, 3.763, 431.3, 225.5, 0.40),
    CalibrationCase("CAL23-E3-S", 26.89, 18.82, 4.053, 435.5, 225.3, 0.70),
    CalibrationCase("CAL23-C1-S", 22.50, 22.50, 4.108, 437.4, 224.0, 1.00),
)

CAVITY_LENGTH = 90.0
CAP_THICKNESS = 3.5
TOTAL_LENGTH = CAVITY_LENGTH + 2.0 * CAP_THICKNESS
SHELL_DENSITY = 7.85e-3  # g/mm^3
EXPLOSIVE_DENSITY = 1.60e-3  # g/mm^3, 2023 experimental average
FAILURE_STRAIN = 0.20
STRUCTURE_SIZE = 2.0
ALE_SIZE = 2.0
AIR_MARGIN = 40.0
END_TIME = 0.15
MPI_PROCESSES = 8

SOLVER_BAT = (
    'call "D:\\App\\ANSYS Inc\\v252\\ansys\\bin\\winx64\\lsprepost413\\LS-Run'
    '\\lsdynaintelvar.bat" && mpiexec -localonly -np 8 '
    '"D:\\App\\ANSYS Inc\\v252\\ansys\\bin\\winx64\\lsdyna_mpp_dp_impi.exe" '
    "i=model.k memory=200m > lsrun.out.txt 2>&1\n"
)


def _card(*values, width: int = 10, kinds: Sequence[str] | None = None) -> KCard:
    return KCard(
        values=list(values),
        widths=[width] * len(values),
        kinds=list(kinds) if kinds else [],
    )


def _word(name: str, cards: Sequence[KCard]) -> KWord:
    return KWord(name, list(cards))


def _header(names: Sequence[str], width: int = 10) -> KCard:
    return KCard.header(names, [width] * len(names))


def _replace_keyword(deck: KeywordFile, name: str, replacement: KWord) -> None:
    replaced = False
    keywords: list[KWord] = []
    for keyword in deck.keywords:
        if keyword.name.upper() == name.upper():
            if replaced:
                raise ValueError(f"multiple *{name} blocks found")
            keywords.append(replacement)
            replaced = True
        else:
            keywords.append(keyword)
    if not replaced:
        raise ValueError(f"*{name} block not found")
    deck.keywords = keywords


def _remove_keyword(deck: KeywordFile, name: str) -> None:
    wanted = name.upper()
    deck.keywords = [
        keyword for keyword in deck.keywords
        if keyword.name.upper() != wanted
    ]


def _insert_before(deck: KeywordFile, before: str, new: KWord) -> None:
    wanted = before.upper()
    index = next(
        (index for index, keyword in enumerate(deck.keywords)
         if keyword.name.upper() == wanted),
        None,
    )
    if index is None:
        raise ValueError(f"*{before} block not found")
    deck.keywords.insert(index, new)


def _explosive_block() -> KWord:
    return _word("MAT_HIGH_EXPLOSIVE_BURN_TITLE", [
        _card("mat-composition-b", width=80, kinds=["s"]),
        _header(["mid", "ro", "d", "pcj", "beta", "k", "g", "sigy"]),
        _card(
            2, EXPLOSIVE_DENSITY, 7980.0, 29000.0, 0.0, 0.0, 0.0, 0.0,
            kinds=["i"] + ["f"] * 7,
        ),
    ])


def _jwl_block() -> KWord:
    return _word("EOS_JWL_TITLE", [
        _card("eos-composition-b", width=80, kinds=["s"]),
        _header(["eosid", "a", "b", "r1", "r2", "omeg", "e0", "vo"]),
        # The paper gives A/B/R1/R2/omega but not E0.  E0=8500 MPa is a
        # provisional Composition-B value used only for the screening pass.
        _card(
            2, 542000.0, 7680.0, 4.2, 1.1, 0.24, 8500.0, 1.0,
            kinds=["i"] + ["f"] * 7,
        ),
    ])


def _shell_block(failure_strain: float) -> KWord:
    return _word("MAT_PLASTIC_KINEMATIC_TITLE", [
        _card("mat-45steel-equivalent", width=80, kinds=["s"]),
        _header(["mid", "ro", "e", "pr", "sigy", "etan", "beta"]),
        _card(
            3, SHELL_DENSITY, 210000.0, 0.30, 507.0, 320.0, 0.0,
            kinds=["i"] + ["f"] * 6,
        ),
        _header(["src", "srp", "fs", "vp"]),
        _card(0.0, 0.0, failure_strain, 0.0, kinds=["f"] * 4),
    ])


def _assert_no_sph(deck: KeywordFile) -> None:
    sph_names = [
        keyword.name for keyword in deck.keywords
        if "SPH" in keyword.name.upper()
    ]
    if sph_names:
        raise ValueError(f"unexpected SPH keywords: {sph_names}")


def _assert_mm_ale(deck: KeywordFile) -> None:
    names = {keyword.name.upper() for keyword in deck.keywords}
    forbidden = sorted(
        name for name in names
        if name.startswith("ALE_STRUCTURED_")
        or name in {"BOUNDARY_SALE_MESH_FACE", "SET_MULTI_MATERIAL_GROUP_TITLE"}
    )
    if forbidden:
        raise ValueError(f"unexpected S-ALE keywords: {forbidden}")
    required = {
        "ALE_MULTI-MATERIAL_GROUP",
        "CONSTRAINED_LAGRANGE_IN_SOLID",
        "INITIAL_DETONATION",
    }
    missing = sorted(required - names)
    if missing:
        raise ValueError(f"missing MM-ALE keywords: {missing}")


def effective_side_thickness(case: CalibrationCase) -> float:
    """Solve a smooth-shell thickness that preserves grooved-shell mass."""
    inner_area = ellipse_area(case.semi_major, case.semi_minor)
    target_volume = case.target_shell_mass_g / SHELL_DENSITY

    def shell_volume(thickness: float) -> float:
        outer_area = offset_ellipse_area(
            case.semi_major, case.semi_minor, thickness
        )
        return (
            CAVITY_LENGTH * (outer_area - inner_area)
            + 2.0 * CAP_THICKNESS * outer_area
        )

    low = 1.0e-6
    high = case.paper_side_thickness
    if shell_volume(high) < target_volume:
        raise ValueError(
            f"{case.case_id}: target shell mass exceeds the solid-wall geometry"
        )
    for _ in range(80):
        middle = 0.5 * (low + high)
        if shell_volume(middle) < target_volume:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def _structural_part_set() -> KWord:
    return _word("SET_PART_LIST_TITLE", [
        _card("part-structural", width=80, kinds=["s"]),
        _header(["sid"]),
        _card(1, kinds=["i"]),
        _header(["pid1", "pid2", "pid3", "pid4", "pid5", "pid6", "pid7", "pid8"]),
        _card(2, 0, 0, 0, 0, 0, 0, 0, kinds=["i"] * 8),
    ])


def _contact_eroding() -> KWord:
    return _word("CONTACT_ERODING_SINGLE_SURFACE", [
        _header(["ssid", "msid", "sstyp", "mstyp", "sboxid", "mboxid", "spr", "mpr"]),
        _card(1, 0, 2, 0, 0, 0, 0, 0, kinds=["i"] * 8),
        _header(["fs", "fd", "dc", "vc", "vdc", "penchk", "bt", "dt"]),
        _card(0.3, 0.3, 0.0, 0.0, 0.0, 0, 0.0, 0.0,
              kinds=["f", "f", "f", "f", "f", "i", "f", "f"]),
        _header(["sfs", "sfm", "sst", "mst", "sfst", "sfmt", "fsf", "vsf"]),
        _card(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, kinds=["f"] * 8),
        _header(["isym", "erosop", "iadj", "", "", "", "", "unused1"]),
        _card(0, 1, 1, "", "", "", "", "", kinds=["i", "i", "i"] + ["s"] * 5),
        _header(["soft", "softscl", "lcidab", "maxpar", "sbopt", "depth", "bsort", "frcfrq"]),
        _card(1, 0.1, 0, 0, 0, 5, 100, 0,
              kinds=["i", "f", "i", "i", "i", "i", "i", "i"]),
    ])


def _build_sale_source(
    case: CalibrationCase,
    structure_size: float,
    failure_strain: float,
) -> KeywordFile:
    smooth_thickness = effective_side_thickness(case)
    deck = build_deck(
        major_semi=case.semi_major,
        minor_semi=case.semi_minor,
        height=CAVITY_LENGTH,
        thickness=smooth_thickness,
        cap_thickness=CAP_THICKNESS,
        cone_angle=90.0,
        element_size=structure_size,
        ale_size=ALE_SIZE,
        endtim=END_TIME,
        air_margin=AIR_MARGIN,
        fill="cavity",
        symmetry="quarter",
        section_label=f"{case.case_id} smooth equivalent",
    )
    _replace_keyword(deck, "MAT_HIGH_EXPLOSIVE_BURN_TITLE", _explosive_block())
    _replace_keyword(deck, "EOS_JWL_TITLE", _jwl_block())
    _replace_keyword(
        deck, "MAT_PLASTIC_KINEMATIC_TITLE", _shell_block(failure_strain)
    )
    _assert_no_sph(deck)
    return deck


def build_case_deck(
    case: CalibrationCase,
    *,
    structure_size: float = STRUCTURE_SIZE,
    failure_strain: float = FAILURE_STRAIN,
) -> KeywordFile:
    smooth_thickness = effective_side_thickness(case)
    with TemporaryDirectory(prefix=f"ls-ex-{case.case_id}-") as temporary:
        scratch = Path(temporary)
        source = scratch / "sale-source.k"
        converted = scratch / "mm-ale.k"
        _build_sale_source(case, structure_size, failure_strain).write(source)
        convert(
            source,
            converted,
            symmetry="quarter",
            detonation_z=0.5 * ALE_SIZE,
            major_semi=case.semi_major,
            minor_semi=case.semi_minor,
            height=CAVITY_LENGTH,
            thickness=smooth_thickness,
            cap_thickness=CAP_THICKNESS,
            small_ratio=1.0,
            air_margin=AIR_MARGIN,
            ale_size=ALE_SIZE,
        )
        deck = KeywordFile.load(converted)
    _remove_keyword(deck, "ALE_COUPLING_NODAL_PENALTY")
    _insert_before(deck, "CONTACT_ERODING_SINGLE_SURFACE", _structural_part_set())
    _replace_keyword(deck, "CONTACT_ERODING_SINGLE_SURFACE", _contact_eroding())
    _assert_no_sph(deck)
    _assert_mm_ale(deck)
    deck.header.extend([
        "$# calibration: 2023 experiment, 2024 material/JWL table",
        "$# model: smooth equivalent shell, quarter, FEM + MM-ALE, no SPH",
        f"$# cavity={2 * case.semi_major} x {2 * case.semi_minor} x "
        f"{CAVITY_LENGTH} mm; paper_side_t={case.paper_side_thickness}; "
        f"smooth_equivalent_t={smooth_thickness:.6f}; "
        f"cap_t={CAP_THICKNESS}",
        f"$# overall_length={TOTAL_LENGTH:g} mm; "
        f"structure_mesh={structure_size:g}; ale_mesh={ALE_SIZE:g}",
        "$# omitted for screening: grooves, PEEK liner, detonator assembly",
        f"$# composition-B rho={EXPLOSIVE_DENSITY:g} g/mm^3; "
        "JWL E0 is provisional because the paper omits it",
        "$# 45 steel is represented by a Plastic-Kinematic screening equivalent",
        f"$# failure strain FS={failure_strain:g}",
    ])
    return deck


def case_metrics(
    case: CalibrationCase,
    *,
    structure_size: float = STRUCTURE_SIZE,
    failure_strain: float = FAILURE_STRAIN,
) -> dict[str, float | str]:
    smooth_thickness = effective_side_thickness(case)
    mesh = elliptical_frustum_shell_mesh(
        2 * case.semi_major,
        2 * case.semi_minor,
        CAVITY_LENGTH,
        1.0,
        smooth_thickness,
        cap_thickness=CAP_THICKNESS,
        element_size=structure_size,
        pid=2,
        symmetry="quarter",
    )
    shell_volume = 4.0 * mesh.solid_volume
    shell_mass = shell_volume * SHELL_DENSITY
    charge_volume = math.pi * case.semi_major * case.semi_minor * CAVITY_LENGTH
    charge_mass = charge_volume * EXPLOSIVE_DENSITY
    return {
        "case_id": case.case_id,
        "semi_major_mm": case.semi_major,
        "semi_minor_mm": case.semi_minor,
        "short_long_ratio": case.ratio,
        "paper_side_thickness_mm": case.paper_side_thickness,
        "smooth_equivalent_side_thickness_mm": smooth_thickness,
        "cap_thickness_mm": CAP_THICKNESS,
        "cavity_length_mm": CAVITY_LENGTH,
        "overall_length_mm": TOTAL_LENGTH,
        "charge_target_g": case.target_charge_mass_g,
        "charge_model_g": charge_mass,
        "charge_error_pct": 100.0 * (charge_mass / case.target_charge_mass_g - 1.0),
        "shell_target_g": case.target_shell_mass_g,
        "shell_model_g": shell_mass,
        "shell_error_pct": 100.0 * (shell_mass / case.target_shell_mass_g - 1.0),
        "shell_nodes_quarter": len(mesh.nodes),
        "shell_elements_quarter": len(mesh.solids),
        "structure_mesh_mm": structure_size,
        "ale_mesh_mm": ALE_SIZE,
        "failure_strain": failure_strain,
        "mpi_processes": MPI_PROCESSES,
    }


def write_case(
    output_root: Path,
    case: CalibrationCase,
    *,
    structure_size: float,
    failure_strain: float,
) -> dict[str, float | str]:
    case_dir = output_root / case.case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    combined = build_case_deck(
        case,
        structure_size=structure_size,
        failure_strain=failure_strain,
    )
    geometry_name = "geometry_quarter.k"
    entry, geometry = combined.split_geometry(geometry_name)
    entry.write(case_dir / "model.k")
    geometry.write(case_dir / geometry_name)
    (case_dir / "lsruncommand.bat").write_text(SOLVER_BAT, encoding="utf-8")
    metrics = case_metrics(
        case,
        structure_size=structure_size,
        failure_strain=failure_strain,
    )
    metrics["configuration"] = asdict(case)
    (case_dir / "case.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return metrics


def write_summary(output_root: Path, rows: Sequence[dict[str, float | str]]) -> None:
    columns = [
        "case_id", "short_long_ratio", "semi_major_mm", "semi_minor_mm",
        "paper_side_thickness_mm", "smooth_equivalent_side_thickness_mm",
        "cap_thickness_mm", "cavity_length_mm",
        "overall_length_mm", "charge_target_g", "charge_model_g",
        "charge_error_pct", "shell_target_g", "shell_model_g",
        "shell_error_pct", "shell_nodes_quarter", "shell_elements_quarter",
        "structure_mesh_mm", "ale_mesh_mm", "failure_strain", "mpi_processes",
    ]
    with (output_root / "case_summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row[name] for name in columns})


def write_readme(
    output_root: Path,
    *,
    structure_size: float,
    failure_strain: float,
) -> None:
    text = f"""# 2023/2024 FEM + MM-ALE 第一组校准

本目录由 `tools/generate_fem_ale_calibration.py` 生成。

## 工况

- `CAL23-E1-S`：短长轴比 0.40；
- `CAL23-E3-S`：短长轴比 0.70；
- `CAL23-C1-S`：圆截面对照。

## 方法

- 四分之一模型；
- 壳体 Lagrange 六面体；
- 炸药和空气显式 MM-ALE；
- `*ALE_MULTI_MATERIAL_GROUP` + `*CONSTRAINED_LAGRANGE_IN_SOLID`；
- FEM + MM-ALE，无 SPH；
- 端面中心单点起爆；
- 结构网格 {structure_size:g} mm；
- ALE 网格 {ALE_SIZE:g} mm；
- `FS={failure_strain:g}`；
- 终止时间 {END_TIME:g} ms；
- MPI {MPI_PROCESSES} 进程。

最终 deck 不包含 S-ALE 或 SPH 关键字。炸药 ALE PART 为 PID 5，
起爆点位于大端第一层 ALE 单元中心（z={0.5 * ALE_SIZE:g} mm）。

## 简化

本轮使用光滑等效壳，暂不包含 0.3 mm 刻槽、PEEK 内衬和起爆器组件。
内腔长度取 {CAVITY_LENGTH:g} mm，端盖厚 {CAP_THICKNESS:g} mm，总长
{TOTAL_LENGTH:g} mm。B 炸药密度采用实验平均密度
{EXPLOSIVE_DENSITY:g} g/mm³。

当前 45 钢采用 Plastic-Kinematic 等效参数，用于快速检查载荷和速度；
正式刻槽壳阶段再切换 Johnson-Cook。

## 运行

进入每个工况目录后执行：

```bat
lsruncommand.bat
```
"""
    (output_root / "README.md").write_text(text, encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "outputs" / "fem-ale-calibration",
    )
    parser.add_argument("--structure-size", type=float, default=STRUCTURE_SIZE)
    parser.add_argument("--failure-strain", type=float, default=FAILURE_STRAIN)
    args = parser.parse_args(argv)
    if args.structure_size <= 0:
        parser.error("--structure-size must be positive")
    if not 0 < args.failure_strain <= 1:
        parser.error("--failure-strain must be in (0, 1]")
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in CASES:
        rows.append(write_case(
            output_root,
            case,
            structure_size=args.structure_size,
            failure_strain=args.failure_strain,
        ))
        print(f"wrote {output_root / case.case_id}")
    write_summary(output_root, rows)
    write_readme(
        output_root,
        structure_size=args.structure_size,
        failure_strain=args.failure_strain,
    )
    print(f"wrote {output_root / 'case_summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
