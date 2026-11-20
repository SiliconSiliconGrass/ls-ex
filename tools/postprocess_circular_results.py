"""Post-process the circular-section blast runs.

This reuses the report pipeline from :mod:`postprocess_elliptical_results`
and only changes the input/output layout and case labels.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from postprocess_elliptical_results import (  # noqa: E402
    DEFAULT_SPEED_MAX,
    DEFAULT_TIMES_US,
    analyze_case,
    configure_matplotlib,
    write_case_outputs,
)


INPUT_ROOT = Path(r"D:\MyStuff\Research\sim-playground\elliptical20261030")
OUTPUT_ROOT = ROOT / "outputs" / "elliptical20261030"

CASES = {
    "no-sph-full": (
        "circle-no-sph-full",
        "no-sph",
        "无 SPH（圆截面全模型）",
        False,
        "circle-no-sph-full",
    ),
    "no-sph-quarter": (
        "circle-no-sph-quarter",
        "no-sph",
        "无 SPH（圆截面 1/4 模型）",
        True,
        "circle-no-sph-quarter",
    ),
    "circle-quarter-1111a": (
        "circle",
        "no-sph",
        "无 SPH（圆截面 1/4 模型，1.5 mm² 过渡环网格）",
        True,
        "circle-no-sph-quarter-1111A",
    ),
    "elliptical-quarter-1111a": (
        "elliptical-no-sph-quarter-1111A",
        "no-sph",
        "无 SPH（椭圆截面 1/4 模型，1.5 mm² 过渡环网格）",
        True,
        "elliptical-no-sph-quarter-1111A",
    ),
    "no-sph-1111": (
        "circle-no-sph-1111",
        "no-sph",
        "无 SPH（圆截面全模型，ALE 居中）",
        False,
        "circle-no-sph-1111",
    ),
    "no-sph-uniform": (
        "circle-no-sph-uniform",
        "no-sph",
        "无 SPH（圆截面等面积网格全模型）",
        False,
        "circle-no-sph-uniform",
    ),
    "no-sph-uniform-1p5": (
        "circle-no-sph-uniform-1p5",
        "no-sph",
        "无 SPH（圆截面过渡环等面积网格全模型）",
        False,
        "circle-no-sph-uniform-1p5",
    ),
    "sph-full": (
        "circle-sph-full",
        "sph",
        "SPH（圆截面全模型）",
        False,
        "circle-sph-full",
    ),
    "sph-quarter": (
        "circle-sph-quarter",
        "sph",
        "SPH（圆截面 1/4 模型）",
        True,
        "circle-sph-quarter",
    ),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Post-process the circular-section full/quarter runs."
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        default=INPUT_ROOT,
        help="directory containing circle-no-sph-full and similar run folders",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=OUTPUT_ROOT,
        help="report root; each case is written to its own subdirectory",
    )
    parser.add_argument(
        "--case",
        choices=tuple(CASES),
        action="append",
        help="case to process; repeat to process several (default: no-sph-full)",
    )
    parser.add_argument(
        "--times-us",
        default=",".join(f"{value:g}" for value in DEFAULT_TIMES_US),
        help="comma-separated post-processing times in microseconds",
    )
    parser.add_argument(
        "--speed-max",
        type=float,
        default=DEFAULT_SPEED_MAX,
        help="hard physical speed-validity threshold in m/s",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    targets = tuple(
        float(value.strip())
        for value in args.times_us.split(",")
        if value.strip()
    )
    if not targets:
        raise ValueError("at least one post-processing time is required")
    if args.speed_max <= 0.0:
        raise ValueError("--speed-max must be positive")

    configure_matplotlib()
    args.output_root.mkdir(parents=True, exist_ok=True)
    cases = tuple(args.case or ("no-sph-full",))
    for case_key in cases:
        folder, model_kind, case_name, mirror, output_key = CASES[case_key]
        d3plot = args.input_root / folder / "d3plot"
        if not d3plot.is_file():
            raise FileNotFoundError(f"d3plot not found: {d3plot}")
        output_dir = args.output_root / output_key
        print(f"Reading {case_name}: {d3plot}", flush=True)
        result = analyze_case(
            case_name=case_name,
            kind=model_kind,
            mirror_symmetry=mirror,
            d3plot=d3plot,
            output_dir=output_dir,
            target_times_us=targets,
            speed_max=args.speed_max,
        )
        write_case_outputs(result, targets)
        print(f"Wrote {output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
