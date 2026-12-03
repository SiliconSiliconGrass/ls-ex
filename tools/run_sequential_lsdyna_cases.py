"""Run LS-DYNA case directories sequentially and maintain resumable status."""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Sequence


NORMAL_PATTERN = re.compile(
    r"N\s+o\s+r\s+m\s+a\s+l\s+t\s+e\s+r\s+m\s+i\s+n\s+a\s+t\s+i\s+o\s+n"
)
ERROR_PATTERN = re.compile(
    r"E\s+r\s+r\s+o\s+r\s+t\s+e\s+r\s+m\s+i\s+n\s+a\s+t\s+i\s+o\s+n",
    re.IGNORECASE,
)


def now_text() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def normal_termination(case_dir: Path) -> bool:
    log = case_dir / "lsrun.out.txt"
    if not log.is_file():
        return False
    return bool(
        NORMAL_PATTERN.search(
            log.read_text(encoding="utf-8", errors="replace")
        )
    )


def terminate_process_tree(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    subprocess.run(
        ["taskkill", "/PID", str(process.pid), "/T", "/F"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )


def write_status(path: Path, rows: Sequence[dict]) -> None:
    path.write_text(
        json.dumps(list(rows), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--patterns",
        default="CAL24-*-I-*,CAL24-*-II-*,CAL24-*-III-*,CAL24-*-IV-*,CAL24-*-V-*",
        help="comma-separated case directory glob patterns",
    )
    parser.add_argument(
        "--case-summary",
        type=Path,
        help="optional case_summary.csv defining the preferred run order",
    )
    parser.add_argument("--stop-on-failure", action="store_true")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    patterns = [item.strip() for item in args.patterns.split(",") if item.strip()]
    summary_path = (
        args.case_summary
        if args.case_summary is not None
        else root / "case_summary.csv"
    )
    if summary_path.is_file():
        with summary_path.open(encoding="utf-8-sig", newline="") as stream:
            case_dirs = [
                root / row["case"]
                for row in csv.DictReader(stream)
                if (root / row["case"]).is_dir()
            ]
    else:
        case_dirs = sorted(
            {
                path
                for pattern in patterns
                for path in root.glob(pattern)
                if path.is_dir()
            }
        )
    if not case_dirs:
        parser.error(f"no case directories found under {root}")

    rows = [
        {
            "case": case_dir.name,
            "status": "pending",
            "started_at": "",
            "finished_at": "",
            "elapsed_s": "",
            "normal_termination": False,
            "error": "",
        }
        for case_dir in case_dirs
    ]
    by_name = {row["case"]: row for row in rows}
    status_path = root / "sequential_run_status.json"
    manifest_path = root / "sequential_run_status.csv"
    write_status(status_path, rows)
    print(f"Sequential run: {len(case_dirs)} cases", flush=True)

    for case_dir in case_dirs:
        row = by_name[case_dir.name]
        if normal_termination(case_dir):
            row["status"] = "already_complete"
            row["normal_termination"] = True
            write_status(status_path, rows)
            print(f"[SKIP] {case_dir.name}", flush=True)
            continue
        started = datetime.now()
        row["status"] = "running"
        row["started_at"] = now_text()
        write_status(status_path, rows)
        print(f"[START] {case_dir.name} {row['started_at']}", flush=True)
        process = subprocess.Popen(
            ["cmd.exe", "/c", "lsruncommand.bat"],
            cwd=case_dir,
        )
        log_path = case_dir / "lsrun.out.txt"
        terminated_on_error = False
        while process.poll() is None:
            time.sleep(10)
            if not log_path.is_file():
                continue
            text = log_path.read_text(encoding="utf-8", errors="replace")
            if ERROR_PATTERN.search(text):
                terminate_process_tree(process)
                terminated_on_error = True
                break
        return_code = process.wait()
        finished = datetime.now()
        normal = (
            not terminated_on_error
            and return_code == 0
            and normal_termination(case_dir)
        )
        row["status"] = "complete" if normal else "failed"
        row["finished_at"] = now_text()
        row["elapsed_s"] = f"{(finished - started).total_seconds():.0f}"
        row["normal_termination"] = normal
        if not normal:
            row["error"] = (
                "LS-DYNA error termination"
                if terminated_on_error
                else f"wrapper exited with code {return_code}"
            )
        write_status(status_path, rows)
        with manifest_path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(
            f"[{'DONE' if normal else 'FAILED'}] {case_dir.name} "
            f"elapsed={row['elapsed_s']} s",
            flush=True,
        )
        if not normal and args.stop_on_failure:
            return 1
    return 0 if all(row["normal_termination"] for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
