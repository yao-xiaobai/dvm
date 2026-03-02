#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List


SKIP_PREFIXES = (
    "=",
    "collected ",
    "warnings summary",
    "short test summary info",
    "ERROR ",
    "FAILED ",
    "INTERNALERROR",
    "Traceback ",
)


@dataclass
class CaseResult:
    index: int
    nodeid: str
    status: str
    exit_code: int
    duration_sec: float
    start_time: str
    end_time: str


def parse_args() -> tuple[argparse.Namespace, List[str]]:
    parser = argparse.ArgumentParser(
        description=(
            "Collect pytest nodeids and run each test case one by one. "
            "Results are exported to CSV/Markdown tables."
        )
    )
    parser.add_argument(
        "target",
        nargs="?",
        default=".",
        help="Collect target from tests/ut context (default: .)",
    )
    parser.add_argument(
        "-t",
        "--target",
        dest="target_opt",
        help="Collect target, same as positional target",
    )
    parser.add_argument("-k", dest="k_expr", default="", help="pytest -k filter")
    parser.add_argument("-m", dest="m_expr", default="", help="pytest -m filter")
    parser.add_argument(
        "--list-only",
        action="store_true",
        help="Only list per-case pytest commands, do not execute",
    )
    parser.add_argument(
        "--stop-on-fail",
        action="store_true",
        help="Stop immediately when one case fails",
    )
    parser.add_argument(
        "--output-csv",
        default="case_run_results.csv",
        help="Output CSV path (default: case_run_results.csv)",
    )
    parser.add_argument(
        "--output-md",
        default="case_run_results.md",
        help="Output Markdown table path (default: case_run_results.md)",
    )
    parser.add_argument(
        "--show-pytest-output",
        action="store_true",
        help="Print pytest output for each case",
    )
    parser.add_argument(
        "--print-fail-output-lines",
        type=int,
        default=80,
        help="When case fails, print last N output lines (default: 80)",
    )
    parser.add_argument(
        "--no-progress-bar",
        action="store_true",
        help="Disable progress bar output",
    )
    args, extra = parser.parse_known_args()
    return args, extra


def normalize_target(target: str) -> str:
    t = target.strip()
    if not t:
        return "."
    if t in ("tests/ut", "./tests/ut"):
        return "."
    if t.startswith("tests/ut/"):
        return t[len("tests/ut/") :]
    if t.startswith("./tests/ut/"):
        return t[len("./tests/ut/") :]
    return t


def normalize_nodeid(nodeid: str) -> str:
    path, sep, suffix = nodeid.partition("::")
    if path.startswith("./tests/ut/"):
        path = path[len("./tests/ut/") :]
    elif path.startswith("tests/ut/"):
        path = path[len("tests/ut/") :]
    return f"{path}{sep}{suffix}" if sep else path


def collect_nodeids(
    ut_root: Path,
    target: str,
    k_expr: str,
    m_expr: str,
    env: dict,
) -> tuple[List[str], int, str]:
    cmd = [sys.executable, "-m", "pytest", "--collect-only", "-q", target]
    if k_expr:
        cmd.extend(["-k", k_expr])
    if m_expr:
        cmd.extend(["-m", m_expr])

    proc = subprocess.run(
        cmd,
        cwd=ut_root,
        env=env,
        capture_output=True,
        text=True,
    )
    out = (proc.stdout or "") + (proc.stderr or "")
    nodeids: List[str] = []
    seen = set()
    for raw in out.splitlines():
        line = raw.strip()
        if not line:
            continue
        if any(line.startswith(prefix) for prefix in SKIP_PREFIXES):
            continue
        if "::" not in line:
            continue
        nodeid = normalize_nodeid(line)
        if nodeid not in seen:
            seen.add(nodeid)
            nodeids.append(nodeid)
    return nodeids, proc.returncode, out


def ensure_parent(path: Path) -> None:
    parent = path.parent
    if str(parent) and not parent.exists():
        parent.mkdir(parents=True, exist_ok=True)


def write_csv(path: Path, rows: List[CaseResult]) -> None:
    ensure_parent(path)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "index",
                "nodeid",
                "status",
                "exit_code",
                "duration_sec",
                "start_time",
                "end_time",
            ]
        )
        for r in rows:
            writer.writerow(
                [
                    r.index,
                    r.nodeid,
                    r.status,
                    r.exit_code,
                    f"{r.duration_sec:.3f}",
                    r.start_time,
                    r.end_time,
                ]
            )


def md_escape(text: str) -> str:
    return text.replace("|", "\\|")


def write_md(path: Path, rows: List[CaseResult]) -> None:
    ensure_parent(path)
    with path.open("w", encoding="utf-8") as f:
        f.write("| # | nodeid | status | exit_code | duration_sec | start_time | end_time |\n")
        f.write("|---:|---|---|---:|---:|---|---|\n")
        for r in rows:
            f.write(
                "| "
                f"{r.index} | "
                f"{md_escape(r.nodeid)} | "
                f"{r.status} | "
                f"{r.exit_code} | "
                f"{r.duration_sec:.3f} | "
                f"{r.start_time} | "
                f"{r.end_time} |\n"
            )


def _shorten(text: str, max_len: int) -> str:
    if max_len <= 3:
        return text[:max_len]
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def build_progress_line(
    done: int,
    total: int,
    passed: int,
    failed: int,
    start_ts: float,
    current_nodeid: str = "",
) -> str:
    width = 28
    ratio = (done / total) if total > 0 else 0.0
    filled = int(width * ratio)
    bar = "#" * filled + "-" * (width - filled)
    pct = ratio * 100.0
    elapsed = time.time() - start_ts
    eta = (elapsed / done * (total - done)) if done > 0 else 0.0
    node_part = f" | {current_nodeid}" if current_nodeid else ""
    return (
        f"[{bar}] {done}/{total} {pct:5.1f}% "
        f"pass={passed} fail={failed} "
        f"elapsed={elapsed:6.1f}s eta={eta:6.1f}s"
        f"{node_part}"
    )


def print_progress_line(
    done: int,
    total: int,
    passed: int,
    failed: int,
    start_ts: float,
    current_nodeid: str,
) -> None:
    cols = shutil.get_terminal_size((140, 20)).columns
    line = build_progress_line(done, total, passed, failed, start_ts, current_nodeid)
    safe_line = _shorten(line, max(20, cols - 1))
    print("\r" + safe_line.ljust(max(20, cols - 1)), end="", flush=True)


def main() -> int:
    args, extra_pytest_args = parse_args()

    script_path = Path(__file__).resolve()
    ut_root = script_path.parent
    repo_root = script_path.parents[2]

    target = normalize_target(args.target_opt or args.target)
    output_csv = Path(args.output_csv)
    output_md = Path(args.output_md)
    if not output_csv.is_absolute():
        output_csv = ut_root / output_csv
    if not output_md.is_absolute():
        output_md = ut_root / output_md

    env = os.environ.copy()
    merged_pythonpath = f"{repo_root}:{repo_root / 'python'}"
    if env.get("PYTHONPATH"):
        merged_pythonpath = f"{merged_pythonpath}:{env['PYTHONPATH']}"
    env["PYTHONPATH"] = merged_pythonpath

    nodeids, collect_rc, collect_out = collect_nodeids(
        ut_root=ut_root,
        target=target,
        k_expr=args.k_expr,
        m_expr=args.m_expr,
        env=env,
    )
    if not nodeids:
        print(f"No test nodeid collected from target: {target}", file=sys.stderr)
        print(collect_out, file=sys.stderr)
        return 1
    if collect_rc != 0:
        print(
            f"Warning: collect step returned non-zero ({collect_rc}), "
            "but nodeids were found.",
            file=sys.stderr,
        )

    print(f"Collected {len(nodeids)} test case(s) from {target}")
    run_cmd_prefix = [sys.executable, "-m", "pytest"]
    total_cases = len(nodeids)
    use_progress_bar = (not args.no_progress_bar) and sys.stdout.isatty()

    if args.list_only:
        for n in nodeids:
            cmd = run_cmd_prefix + [n] + extra_pytest_args
            print(" ".join(subprocess.list2cmdline([x]) for x in cmd))
        return 0

    rows: List[CaseResult] = []
    failed_nodeids: List[str] = []
    all_start_ts = time.time()
    passed_count = 0
    failed_count = 0

    for idx, nodeid in enumerate(nodeids, start=1):
        cmd = run_cmd_prefix + [nodeid] + extra_pytest_args
        if use_progress_bar:
            print_progress_line(
                done=idx - 1,
                total=total_cases,
                passed=passed_count,
                failed=failed_count,
                start_ts=all_start_ts,
                current_nodeid=nodeid,
            )
        else:
            print(f"\n[{idx}/{total_cases}] {' '.join(subprocess.list2cmdline([x]) for x in cmd)}")

        begin_ts = time.time()
        begin_iso = datetime.now().isoformat(timespec="seconds")
        proc = subprocess.run(
            cmd,
            cwd=ut_root,
            env=env,
            capture_output=True,
            text=True,
        )
        end_ts = time.time()
        end_iso = datetime.now().isoformat(timespec="seconds")

        merged_output = (proc.stdout or "") + (proc.stderr or "")
        if args.show_pytest_output:
            if use_progress_bar:
                print()
            if merged_output:
                print(merged_output, end="" if merged_output.endswith("\n") else "\n")
        elif proc.returncode != 0 and args.print_fail_output_lines > 0:
            if use_progress_bar:
                print()
            lines = merged_output.splitlines()
            tail = lines[-args.print_fail_output_lines :]
            if tail:
                print("---- pytest output (tail) ----")
                print("\n".join(tail))
                print("---- end tail ----")

        status = "PASSED" if proc.returncode == 0 else "FAILED"
        if status == "FAILED":
            failed_nodeids.append(nodeid)
            failed_count += 1
        else:
            passed_count += 1
        rows.append(
            CaseResult(
                index=idx,
                nodeid=nodeid,
                status=status,
                exit_code=proc.returncode,
                duration_sec=end_ts - begin_ts,
                start_time=begin_iso,
                end_time=end_iso,
            )
        )
        if use_progress_bar:
            print_progress_line(
                done=idx,
                total=total_cases,
                passed=passed_count,
                failed=failed_count,
                start_ts=all_start_ts,
                current_nodeid=nodeid,
            )
        else:
            print(f"{status} {nodeid} ({end_ts - begin_ts:.2f}s)")

        if args.stop_on_fail and proc.returncode != 0:
            break

    if use_progress_bar:
        print()

    write_csv(output_csv, rows)
    write_md(output_md, rows)

    passed = sum(1 for r in rows if r.status == "PASSED")
    failed = len(rows) - passed
    print("\nFinished.")
    print(f"passed={passed}, failed={failed}, total_run={len(rows)}, total_collected={len(nodeids)}")
    print(f"CSV: {output_csv}")
    print(f"MD : {output_md}")

    if failed_nodeids:
        print("Failed case(s):")
        for n in failed_nodeids:
            print(f"  - {n}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
