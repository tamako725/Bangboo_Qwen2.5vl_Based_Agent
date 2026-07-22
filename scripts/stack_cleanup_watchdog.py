#!/usr/bin/env python3
"""Clean a managed process group if the local-stack parent disappears."""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import time
from pathlib import Path


def process_stat(pid: int) -> tuple[str, int, int] | None:
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except OSError:
        return None
    closing = raw.rfind(")")
    if closing < 0:
        return None
    fields = raw[closing + 2 :].split()
    if len(fields) < 20:
        return None
    return fields[0], int(fields[2]), int(fields[19])


def parent_is_original(pid: int, start_ticks: int) -> bool:
    stat = process_stat(pid)
    return stat is not None and stat[2] == start_ticks


def live_group_pids(process_group: int) -> list[int]:
    result = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        stat = process_stat(int(entry.name))
        if stat is not None and stat[0] != "Z" and stat[1] == process_group:
            result.append(int(entry.name))
    return result


def compute_pids() -> set[int]:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=3,
        )
    except (OSError, subprocess.TimeoutExpired):
        return set()
    return {
        int(line.strip())
        for line in result.stdout.splitlines()
        if line.strip().isdigit()
    }


def gpu_memory_used() -> int | None:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=3,
        )
        first = result.stdout.splitlines()[0].strip()
        return int(first) if first.isdigit() else None
    except (OSError, IndexError, subprocess.TimeoutExpired):
        return None


def stop_group(process_group: int, label: str) -> None:
    if process_group <= 1 or process_group == os.getpgrp():
        print(f"[watchdog] 拒绝清理不安全的 {label} PGID: {process_group}", flush=True)
        return

    initial_pids = live_group_pids(process_group)
    if not initial_pids:
        return
    gpu_pids = compute_pids().intersection(initial_pids)
    memory_before = gpu_memory_used() if gpu_pids else None
    print(
        f"[watchdog] 启动脚本已退出，清理 {label} PGID {process_group}: {initial_pids}",
        flush=True,
    )
    try:
        os.killpg(process_group, signal.SIGTERM)
    except ProcessLookupError:
        return
    except PermissionError as exc:
        print(f"[watchdog] 无权清理 {label}: {exc}", flush=True)
        return

    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline and live_group_pids(process_group):
        time.sleep(0.1)
    if live_group_pids(process_group):
        print(f"[watchdog] {label} 未及时退出，发送 SIGKILL", flush=True)
        try:
            os.killpg(process_group, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass

    if gpu_pids:
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline and compute_pids().intersection(gpu_pids):
            time.sleep(0.1)
        memory_after = gpu_memory_used()
        if memory_before is not None and memory_after is not None:
            released = max(0, memory_before - memory_after)
            print(
                f"[watchdog] CUDA PID 已退出；显存 {memory_before} → "
                f"{memory_after} MiB（释放约 {released} MiB）",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent-pid", type=int, required=True)
    parser.add_argument("--parent-start", type=int, required=True)
    parser.add_argument("--process-group", type=int, required=True)
    parser.add_argument("--label", required=True)
    args = parser.parse_args()

    while parent_is_original(args.parent_pid, args.parent_start):
        time.sleep(0.2)
    stop_group(args.process_group, args.label)


if __name__ == "__main__":
    main()
