from __future__ import annotations

import os
import subprocess
from typing import Any


class GPUAutodetectError(RuntimeError):
    """Raised when official execution cannot identify usable local GPUs."""


def query_gpu_inventory() -> list[dict[str, Any]]:
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except FileNotFoundError:
        raise GPUAutodetectError("nvidia-smi not found; official GenomeFT execution requires a visible GPU environment")
    if completed.returncode != 0:
        detail = completed.stderr.strip() if completed.stderr else ""
        raise GPUAutodetectError(f"nvidia-smi failed during GPU autodetect{': ' + detail if detail else ''}")
    gpus: list[dict[str, Any]] = []
    for line in completed.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 6:
            continue
        try:
            gpus.append(
                {
                    "index": parts[0],
                    "uuid": parts[1],
                    "name": parts[2],
                    "memory_total_mb": int(float(parts[3])),
                    "memory_free_mb": int(float(parts[4])),
                    "utilization_gpu_percent": int(float(parts[5])),
                    "compute_process_count": 0,
                    "compute_process_memory_mb": 0,
                    "own_compute_process_count": 0,
                    "own_compute_process_memory_mb": 0,
                }
            )
        except ValueError:
            continue
    attach_compute_process_counts(gpus)
    return gpus


def attach_compute_process_counts(gpus: list[dict[str, Any]]) -> None:
    by_uuid = {str(gpu.get("uuid")): gpu for gpu in gpus if gpu.get("uuid")}
    if not by_uuid:
        return
    ignored_pids = {
        item.strip()
        for item in os.environ.get("GENOMEFT_IGNORE_GPU_PIDS", "").split(",")
        if item.strip()
    }
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except FileNotFoundError:
        return
    if completed.returncode != 0:
        return
    seen: set[tuple[str, str]] = set()
    for line in completed.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 3:
            continue
        uuid, pid, memory = parts
        if pid in ignored_pids:
            continue
        gpu = by_uuid.get(uuid)
        if gpu is None:
            continue
        key = (uuid, pid)
        if key in seen:
            continue
        seen.add(key)
        gpu["compute_process_count"] = int(gpu.get("compute_process_count", 0)) + 1
        try:
            memory_mb = int(float(memory))
            gpu["compute_process_memory_mb"] = int(gpu.get("compute_process_memory_mb", 0)) + memory_mb
        except ValueError:
            memory_mb = 0
        try:
            is_own_process = os.stat(f"/proc/{pid}").st_uid == os.getuid()
        except OSError:
            is_own_process = False
        if is_own_process:
            gpu["own_compute_process_count"] = int(gpu.get("own_compute_process_count", 0)) + 1
            gpu["own_compute_process_memory_mb"] = int(gpu.get("own_compute_process_memory_mb", 0)) + memory_mb


def autodetect_gpus() -> list[str]:
    min_free_mb = int(os.environ.get("GENOMEFT_MIN_FREE_GPU_MEMORY_MB", "24000"))
    inventory = query_gpu_inventory()
    eligible = [gpu for gpu in inventory if int(gpu["memory_free_mb"]) >= min_free_mb]
    eligible.sort(
        key=lambda gpu: (
            int(gpu.get("compute_process_count", 0)),
            -int(gpu["memory_free_mb"]),
            int(gpu["index"]),
        )
    )
    if eligible:
        return [str(gpu["index"]) for gpu in eligible]
    raise GPUAutodetectError(
        f"no GPU has at least {min_free_mb} MB free memory; set GENOMEFT_MIN_FREE_GPU_MEMORY_MB or provide explicit --gpus"
    )
