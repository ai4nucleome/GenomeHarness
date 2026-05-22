from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

from genomeft.core.memory import TrialRecord, utc_now
from genomeft.core.paths import DEFAULT_CONDA_PYTHON, PROJECT_ROOT, prepend_python_nvjitlink_lib
from genomeft.core.recipe import Recipe


def build_train_command(
    *,
    recipe_path: Path,
    trial_dir: Path,
    metrics_path: Path,
    python_executable: Path = DEFAULT_CONDA_PYTHON,
) -> list[str]:
    return [
        str(python_executable),
        "-m",
        "genomeft.trainers.hf_sequence",
        "--recipe",
        str(recipe_path),
        "--output-dir",
        str(trial_dir),
        "--metrics-out",
        str(metrics_path),
    ]


def run_trial(
    *,
    recipe: Recipe,
    recipe_path: Path,
    trial_dir: Path,
    dry_run: bool,
    python_executable: Path = DEFAULT_CONDA_PYTHON,
    cuda_visible_devices: str | None = None,
    env_overrides: dict[str, str] | None = None,
    metadata: dict[str, Any] | None = None,
    heartbeat_callback: Callable[[], None] | None = None,
    heartbeat_interval_seconds: float = 60.0,
) -> TrialRecord:
    proc, record, started = start_trial_process(
        recipe=recipe,
        recipe_path=recipe_path,
        trial_dir=trial_dir,
        dry_run=dry_run,
        python_executable=python_executable,
        cuda_visible_devices=cuda_visible_devices,
        env_overrides=env_overrides,
        metadata=metadata,
    )
    if proc is None:
        return record
    next_heartbeat = time.time() + max(1.0, heartbeat_interval_seconds)
    while True:
        return_code = proc.poll()
        if return_code is not None:
            break
        now = time.time()
        if heartbeat_callback is not None and now >= next_heartbeat:
            try:
                heartbeat_callback()
            except Exception:
                pass
            next_heartbeat = now + max(1.0, heartbeat_interval_seconds)
        time.sleep(1.0)
    return finish_trial_process(proc=proc, record=record, started=started)


def build_trial_env(
    *,
    recipe: Recipe,
    python_executable: Path = DEFAULT_CONDA_PYTHON,
    cuda_visible_devices: str | None = None,
    env_overrides: dict[str, str] | None = None,
) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    nvjitlink_lib = prepend_python_nvjitlink_lib(python_executable)
    if nvjitlink_lib is not None and nvjitlink_lib.exists():
        env["LD_LIBRARY_PATH"] = str(nvjitlink_lib) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    assigned_cuda = cuda_visible_devices or recipe.execution.cuda_visible_devices
    if assigned_cuda:
        env["CUDA_VISIBLE_DEVICES"] = assigned_cuda
    if env_overrides:
        for key, value in env_overrides.items():
            env[str(key)] = str(value)
    return env


def start_trial_process(
    *,
    recipe: Recipe,
    recipe_path: Path,
    trial_dir: Path,
    dry_run: bool,
    python_executable: Path = DEFAULT_CONDA_PYTHON,
    cuda_visible_devices: str | None = None,
    env_overrides: dict[str, str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> tuple[subprocess.Popen[str] | None, TrialRecord, float]:
    trial_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = trial_dir / "stdout.log"
    stderr_path = trial_dir / "stderr.log"
    metrics_path = trial_dir / "metrics.json"
    command = build_train_command(
        recipe_path=recipe_path,
        trial_dir=trial_dir,
        metrics_path=metrics_path,
        python_executable=python_executable,
    )
    record = TrialRecord(
        trial_id=trial_dir.name,
        recipe_id=recipe.recipe_id,
        parent_id=recipe.parent_id,
        benchmark_id=recipe.benchmark_id,
        mode=recipe.mode,
        eval_split=recipe.eval_split,
        status="dry_run" if dry_run else "running",
        command=command,
        recipe_path=str(recipe_path),
        trial_dir=str(trial_dir),
        stdout_path=str(stdout_path),
        stderr_path=str(stderr_path),
        metrics_path=str(metrics_path),
        metadata=metadata or {},
    )
    if dry_run:
        record.finished_at_utc = utc_now()
        return None, record, time.time()

    env = build_trial_env(
        recipe=recipe,
        python_executable=python_executable,
        cuda_visible_devices=cuda_visible_devices,
        env_overrides=env_overrides,
    )
    started = time.time()
    stdout = stdout_path.open("w", encoding="utf-8")
    stderr = stderr_path.open("w", encoding="utf-8")
    try:
        proc = subprocess.Popen(command, cwd=PROJECT_ROOT, env=env, stdout=stdout, stderr=stderr, text=True)
    finally:
        stdout.close()
        stderr.close()
    return proc, record, started


def finish_trial_process(*, proc: subprocess.Popen[str], record: TrialRecord, started: float) -> TrialRecord:
    return_code = proc.wait()
    metrics_path = Path(record.metrics_path) if record.metrics_path else None
    record.finished_at_utc = utc_now()
    if return_code == 0:
        record.status = "completed"
        if metrics_path and metrics_path.exists():
            with metrics_path.open("r", encoding="utf-8") as handle:
                record.metrics = json.load(handle)
        record.metrics["runtime_seconds"] = round(time.time() - started, 3)
    else:
        record.status = "failed"
        record.error = f"Command exited with code {return_code}"
    return record
