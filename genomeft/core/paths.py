from __future__ import annotations

import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BENCHMARK_ROOT = Path(
    os.environ.get("GENOMEHARNESS_BENCHMARK_ROOT", str(PROJECT_ROOT / "data" / "benchmarks"))
)
DEFAULT_MODEL_ROOT = Path(os.environ.get("GENOMEHARNESS_MODEL_ROOT", str(PROJECT_ROOT / "models")))
DEFAULT_CONDA_PYTHON = Path(os.environ.get("GENOMEHARNESS_PYTHON", sys.executable))
DEFAULT_RUNS_DIR = Path(os.environ.get("GENOMEHARNESS_RUNS_DIR", str(PROJECT_ROOT / "runs")))


def resolve_project_path(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return (PROJECT_ROOT / candidate).resolve()


def prepend_python_nvjitlink_lib(python_executable: str | Path | None = None) -> Path | None:
    executable = Path(python_executable or sys.executable)
    site_package_candidates = sorted((executable.parent.parent / "lib").glob("python*/site-packages"))
    if not site_package_candidates:
        return None
    nvjitlink_lib = site_package_candidates[0] / "nvidia" / "nvjitlink" / "lib"
    if not nvjitlink_lib.exists():
        return None
    current = os.environ.get("LD_LIBRARY_PATH", "")
    entries = [entry for entry in current.split(os.pathsep) if entry]
    entries = [entry for entry in entries if entry != str(nvjitlink_lib)]
    os.environ["LD_LIBRARY_PATH"] = os.pathsep.join([str(nvjitlink_lib), *entries])
    return nvjitlink_lib
