from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class TrialRecord:
    trial_id: str
    recipe_id: str
    parent_id: str | None
    benchmark_id: str
    mode: str
    eval_split: str
    status: str
    command: list[str]
    recipe_path: str
    trial_dir: str
    stdout_path: str | None = None
    stderr_path: str | None = None
    metrics_path: str | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    started_at_utc: str = field(default_factory=utc_now)
    finished_at_utc: str | None = None
