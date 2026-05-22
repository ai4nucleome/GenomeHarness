from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class BenchmarkTask:
    benchmark_id: str
    benchmark: str
    task: str
    source_dataset: str
    splits: dict[str, Path]
    rows: dict[str, int]
    sha256: dict[str, str]
    sequence_column: str
    label_column: str
    num_labels: int
    primary_metric: str

    def require_split(self, split: str) -> Path:
        if split not in self.splits:
            raise KeyError(f"{self.benchmark_id} does not have split {split!r}")
        return self.splits[split]
