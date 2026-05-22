from __future__ import annotations

from pathlib import Path

import pandas as pd

from genomeft.benchmarks.base import BenchmarkTask
from genomeft.core.paths import DEFAULT_BENCHMARK_ROOT


def normalize_benchmark_id(benchmark_id: str) -> str:
    if "/" not in benchmark_id:
        raise ValueError("Benchmark id must look like 'nt/enhancers'.")
    benchmark, task = benchmark_id.split("/", 1)
    return f"{benchmark}/{task}"


class BenchmarkRegistry:
    def __init__(self, root: Path = DEFAULT_BENCHMARK_ROOT):
        self.root = Path(root).resolve()
        self.summary_path = self.root / "manifests" / "all_benchmarks.summary.csv"
        if not self.summary_path.exists():
            raise FileNotFoundError(f"Benchmark summary not found: {self.summary_path}")
        self.summary = pd.read_csv(self.summary_path)

    def list_tasks(self) -> list[BenchmarkTask]:
        tasks = []
        for (benchmark, task), frame in self.summary.groupby(["benchmark", "task"], sort=True):
            tasks.append(self._task_from_frame(str(benchmark), str(task), frame))
        return tasks

    def get(self, benchmark_id: str) -> BenchmarkTask:
        benchmark_id = normalize_benchmark_id(benchmark_id)
        benchmark, task = benchmark_id.split("/", 1)
        frame = self.summary[(self.summary["benchmark"] == benchmark) & (self.summary["task"] == task)]
        if frame.empty:
            available = ", ".join(task.benchmark_id for task in self.list_tasks())
            raise KeyError(f"Unknown benchmark {benchmark_id!r}. Available: {available}")
        return self._task_from_frame(benchmark, task, frame)

    def _task_from_frame(self, benchmark: str, task: str, frame: pd.DataFrame) -> BenchmarkTask:
        splits = {row["split"]: Path(row["path"]) for _, row in frame.iterrows()}
        rows = {row["split"]: int(row["rows"]) for _, row in frame.iterrows()}
        sha256 = {row["split"]: str(row["sha256"]) for _, row in frame.iterrows()}
        source_dataset = str(frame["source_dataset"].iloc[0])
        first_path = splits.get("train") or next(iter(splits.values()))
        header = pd.read_csv(first_path, nrows=0).columns.tolist()
        if "sequence" in header:
            sequence_column = "sequence"
        elif "seq" in header:
            sequence_column = "seq"
        else:
            raise ValueError(f"Could not infer sequence column for {benchmark}/{task}.")
        label_column = "label"
        num_labels = int(pd.read_csv(first_path, usecols=[label_column])[label_column].nunique())
        return BenchmarkTask(
            benchmark_id=f"{benchmark}/{task}",
            benchmark=benchmark,
            task=task,
            source_dataset=source_dataset,
            splits=splits,
            rows=rows,
            sha256=sha256,
            sequence_column=sequence_column,
            label_column=label_column,
            num_labels=num_labels,
            primary_metric="eval_matthews_correlation",
        )
