#!/usr/bin/env python3
"""Download and normalize benchmark datasets for GenomeFT-Harness.

The script keeps a faithful HuggingFace DatasetDict snapshot under raw/ and
exports deterministic per-task CSV files under processed/. Original columns are
kept first; extra columns are appended for bookkeeping and harness routing.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from datasets import DatasetDict, load_dataset


NT_REPO = "InstaDeepAI/nucleotide_transformer_downstream_tasks_revised"

GENOMIC_REPOS = [
    "katarinagresova/Genomic_Benchmarks_dummy_mouse_enhancers_ensembl",
    "katarinagresova/Genomic_Benchmarks_human_nontata_promoters",
    "katarinagresova/Genomic_Benchmarks_demo_coding_vs_intergenomic_seqs",
    "katarinagresova/Genomic_Benchmarks_drosophila_enhancers_stark",
    "katarinagresova/Genomic_Benchmarks_human_enhancers_cohn",
    "katarinagresova/Genomic_Benchmarks_demo_human_or_worm",
    "katarinagresova/Genomic_Benchmarks_human_ocr_ensembl",
    "katarinagresova/Genomic_Benchmarks_human_ensembl_regulatory",
    "katarinagresova/Genomic_Benchmarks_human_enhancers_ensembl",
]


@dataclass
class CsvRecord:
    benchmark: str
    source_dataset: str
    task: str
    split: str
    source_split: str
    path: str
    rows: int
    sha256: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/benchmarks"),
        help="Benchmark data root.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed for deterministic validation splits from official train splits.",
    )
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=0.1,
        help="Fraction of official train rows assigned to validation when no official validation split exists.",
    )
    parser.add_argument(
        "--only",
        choices=["all", "nt", "genomic"],
        default="all",
        help="Which benchmark family to prepare.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing raw DatasetDict snapshots.",
    )
    return parser.parse_args()


def slugify(repo_id: str) -> str:
    return repo_id.split("/", 1)[-1]


def task_from_genomic_repo(repo_id: str) -> str:
    slug = slugify(repo_id)
    prefix = "Genomic_Benchmarks_"
    return slug[len(prefix) :] if slug.startswith(prefix) else slug


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def ensure_dataset_dict(obj) -> DatasetDict:
    if isinstance(obj, DatasetDict):
        return obj
    return DatasetDict({"train": obj})


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def write_csv(df: pd.DataFrame, path: Path) -> CsvRecord:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, quoting=csv.QUOTE_MINIMAL)
    return CsvRecord(
        benchmark=str(df["benchmark"].iloc[0]) if len(df) else "",
        source_dataset=str(df["source_dataset"].iloc[0]) if len(df) else "",
        task=str(df["task"].iloc[0]) if len(df) else "",
        split=str(df["split"].iloc[0]) if len(df) else "",
        source_split=str(df["source_split"].iloc[0]) if len(df) else "",
        path=str(path),
        rows=int(len(df)),
        sha256=sha256_file(path),
    )


def validation_mask(n_rows: int, fraction: float, seed: int, salt: str) -> np.ndarray:
    if n_rows <= 1 or fraction <= 0:
        return np.zeros(n_rows, dtype=bool)
    n_valid = max(1, int(round(n_rows * fraction)))
    n_valid = min(n_valid, n_rows - 1)
    salt_int = int(hashlib.sha256(salt.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed + salt_int)
    valid_indices = rng.choice(n_rows, size=n_valid, replace=False)
    mask = np.zeros(n_rows, dtype=bool)
    mask[valid_indices] = True
    return mask


def order_columns(df: pd.DataFrame, original_columns: Iterable[str]) -> pd.DataFrame:
    extra = [
        "benchmark",
        "source_dataset",
        "task",
        "source_split",
        "split",
        "source_index",
        "row_id",
    ]
    columns = list(original_columns) + [column for column in extra if column not in original_columns]
    return df[columns]


def add_common_columns(
    df: pd.DataFrame,
    *,
    benchmark: str,
    source_dataset: str,
    task: str,
    source_split: str,
    split: str,
    source_indices: Iterable[int],
) -> pd.DataFrame:
    out = df.copy()
    out["benchmark"] = benchmark
    out["source_dataset"] = source_dataset
    out["task"] = task
    out["source_split"] = source_split
    out["split"] = split
    out["source_index"] = list(source_indices)
    out["row_id"] = [
        f"{benchmark}:{task}:{source_split}:{split}:{idx}" for idx in out["source_index"].tolist()
    ]
    return out


def save_raw_snapshot(ds: DatasetDict, raw_dir: Path, force: bool) -> None:
    if raw_dir.exists() and not force:
        return
    if raw_dir.exists():
        import shutil

        shutil.rmtree(raw_dir)
    raw_dir.parent.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(raw_dir))


def process_nt(root: Path, seed: int, validation_fraction: float, force: bool) -> list[CsvRecord]:
    print(f"[NT] Loading {NT_REPO}")
    ds = ensure_dataset_dict(load_dataset(NT_REPO))
    save_raw_snapshot(ds, root / "raw" / "nt_hf_dataset", force)

    processed_dir = root / "processed" / "nt"
    records: list[CsvRecord] = []

    split_frames: dict[str, pd.DataFrame] = {}
    for split_name, split_ds in ds.items():
        frame = split_ds.to_pandas()
        frame["source_index"] = np.arange(len(frame))
        split_frames[split_name] = frame

    all_tasks = sorted(
        {
            str(task)
            for frame in split_frames.values()
            if "task" in frame.columns
            for task in frame["task"].dropna().unique().tolist()
        }
    )
    if not all_tasks:
        raise ValueError("NT benchmark did not expose a task column.")

    original_columns = [column for column in ds["train"].column_names if column != "source_index"]

    for task in all_tasks:
        task_dir = processed_dir / "tasks" / task
        train_source = split_frames.get("train", pd.DataFrame())
        task_train = train_source[train_source["task"].astype(str) == task].copy()
        task_train = task_train.sort_values("source_index").reset_index(drop=True)
        mask = validation_mask(len(task_train), validation_fraction, seed, f"nt:{task}")

        for split_name, split_mask in [("train", ~mask), ("validation", mask)]:
            part = task_train[split_mask].copy()
            source_indices = part.pop("source_index").astype(int).tolist()
            part = add_common_columns(
                part,
                benchmark="nt",
                source_dataset=NT_REPO,
                task=task,
                source_split="train",
                split=split_name,
                source_indices=source_indices,
            )
            part = order_columns(part, original_columns)
            records.append(write_csv(part, task_dir / f"{split_name}.csv"))

        if "test" in split_frames:
            test_source = split_frames["test"]
            task_test = test_source[test_source["task"].astype(str) == task].copy()
            task_test = task_test.sort_values("source_index")
            source_indices = task_test.pop("source_index").astype(int).tolist()
            task_test = add_common_columns(
                task_test,
                benchmark="nt",
                source_dataset=NT_REPO,
                task=task,
                source_split="test",
                split="test",
                source_indices=source_indices,
            )
            task_test = order_columns(task_test, original_columns)
            records.append(write_csv(task_test, task_dir / "test.csv"))

    write_manifest(root, "nt", records, seed, validation_fraction, {"repo": NT_REPO})
    return records


def process_genomic(root: Path, seed: int, validation_fraction: float, force: bool) -> list[CsvRecord]:
    processed_dir = root / "processed" / "genomic_benchmarks"
    records: list[CsvRecord] = []

    for repo in GENOMIC_REPOS:
        task = task_from_genomic_repo(repo)
        print(f"[GenomicBenchmarks] Loading {repo}")
        ds = ensure_dataset_dict(load_dataset(repo))
        save_raw_snapshot(ds, root / "raw" / "genomic_hf_datasets" / slugify(repo), force)

        if "train" not in ds:
            raise ValueError(f"{repo} does not have a train split.")

        original_columns = [column for column in ds["train"].column_names if column != "source_index"]
        split_frames: dict[str, pd.DataFrame] = {}
        for split_name, split_ds in ds.items():
            frame = split_ds.to_pandas()
            frame["source_index"] = np.arange(len(frame))
            split_frames[split_name] = frame

        task_dir = processed_dir / "tasks" / task
        train_source = split_frames["train"].sort_values("source_index").reset_index(drop=True)
        mask = validation_mask(len(train_source), validation_fraction, seed, f"genomic:{task}")

        for split_name, split_mask in [("train", ~mask), ("validation", mask)]:
            part = train_source[split_mask].copy()
            source_indices = part.pop("source_index").astype(int).tolist()
            part = add_common_columns(
                part,
                benchmark="genomic_benchmarks",
                source_dataset=repo,
                task=task,
                source_split="train",
                split=split_name,
                source_indices=source_indices,
            )
            part = order_columns(part, original_columns)
            records.append(write_csv(part, task_dir / f"{split_name}.csv"))

        if "test" in split_frames:
            test_source = split_frames["test"].sort_values("source_index")
            source_indices = test_source.pop("source_index").astype(int).tolist()
            test_source = add_common_columns(
                test_source,
                benchmark="genomic_benchmarks",
                source_dataset=repo,
                task=task,
                source_split="test",
                split="test",
                source_indices=source_indices,
            )
            test_source = order_columns(test_source, original_columns)
            records.append(write_csv(test_source, task_dir / "test.csv"))

    write_manifest(
        root,
        "genomic_benchmarks",
        records,
        seed,
        validation_fraction,
        {"repos": GENOMIC_REPOS},
    )
    return records


def package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def environment_payload() -> dict[str, object]:
    packages = [
        "datasets",
        "huggingface_hub",
        "numpy",
        "pandas",
        "pyarrow",
        "genomic-benchmarks",
    ]
    return {
        "created_at_utc": utc_now(),
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "packages": {package: package_version(package) for package in packages},
        "hf_endpoint": os.environ.get("HF_ENDPOINT"),
    }


def write_manifest(
    root: Path,
    benchmark: str,
    records: list[CsvRecord],
    seed: int,
    validation_fraction: float,
    source: dict[str, object],
) -> None:
    manifest = {
        "benchmark": benchmark,
        "created_at_utc": utc_now(),
        "seed": seed,
        "validation_fraction": validation_fraction,
        "split_policy": (
            "Official test split is preserved. Official train split is deterministically partitioned "
            "into train/validation because no official validation split is present in these sources."
        ),
        "source": source,
        "csv_files": [asdict(record) for record in records],
        "summary": summarize_records(records),
    }
    write_json(root / "manifests" / f"{benchmark}.manifest.json", manifest)
    write_summary_csv(root / "manifests" / f"{benchmark}.summary.csv", records)


def summarize_records(records: list[CsvRecord]) -> dict[str, object]:
    total_rows = sum(record.rows for record in records)
    by_split: dict[str, int] = {}
    by_task: dict[str, int] = {}
    for record in records:
        by_split[record.split] = by_split.get(record.split, 0) + record.rows
        by_task[record.task] = by_task.get(record.task, 0) + record.rows
    return {
        "num_csv_files": len(records),
        "num_tasks": len(by_task),
        "total_rows": total_rows,
        "rows_by_split": dict(sorted(by_split.items())),
        "rows_by_task": dict(sorted(by_task.items())),
    }


def write_summary_csv(path: Path, records: list[CsvRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame([asdict(record) for record in records])
    if not frame.empty:
        frame = frame.sort_values(["benchmark", "task", "split"]).reset_index(drop=True)
    frame.to_csv(path, index=False)


def main() -> None:
    args = parse_args()
    if not 0 <= args.validation_fraction < 1:
        raise ValueError("--validation-fraction must be in [0, 1).")

    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "manifests" / "environment.json", environment_payload())

    all_records: list[CsvRecord] = []
    if args.only in {"all", "nt"}:
        all_records.extend(process_nt(root, args.seed, args.validation_fraction, args.force))
    if args.only in {"all", "genomic"}:
        all_records.extend(process_genomic(root, args.seed, args.validation_fraction, args.force))

    write_summary_csv(root / "manifests" / "all_benchmarks.summary.csv", all_records)
    print(f"Wrote {len(all_records)} CSV files under {root / 'processed'}")
    print(f"Manifest directory: {root / 'manifests'}")


if __name__ == "__main__":
    main()
