from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_ROOT = PROJECT_ROOT / "data" / "benchmarks" / "processed" / "genomic_benchmarks" / "tasks"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "benchmarks" / "processed" / "gb" / "tasks"
DEFAULT_MANIFEST_DIR = PROJECT_ROOT / "data" / "benchmarks" / "manifests"
GB_TASKS = (
    "demo_coding_vs_intergenomic_seqs",
    "demo_human_or_worm",
    "dummy_mouse_enhancers_ensembl",
    "human_enhancers_cohn",
    "human_enhancers_ensembl",
    "human_ensembl_regulatory",
    "human_nontata_promoters",
    "human_ocr_ensembl",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the sampled Genomic Benchmarks subset used by GenomeFT.")
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--manifest-dir", type=Path, default=DEFAULT_MANIFEST_DIR)
    parser.add_argument("--max-train-val-samples", type=int, default=30000)
    parser.add_argument("--validation-fraction", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=20260514)
    return parser.parse_args()


def stable_seed(*parts: object) -> int:
    encoded = json.dumps(parts, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return int(hashlib.sha256(encoded).hexdigest()[:8], 16)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def allocate_label_counts(counts: pd.Series, total: int) -> dict[object, int]:
    counts = counts.sort_index()
    if total >= int(counts.sum()):
        return {label: int(count) for label, count in counts.items()}
    quotas = counts / counts.sum() * total
    allocated = quotas.astype(int)
    for label, count in counts.items():
        if count > 0 and allocated.loc[label] == 0:
            allocated.loc[label] = 1
    while int(allocated.sum()) > total:
        removable = [label for label in allocated.index if allocated.loc[label] > 1]
        label = min(removable, key=lambda item: quotas.loc[item] - allocated.loc[item])
        allocated.loc[label] -= 1
    while int(allocated.sum()) < total:
        available = [label for label in allocated.index if allocated.loc[label] < counts.loc[label]]
        label = max(available, key=lambda item: quotas.loc[item] - allocated.loc[item])
        allocated.loc[label] += 1
    return {label: int(value) for label, value in allocated.items()}


def stratified_sample(frame: pd.DataFrame, total: int, *, task: str, seed: int) -> pd.DataFrame:
    counts = frame["label"].value_counts().sort_index()
    allocation = allocate_label_counts(counts, min(total, len(frame)))
    pieces = []
    for label, count in allocation.items():
        label_frame = frame[frame["label"] == label]
        random_state = stable_seed(seed, task, "sample", str(label))
        pieces.append(label_frame.sample(n=count, random_state=random_state, replace=False))
    sampled = pd.concat(pieces, ignore_index=False)
    sampled = sampled.sample(frac=1.0, random_state=stable_seed(seed, task, "sample_shuffle")).reset_index(drop=True)
    return sampled


def stratified_split(frame: pd.DataFrame, validation_fraction: float, *, task: str, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    val_indices: list[int] = []
    for label, label_frame in frame.groupby("label", sort=True):
        if len(label_frame) <= 1:
            continue
        val_count = int(round(len(label_frame) * validation_fraction))
        val_count = max(1, min(val_count, len(label_frame) - 1))
        sampled = label_frame.sample(n=val_count, random_state=stable_seed(seed, task, "validation", str(label)))
        val_indices.extend(int(idx) for idx in sampled.index)
    validation = frame.loc[sorted(val_indices)].copy()
    train = frame.drop(index=val_indices).copy()
    train = train.sample(frac=1.0, random_state=stable_seed(seed, task, "train_shuffle")).reset_index(drop=True)
    validation = validation.sample(frac=1.0, random_state=stable_seed(seed, task, "validation_shuffle")).reset_index(drop=True)
    return train, validation


def normalize_frame(frame: pd.DataFrame, *, task: str, split: str) -> pd.DataFrame:
    result = frame.copy()
    result["benchmark"] = "gb"
    result["task"] = task
    result["source_split"] = "train+validation" if split in {"train", "validation"} else "test"
    result["split"] = split
    result["source_index"] = range(len(result))
    result["row_id"] = [f"gb:{task}:{split}:{idx}" for idx in range(len(result))]
    return result


def build_task(
    *,
    task: str,
    source_root: Path,
    output_root: Path,
    max_train_val_samples: int,
    validation_fraction: float,
    seed: int,
) -> list[dict[str, object]]:
    source_task_dir = source_root / task
    output_task_dir = output_root / task
    output_task_dir.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(source_task_dir / "train.csv")
    validation = pd.read_csv(source_task_dir / "validation.csv")
    combined = pd.concat([train, validation], ignore_index=True)
    sampled = stratified_sample(combined, max_train_val_samples, task=task, seed=seed)
    out_train, out_validation = stratified_split(sampled, validation_fraction, task=task, seed=seed)
    test = pd.read_csv(source_task_dir / "test.csv")
    split_frames = {
        "train": normalize_frame(out_train, task=task, split="train"),
        "validation": normalize_frame(out_validation, task=task, split="validation"),
        "test": normalize_frame(test, task=task, split="test"),
    }
    rows: list[dict[str, object]] = []
    source_dataset = str(combined["source_dataset"].iloc[0]) if "source_dataset" in combined.columns else f"genomic_benchmarks/{task}"
    for split, frame in split_frames.items():
        path = output_task_dir / f"{split}.csv"
        frame.to_csv(path, index=False)
        rows.append(
            {
                "benchmark": "gb",
                "source_dataset": source_dataset,
                "task": task,
                "split": split,
                "source_split": "train+validation" if split in {"train", "validation"} else "test",
                "path": str(path.resolve()),
                "rows": len(frame),
                "sha256": sha256_file(path),
            }
        )
    return rows


def update_all_benchmarks(manifest_dir: Path, gb_summary: pd.DataFrame) -> None:
    all_path = manifest_dir / "all_benchmarks.summary.csv"
    if all_path.exists():
        all_frame = pd.read_csv(all_path)
        all_frame = all_frame[all_frame["benchmark"] != "gb"].copy()
        all_frame = pd.concat([all_frame, gb_summary], ignore_index=True)
    else:
        all_frame = gb_summary
    all_frame = all_frame.sort_values(["benchmark", "task", "split"]).reset_index(drop=True)
    all_frame.to_csv(all_path, index=False)


def main() -> None:
    args = parse_args()
    args.manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict[str, object]] = []
    for task in GB_TASKS:
        manifest_rows.extend(
            build_task(
                task=task,
                source_root=args.source_root,
                output_root=args.output_root,
                max_train_val_samples=args.max_train_val_samples,
                validation_fraction=args.validation_fraction,
                seed=args.seed,
            )
        )
    summary = pd.DataFrame(manifest_rows).sort_values(["task", "split"]).reset_index(drop=True)
    summary_path = args.manifest_dir / "gb.summary.csv"
    summary.to_csv(summary_path, index=False)
    manifest_payload = {
        "benchmark": "gb",
        "source_benchmark": "genomic_benchmarks",
        "excluded_tasks": ["drosophila_enhancers_stark"],
        "max_train_val_samples": args.max_train_val_samples,
        "validation_fraction": args.validation_fraction,
        "seed": args.seed,
        "tasks": list(GB_TASKS),
        "summary_csv": str(summary_path.resolve()),
    }
    (args.manifest_dir / "gb.manifest.json").write_text(json.dumps(manifest_payload, indent=2, sort_keys=True) + "\n")
    update_all_benchmarks(args.manifest_dir, summary)
    print(summary[["benchmark", "task", "split", "rows"]].to_string(index=False))


if __name__ == "__main__":
    main()
