from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from genomeft.benchmarks.base import BenchmarkTask
from genomeft.core.paths import PROJECT_ROOT
from genomeft.models.profile import default_model_profile_path, read_model_profile
from genomeft.profiling.token_profile import default_profile_path, read_profile, safe_model_slug


PROFILE_VERSION = "0.1"


@dataclass(frozen=True)
class ModelTaskProfile:
    profile_version: str
    created_at_utc: str
    benchmark_id: str
    model_name_or_path: str
    model_profile_path: str
    token_profile_path: str
    task: dict[str, Any]
    compatibility: dict[str, Any]
    suggested_training: dict[str, Any]
    protocol: dict[str, Any]
    notes: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def default_model_task_profile_path(benchmark_id: str, model_name_or_path: str) -> Path:
    benchmark_slug = benchmark_id.replace("/", "_")
    return PROJECT_ROOT / "configs" / "model_tasks" / f"{benchmark_slug}.{safe_model_slug(model_name_or_path)}.profile.json"


def write_model_task_profile(profile: ModelTaskProfile, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(profile.to_dict(), handle, indent=2, sort_keys=True)
        handle.write("\n")


def read_model_task_profile(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _label_distribution(benchmark: BenchmarkTask, split: str = "train") -> dict[str, Any]:
    frame = pd.read_csv(benchmark.require_split(split), usecols=[benchmark.label_column])
    counts = frame[benchmark.label_column].value_counts(dropna=False).sort_index()
    total = int(counts.sum())
    frequencies = {str(label): int(count) / total for label, count in counts.items()} if total else {}
    count_payload = {str(label): int(count) for label, count in counts.items()}
    min_count = int(counts.min()) if len(counts) else 0
    max_count = int(counts.max()) if len(counts) else 0
    return {
        "split": split,
        "counts": count_payload,
        "frequencies": frequencies,
        "total": total,
        "minority_fraction": (min_count / total) if total else None,
        "min_to_max_ratio": (min_count / max_count) if max_count else None,
    }


def _task_type(num_labels: int) -> str:
    if num_labels == 1:
        return "regression_or_binary_single_logit"
    if num_labels == 2:
        return "binary_classification"
    return "multiclass_classification"


def _length_compatibility(model_profile: dict[str, Any], token_profile: dict[str, Any]) -> dict[str, Any]:
    observed_max = int(token_profile["token_length"]["max"])
    recommended = int(token_profile["recommended_max_length"])
    capacity = model_profile.get("capacity", {}).get("effective_token_capacity")
    if capacity is None:
        status = "unknown_capacity"
        strategy = "dynamic_padding_profile_cap"
        fits = None
    elif observed_max <= int(capacity):
        status = "fits"
        strategy = "dynamic_padding_profile_cap"
        fits = True
    else:
        status = "exceeds_capacity"
        strategy = "requires_truncation_windowing_or_chunk_pooling"
        fits = False
    return {
        "status": status,
        "observed_token_max": observed_max,
        "recommended_max_length": recommended,
        "effective_token_capacity": capacity,
        "fits_without_information_loss": fits,
        "length_strategy": strategy,
        "dynamic_padding": bool(token_profile.get("dynamic_padding", True)),
    }


def _batch_probe_grid(recommended_max_length: int) -> list[int]:
    if recommended_max_length <= 128:
        return [8, 16, 32, 64]
    if recommended_max_length <= 512:
        return [4, 8, 16, 32]
    if recommended_max_length <= 1024:
        return [2, 4, 8, 16]
    return [1, 2, 4, 8]


def _suggested_training(
    *,
    benchmark: BenchmarkTask,
    model_profile: dict[str, Any],
    token_profile: dict[str, Any],
    label_distribution: dict[str, Any],
    length_compatibility: dict[str, Any],
) -> dict[str, Any]:
    architecture_family = model_profile.get("architecture", {}).get("family")
    modes = ["full", "lora"] if architecture_family != "decoder_only" else ["lora"]
    loss_candidates = ["cross_entropy"]
    lora_targets = model_profile.get("suggested_lora", {}).get("target_modules") or []
    length = int(length_compatibility["recommended_max_length"])
    return {
        "modes_to_calibrate": modes,
        "batch_probe_grid": _batch_probe_grid(length),
        "precision_candidates": ["fp16", "bf16"],
        "loss_candidates": loss_candidates,
        "layerwise_lr_decay_candidates": [0.90, 0.95],
        "classifier_dropout_candidates": [0.0, 0.1, 0.2],
        "lora_target_modules": lora_targets,
        "root_learning_rates": {
            "full": [1e-4],
            "lora": [1e-4],
        },
        "search_entry_policy": (
            "Use the official full fine-tune root recipe first. Search can compare full-FT strategy axes "
            "and LoRA alternatives; do not use linear probe or partial-unfreeze."
        ),
        "requires_long_sequence_strategy_before_search": length_compatibility["status"] == "exceeds_capacity",
        "reverse_complement_augmentation": {
            "default": False,
            "policy": "disabled in the current official search",
        },
        "primary_metric": benchmark.primary_metric,
    }


def build_model_task_profile(
    *,
    benchmark: BenchmarkTask,
    model_name_or_path: str,
    model_profile_path: Path | None = None,
    token_profile_path: Path | None = None,
) -> ModelTaskProfile:
    model_profile_path = model_profile_path or default_model_profile_path(model_name_or_path)
    token_profile_path = token_profile_path or default_profile_path(benchmark.benchmark_id, model_name_or_path)
    model_profile = read_model_profile(model_profile_path)
    token_profile = read_profile(token_profile_path)
    label_distribution = _label_distribution(benchmark)
    length_compatibility = _length_compatibility(model_profile, token_profile)
    return ModelTaskProfile(
        profile_version=PROFILE_VERSION,
        created_at_utc=utc_now(),
        benchmark_id=benchmark.benchmark_id,
        model_name_or_path=model_name_or_path,
        model_profile_path=str(model_profile_path),
        token_profile_path=str(token_profile_path),
        task={
            "benchmark": benchmark.benchmark,
            "task": benchmark.task,
            "source_dataset": benchmark.source_dataset,
            "rows": benchmark.rows,
            "sequence_column": benchmark.sequence_column,
            "label_column": benchmark.label_column,
            "num_labels": benchmark.num_labels,
            "task_type": _task_type(benchmark.num_labels),
            "primary_metric": benchmark.primary_metric,
            "label_distribution": label_distribution,
        },
        compatibility={
            "architecture_family": model_profile.get("architecture", {}).get("family"),
            "length": length_compatibility,
            "tokenizer_class": token_profile.get("tokenizer_class"),
            "raw_sequence_length": token_profile.get("raw_sequence_length"),
            "token_length": token_profile.get("token_length"),
        },
        suggested_training=_suggested_training(
            benchmark=benchmark,
            model_profile=model_profile,
            token_profile=token_profile,
            label_distribution=label_distribution,
            length_compatibility=length_compatibility,
        ),
        protocol={
            "search_eval_split": "validation",
            "final_eval_split": "test",
            "test_split_policy": "Never use test during search or calibration; run only after recipe freeze and explicit confirmation.",
        },
        notes=(
            "This profile joins model intake, task statistics, and tokenizer length compatibility. "
            "It is the handoff artifact before calibration and adaptive search."
        ),
    )
