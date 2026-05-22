from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from genomeft.benchmarks.base import BenchmarkTask
from genomeft.core.paths import PROJECT_ROOT


PROFILE_VERSION = "0.1"


@dataclass(frozen=True)
class TokenProfile:
    profile_version: str
    created_at_utc: str
    benchmark_id: str
    model_name_or_path: str
    tokenizer_class: str
    sequence_column: str
    splits_profiled: list[str]
    raw_sequence_length: dict[str, float]
    token_length: dict[str, float]
    recommended_max_length: int
    dynamic_padding: bool
    truncation_required: bool
    model_max_length: int
    rows_profiled: int
    notes: str

    def to_dict(self) -> dict:
        return asdict(self)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def safe_model_slug(model_name_or_path: str) -> str:
    path_name = Path(model_name_or_path).name if "/" in model_name_or_path else model_name_or_path
    return "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in path_name)


def default_profile_path(benchmark_id: str, model_name_or_path: str) -> Path:
    benchmark_slug = benchmark_id.replace("/", "_")
    return PROJECT_ROOT / "configs" / "benchmarks" / f"{benchmark_slug}.{safe_model_slug(model_name_or_path)}.profile.json"


def summarize(values: list[int]) -> dict[str, float]:
    series = pd.Series(values)
    return {
        "min": float(series.min()),
        "p50": float(series.quantile(0.50)),
        "p90": float(series.quantile(0.90)),
        "p95": float(series.quantile(0.95)),
        "p99": float(series.quantile(0.99)),
        "max": float(series.max()),
        "mean": float(series.mean()),
    }


def build_token_profile(
    *,
    benchmark: BenchmarkTask,
    model_name_or_path: str,
    splits: tuple[str, ...] = ("train", "validation"),
    sample_per_split: int | None = None,
) -> TokenProfile:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        padding_side="right",
        trust_remote_code=True,
    )

    raw_lengths: list[int] = []
    token_lengths: list[int] = []
    rows_profiled = 0
    for split in splits:
        frame = pd.read_csv(benchmark.require_split(split), usecols=[benchmark.sequence_column])
        if sample_per_split is not None and len(frame) > sample_per_split:
            frame = frame.head(sample_per_split)
        sequences = frame[benchmark.sequence_column].astype(str).tolist()
        raw_lengths.extend([len(sequence) for sequence in sequences])
        encoded = tokenizer(
            sequences,
            add_special_tokens=True,
            padding=False,
            truncation=False,
        )
        token_lengths.extend([len(ids) for ids in encoded["input_ids"]])
        rows_profiled += len(sequences)

    model_max_length = int(getattr(tokenizer, "model_max_length", 10**30))
    recommended = int(max(token_lengths))
    truncation_required = recommended > model_max_length
    if truncation_required:
        recommended = model_max_length

    return TokenProfile(
        profile_version=PROFILE_VERSION,
        created_at_utc=utc_now(),
        benchmark_id=benchmark.benchmark_id,
        model_name_or_path=model_name_or_path,
        tokenizer_class=type(tokenizer).__name__,
        sequence_column=benchmark.sequence_column,
        splits_profiled=list(splits),
        raw_sequence_length=summarize(raw_lengths),
        token_length=summarize(token_lengths),
        recommended_max_length=recommended,
        dynamic_padding=True,
        truncation_required=truncation_required,
        model_max_length=model_max_length,
        rows_profiled=rows_profiled,
        notes=(
            "recommended_max_length is the observed max tokenized length over profiled splits. "
            "Training uses dynamic batch padding, so this value is only a truncation safety cap."
        ),
    )


def write_profile(profile: TokenProfile, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(profile.to_dict(), handle, indent=2, sort_keys=True)
        handle.write("\n")


def read_profile(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def resolve_recipe_max_length(recipe) -> int:
    if recipe.max_length is not None:
        return int(recipe.max_length)
    if not recipe.token_profile_path:
        raise ValueError("Recipe max_length is null and token_profile_path is not set.")
    profile = read_profile(Path(recipe.token_profile_path))
    return int(profile["recommended_max_length"])
