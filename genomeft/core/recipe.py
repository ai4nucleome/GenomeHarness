from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


SEARCH_EVAL_SPLIT = "validation"
FINAL_EVAL_SPLIT = "test"


@dataclass(frozen=True)
class LoraConfig:
    r: int = 8
    alpha: int = 16
    dropout: float = 0.05
    target_modules: tuple[str, ...] = ("query", "value", "key", "dense")


@dataclass(frozen=True)
class ExecutionConfig:
    max_steps: int = 20
    num_train_epochs: float | None = None
    logging_steps: int = 10
    eval_steps: int = 20
    save_steps: int = 0
    warmup_steps: int | None = None
    optimizer: str = "adamw_torch"
    max_grad_norm: float = 1.0
    max_train_samples: int | None = None
    max_eval_samples: int | None = None
    train_subset_indices_path: str | None = None
    eval_subset_indices_path: str | None = None
    init_checkpoint_path: str | None = None
    evaluate_only: bool = False
    fp16: bool = True
    bf16: bool = False
    cuda_visible_devices: str | None = None
    save_best_checkpoint: bool = False
    metric_for_best_model: str = "eval_matthews_correlation"
    greater_is_better: bool = True


@dataclass(frozen=True)
class Recipe:
    schema_version: str
    recipe_id: str
    parent_id: str | None
    model_name_or_path: str
    benchmark_id: str
    mode: str
    train_splits: tuple[str, ...]
    eval_split: str
    checkpoint_selection_split: str | None
    metric: str
    seed: int
    max_length: int | None
    length_policy: str
    token_profile_path: str | None
    pooling_type: str
    learning_rate: float
    per_device_train_batch_size: int
    per_device_eval_batch_size: int
    gradient_accumulation_steps: int
    warmup_ratio: float
    weight_decay: float
    scheduler: str
    reverse_complement_augmentation: bool
    loss_type: str
    num_labels: int
    layerwise_lr_decay: float | None = None
    classifier_dropout: float | None = None
    trainable_last_layers: int | None = None
    lora: LoraConfig = field(default_factory=LoraConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["lora"]["target_modules"] = list(self.lora.target_modules)
        payload["train_splits"] = list(self.train_splits)
        return payload

    def stable_hash(self) -> str:
        payload = self.to_dict()
        payload = {key: value for key, value in payload.items() if key != "recipe_id"}
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()[:12]

    def with_stable_id(self) -> "Recipe":
        rid = self.stable_hash()
        return Recipe(**{**self.to_dict(), "recipe_id": rid, "lora": self.lora, "execution": self.execution})

    def validate(self, *, final_test: bool = False) -> None:
        if self.mode not in {"full", "lora", "linear_probe", "last_layers"}:
            raise ValueError(f"Unsupported fine-tuning mode: {self.mode}")
        if not self.train_splits:
            raise ValueError("At least one train split is required.")
        if self.eval_split == FINAL_EVAL_SPLIT and not final_test:
            raise ValueError("Recipes that evaluate test require final_test=True.")
        if self.eval_split != FINAL_EVAL_SPLIT and final_test:
            raise ValueError("final_test=True requires eval_split='test'.")
        if final_test and self.checkpoint_selection_split != SEARCH_EVAL_SPLIT:
            raise ValueError("final_test=True requires checkpoint_selection_split='validation'.")
        if self.eval_split in self.train_splits:
            raise ValueError("eval_split must not also be used for training.")
        if self.checkpoint_selection_split and self.checkpoint_selection_split in self.train_splits:
            raise ValueError("checkpoint_selection_split must not also be used for training.")
        if self.checkpoint_selection_split == self.eval_split and self.eval_split == FINAL_EVAL_SPLIT:
            raise ValueError("test split cannot be used for checkpoint selection.")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if self.per_device_train_batch_size <= 0:
            raise ValueError("per_device_train_batch_size must be positive.")
        if self.pooling_type not in {"cls", "pooler", "cls_token", "mean", "max"}:
            raise ValueError(f"Unsupported pooling_type: {self.pooling_type}")
        if self.loss_type not in {"cross_entropy", "weighted_cross_entropy", "label_smoothing", "focal"}:
            raise ValueError(f"Unsupported loss_type: {self.loss_type}")
        if self.layerwise_lr_decay is not None and not (0.0 < self.layerwise_lr_decay <= 1.0):
            raise ValueError("layerwise_lr_decay must be in (0, 1].")
        if self.classifier_dropout is not None and not (0.0 <= self.classifier_dropout < 1.0):
            raise ValueError("classifier_dropout must be in [0, 1).")
        if self.length_policy not in {"static", "benchmark_token_profile"}:
            raise ValueError(f"Unsupported length policy: {self.length_policy}")
        if self.length_policy == "static" and (self.max_length is None or self.max_length <= 0):
            raise ValueError("max_length must be positive.")
        if self.length_policy == "benchmark_token_profile" and not self.token_profile_path:
            raise ValueError("benchmark_token_profile requires token_profile_path.")

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Recipe":
        payload = dict(payload)
        payload.setdefault("checkpoint_selection_split", None)
        payload.setdefault("trainable_last_layers", None)
        payload.setdefault("layerwise_lr_decay", None)
        payload.setdefault("classifier_dropout", None)
        lora_payload = payload.get("lora", {})
        execution_payload = payload.get("execution", {})
        return cls(
            **{
                **payload,
                "train_splits": tuple(payload["train_splits"]),
                "lora": LoraConfig(
                    **{**lora_payload, "target_modules": tuple(lora_payload.get("target_modules", ()))}
                ),
                "execution": ExecutionConfig(**execution_payload),
            }
        )


def write_recipe(recipe: Recipe, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(recipe.to_dict(), handle, indent=2, sort_keys=True)
        handle.write("\n")


def read_recipe(path: Path) -> Recipe:
    with path.open("r", encoding="utf-8") as handle:
        return Recipe.from_dict(json.load(handle))
