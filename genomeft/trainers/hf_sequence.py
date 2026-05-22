from __future__ import annotations

import argparse
import json
import re
import sys
from types import MethodType
from pathlib import Path

import pandas as pd

from genomeft.benchmarks.registry import BenchmarkRegistry
from genomeft.core.paths import DEFAULT_BENCHMARK_ROOT
from genomeft.core.recipe import read_recipe
from genomeft.profiling.token_profile import resolve_recipe_max_length


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HF sequence-classification trainer for GenomeFT recipes.")
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--metrics-out", type=Path, required=True)
    parser.add_argument("--benchmark-root", type=Path, default=DEFAULT_BENCHMARK_ROOT)
    return parser.parse_args()


def require_training_imports():
    try:
        import numpy as np
        import torch
        from datasets import Dataset
        from sklearn import metrics as sk_metrics
        from transformers import (
            AutoConfig,
            AutoModelForSequenceClassification,
            AutoTokenizer,
            DataCollatorWithPadding,
            Trainer,
            TrainingArguments,
            set_seed,
        )
        from transformers.modeling_outputs import SequenceClassifierOutput
    except ImportError as exc:
        raise SystemExit(
            "Training dependencies are missing. Install torch, transformers, peft, accelerate, and scikit-learn "
            "in the gft environment before running non-dry-run training."
        ) from exc
    return {
        "np": np,
        "torch": torch,
        "Dataset": Dataset,
        "sk_metrics": sk_metrics,
        "AutoConfig": AutoConfig,
        "AutoModelForSequenceClassification": AutoModelForSequenceClassification,
        "AutoTokenizer": AutoTokenizer,
        "DataCollatorWithPadding": DataCollatorWithPadding,
        "Trainer": Trainer,
        "TrainingArguments": TrainingArguments,
        "SequenceClassifierOutput": SequenceClassifierOutput,
        "set_seed": set_seed,
    }


def maybe_apply_peft(model, recipe):
    if recipe.mode != "lora":
        return model
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError as exc:
        raise SystemExit("LoRA mode requires peft in the gft environment.") from exc
    config = LoraConfig(
        r=recipe.lora.r,
        lora_alpha=recipe.lora.alpha,
        target_modules=list(recipe.lora.target_modules),
        lora_dropout=recipe.lora.dropout,
        bias="none",
        task_type="SEQ_CLS",
        inference_mode=False,
    )
    return get_peft_model(model, config)


def maybe_freeze_for_linear_probe(model, recipe) -> None:
    if recipe.mode != "linear_probe":
        return
    for _, param in model.named_parameters():
        param.requires_grad = False
    for name, param in model.named_parameters():
        lowered = name.lower()
        if "classifier" in lowered or "score" in lowered or "pooler" in lowered:
            param.requires_grad = True


def maybe_freeze_for_last_layers(model, recipe) -> None:
    if recipe.mode != "last_layers":
        return
    trainable_last_layers = recipe.trainable_last_layers or 1
    num_layers = int(getattr(getattr(model, "config", None), "num_hidden_layers", 0) or 0)
    trainable_indices = set(range(max(0, num_layers - trainable_last_layers), num_layers))
    for _, param in model.named_parameters():
        param.requires_grad = False
    for name, param in model.named_parameters():
        lowered = name.lower()
        if "classifier" in lowered or "score" in lowered or "pooler" in lowered:
            param.requires_grad = True
            continue
        for idx in trainable_indices:
            if f".layer.{idx}." in name or f".layers.{idx}." in name:
                param.requires_grad = True
                break


def load_sequence_config(imports, recipe):
    try:
        return imports["AutoConfig"].from_pretrained(
            recipe.model_name_or_path,
            num_labels=recipe.num_labels,
            trust_remote_code=True,
        )
    except OSError as exc:
        if "configuration_bert.py" not in str(exc):
            raise
        from transformers.models.bert.configuration_bert import BertConfig

        return BertConfig.from_pretrained(recipe.model_name_or_path, num_labels=recipe.num_labels)


def load_checkpoint_state_dict(imports, checkpoint_path: str | Path):
    path = Path(checkpoint_path)
    safetensors_path = path / "model.safetensors"
    adapter_safetensors_path = path / "adapter_model.safetensors"
    pytorch_path = path / "pytorch_model.bin"
    if safetensors_path.exists():
        try:
            from safetensors.torch import load_file
        except ImportError as exc:
            raise SystemExit("Loading safetensors checkpoints requires safetensors in the gft environment.") from exc
        return load_file(str(safetensors_path), device="cpu"), safetensors_path.name
    if adapter_safetensors_path.exists():
        try:
            from safetensors.torch import load_file
        except ImportError as exc:
            raise SystemExit("Loading safetensors checkpoints requires safetensors in the gft environment.") from exc
        return load_file(str(adapter_safetensors_path), device="cpu"), adapter_safetensors_path.name
    if pytorch_path.exists():
        return imports["torch"].load(str(pytorch_path), map_location="cpu"), pytorch_path.name
    raise FileNotFoundError(
        f"Checkpoint {path} does not contain model.safetensors, adapter_model.safetensors, or pytorch_model.bin. "
        "Cannot reuse it for final test evaluation."
    )


def load_base_sequence_classifier(imports, recipe):
    config = load_sequence_config(imports, recipe)
    config.num_labels = recipe.num_labels
    setattr(config, "pooling_type", recipe.pooling_type)
    setattr(config, "loss_type", recipe.loss_type)
    try:
        return imports["AutoModelForSequenceClassification"].from_pretrained(
            recipe.model_name_or_path,
            config=config,
            trust_remote_code=True,
        )
    except ValueError as exc:
        if "config_class" not in str(exc):
            raise
        from transformers.models.bert.configuration_bert import BertConfig

        config = BertConfig.from_pretrained(recipe.model_name_or_path, num_labels=recipe.num_labels)
        setattr(config, "pooling_type", recipe.pooling_type)
        setattr(config, "loss_type", recipe.loss_type)
        return imports["AutoModelForSequenceClassification"].from_pretrained(
            recipe.model_name_or_path,
            config=config,
            trust_remote_code=True,
        )


def apply_classifier_dropout(imports, model, recipe):
    if recipe.classifier_dropout is None:
        return None
    torch = imports["torch"]
    dropout_cls = torch.nn.Dropout
    p = float(recipe.classifier_dropout)
    touched: list[str] = []
    top_dropout = getattr(model, "dropout", None)
    if isinstance(top_dropout, dropout_cls):
        top_dropout.p = p
        touched.append("model.dropout")
    for head_name in ("classifier", "score", "classification_head"):
        head = getattr(model, head_name, None)
        if head is None:
            continue
        for module_name, module in head.named_modules():
            if isinstance(module, dropout_cls):
                module.p = p
                touched.append(f"{head_name}.{module_name or '<self>'}")
    info = {"classifier_dropout": p, "modules": touched}
    setattr(model, "_genomeft_classifier_dropout_info", info)
    return info


def sequence_classification_loss(imports, logits, labels, recipe, class_weights=None):
    torch = imports["torch"]
    if recipe.num_labels == 1:
        return torch.nn.functional.mse_loss(logits.squeeze(), labels.squeeze())
    flat_logits = logits.view(-1, recipe.num_labels)
    flat_labels = labels.view(-1).long()
    if recipe.loss_type == "weighted_cross_entropy":
        weight = class_weights.to(logits.device) if class_weights is not None else None
        return torch.nn.functional.cross_entropy(flat_logits, flat_labels, weight=weight)
    if recipe.loss_type == "label_smoothing":
        return torch.nn.functional.cross_entropy(flat_logits, flat_labels, label_smoothing=0.05)
    if recipe.loss_type == "focal":
        ce_loss = torch.nn.functional.cross_entropy(flat_logits, flat_labels, reduction="none")
        pt = torch.exp(-ce_loss)
        return ((1.0 - pt) ** 2.0 * ce_loss).mean()
    return torch.nn.functional.cross_entropy(flat_logits, flat_labels)


def pool_sequence_output(imports, sequence_output, attention_mask, pooling_type: str, fallback_pooled_output=None):
    torch = imports["torch"]
    if pooling_type in {"cls", "pooler"}:
        return fallback_pooled_output if fallback_pooled_output is not None else sequence_output[:, 0]
    if pooling_type == "cls_token":
        return sequence_output[:, 0]
    if attention_mask is None:
        attention_mask = torch.ones(sequence_output.shape[:2], dtype=torch.long, device=sequence_output.device)
    mask = attention_mask.to(sequence_output.device).bool()
    if pooling_type == "mean":
        weights = mask.unsqueeze(-1).to(sequence_output.dtype)
        denom = weights.sum(dim=1).clamp_min(1.0)
        return (sequence_output * weights).sum(dim=1) / denom
    if pooling_type == "max":
        masked = sequence_output.masked_fill(~mask.unsqueeze(-1), torch.finfo(sequence_output.dtype).min)
        return masked.max(dim=1).values
    raise ValueError(f"Unsupported pooling_type: {pooling_type}")


def maybe_apply_pooling_strategy(imports, model, recipe):
    if recipe.pooling_type in {"cls", "pooler"}:
        return model
    if hasattr(model, "esm") and hasattr(model, "classifier"):
        return maybe_apply_esm_pooling_strategy(imports, model, recipe)
    if not hasattr(model, "bert") or not hasattr(model, "classifier"):
        raise RuntimeError(f"pooling_type={recipe.pooling_type!r} requires a BERT-style classifier model")

    def forward_with_pooling(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        head_mask=None,
        inputs_embeds=None,
        labels=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
    ):
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        outputs = self.bert(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        sequence_output, fallback_pooled_output = outputs[0], outputs[1]
        if isinstance(sequence_output, (list, tuple)):
            sequence_output = sequence_output[-1]
        pooled_output = pool_sequence_output(
            imports,
            sequence_output,
            attention_mask,
            recipe.pooling_type,
            fallback_pooled_output=fallback_pooled_output,
        )
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        loss = None
        if labels is not None:
            loss = sequence_classification_loss(imports, logits, labels, recipe)
        if not return_dict:
            output = (logits,)
            return ((loss,) + output) if loss is not None else output
        return imports["SequenceClassifierOutput"](
            loss=loss,
            logits=logits,
            hidden_states=None,
            attentions=None,
        )

    model.forward = MethodType(forward_with_pooling, model)
    return model


def maybe_apply_esm_pooling_strategy(imports, model, recipe):
    torch = imports["torch"]

    def forward_with_esm_pooling(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        head_mask=None,
        inputs_embeds=None,
        labels=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
    ):
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        outputs = self.esm(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        sequence_output = outputs[0]
        pooled_output = pool_sequence_output(imports, sequence_output, attention_mask, recipe.pooling_type)
        classifier = self.classifier
        if hasattr(classifier, "dense") and hasattr(classifier, "out_proj"):
            x = classifier.dropout(pooled_output) if hasattr(classifier, "dropout") else pooled_output
            x = classifier.dense(x)
            x = torch.tanh(x)
            x = classifier.dropout(x) if hasattr(classifier, "dropout") else x
            logits = classifier.out_proj(x)
        else:
            logits = classifier(pooled_output)
        loss = None
        if labels is not None:
            loss = sequence_classification_loss(imports, logits, labels, recipe)
        if not return_dict:
            output = (logits,)
            return ((loss,) + output) if loss is not None else output
        return imports["SequenceClassifierOutput"](
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    model.forward = MethodType(forward_with_esm_pooling, model)
    return model


def load_sequence_classifier(imports, recipe):
    model = maybe_apply_pooling_strategy(imports, load_base_sequence_classifier(imports, recipe), recipe)
    apply_classifier_dropout(imports, model, recipe)
    return model


LAYER_INDEX_RE = re.compile(r"(?:^|\.)(?:encoder\.)?(?:layer|layers)\.(\d+)(?:\.|$)")


def layer_depth_from_parameter_name(name: str, num_layers: int) -> int:
    lowered = name.lower()
    if any(token in lowered for token in ("classifier", "classification_head", "score", "pooler")):
        return num_layers
    match = LAYER_INDEX_RE.search(name)
    if match:
        return min(max(int(match.group(1)), 0), num_layers)
    if any(token in lowered for token in ("embedding", "embeddings", "embed_tokens")):
        return 0
    return num_layers


def attach_layerwise_optimizer(imports, trainer, model, recipe):
    if recipe.layerwise_lr_decay is None or float(recipe.layerwise_lr_decay) >= 1.0:
        return None
    torch = imports["torch"]
    decay = float(recipe.layerwise_lr_decay)
    config = getattr(model, "config", None)
    num_layers = int(
        getattr(config, "num_hidden_layers", 0)
        or getattr(config, "num_layers", 0)
        or getattr(config, "n_layer", 0)
        or 0
    )
    if num_layers <= 0:
        raise RuntimeError("layerwise_lr_decay requires model.config.num_hidden_layers/num_layers.")
    no_decay_tokens = ("bias", "layernorm.weight", "layer_norm.weight", "layernorm.bias", "layer_norm.bias", "norm.weight", "norm.bias")
    groups: dict[tuple[float, float], dict[str, object]] = {}
    trainable_count = 0
    min_lr = float(recipe.learning_rate)
    max_lr = 0.0
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        trainable_count += int(param.numel())
        depth = layer_depth_from_parameter_name(name, num_layers)
        lr = float(recipe.learning_rate) * (decay ** max(0, num_layers - depth))
        lowered = name.lower()
        weight_decay = 0.0 if any(token in lowered for token in no_decay_tokens) else float(recipe.weight_decay)
        key = (round(lr, 12), weight_decay)
        if key not in groups:
            groups[key] = {"params": [], "lr": lr, "weight_decay": weight_decay}
        groups[key]["params"].append(param)  # type: ignore[index, union-attr]
        min_lr = min(min_lr, lr)
        max_lr = max(max_lr, lr)
    if not groups:
        raise RuntimeError("layerwise_lr_decay found no trainable parameters.")
    args = trainer.args
    trainer.optimizer = torch.optim.AdamW(
        list(groups.values()),
        lr=float(recipe.learning_rate),
        betas=(float(getattr(args, "adam_beta1", 0.9)), float(getattr(args, "adam_beta2", 0.999))),
        eps=float(getattr(args, "adam_epsilon", 1e-8)),
    )
    info = {
        "layerwise_lr_decay": decay,
        "num_layers": num_layers,
        "param_groups": len(groups),
        "base_lr": float(recipe.learning_rate),
        "min_lr": min_lr,
        "max_lr": max_lr,
        "trainable_parameters": trainable_count,
    }
    setattr(model, "_genomeft_layerwise_optimizer_info", info)
    return info


def class_weights_from_frame(imports, frame: pd.DataFrame, label_column: str, num_labels: int):
    torch = imports["torch"]
    counts = {int(label): int(count) for label, count in frame[label_column].value_counts().to_dict().items()}
    total = float(sum(int(counts.get(label, 0)) for label in range(num_labels)))
    if total <= 0:
        return None
    weights = []
    for label in range(num_labels):
        count = float(counts.get(label, 0))
        weights.append(0.0 if count <= 0 else total / (num_labels * count))
    return torch.tensor(weights, dtype=torch.float32)


def trainer_class_for_loss(imports, recipe, class_weights):
    if recipe.loss_type == "cross_entropy":
        return imports["Trainer"]

    class GenomeFTTrainer(imports["Trainer"]):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.get("labels")
            if labels is None:
                return super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)
            model_inputs = dict(inputs)
            model_inputs.pop("labels", None)
            outputs = model(**model_inputs)
            if isinstance(outputs, dict):
                logits = outputs["logits"]
            else:
                logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
            loss = sequence_classification_loss(imports, logits, labels, recipe, class_weights=class_weights)
            return (loss, outputs) if return_outputs else loss

    return GenomeFTTrainer


def load_init_checkpoint_into_model(imports, model, recipe):
    if not recipe.execution.init_checkpoint_path:
        return None
    # HF Trainer checkpoints for remote-code models such as DNABERT2 are not
    # complete model repositories: they usually contain config + weights, but
    # not remote-code files such as bert_layers.py. The model/wrapper has
    # already been built from the original model directory, so load weights
    # directly into that object.
    state_dict, weight_file = load_checkpoint_state_dict(imports, recipe.execution.init_checkpoint_path)
    load_result = model.load_state_dict(state_dict, strict=False)
    missing = list(getattr(load_result, "missing_keys", []))
    unexpected = list(getattr(load_result, "unexpected_keys", []))
    info = {
        "init_checkpoint_path": str(recipe.execution.init_checkpoint_path),
        "weight_file": weight_file,
        "missing_keys": missing[:50],
        "unexpected_keys": unexpected[:50],
        "missing_key_count": len(missing),
        "unexpected_key_count": len(unexpected),
        "load_strategy": "base_remote_code_plus_checkpoint_state_dict",
    }
    setattr(model, "_genomeft_checkpoint_load_info", info)
    critical_missing = [
        key for key in missing if "classifier" in key.lower() or key.lower().endswith("score.weight") or key.lower().endswith("score.bias")
    ]
    if critical_missing:
        raise RuntimeError(
            "Checkpoint load missed classification-head weights: "
            f"{critical_missing}. Refusing final test evaluation with an incomplete checkpoint."
        )
    return info


def disable_incompatible_flash_attention() -> None:
    for module in list(sys.modules.values()):
        if hasattr(module, "flash_attn_qkvpacked_func"):
            setattr(module, "flash_attn_qkvpacked_func", None)


def load_indices(path: str | None) -> list[int] | None:
    if not path:
        return None
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, dict):
        return [int(idx) for idx in payload.get("indices", [])]
    return [int(idx) for idx in payload]


def load_split(task, split: str, max_samples: int | None, indices_path: str | None = None) -> pd.DataFrame:
    frame = pd.read_csv(task.require_split(split))
    indices = load_indices(indices_path)
    if indices is not None:
        frame = frame.iloc[indices].copy()
    if max_samples is not None and len(frame) > max_samples:
        frame = frame.head(max_samples).copy()
    return frame


def reverse_complement(sequence: str) -> str:
    table = str.maketrans("ACGTNacgtn", "TGCANtgcan")
    return sequence.translate(table)[::-1]


def main() -> None:
    args = parse_args()
    recipe = read_recipe(args.recipe)
    recipe.validate(final_test=recipe.eval_split == "test")
    imports = require_training_imports()
    imports["set_seed"](recipe.seed)

    registry = BenchmarkRegistry(args.benchmark_root)
    task = registry.get(recipe.benchmark_id)
    max_length = resolve_recipe_max_length(recipe)

    train_frames = [
        load_split(
            task,
            split,
            recipe.execution.max_train_samples,
            recipe.execution.train_subset_indices_path if split == "train" else None,
        )
        for split in recipe.train_splits
    ]
    train_frame = pd.concat(train_frames, ignore_index=True)
    if recipe.reverse_complement_augmentation:
        augmented = train_frame.copy()
        augmented[task.sequence_column] = augmented[task.sequence_column].map(reverse_complement)
        train_frame = pd.concat([train_frame, augmented], ignore_index=True)
    checkpoint_split = recipe.checkpoint_selection_split or recipe.eval_split
    eval_frame = load_split(
        task,
        checkpoint_split,
        recipe.execution.max_eval_samples,
        recipe.execution.eval_subset_indices_path if checkpoint_split == recipe.eval_split else None,
    )
    final_eval_frame = None
    if recipe.eval_split != checkpoint_split:
        final_eval_frame = load_split(task, recipe.eval_split, recipe.execution.max_eval_samples)

    tokenizer = imports["AutoTokenizer"].from_pretrained(
        recipe.model_name_or_path,
        model_max_length=max_length,
        padding_side="right",
        trust_remote_code=True,
    )
    model = load_sequence_classifier(imports, recipe)
    disable_incompatible_flash_attention()
    model = maybe_apply_peft(model, recipe)
    checkpoint_load_info = load_init_checkpoint_into_model(imports, model, recipe)
    maybe_freeze_for_linear_probe(model, recipe)
    maybe_freeze_for_last_layers(model, recipe)

    sequence_column = task.sequence_column
    label_column = task.label_column

    def tokenize(batch):
        tokenized = tokenizer(
            batch[sequence_column],
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        tokenized["labels"] = batch[label_column]
        return tokenized

    train_dataset = imports["Dataset"].from_pandas(
        train_frame[[sequence_column, label_column]], preserve_index=False
    ).map(tokenize, batched=True, remove_columns=[sequence_column, label_column])
    eval_dataset = imports["Dataset"].from_pandas(
        eval_frame[[sequence_column, label_column]], preserve_index=False
    ).map(tokenize, batched=True, remove_columns=[sequence_column, label_column])
    final_eval_dataset = None
    if final_eval_frame is not None:
        final_eval_dataset = imports["Dataset"].from_pandas(
            final_eval_frame[[sequence_column, label_column]], preserve_index=False
        ).map(tokenize, batched=True, remove_columns=[sequence_column, label_column])

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        if isinstance(logits, tuple):
            logits = logits[0]
        predictions = imports["np"].argmax(logits, axis=-1)
        return {
            "accuracy": imports["sk_metrics"].accuracy_score(labels, predictions),
            "f1": imports["sk_metrics"].f1_score(labels, predictions, average="macro", zero_division=0),
            "matthews_correlation": imports["sk_metrics"].matthews_corrcoef(labels, predictions),
            "precision": imports["sk_metrics"].precision_score(labels, predictions, average="macro", zero_division=0),
            "recall": imports["sk_metrics"].recall_score(labels, predictions, average="macro", zero_division=0),
        }

    training_args_cls = imports["TrainingArguments"]
    field_names = set(getattr(training_args_cls, "__dataclass_fields__", {}).keys())
    eval_key = "eval_strategy" if "eval_strategy" in field_names else "evaluation_strategy"
    save_best = bool(recipe.execution.save_best_checkpoint)
    save_steps = recipe.execution.save_steps or recipe.execution.eval_steps
    training_kwargs = {
        "output_dir": str(args.output_dir / "checkpoints"),
        "overwrite_output_dir": True,
        "per_device_train_batch_size": recipe.per_device_train_batch_size,
        "per_device_eval_batch_size": recipe.per_device_eval_batch_size,
        "gradient_accumulation_steps": recipe.gradient_accumulation_steps,
        "learning_rate": recipe.learning_rate,
        "weight_decay": recipe.weight_decay,
        "warmup_ratio": recipe.warmup_ratio,
        "max_steps": recipe.execution.max_steps,
        "optim": recipe.execution.optimizer,
        "max_grad_norm": recipe.execution.max_grad_norm,
        "logging_steps": recipe.execution.logging_steps,
        "save_strategy": "steps" if save_best else "no",
        "save_steps": save_steps,
        "save_total_limit": 1,
        "lr_scheduler_type": recipe.scheduler,
        eval_key: "steps",
        "eval_steps": recipe.execution.eval_steps,
        "load_best_model_at_end": save_best,
        "metric_for_best_model": recipe.execution.metric_for_best_model,
        "greater_is_better": recipe.execution.greater_is_better,
        "report_to": [],
        "seed": recipe.seed,
        "fp16": recipe.execution.fp16,
        "bf16": recipe.execution.bf16,
        "remove_unused_columns": False,
    }
    if "data_seed" in field_names:
        training_kwargs["data_seed"] = recipe.seed
    if recipe.execution.num_train_epochs is not None:
        training_kwargs["num_train_epochs"] = recipe.execution.num_train_epochs
    if recipe.execution.warmup_steps is not None:
        training_kwargs["warmup_steps"] = recipe.execution.warmup_steps
    class_weights = class_weights_from_frame(imports, train_frame, label_column, recipe.num_labels)
    trainer_cls = trainer_class_for_loss(imports, recipe, class_weights)
    training_args = training_args_cls(**training_kwargs)
    imports["set_seed"](training_args.seed)
    trainer = trainer_cls(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=imports["DataCollatorWithPadding"](tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )
    layerwise_optimizer_info = attach_layerwise_optimizer(imports, trainer, model, recipe)
    if not recipe.execution.evaluate_only:
        trainer.train()
    metrics = trainer.evaluate(eval_dataset=eval_dataset, metric_key_prefix="eval")
    if final_eval_dataset is not None:
        test_metrics = trainer.evaluate(eval_dataset=final_eval_dataset, metric_key_prefix="test")
        metrics.update(test_metrics)
    log_history_path = args.output_dir / "log_history.json"
    state_path = args.output_dir / "trainer_state.json"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with log_history_path.open("w", encoding="utf-8") as handle:
        json.dump(trainer.state.log_history, handle, indent=2, sort_keys=True)
        handle.write("\n")
    if hasattr(trainer.state, "save_to_json"):
        trainer.state.save_to_json(str(state_path))
    else:
        with state_path.open("w", encoding="utf-8") as handle:
            json.dump(vars(trainer.state), handle, indent=2, sort_keys=True, default=str)
            handle.write("\n")
    metrics["log_history_path"] = str(log_history_path)
    metrics["trainer_state_path"] = str(state_path)
    metrics["best_model_checkpoint"] = trainer.state.best_model_checkpoint
    metrics["checkpoint_selection_split"] = checkpoint_split
    metrics["final_eval_split"] = recipe.eval_split
    metrics["layerwise_lr_decay"] = recipe.layerwise_lr_decay
    metrics["classifier_dropout"] = recipe.classifier_dropout
    classifier_dropout_info = getattr(model, "_genomeft_classifier_dropout_info", None)
    if classifier_dropout_info is not None:
        metrics["classifier_dropout_info"] = classifier_dropout_info
    if layerwise_optimizer_info is not None:
        metrics["layerwise_optimizer_info"] = layerwise_optimizer_info
    if checkpoint_load_info is not None:
        metrics["checkpoint_load_info"] = checkpoint_load_info
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    with args.metrics_out.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
