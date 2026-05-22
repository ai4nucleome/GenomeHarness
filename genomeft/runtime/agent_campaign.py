from __future__ import annotations

import hashlib
import html
import json
import math
import os
import csv
import random
import shlex
import shutil
import sqlite3
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from genomeft.benchmarks.registry import BenchmarkRegistry
from genomeft.core.paths import DEFAULT_BENCHMARK_ROOT, DEFAULT_CONDA_PYTHON, DEFAULT_MODEL_ROOT, DEFAULT_RUNS_DIR, PROJECT_ROOT
from genomeft.core.recipe import ExecutionConfig, LoraConfig, Recipe, write_recipe
from genomeft.executors.schedule import GPUAutodetectError, query_gpu_inventory
from genomeft.executors.local import finish_trial_process, run_trial, start_trial_process
from genomeft.profiling.token_profile import default_profile_path
from genomeft.reports.evolution_tree import write_evolution_tree


ACTIONABLE_PHASES = {"PROPOSE", "REPAIR", "FREEZE", "DONE", "FAILED"}
RUNNING_PHASES = {
    "RUNNING",
    "DRAINING",
    "FREEZE",
    "CONFIRMATION",
    "FINAL",
    "REPORTING",
}
TERMINAL_PHASES = {"DONE", "FAILED"}
MAX_EFFECTIVE_TRAIN_EPOCHS = 5.0
ALLOWED_PATCH_FIELDS = {
    "learning_rate",
    "weight_decay",
    "scheduler",
    "warmup_ratio",
    "warmup_steps",
    "epochs",
    "max_steps",
    "per_device_train_batch_size",
    "per_device_eval_batch_size",
    "gradient_accumulation_steps",
    "bf16",
    "mode",
    "lora_r",
    "lora_alpha",
    "lora_dropout",
    "layerwise_lr_decay",
    "classifier_dropout",
}
FORBIDDEN_TOP_LEVEL = {"enter_confirmation", "stop_search", "change_budget", "change_patience", "use_test"}
PROPOSAL_REQUIRED_FIELDS = {
    "parent_id",
    "action_family",
    "proposal_name",
    "axis",
    "changed_axes",
    "edit",
    "recipe_patch",
    "rationale",
    "evidence_refs",
    "expected_effect",
    "risk",
    "suggested_min_fidelity",
}
PROPOSAL_OPTIONAL_HIERARCHY_FIELDS = {
    "granularity",
    "family_key",
    "edit_radius",
    "changed_fields",
    "axis",
    "changed_axes",
    "edit",
}
PROPOSAL_ALLOWED_FIELDS = set(PROPOSAL_REQUIRED_FIELDS) | PROPOSAL_OPTIONAL_HIERARCHY_FIELDS
PROPOSAL_PAYLOAD_FIELDS = {
    "event_id",
    "decision_version",
    "branch_decision",
    "proposals",
    "no_valid_proposal_reason",
}
BRANCH_DECISION_CHOICES = {
    "continue_current_branch",
    "refine_current_branch",
    "switch_to_better_branch",
    "park_current_branch",
    "request_action_family_change",
    "freeze_best_recipe",
    "freeze_root",
}
REPAIR_REQUIRED_FIELDS = {"event_id", "decision_version", "repair_level", "action", "rationale"}
REPAIR_PAYLOAD_FIELDS = set(REPAIR_REQUIRED_FIELDS) | {"details", "notes", "metadata"}
SEARCH_FIDELITIES = ("level1", "level2", "level3")
SEARCH_READY_STATUSES = {
    "root_reference_requested",
    "proposal_accepted",
    "level1_promoted",
    "level3_requested",
}
SEARCH_IN_FLIGHT_STATUSES = {
    "root_reference_requested",
    "proposal_accepted",
    "level1_running",
    "level1_evaluated",
    "level1_promoted",
    "level2_running",
    "level2_evaluated",
    "level3_requested",
    "level3_running",
}
CHEAP_FINALIST_STATUSES = {"level2_promoted", "level3_evaluated"}
LOCAL_FINE_TUNE_FAMILIES = {
    "lr_local_refine",
    "training_length_refine",
    "warmup_refine",
    "weight_decay_refine",
    "scheduler_refine",
    "regularization_or_aug",
}
MACRO_ACTION_FAMILIES = {
    "lora_branch",
    "optimizer_precision_repair",
}
MESO_ACTION_FAMILIES = {
    "scheduler_refine",
    "batch_refine",
    "regularization_or_aug",
    "layerwise_lr_decay_strategy",
    "classifier_dropout_strategy",
}
MICRO_ACTION_FAMILIES = {
    "lr_local_refine",
    "training_length_refine",
    "warmup_refine",
    "weight_decay_refine",
}
COARSE_AXIS_ALLOWED_ACTION_FAMILIES = {
    "lora_branch",
    "scheduler_refine",
    "batch_refine",
    "regularization_or_aug",
    "layerwise_lr_decay_strategy",
    "classifier_dropout_strategy",
    "lr_local_refine",
    "training_length_refine",
    "warmup_refine",
    "weight_decay_refine",
    "optimizer_precision_repair",
}
ROOT_BOOTSTRAP_ALLOWED_ACTION_FAMILIES: set[str] = set()
ROOT_BOOTSTRAP_REQUIRED_MODE = "lora"
COARSE_AXIS_FIELDS = {
    "mode",
    "scheduler",
    "per_device_train_batch_size",
    "gradient_accumulation_steps",
    "bf16",
    "lora_r",
    "lora_alpha",
    "lora_dropout",
    "learning_rate",
    "weight_decay",
    "warmup_steps",
    "warmup_ratio",
    "epochs",
    "max_steps",
    "layerwise_lr_decay",
    "classifier_dropout",
}
DISABLED_SEARCH_PATCH_FIELDS = {"reverse_complement_augmentation", "pooling_type", "loss_type"}
DISABLED_ADAPTATION_MODES = {"linear_probe", "last_layers", "frozen_head"}
DISABLED_ACTION_FAMILIES = {"last_layers_repair"}
SEARCH_AXES = {
    "lr",
    "batch",
    "scheduler",
    "precision",
    "warmup",
    "training_length",
    "weight_decay",
    "lora",
    "optimizer",
    "layerwise_lr_decay",
    "classifier_dropout",
}
COARSE_AXIS_ALLOWED_AXES = SEARCH_AXES
SEARCH_GRANULARITIES = {"macro", "meso", "micro"}
EDIT_RADII = {"large", "medium", "small"}
DEFAULT_LEVEL_TRAIN_FRACTIONS = {"level1": 0.10, "level2": 0.30, "level3": 1.0}
DEFAULT_CONTROL_CONFIG = {
    "search_mode": "full_l3_async",
    "search_active_wall_time_cap": "1h",
    "search_max_trials": 200,
    "search_max_parallel_trials": 4,
    "max_search_gpus": 4,
    "target_active_search_slots": 4,
    "proposal_request_timeout_seconds": 120,
    "freeze_request_timeout_seconds": 300,
    "mcts_ucb_c": 0.05,
    "mcts_reservation_beta": 1.0,
    "progressive_widening_k": 2.0,
    "progressive_widening_alpha": 0.5,
    "max_bootstrap_focus_retries": 2,
    "cleanup_checkpoints_after_report": True,
    "min_delta": 0.001,
    "patience": 3,
    "level1_train_data_fraction": DEFAULT_LEVEL_TRAIN_FRACTIONS["level1"],
    "level2_train_data_fraction": DEFAULT_LEVEL_TRAIN_FRACTIONS["level2"],
    "level3_train_data_fraction": DEFAULT_LEVEL_TRAIN_FRACTIONS["level3"],
    "level1_promotion_fraction": 0.5,
    "level1_max_promotions_per_batch": 3,
    "level2_promotion_fraction": 0.5,
    "level2_max_promotions_per_batch": 1,
    "late_level3_density_window": 10,
    "late_level3_min_count": 3,
    "agent_early_check_interval_seconds": 60,
    "agent_late_check_interval_seconds": 180,
    "min_free_gpu_memory_mb": 24000,
    "reserve_gpu_memory_mb": 4000,
    "allow_high_utilization": False,
    "max_gpu_utilization_percent": 10,
    "min_completed_axes_before_first_promotion": 4,
    "broad_axis_gate_deadline_grace_seconds": 300,
    "max_concurrent_final_trials": 4,
    "stable_confirmation_max_recipe_candidates": 3,
    "confirmation_collapse_check_interval_seconds": 30,
    "token_budget_mode": "concise",
}


def collect_config_overrides(config: dict[str, Any]) -> list[dict[str, Any]]:
    overrides = []
    for key, default in DEFAULT_CONTROL_CONFIG.items():
        actual = config.get(key, default)
        if str(actual) != str(default):
            overrides.append({"setting": key, "default": default, "actual": actual, "source": "user_override"})
    return overrides


def infer_proposal_granularity(action_family: str, patch: dict[str, Any]) -> str:
    changed = set(patch)
    if action_family in MACRO_ACTION_FAMILIES or "mode" in changed:
        return "macro"
    if action_family in MESO_ACTION_FAMILIES or {
        "scheduler",
        "lora_r",
        "lora_alpha",
        "layerwise_lr_decay",
        "classifier_dropout",
    } & changed:
        return "meso"
    if action_family in MICRO_ACTION_FAMILIES:
        return "micro"
    return "meso"


def infer_changed_axes(action_family: str, patch: dict[str, Any]) -> list[str]:
    axes: set[str] = set()
    changed = set(patch)
    mode = str(patch.get("mode", "")).strip().lower()
    if action_family == "lora_branch" or mode == "lora" or {"lora_r", "lora_alpha", "lora_dropout"} & changed:
        axes.add("lora")
    if "learning_rate" in changed:
        axes.add("lr")
    if "weight_decay" in changed:
        axes.add("weight_decay")
    if "scheduler" in changed:
        axes.add("scheduler")
    if {"epochs", "max_steps"} & changed:
        axes.add("training_length")
    if {"per_device_train_batch_size", "gradient_accumulation_steps"} & changed:
        axes.add("batch")
    if {"warmup_steps", "warmup_ratio"} & changed:
        axes.add("warmup")
    if "bf16" in changed:
        axes.add("precision")
    if "layerwise_lr_decay" in changed:
        axes.add("layerwise_lr_decay")
    if "classifier_dropout" in changed:
        axes.add("classifier_dropout")
    return sorted(axes)


def edit_radius_for_granularity(granularity: str) -> str:
    return {"macro": "large", "meso": "medium", "micro": "small"}.get(granularity, "medium")


def infer_family_key(parent_effective_patch: dict[str, Any], proposal: dict[str, Any]) -> str:
    patch = proposal.get("recipe_patch") if isinstance(proposal.get("recipe_patch"), dict) else {}
    effective = {**parent_effective_patch, **patch}
    mode = str(effective.get("mode", "full"))
    scheduler = str(effective.get("scheduler", effective.get("lr_scheduler", "cosine")))
    action_family = str(proposal.get("action_family", "unknown"))
    if mode == "lora":
        rank = effective.get("lora_r", "r?")
        return f"lora/r{rank}/{action_family}"
    if action_family == "layerwise_lr_decay_strategy":
        decay = effective.get("layerwise_lr_decay", "decay?")
        return f"{mode}/layerwise_decay_{decay}/{action_family}"
    if action_family == "classifier_dropout_strategy":
        dropout = effective.get("classifier_dropout", "dropout?")
        return f"{mode}/head_dropout_{dropout}/{action_family}"
    if mode == "last_layers":
        layers = effective.get("trainable_last_layers", "k?")
        return f"last_layers/k{layers}/{action_family}"
    return f"{mode}/{scheduler}/{action_family}"


def normalize_proposal_hierarchy(db: "AgentCampaignDB", proposal: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(proposal)
    patch = normalized.get("recipe_patch") if isinstance(normalized.get("recipe_patch"), dict) else {}
    parent_id = str(normalized.get("parent_id", ""))
    parent_effective = db.effective_patch_for_node(parent_id) if parent_id and db.node_exists(parent_id) else {}
    action_family = str(normalized.get("action_family", ""))
    declared_granularity = str(normalized.get("granularity") or "").lower()
    granularity = infer_proposal_granularity(action_family, patch)
    if declared_granularity and declared_granularity != granularity:
        normalized["declared_granularity"] = declared_granularity
    normalized["granularity"] = granularity
    normalized["edit_radius"] = str(normalized.get("edit_radius") or edit_radius_for_granularity(granularity)).lower()
    normalized["changed_fields"] = sorted(str(key) for key in patch)
    inferred_axes = infer_changed_axes(action_family, patch)
    declared_axes = normalized.get("changed_axes")
    if declared_axes and sorted(str(item) for item in declared_axes) != inferred_axes:
        normalized["declared_changed_axes"] = declared_axes
    normalized["changed_axes"] = inferred_axes
    normalized["axis"] = str(normalized.get("axis") or (inferred_axes[0] if len(inferred_axes) == 1 else "multi_axis"))
    normalized["family_key"] = str(normalized.get("family_key") or infer_family_key(parent_effective, normalized))
    return normalized


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def stable_hash(payload: Any) -> str:
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(data).hexdigest()[:16]


def load_text_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Campaign config not found: {path}")
    raw = path.read_text(encoding="utf-8")
    parsed: Any = None
    if path.suffix.lower() == ".json":
        parsed = json.loads(raw)
    else:
        try:
            import yaml  # type: ignore
        except ImportError as exc:
            raise RuntimeError("YAML campaign configs require PyYAML in the active environment") from exc
        try:
            parsed = yaml.safe_load(raw)
        except Exception as exc:
            raise ValueError(f"Failed to parse campaign config {path}: {exc}") from exc
        if parsed is None:
            parsed = {}
    if not isinstance(parsed, dict):
        raise ValueError(f"Campaign config must parse to an object: {path}")
    return {"raw": raw, "parsed": parsed, "path": str(path), "hash": stable_hash(raw)}


def resolve_campaign_paths(value: str | Path) -> tuple[Path, Path]:
    path = Path(value).expanduser().resolve()
    if path.suffix.lower() in {".yaml", ".yml", ".json"}:
        return path.parent, path
    return path, path / "config.yaml"


def is_pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def safe_session_name(campaign_dir: Path) -> str:
    digest = stable_hash(str(campaign_dir))
    return f"genharness_{campaign_dir.name}_{digest}"[:80].replace(".", "_")


def safe_slug(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in value.replace("/", "_"))


def resolve_model_path(model: str | Path | None) -> str:
    value = str(model or (DEFAULT_MODEL_ROOT / "DNABERT-2-117M"))
    candidate = Path(value).expanduser()
    if candidate.exists():
        return str(candidate.resolve())
    rooted = DEFAULT_MODEL_ROOT / value
    if rooted.exists():
        return str(rooted.resolve())
    return value


def config_bool(config: dict[str, Any], key: str, default: bool = False) -> bool:
    value = config.get(key, default)
    if isinstance(value, str):
        return value.lower() in {"1", "true", "yes", "on"}
    return bool(value)


def config_int(config: dict[str, Any], key: str, default: int) -> int:
    try:
        return int(config.get(key, default))
    except Exception:
        return default


def config_float(config: dict[str, Any], key: str, default: float) -> float:
    try:
        return float(config.get(key, default))
    except Exception:
        return default


def parse_duration_seconds(value: Any, default_seconds: float) -> float:
    if value is None:
        return default_seconds
    if isinstance(value, (int, float)):
        return float(value)
    raw = str(value).strip().lower()
    if not raw:
        return default_seconds
    units = {
        "s": 1.0,
        "sec": 1.0,
        "secs": 1.0,
        "second": 1.0,
        "seconds": 1.0,
        "m": 60.0,
        "min": 60.0,
        "mins": 60.0,
        "minute": 60.0,
        "minutes": 60.0,
        "h": 3600.0,
        "hr": 3600.0,
        "hrs": 3600.0,
        "hour": 3600.0,
        "hours": 3600.0,
    }
    for suffix, multiplier in units.items():
        if raw.endswith(suffix):
            try:
                return float(raw[: -len(suffix)].strip()) * multiplier
            except Exception:
                return default_seconds
    try:
        return float(raw)
    except Exception:
        return default_seconds


def parse_utc_timestamp(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except Exception:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def parse_gpu_policy(config: dict[str, Any], db: "AgentCampaignDB | None" = None) -> list[str]:
    raw = config.get("gpus", "auto")
    if raw == "auto":
        policy = resource_allocation_policy(config, db=db)
        eligible = [str(gpu) for gpu in policy.get("eligible_order", []) if str(gpu).strip()]
        if eligible:
            return eligible
        reason = policy.get("reason") or f"no GPU has at least {policy.get('min_free_memory_mb', 24000)} MB free memory"
        raise GPUAutodetectError(
            f"{reason}; GenomeFT auto GPU policy is process-aware, lease-aware, and free-memory-thresholded"
        )
    if isinstance(raw, str):
        return [item.strip() for item in raw.split(",") if item.strip()]
    if isinstance(raw, (list, tuple)):
        return [str(item).strip() for item in raw if str(item).strip()]
    return []


def current_gpu_snapshot(gpu_ids: list[str] | None = None) -> list[dict[str, Any]]:
    wanted = {str(gpu) for gpu in gpu_ids} if gpu_ids else None
    try:
        inventory = query_gpu_inventory()
    except Exception:
        return []
    if wanted is None:
        return inventory
    return [gpu for gpu in inventory if str(gpu.get("index")) in wanted]


def active_lease_counts(db: "AgentCampaignDB | None") -> dict[str, int]:
    if db is None:
        return {}
    rows = db.conn.execute("SELECT gpu_ids FROM resources WHERE status='active'").fetchall()
    counts: dict[str, int] = {}
    for row in rows:
        for gpu_id in str(row["gpu_ids"] or "").split(","):
            gpu_id = gpu_id.strip()
            if gpu_id:
                counts[gpu_id] = counts.get(gpu_id, 0) + 1
    return counts


def resource_allocation_policy(config: dict[str, Any], db: "AgentCampaignDB | None" = None) -> dict[str, Any]:
    min_free_mb = int(os.environ.get("GENOMEFT_MIN_FREE_GPU_MEMORY_MB", str(config_int(config, "min_free_gpu_memory_mb", 24000))))
    reserve_mb = config_int(config, "reserve_gpu_memory_mb", 4000)
    allow_high_utilization = config_bool(config, "allow_high_utilization", bool(DEFAULT_CONTROL_CONFIG["allow_high_utilization"]))
    max_utilization = config_int(config, "max_gpu_utilization_percent", int(DEFAULT_CONTROL_CONFIG["max_gpu_utilization_percent"]))
    max_search_gpus = config_int(config, "max_search_gpus", int(DEFAULT_CONTROL_CONFIG["max_search_gpus"]))
    requested = config.get("gpus", "auto")
    lease_counts = active_lease_counts(db)
    try:
        inventory = query_gpu_inventory()
    except Exception as exc:
        return {
            "gpu_selection": "process_lease_memory",
            "allow_high_utilization": allow_high_utilization,
            "max_gpu_utilization_percent": max_utilization,
            "max_search_gpus": max_search_gpus,
            "min_free_memory_mb": min_free_mb,
            "reserve_memory_mb": reserve_mb,
            "requested_gpus": requested,
            "available": False,
            "reason": str(exc),
            "all_gpus": [],
            "eligible_gpus": [],
            "eligible_order": [],
        }
    if requested == "auto":
        allowed = {str(gpu["index"]) for gpu in inventory}
    elif isinstance(requested, str):
        allowed = {item.strip() for item in requested.split(",") if item.strip()}
    elif isinstance(requested, (list, tuple)):
        allowed = {str(item).strip() for item in requested if str(item).strip()}
    else:
        allowed = set()
    eligible = []
    for gpu in inventory:
        gpu_id = str(gpu["index"])
        if gpu_id not in allowed or int(gpu["memory_free_mb"]) < min_free_mb:
            continue
        utilization = int(gpu.get("utilization_gpu_percent", 0) or 0)
        compute_processes = int(gpu.get("compute_process_count", 0) or 0)
        own_compute_processes = int(gpu.get("own_compute_process_count", 0) or 0)
        if compute_processes == 0 and utilization <= max_utilization:
            tier = 1
            tier_name = "idle_enough_memory"
        elif utilization <= max_utilization:
            tier = 3
            tier_name = "low_utilization_enough_memory"
        elif allow_high_utilization:
            tier = 4
            tier_name = "high_utilization_allowed_memory_fallback"
        else:
            tier = 4
            tier_name = "memory_fallback_enough_memory"
        eligible.append(
            {
                **gpu,
                "allocation_tier": tier,
                "allocation_tier_name": tier_name,
                "active_harness_lease_count": int(lease_counts.get(gpu_id, 0)),
                "eligible_reason": (
                    f"free_memory_mb >= {min_free_mb}; dynamic tiered selection prefers idle GPUs, "
                    "then safe/low-util GPUs, then memory fallback; never kills other users' processes"
                ),
            }
        )
    eligible.sort(
        key=lambda gpu: (
            int(gpu.get("allocation_tier", 4)),
            int(gpu.get("active_harness_lease_count", 0)),
            int(gpu.get("own_compute_process_count", 0)),
            int(gpu.get("compute_process_count", 0)),
            -int(gpu["memory_free_mb"]),
            int(gpu["index"]),
        )
    )
    return {
        "gpu_selection": "tiered_process_lease_memory",
        "allow_high_utilization": allow_high_utilization,
        "max_gpu_utilization_percent": max_utilization,
        "max_search_gpus": max_search_gpus,
        "min_free_memory_mb": min_free_mb,
        "reserve_memory_mb": reserve_mb,
        "max_trials_per_gpu": 1,
        "sort_by": [
            "allocation_tier_asc",
            "active_harness_lease_count_asc",
            "own_compute_process_count_asc",
            "compute_process_count_asc",
            "free_memory_desc",
            "index_asc",
        ],
        "requested_gpus": requested,
        "available": True,
        "all_gpus": inventory,
        "eligible_gpus": eligible,
        "eligible_order": [str(gpu["index"]) for gpu in eligible[:max_search_gpus]],
        "eligible_order_before_cap": [str(gpu["index"]) for gpu in eligible],
        "note": (
            f"Default v15 policy uses at most {max_search_gpus} GPUs. It prefers idle cards but can use "
            "memory-sufficient busy cards as lower-priority launch targets without killing external processes."
        ),
    }


def select_trial_gpus(config: dict[str, Any], db: "AgentCampaignDB | None" = None) -> list[str]:
    gpus = parse_gpu_policy(config, db=db)
    return gpus[:1] if gpus else []


def gpu_assignments(
    config: dict[str, Any],
    ready_count: int,
    *,
    db: "AgentCampaignDB | None" = None,
    limit_key: str = "search_max_parallel_trials",
    fallback_limit_key: str = "max_parallel_trials",
) -> list[list[str]]:
    if ready_count <= 0:
        return []
    raw_gpus = parse_gpu_policy(config, db=db)
    gpus: list[str] = []
    seen_gpus: set[str] = set()
    for gpu in raw_gpus:
        gpu = str(gpu)
        if gpu not in seen_gpus:
            seen_gpus.add(gpu)
            gpus.append(gpu)
    if db is not None and gpus:
        lease_counts = active_lease_counts(db)
        unused_gpus = [gpu for gpu in gpus if int(lease_counts.get(gpu, 0)) == 0]
        if unused_gpus:
            gpus = unused_gpus
        elif lease_counts:
            return []
    max_search_gpus = config_int(config, "max_search_gpus", int(DEFAULT_CONTROL_CONFIG["max_search_gpus"]))
    default_parallel = min(len(gpus), max_search_gpus) if gpus else 1
    raw_limit = config.get(limit_key, config.get(fallback_limit_key, "auto"))
    if isinstance(raw_limit, str) and raw_limit.strip().lower() in {"", "auto", "all"}:
        limit = default_parallel
    else:
        try:
            limit = int(raw_limit)
        except Exception:
            limit = default_parallel
    limit = min(limit, default_parallel, max_search_gpus, ready_count)
    if limit <= 0:
        return []
    if not gpus:
        return [[] for _ in range(limit)]
    return [[gpu] for gpu in gpus[:limit]]


def search_trial_gpu_assignments(config: dict[str, Any], ready_count: int, db: "AgentCampaignDB | None" = None) -> list[list[str]]:
    return gpu_assignments(config, ready_count, db=db, limit_key="search_max_parallel_trials")


def final_trial_gpu_assignments(config: dict[str, Any], ready_count: int, db: "AgentCampaignDB | None" = None) -> list[list[str]]:
    return gpu_assignments(
        config,
        ready_count,
        db=db,
        limit_key="max_concurrent_final_trials",
        fallback_limit_key="search_max_parallel_trials",
    )


@dataclass
class SearchTrialHandle:
    node_id: str
    fidelity: str
    trial_id: str
    lease_id: str
    proc: subprocess.Popen[str] | None
    record: Any
    started: float


@dataclass
class ManagedTrialSpec:
    node_id: str
    trial_id: str
    trial_dir: Path
    recipe_path: Path
    recipe: Recipe
    fidelity: str
    seed: int
    protocol: str
    metadata: dict[str, Any]
    lease_payload: dict[str, Any]
    env_overrides: dict[str, str] | None = None


@dataclass(frozen=True)
class CampaignPaths:
    campaign_dir: Path
    config_path: Path

    @property
    def db_path(self) -> Path:
        return self.campaign_dir / "state.sqlite"


class AgentCampaignDB:
    def __init__(self, campaign_dir: Path) -> None:
        self.campaign_dir = Path(campaign_dir)
        self.campaign_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.campaign_dir / "state.sqlite"
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self.init_schema()

    def close(self) -> None:
        self.conn.close()

    def init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS campaign_state (
              key TEXT PRIMARY KEY,
              value_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS pending_event (
              event_id TEXT PRIMARY KEY,
              event_type TEXT NOT NULL,
              status TEXT NOT NULL,
              packet_path TEXT,
              decision_version INTEGER NOT NULL,
              created_at TEXT NOT NULL,
              resolved_at TEXT
            );
            CREATE UNIQUE INDEX IF NOT EXISTS idx_one_pending_event
            ON pending_event(status)
            WHERE status='pending';
            CREATE TABLE IF NOT EXISTS proposal_requests (
              request_id TEXT PRIMARY KEY,
              slot_id INTEGER NOT NULL,
              request_type TEXT NOT NULL,
              status TEXT NOT NULL,
              bootstrap_group_id TEXT,
              selected_parent_id TEXT,
              selected_path_json TEXT,
              uct_trace_json TEXT,
              accepted_node_id TEXT,
              idle_slot_created_at TEXT,
              payload_json TEXT NOT NULL,
              rejection_reasons TEXT,
              timeout_seconds REAL,
              created_at TEXT NOT NULL,
              resolved_at TEXT
            );
            CREATE TABLE IF NOT EXISTS search_slots (
              slot_id INTEGER PRIMARY KEY,
              status TEXT NOT NULL,
              current_request_id TEXT,
              current_trial_id TEXT,
              updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS nodes (
              node_id TEXT PRIMARY KEY,
              parent_id TEXT,
              recipe_hash TEXT,
              status TEXT NOT NULL,
              best_level3_mcc REAL,
              payload_json TEXT NOT NULL,
              created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS freeze_decisions (
              decision_id TEXT PRIMARY KEY,
              request_id TEXT,
              selected_node_id TEXT,
              default_node_id TEXT,
              is_override INTEGER NOT NULL DEFAULT 0,
              override_reason TEXT,
              freeze_timeout_default_used INTEGER NOT NULL DEFAULT 0,
              created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS recipes (
              recipe_hash TEXT PRIMARY KEY,
              node_id TEXT NOT NULL,
              payload_json TEXT NOT NULL,
              created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS trials (
              trial_id TEXT PRIMARY KEY,
              node_id TEXT,
              fidelity TEXT,
              seed INTEGER,
              protocol TEXT,
              status TEXT NOT NULL,
              started_at TEXT,
              finished_at TEXT,
              runtime_seconds REAL,
              checkpoint_path TEXT,
              payload_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS metrics (
              metric_id TEXT PRIMARY KEY,
              trial_id TEXT,
              split TEXT,
              metric_name TEXT,
              metric_value REAL,
              created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS proposals (
              proposal_id TEXT PRIMARY KEY,
              event_id TEXT,
              node_id TEXT,
              parent_id TEXT,
              recipe_hash TEXT,
              status TEXT NOT NULL,
              reject_reasons TEXT,
              payload_json TEXT NOT NULL,
              created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS repairs (
              repair_id TEXT PRIMARY KEY,
              event_id TEXT,
              status TEXT NOT NULL,
              payload_json TEXT NOT NULL,
              created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS resources (
              lease_id TEXT PRIMARY KEY,
              trial_id TEXT,
              gpu_ids TEXT,
              status TEXT NOT NULL,
              payload_json TEXT NOT NULL,
              created_at TEXT NOT NULL,
              released_at TEXT
            );
            CREATE TABLE IF NOT EXISTS artifacts (
              artifact_id TEXT PRIMARY KEY,
              kind TEXT NOT NULL,
              path TEXT NOT NULL,
              payload_json TEXT NOT NULL,
              created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS events_history (
              history_id TEXT PRIMARY KEY,
              event_type TEXT NOT NULL,
              message TEXT,
              payload_json TEXT NOT NULL,
              created_at TEXT NOT NULL
            );
            """
        )
        self.conn.commit()
        self._migrate_v15_schema()
        self.set_default("phase", "INIT")
        self.set_default("decision_version", 0)
        self.set_default("current_search_phase", "breadth")
        self.set_default("invalid_proposal_count", 0)

    def _ensure_column(self, table: str, column: str, definition: str) -> None:
        rows = self.conn.execute(f"PRAGMA table_info({table})").fetchall()
        if column not in {str(row["name"]) for row in rows}:
            self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    def _migrate_v15_schema(self) -> None:
        for column, definition in {
            "proposal_name": "TEXT",
            "primary_focus": "TEXT",
            "val_mcc": "REAL",
            "mcts_n": "INTEGER NOT NULL DEFAULT 0",
            "mcts_w": "REAL NOT NULL DEFAULT 0.0",
            "mcts_q": "REAL NOT NULL DEFAULT 0.0",
            "pending_subtree_count": "INTEGER NOT NULL DEFAULT 0",
            "running_subtree_count": "INTEGER NOT NULL DEFAULT 0",
            "launched_at": "TEXT",
            "completed_at": "TEXT",
        }.items():
            self._ensure_column("nodes", column, definition)
        self.conn.commit()

    def set_default(self, key: str, value: Any) -> None:
        self.conn.execute(
            "INSERT OR IGNORE INTO campaign_state (key, value_json) VALUES (?, ?)",
            (key, json.dumps(value, sort_keys=True, default=str)),
        )
        self.conn.commit()

    def get(self, key: str, default: Any = None) -> Any:
        row = self.conn.execute("SELECT value_json FROM campaign_state WHERE key=?", (key,)).fetchone()
        if row is None:
            return default
        return json.loads(row["value_json"])

    def set(self, key: str, value: Any) -> None:
        self.conn.execute(
            """
            INSERT INTO campaign_state (key, value_json) VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json
            """,
            (key, json.dumps(value, sort_keys=True, default=str)),
        )
        self.conn.commit()

    def phase(self) -> str:
        return str(self.get("phase", "INIT"))

    def set_phase(self, phase: str) -> None:
        self.set("phase", phase)
        self.add_history("phase", f"phase -> {phase}", {"phase": phase})

    def heartbeat(self) -> None:
        self.set("runner_heartbeat_at", utc_now())

    def pending(self) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM pending_event WHERE status='pending' ORDER BY created_at DESC LIMIT 1"
        ).fetchone()
        return dict(row) if row else None

    def next_event_id(self) -> str:
        row = self.conn.execute("SELECT COUNT(*) AS n FROM pending_event").fetchone()
        return f"evt_{int(row['n']) + 1:04d}"

    def next_node_id(self) -> str:
        row = self.conn.execute("SELECT COUNT(*) AS n FROM nodes").fetchone()
        return f"n_{int(row['n']):04d}"

    def begin_event(self, event_type: str, packet_path: Path | None) -> dict[str, Any]:
        current = self.pending()
        if current:
            return current
        decision_version = int(self.get("decision_version", 0)) + 1
        event_id = self.next_event_id()
        self.set("decision_version", decision_version)
        self.conn.execute(
            """
            INSERT INTO pending_event
            (event_id, event_type, status, packet_path, decision_version, created_at)
            VALUES (?, ?, 'pending', ?, ?, ?)
            """,
            (event_id, event_type, str(packet_path) if packet_path else None, decision_version, utc_now()),
        )
        self.conn.commit()
        self.set_phase(event_type)
        self.add_history(event_type, f"pending {event_type}", {"event_id": event_id, "packet_path": str(packet_path)})
        return {
            "event_id": event_id,
            "event_type": event_type,
            "status": "pending",
            "packet_path": str(packet_path) if packet_path else None,
            "decision_version": decision_version,
        }

    def update_event_packet(self, event_id: str, packet_path: Path) -> None:
        self.conn.execute("UPDATE pending_event SET packet_path=? WHERE event_id=?", (str(packet_path), event_id))
        self.conn.commit()

    def resolve_event(self, event_id: str) -> None:
        self.conn.execute(
            "UPDATE pending_event SET status='resolved', resolved_at=? WHERE event_id=? AND status='pending'",
            (utc_now(), event_id),
        )
        self.conn.commit()

    def add_history(self, event_type: str, message: str, payload: dict[str, Any] | None = None) -> None:
        history_id = f"hist_{stable_hash([event_type, message, utc_now(), payload or {}])}"
        self.conn.execute(
            """
            INSERT OR REPLACE INTO events_history
            (history_id, event_type, message, payload_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (history_id, event_type, message, json.dumps(payload or {}, sort_keys=True, default=str), utc_now()),
        )
        self.conn.commit()

    def effective_patch_for_node(self, node_id: str, seen: set[str] | None = None) -> dict[str, Any]:
        seen = seen or set()
        if node_id in seen:
            return {}
        seen.add(node_id)
        row = self.get_node(node_id)
        if row is None:
            return {}
        payload = json.loads(row["payload_json"])
        parent_id = payload.get("parent_id")
        inherited = self.effective_patch_for_node(str(parent_id), seen) if parent_id else {}
        if payload.get("operator") == "root":
            root_recipe = payload.get("recipe") or {}
            root_patch = {key: root_recipe[key] for key in ALLOWED_PATCH_FIELDS if key in root_recipe}
            if "lr_scheduler" in root_recipe and "scheduler" not in root_patch:
                root_patch["scheduler"] = root_recipe["lr_scheduler"]
            inherited.update(root_patch)
        patch = payload.get("recipe_patch") or {}
        if isinstance(patch, dict):
            inherited.update(patch)
        return inherited

    def compose_effective_patch(self, parent_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        effective = self.effective_patch_for_node(parent_id)
        effective.update(patch)
        return effective

    def ensure_root_node(self) -> None:
        row = self.conn.execute("SELECT node_id FROM nodes WHERE node_id='n_0000'").fetchone()
        if row:
            return
        config = self.get("config", {}) or {}
        per_device_train_batch = config_int(config, "per_device_train_batch_size", 32)
        grad_accum = config_int(config, "gradient_accumulation_steps", 1)
        payload = {
            "node_id": "n_0000",
            "parent_id": None,
            "operator": "root",
            "lineage_key": "root/default_baseline",
            "recipe": {
                "mode": "full",
                "epochs": 3,
                "learning_rate": 1e-4,
                "effective_batch_size": per_device_train_batch * grad_accum,
                "per_device_train_batch_size": per_device_train_batch,
                "gradient_accumulation_steps": grad_accum,
                "eval_steps": 200,
                "save_steps": 200,
                "warmup_steps": 50,
                "optimizer": "adamw_torch",
                "lr_scheduler": "cosine",
                "weight_decay": 0.01,
                "pooling_type": "mean",
                "loss_type": "cross_entropy",
                "seed": 42,
            },
        }
        recipe_hash = stable_hash(payload["recipe"])
        now = utc_now()
        self.conn.execute(
            """
            INSERT INTO nodes
            (node_id, parent_id, recipe_hash, status, payload_json, created_at)
            VALUES ('n_0000', NULL, ?, 'root', ?, ?)
            """,
            (recipe_hash, json.dumps(payload, sort_keys=True, default=str), now),
        )
        self.conn.execute(
            """
            INSERT OR IGNORE INTO recipes
            (recipe_hash, node_id, payload_json, created_at)
            VALUES (?, 'n_0000', ?, ?)
            """,
            (recipe_hash, json.dumps(payload["recipe"], sort_keys=True, default=str), now),
        )
        self.conn.commit()

    def node_exists(self, node_id: str) -> bool:
        row = self.conn.execute("SELECT node_id FROM nodes WHERE node_id=?", (node_id,)).fetchone()
        return row is not None

    def recipe_hash_exists(self, recipe_hash: str) -> bool:
        row = self.conn.execute("SELECT recipe_hash FROM recipes WHERE recipe_hash=?", (recipe_hash,)).fetchone()
        return row is not None

    def insert_accepted_proposal(self, event_id: str, proposal: dict[str, Any], recipe_hash: str) -> str:
        node_id = self.next_node_id()
        proposal = normalize_proposal_hierarchy(self, proposal)
        recipe_patch_delta = dict(proposal.get("recipe_patch") or {})
        effective_patch = self.compose_effective_patch(proposal["parent_id"], recipe_patch_delta)
        payload = {
            **proposal,
            "node_id": node_id,
            "recipe_hash": recipe_hash,
            "recipe_patch": effective_patch,
            "recipe_patch_delta": recipe_patch_delta,
        }
        now = utc_now()
        self.conn.execute(
            """
            INSERT INTO nodes
            (node_id, parent_id, recipe_hash, status, payload_json, created_at)
            VALUES (?, ?, ?, 'proposal_accepted', ?, ?)
            """,
            (node_id, proposal["parent_id"], recipe_hash, json.dumps(payload, sort_keys=True, default=str), now),
        )
        self.conn.execute(
            """
            INSERT INTO recipes
            (recipe_hash, node_id, payload_json, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (recipe_hash, node_id, json.dumps(effective_patch, sort_keys=True, default=str), now),
        )
        proposal_id = f"prop_{stable_hash([event_id, node_id, proposal])}"
        self.conn.execute(
            """
            INSERT INTO proposals
            (proposal_id, event_id, node_id, parent_id, recipe_hash, status, reject_reasons, payload_json, created_at)
            VALUES (?, ?, ?, ?, ?, 'accepted', '', ?, ?)
            """,
            (
                proposal_id,
                event_id,
                node_id,
                proposal["parent_id"],
                recipe_hash,
                json.dumps(payload, sort_keys=True, default=str),
                now,
            ),
        )
        self.conn.commit()
        return node_id

    def insert_rejected_proposal(self, event_id: str, proposal: dict[str, Any], reasons: list[str]) -> None:
        proposal_id = f"prop_rej_{stable_hash([event_id, proposal, reasons])}"
        self.conn.execute(
            """
            INSERT OR REPLACE INTO proposals
            (proposal_id, event_id, status, reject_reasons, payload_json, created_at)
            VALUES (?, ?, 'rejected', ?, ?, ?)
            """,
            (
                proposal_id,
                event_id,
                "; ".join(reasons),
                json.dumps(proposal, sort_keys=True, default=str),
                utc_now(),
            ),
        )
        self.conn.commit()

    def proposal_nodes_waiting_for_trial(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT * FROM nodes
            WHERE status='proposal_accepted'
            ORDER BY created_at
            """
        ).fetchall()
        return [dict(row) for row in rows]

    def nodes_with_status(self, *statuses: str) -> list[dict[str, Any]]:
        if not statuses:
            return []
        placeholders = ",".join("?" for _ in statuses)
        rows = self.conn.execute(
            f"""
            SELECT * FROM nodes
            WHERE status IN ({placeholders})
            ORDER BY created_at
            """,
            tuple(statuses),
        ).fetchall()
        return [dict(row) for row in rows]

    def count_nodes_with_status(self, *statuses: str) -> int:
        if not statuses:
            return 0
        placeholders = ",".join("?" for _ in statuses)
        row = self.conn.execute(
            f"SELECT COUNT(*) AS n FROM nodes WHERE status IN ({placeholders})",
            tuple(statuses),
        ).fetchone()
        return int(row["n"])

    def get_node(self, node_id: str) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM nodes WHERE node_id=?", (node_id,)).fetchone()
        return dict(row) if row else None

    def first_non_root_node(self) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM nodes WHERE node_id != 'n_0000' ORDER BY created_at LIMIT 1"
        ).fetchone()
        return dict(row) if row else None

    def update_node_status(self, node_id: str, status: str, *, best_level3_mcc: float | None = None) -> None:
        if best_level3_mcc is None:
            self.conn.execute("UPDATE nodes SET status=? WHERE node_id=?", (status, node_id))
        else:
            self.conn.execute(
                "UPDATE nodes SET status=?, best_level3_mcc=? WHERE node_id=?",
                (status, best_level3_mcc, node_id),
            )
        self.conn.commit()

    def insert_trial_record(
        self,
        *,
        node_id: str,
        trial_id: str,
        record: dict[str, Any],
        fidelity: str = "level3",
        seed: int = 42,
        protocol: str = "search_train_val",
    ) -> None:
        metrics = record.get("metrics") or {}
        runtime = metrics.get("runtime_seconds")
        checkpoint_path = None
        trial_dir = record.get("trial_dir")
        if trial_dir:
            candidate = Path(trial_dir) / "checkpoints"
            if candidate.exists():
                checkpoint_path = str(candidate)
        self.conn.execute(
            """
            INSERT OR REPLACE INTO trials
            (trial_id, node_id, fidelity, seed, protocol, status, started_at, finished_at,
             runtime_seconds, checkpoint_path, payload_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                trial_id,
                node_id,
                fidelity,
                seed,
                protocol,
                record.get("status", "unknown"),
                record.get("started_at_utc"),
                record.get("finished_at_utc"),
                runtime,
                checkpoint_path,
                json.dumps(record, sort_keys=True, default=str),
            ),
        )
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                metric_id = f"metric_{stable_hash([trial_id, key, value])}"
                self.conn.execute(
                    """
                    INSERT OR REPLACE INTO metrics
                    (metric_id, trial_id, split, metric_name, metric_value, created_at)
                    VALUES (?, ?, 'validation', ?, ?, ?)
                    """,
                    (metric_id, trial_id, key, float(value), utc_now()),
                )
        self.conn.commit()

    def create_resource_lease(self, *, trial_id: str, gpu_ids: list[str], payload: dict[str, Any]) -> str:
        lease_id = f"lease_{stable_hash([trial_id, gpu_ids, utc_now()])}"
        enriched_payload = {
            **payload,
            "gpu_selection": "process_lease_memory",
            "allow_high_utilization": bool(payload.get("allow_high_utilization", DEFAULT_CONTROL_CONFIG["allow_high_utilization"])),
            "max_gpu_utilization_percent": int(
                payload.get("max_gpu_utilization_percent", DEFAULT_CONTROL_CONFIG["max_gpu_utilization_percent"])
            ),
            "max_search_gpus": int(payload.get("max_search_gpus", DEFAULT_CONTROL_CONFIG["max_search_gpus"])),
            "gpu_snapshot_at_launch": current_gpu_snapshot(gpu_ids),
        }
        self.conn.execute(
            """
            INSERT INTO resources
            (lease_id, trial_id, gpu_ids, status, payload_json, created_at)
            VALUES (?, ?, ?, 'active', ?, ?)
            """,
            (
                lease_id,
                trial_id,
                ",".join(gpu_ids),
                json.dumps(enriched_payload, sort_keys=True, default=str),
                utc_now(),
            ),
        )
        self.conn.commit()
        return lease_id

    def release_resource_lease(self, lease_id: str) -> None:
        self.conn.execute(
            "UPDATE resources SET status='released', released_at=? WHERE lease_id=?",
            (utc_now(), lease_id),
        )
        self.conn.commit()

    def release_trial_resources(self, trial_id: str) -> None:
        self.conn.execute(
            "UPDATE resources SET status='released', released_at=? WHERE trial_id=? AND status!='released'",
            (utc_now(), trial_id),
        )
        self.conn.commit()

    def best_level3(self) -> tuple[str | None, float | None]:
        row = self.conn.execute(
            """
            SELECT node_id, best_level3_mcc
            FROM nodes
            WHERE best_level3_mcc IS NOT NULL
            ORDER BY best_level3_mcc DESC
            LIMIT 1
            """
        ).fetchone()
        if not row:
            return None, None
        return str(row["node_id"]), float(row["best_level3_mcc"])

    def status(self) -> dict[str, Any]:
        pending = self.pending()
        runner_pid = self.get("runner_pid")
        pending_requests = self.conn.execute(
            """
            SELECT request_id, slot_id, request_type, status, selected_parent_id, created_at, resolved_at
            FROM proposal_requests
            WHERE status IN ('pending', 'accepted_waiting_gpu')
            ORDER BY slot_id, created_at
            """
        ).fetchall()
        slots = self.conn.execute(
            "SELECT slot_id, status, current_request_id, current_trial_id, updated_at FROM search_slots ORDER BY slot_id"
        ).fetchall()
        rows = {
            "nodes": self.conn.execute("SELECT COUNT(*) AS n FROM nodes").fetchone()["n"],
            "trials": self.conn.execute("SELECT COUNT(*) AS n FROM trials").fetchone()["n"],
            "proposals": self.conn.execute("SELECT COUNT(*) AS n FROM proposals").fetchone()["n"],
            "proposal_requests": self.conn.execute("SELECT COUNT(*) AS n FROM proposal_requests").fetchone()["n"],
            "repairs": self.conn.execute("SELECT COUNT(*) AS n FROM repairs").fetchone()["n"],
            "resources": self.conn.execute("SELECT COUNT(*) AS n FROM resources").fetchone()["n"],
            "artifacts": self.conn.execute("SELECT COUNT(*) AS n FROM artifacts").fetchone()["n"],
        }
        runner_alive = is_pid_alive(int(runner_pid)) if runner_pid else False
        phase_for_command = self.phase()
        if any(str(row["request_type"]) == "FREEZE" and str(row["status"]) == "pending" for row in pending_requests):
            phase_for_command = "FREEZE"
        elif any(str(row["request_type"]) == "PROPOSE" and str(row["status"]) == "pending" for row in pending_requests):
            phase_for_command = "PROPOSE"
        return {
            "campaign_dir": str(self.campaign_dir),
            "state_db": str(self.db_path),
            "phase": self.phase(),
            "current_search_phase": self.get("current_search_phase"),
            "search_mode": (self.get("config", {}) or {}).get("search_mode", DEFAULT_CONTROL_CONFIG["search_mode"]),
            "decision_version": self.get("decision_version", 0),
            "pending_event": pending,
            "pending_requests": [dict(row) for row in pending_requests],
            "search_slots": [dict(row) for row in slots],
            "runner": {
                "pid": runner_pid,
                "alive": runner_alive,
                "backend": self.get("runner_backend"),
                "heartbeat_at": self.get("runner_heartbeat_at"),
                "session": self.get("runner_session"),
            },
            "agent_monitoring": agent_monitoring_status(self),
            "best_node_id": self.get("best_node_id"),
            "frozen_node_id": self.get("frozen_node_id"),
            "counts": rows,
            "next_command": next_command_for_phase(self.campaign_dir, phase_for_command, pending, runner_pid, runner_alive),
        }


def next_command_for_phase(
    campaign_dir: Path,
    phase: str,
    pending: dict[str, Any] | None,
    runner_pid: int | str | None = None,
    runner_alive: bool | None = None,
) -> str:
    if phase == "PROPOSE":
        return f"read pending PROPOSE packet(s), then genharness submit-proposals --campaign {campaign_dir} --proposal <proposal.json>"
    if phase == "FREEZE":
        return f"read pending FREEZE packet, then genharness submit-proposals --campaign {campaign_dir} --proposal <freeze.json>"
    if phase == "REPAIR":
        return f"read pending REPAIR packet, then genharness submit-repair --campaign {campaign_dir} --repair <repair.json>"
    if phase == "NEED_DECISION" and pending:
        return f"read {pending.get('packet_path')} then genharness submit-proposals --campaign {campaign_dir} --proposal <proposal.json>"
    if phase == "NEED_REPAIR" and pending:
        return f"read {pending.get('packet_path')} then genharness submit-repair --campaign {campaign_dir} --repair <repair.json>"
    if phase in RUNNING_PHASES:
        if runner_alive is False:
            if runner_pid:
                return f"genharness recover --campaign {campaign_dir} then genharness start --campaign {campaign_dir}"
            return f"genharness start --campaign {campaign_dir}"
        return f"genharness advance --campaign {campaign_dir} --wait"
    if phase == "DONE":
        return f"genharness report --campaign {campaign_dir}"
    if phase == "FAILED":
        return f"inspect status and repair records under {campaign_dir}"
    return f"genharness start --campaign {campaign_dir / 'config.yaml'}"


def level_eval_steps(config: dict[str, Any], fidelity: str, max_steps: int) -> int:
    configured = config_int(config, "eval_steps", 200)
    if max_steps > 0:
        return max(1, min(configured, max_steps))
    return max(1, configured)


def level_train_fraction(fidelity: str, config: dict[str, Any] | None = None) -> float:
    default = DEFAULT_LEVEL_TRAIN_FRACTIONS.get(fidelity, DEFAULT_LEVEL_TRAIN_FRACTIONS["level3"])
    if not config:
        return default
    key = f"{fidelity}_train_data_fraction"
    return max(0.0, min(1.0, config_float(config, key, default)))


def level_train_fraction_label(fidelity: str, config: dict[str, Any] | None = None) -> str:
    return f"{level_train_fraction(fidelity, config) * 100:g}%"


def max_steps_for_effective_epochs(
    *,
    train_rows_selected: int,
    per_device_train_batch_size: int,
    gradient_accumulation_steps: int,
    max_epochs: float = MAX_EFFECTIVE_TRAIN_EPOCHS,
) -> int:
    effective_batch = max(1, int(per_device_train_batch_size) * int(gradient_accumulation_steps))
    rows = max(1, int(train_rows_selected))
    steps_per_epoch = max(1, (rows + effective_batch - 1) // effective_batch)
    return max(1, int(steps_per_epoch * max_epochs))


def count_csv_data_rows(path: Path) -> int:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        next(reader, None)
        return sum(1 for _ in reader)


def nested_stratified_indices(*, task: Any, fraction: float, seed: int) -> tuple[list[int], dict[str, Any]]:
    split_path = task.require_split("train")
    by_label: dict[str, list[int]] = {}
    with split_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if task.label_column not in (reader.fieldnames or []):
            raise ValueError(f"Label column {task.label_column!r} not found in {split_path}")
        for idx, row in enumerate(reader):
            label = str(row[task.label_column])
            by_label.setdefault(label, []).append(idx)
    total_rows = sum(len(indices) for indices in by_label.values())
    if total_rows <= 0:
        raise ValueError(f"Training split is empty for {task.benchmark_id}")
    selected: list[int] = []
    label_counts: dict[str, dict[str, int]] = {}
    for label, indices in sorted(by_label.items(), key=lambda item: item[0]):
        ordered = list(indices)
        seed_value = int(stable_hash([task.benchmark_id, "nested_stratified_train_subset", seed, label]), 16)
        random.Random(seed_value).shuffle(ordered)
        if fraction >= 1.0:
            selected_for_label = ordered
        else:
            k = max(1, int(len(ordered) * fraction)) if ordered else 0
            selected_for_label = ordered[:k]
        selected.extend(selected_for_label)
        label_counts[label] = {"total": len(indices), "selected": len(selected_for_label)}
    selected = sorted(set(selected))
    return selected, {
        "label_counts": label_counts,
        "total_rows": total_rows,
        "selected_rows": len(selected),
        "subset_strategy": "deterministic_stratified_nested_by_label",
        "nesting_rule": "same per-label deterministic order; smaller fractions are prefixes of larger fractions",
    }


def write_train_subset_indices(
    *,
    task: Any,
    fidelity: str,
    seed: int,
    trial_dir: Path,
    config: dict[str, Any] | None = None,
) -> tuple[str | None, dict[str, Any]]:
    fraction = level_train_fraction(fidelity, config)
    selected, subset_info = nested_stratified_indices(task=task, fraction=fraction, seed=seed)
    total_rows = int(subset_info["total_rows"])
    if fraction >= 1.0:
        return None, {
            "train_data_fraction": fraction,
            "train_rows_total": total_rows,
            "train_rows_selected": total_rows,
            "subset_strategy": subset_info["subset_strategy"],
        }
    path = trial_dir / f"{fidelity}_train_subset_indices.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "genomeft-train-subset-v2",
        "benchmark_id": task.benchmark_id,
        "split": "train",
        "fidelity": fidelity,
        "train_data_fraction": fraction,
        "seed": seed,
        "total_rows": total_rows,
        "selected_rows": len(selected),
        "indices": selected,
        "label_counts": subset_info["label_counts"],
        "subset_strategy": subset_info["subset_strategy"],
        "nesting_rule": subset_info["nesting_rule"],
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return str(path), {
        "train_data_fraction": fraction,
        "train_rows_total": total_rows,
        "train_rows_selected": len(selected),
        "train_subset_indices_path": str(path),
        "subset_strategy": subset_info["subset_strategy"],
    }


def recent_search_fidelity_counts(db: AgentCampaignDB, window: int | None = None) -> dict[str, int]:
    config = db.get("config", {}) or {}
    limit = window if window is not None else config_int(config, "late_level3_density_window", 10)
    rows = db.conn.execute(
        """
        SELECT fidelity
        FROM trials
        WHERE protocol='search_train_val' AND status IN ('completed', 'dry_run')
        ORDER BY trial_id DESC
        LIMIT ?
        """,
        (max(1, int(limit)),),
    ).fetchall()
    counts = {name: 0 for name in SEARCH_FIDELITIES}
    for row in rows:
        fidelity = str(row["fidelity"])
        if fidelity in counts:
            counts[fidelity] += 1
    counts["total"] = len(rows)
    return counts


def proposal_payload_summary(node_row: dict[str, Any] | None) -> dict[str, Any] | None:
    if node_row is None:
        return None
    payload = json.loads(node_row["payload_json"])
    recipe_patch = payload.get("recipe_patch") or payload.get("recipe") or {}
    if isinstance(recipe_patch, dict):
        compact_patch = {key: recipe_patch[key] for key in sorted(recipe_patch) if key in ALLOWED_PATCH_FIELDS}
    else:
        compact_patch = {}
    return {
        "node_id": node_row["node_id"],
        "parent_id": payload.get("parent_id"),
        "status": node_row["status"],
        "action_family": payload.get("action_family") or payload.get("operator"),
        "proposal_name": payload.get("proposal_name") or payload.get("lineage_key"),
        "family_key": payload.get("family_key"),
        "granularity": payload.get("granularity"),
        "edit_radius": payload.get("edit_radius"),
        "changed_fields": payload.get("changed_fields"),
        "recipe_patch": compact_patch,
        "best_level3_mcc": node_row.get("best_level3_mcc"),
    }


def trial_row_summary(db: AgentCampaignDB, row: sqlite3.Row) -> dict[str, Any]:
    payload = json.loads(row["payload_json"])
    node = db.get_node(str(row["node_id"])) if row["node_id"] else None
    node_summary = proposal_payload_summary(node) or {}
    return {
        "trial_id": row["trial_id"],
        "node_id": row["node_id"],
        "fidelity": row["fidelity"],
        "status": row["status"],
        "score": score_from_record(payload),
        "started_at": row["started_at"],
        "finished_at": row["finished_at"],
        "action_family": node_summary.get("action_family"),
        "proposal_name": node_summary.get("proposal_name"),
        "family_key": node_summary.get("family_key"),
        "granularity": node_summary.get("granularity"),
        "edit_radius": node_summary.get("edit_radius"),
        "parent_id": node_summary.get("parent_id"),
        "recipe_patch": node_summary.get("recipe_patch"),
    }


def scored_trial_summaries(
    db: AgentCampaignDB,
    *,
    fidelities: set[str] | None = None,
    node_id: str | None = None,
    limit: int = 8,
) -> list[dict[str, Any]]:
    clauses = ["protocol='search_train_val'", "status IN ('completed', 'dry_run')"]
    params: list[Any] = []
    if fidelities:
        placeholders = ",".join("?" for _ in fidelities)
        clauses.append(f"fidelity IN ({placeholders})")
        params.extend(sorted(fidelities))
    if node_id:
        clauses.append("node_id=?")
        params.append(node_id)
    rows = db.conn.execute(
        f"""
        SELECT *
        FROM trials
        WHERE {' AND '.join(clauses)}
        ORDER BY finished_at DESC, started_at DESC, trial_id DESC
        """,
        tuple(params),
    ).fetchall()
    summaries = [trial_row_summary(db, row) for row in rows]
    scored = [summary for summary in summaries if summary.get("score") is not None]
    scored.sort(key=lambda item: float(item["score"]), reverse=True)
    return scored[:limit]


def current_parent_trial_summary(db: AgentCampaignDB, parent_id: str) -> list[dict[str, Any]]:
    rows = db.conn.execute(
        """
        SELECT *
        FROM trials
        WHERE node_id=?
        ORDER BY started_at DESC, trial_id DESC
        LIMIT 10
        """,
        (parent_id,),
    ).fetchall()
    return [trial_row_summary(db, row) for row in rows]


def sibling_branch_summary(db: AgentCampaignDB, parent_id: str, limit: int = 8) -> list[dict[str, Any]]:
    parent = db.get_node(parent_id)
    if parent is None:
        return []
    payload = json.loads(parent["payload_json"])
    sibling_parent_id = payload.get("parent_id")
    if sibling_parent_id is None:
        rows = db.conn.execute(
            "SELECT * FROM nodes WHERE parent_id IS NULL OR parent_id='n_0000' ORDER BY created_at LIMIT ?",
            (limit,),
        ).fetchall()
    else:
        rows = db.conn.execute(
            "SELECT * FROM nodes WHERE parent_id=? ORDER BY created_at LIMIT ?",
            (sibling_parent_id, limit),
        ).fetchall()
    return [proposal_payload_summary(dict(row)) or {} for row in rows]


def recent_action_family_outcomes(db: AgentCampaignDB, limit: int = 12) -> list[dict[str, Any]]:
    rows = db.conn.execute(
        """
        SELECT *
        FROM trials
        WHERE protocol='search_train_val'
          AND status IN ('completed', 'dry_run', 'failed')
        ORDER BY finished_at DESC, started_at DESC, trial_id DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
    grouped: dict[str, dict[str, Any]] = {}
    for row in rows:
        summary = trial_row_summary(db, row)
        family = str(summary.get("action_family") or "unknown")
        entry = grouped.setdefault(
            family,
            {"action_family": family, "completed": 0, "failed": 0, "best_score": None, "trials": []},
        )
        if row["status"] in {"completed", "dry_run"}:
            entry["completed"] += 1
        else:
            entry["failed"] += 1
        score = summary.get("score")
        if isinstance(score, (int, float)):
            entry["best_score"] = score if entry["best_score"] is None else max(float(entry["best_score"]), float(score))
        entry["trials"].append(summary["trial_id"])
    return sorted(
        grouped.values(),
        key=lambda item: (item["best_score"] is None, -float(item["best_score"] or 0.0)),
    )


def search_family_summary(db: AgentCampaignDB, limit: int = 12) -> list[dict[str, Any]]:
    rows = db.conn.execute(
        """
        SELECT *
        FROM trials
        WHERE protocol='search_train_val'
          AND status IN ('completed', 'dry_run', 'failed')
        ORDER BY finished_at DESC, started_at DESC, trial_id DESC
        LIMIT ?
        """,
        (max(limit * 4, limit),),
    ).fetchall()
    grouped: dict[str, dict[str, Any]] = {}
    for row in rows:
        summary = trial_row_summary(db, row)
        family = str(summary.get("family_key") or summary.get("action_family") or "unknown")
        granularity = str(summary.get("granularity") or "unknown")
        entry = grouped.setdefault(
            family,
            {
                "family_key": family,
                "granularities": {},
                "completed": 0,
                "failed": 0,
                "best_by_fidelity": {},
                "trials": [],
            },
        )
        entry["granularities"][granularity] = entry["granularities"].get(granularity, 0) + 1
        if row["status"] in {"completed", "dry_run"}:
            entry["completed"] += 1
        else:
            entry["failed"] += 1
        score = summary.get("score")
        fidelity = str(summary.get("fidelity"))
        if isinstance(score, (int, float)):
            current = entry["best_by_fidelity"].get(fidelity)
            entry["best_by_fidelity"][fidelity] = score if current is None else max(float(current), float(score))
        entry["trials"].append(summary["trial_id"])
    return sorted(
        grouped.values(),
        key=lambda item: (
            item["best_by_fidelity"].get("level3") is None,
            -float(item["best_by_fidelity"].get("level3") or item["best_by_fidelity"].get("level2") or item["best_by_fidelity"].get("level1") or 0.0),
        ),
    )[:limit]


def recommended_parent_pool(db: AgentCampaignDB, limit: int = 6) -> list[dict[str, Any]]:
    pool: list[dict[str, Any]] = []
    seen: set[str] = set()
    for summary in scored_trial_summaries(db, fidelities={"level2"}, limit=limit):
        node_id = str(summary["node_id"])
        if node_id not in seen:
            pool.append({**summary, "recommendation": "cheap_level2_candidate"})
            seen.add(node_id)
    for summary in scored_trial_summaries(db, fidelities={"level1"}, limit=limit):
        node_id = str(summary["node_id"])
        if node_id not in seen:
            pool.append({**summary, "recommendation": "cheap_level1_candidate"})
            seen.add(node_id)
    for summary in scored_trial_summaries(db, fidelities={"level3"}, limit=limit):
        node_id = str(summary["node_id"])
        if node_id not in seen:
            pool.append({**summary, "recommendation": "level3_validated_candidate"})
            seen.add(node_id)
    if not pool:
        root = db.get_node("n_0000")
        root_summary = proposal_payload_summary(root)
        if root_summary:
            pool.append({**root_summary, "recommendation": "root_bootstrap"})
    return pool[:limit]


def selected_parent_for_decision(db: AgentCampaignDB) -> tuple[str, str]:
    best_level3 = db.get("best_node_id")
    if best_level3:
        return str(best_level3), "best level3 node"
    pool = recommended_parent_pool(db, limit=1)
    if pool:
        node_id = str(pool[0]["node_id"])
        if node_id != "n_0000":
            return node_id, "best cheap-evidence candidate"
    return "n_0000", "root bootstrap until cheap evidence exists"


def is_late_search_stage(db: AgentCampaignDB) -> bool:
    config = db.get("config", {}) or {}
    counts = recent_search_fidelity_counts(db)
    min_level3 = config_int(config, "late_level3_min_count", int(DEFAULT_CONTROL_CONFIG["late_level3_min_count"]))
    return counts.get("level3", 0) >= min_level3


def agent_check_interval_seconds(db: AgentCampaignDB) -> int:
    config = db.get("config", {}) or {}
    if db.phase() in {"CONFIRMATION_RUNNING", "FINAL_RUNNING", "REPORTING"} or is_late_search_stage(db):
        return config_int(
            config,
            "agent_late_check_interval_seconds",
            int(DEFAULT_CONTROL_CONFIG["agent_late_check_interval_seconds"]),
        )
    return config_int(
        config,
        "agent_early_check_interval_seconds",
        int(DEFAULT_CONTROL_CONFIG["agent_early_check_interval_seconds"]),
    )


def agent_monitoring_status(db: AgentCampaignDB) -> dict[str, Any]:
    counts = recent_search_fidelity_counts(db)
    stage = "late" if is_late_search_stage(db) else "early"
    return {
        "stage": stage,
        "next_check_interval_seconds": agent_check_interval_seconds(db),
        "recent_search_trial_window": counts.get("total", 0),
        "recent_level3_trials": counts.get("level3", 0),
    }


def trial_score_for_node(db: AgentCampaignDB, node_id: str, fidelity: str) -> float | None:
    rows = db.conn.execute(
        """
        SELECT payload_json
        FROM trials
        WHERE node_id=? AND fidelity=?
        ORDER BY finished_at DESC, started_at DESC, trial_id DESC
        """,
        (node_id, fidelity),
    ).fetchall()
    for row in rows:
        score = score_from_record(json.loads(row["payload_json"]))
        if score is not None:
            return score
    return None


def completed_or_started_search_trial_count(db: AgentCampaignDB) -> int:
    row = db.conn.execute(
        """
        SELECT COUNT(*) AS n
        FROM trials
        WHERE protocol='search_train_val'
        """
    ).fetchone()
    return int(row["n"]) if row else 0


def completed_search_trial_count(db: AgentCampaignDB, *, exclude_root: bool = False, fidelity: str | None = None) -> int:
    where = ["protocol='search_train_val'", "status IN ('completed', 'dry_run')"]
    params: list[Any] = []
    if exclude_root:
        where.append("node_id!='n_0000'")
    if fidelity:
        where.append("fidelity=?")
        params.append(fidelity)
    row = db.conn.execute(
        f"SELECT COUNT(*) AS n FROM trials WHERE {' AND '.join(where)}",
        tuple(params),
    ).fetchone()
    return int(row["n"]) if row else 0


def has_root_reference_trial(db: AgentCampaignDB) -> bool:
    row = db.conn.execute(
        """
        SELECT COUNT(*) AS n
        FROM trials
        WHERE node_id='n_0000' AND protocol='search_train_val'
        """
    ).fetchone()
    if row and int(row["n"]) > 0:
        return True
    root = db.get_node("n_0000")
    return bool(root and str(root["status"]) != "root")


def is_root_bootstrap_context(db: AgentCampaignDB, parent_id: str) -> bool:
    return parent_id == "n_0000" and completed_or_started_search_trial_count(db) == 0


def root_level1_score(db: AgentCampaignDB) -> float | None:
    return trial_score_for_node(db, "n_0000", "level1")


def root_level1_completed(db: AgentCampaignDB) -> bool:
    row = db.conn.execute(
        """
        SELECT COUNT(*) AS n
        FROM trials
        WHERE node_id='n_0000'
          AND fidelity='level1'
          AND protocol='search_train_val'
          AND status IN ('completed', 'dry_run')
        """
    ).fetchone()
    return bool(row and int(row["n"]) > 0)


def completed_level1_axes(db: AgentCampaignDB) -> set[str]:
    rows = db.conn.execute(
        """
        SELECT DISTINCT n.node_id, n.payload_json
        FROM nodes n
        JOIN trials t ON t.node_id=n.node_id
        WHERE t.protocol='search_train_val'
          AND t.fidelity='level1'
          AND t.status IN ('completed', 'dry_run')
          AND n.node_id!='n_0000'
        """
    ).fetchall()
    axes: set[str] = set()
    for row in rows:
        try:
            payload = json.loads(row["payload_json"])
        except Exception:
            continue
        declared = payload.get("changed_axes")
        if isinstance(declared, list):
            inferred = [str(item) for item in declared]
        else:
            patch = payload.get("recipe_patch") if isinstance(payload.get("recipe_patch"), dict) else {}
            inferred = infer_changed_axes(str(payload.get("action_family", "")), patch)
        if len(inferred) == 1 and inferred[0] in COARSE_AXIS_ALLOWED_AXES:
            axes.add(inferred[0])
    return axes


def broad_axis_gate_status(db: AgentCampaignDB) -> dict[str, Any]:
    config = db.get("config", {}) or {}
    supported_axes = sorted(COARSE_AXIS_ALLOWED_AXES)
    required = min(config_int(config, "min_completed_axes_before_first_promotion", 4), len(supported_axes))
    completed_axes = sorted(completed_level1_axes(db))
    launch_window = search_launch_window_status(db)
    remaining_seconds = None
    if launch_window.get("deadline_at"):
        remaining_seconds = max(0.0, float(launch_window["cap_seconds"]) - float(launch_window["elapsed_seconds"]))
    deadline_grace = config_int(config, "broad_axis_gate_deadline_grace_seconds", 300)
    deadline_near = bool(launch_window.get("closed")) or (
        remaining_seconds is not None and remaining_seconds <= deadline_grace
    )
    satisfied = len(completed_axes) >= required or deadline_near
    return {
        "satisfied": satisfied,
        "completed_axes": completed_axes,
        "completed_axis_count": len(completed_axes),
        "required_axis_count": required,
        "supported_axes": supported_axes,
        "deadline_near_or_closed": deadline_near,
        "remaining_seconds": remaining_seconds,
        "rule": (
            "Before the first Level2/Level3 promotion, complete at least 4 distinct one-axis "
            "Level1 scouts when supported and time allows; this is a diversity gate, not a fixed trial quota."
        ),
    }


def parameter_search_stage(db: AgentCampaignDB) -> str:
    if not root_level1_completed(db):
        return "root_anchor"
    if completed_search_trial_count(db, exclude_root=True, fidelity="level1") == 0:
        return "coarse_axis_probe"
    if completed_search_trial_count(db, fidelity="level2") == 0 and not broad_axis_gate_status(db)["satisfied"]:
        return "coarse_axis_probe"
    if completed_search_trial_count(db, fidelity="level2") == 0:
        return "axis_sensitivity_refine"
    if completed_search_trial_count(db, fidelity="level3") == 0:
        return "level2_to_level3_selection"
    return "local_refinement"


def schedule_root_reference_if_needed(db: AgentCampaignDB) -> bool:
    root = db.get_node("n_0000")
    if not root or root["status"] != "root" or has_root_reference_trial(db):
        return False
    db.update_node_status("n_0000", "root_reference_requested")
    db.add_history(
        "scheduler",
        "scheduled automatic full-ft root reference",
        {
            "node_id": "n_0000",
            "fidelity": "level1",
            "reason": "stage0 root anchor; all later axis probes are compared against this root Level1 result",
        },
    )
    return True


def validate_disabled_adaptation(patch: dict[str, Any], action_family: str) -> list[str]:
    reasons: list[str] = []
    mode = str(patch.get("mode", "")).strip().lower()
    if mode in DISABLED_ADAPTATION_MODES:
        reasons.append(
            f"disabled adaptation mode `{mode}`; official search currently allows full fine-tune strategy search and LoRA"
        )
    if "trainable_last_layers" in patch:
        reasons.append("trainable_last_layers/partial unfreeze is disabled in official search")
    if "reverse_complement_augmentation" in patch:
        reasons.append("reverse_complement_augmentation is disabled in official search")
    if "pooling_type" in patch or "loss_type" in patch:
        reasons.append("pooling_type/loss_type exploration is disabled in official search")
    if action_family in DISABLED_ACTION_FAMILIES:
        reasons.append(f"disabled action_family `{action_family}`")
    return reasons


def validate_root_bootstrap_proposal(db: AgentCampaignDB, proposal: dict[str, Any], patch: dict[str, Any]) -> list[str]:
    parent_id = str(proposal.get("parent_id", ""))
    if not is_root_bootstrap_context(db, parent_id):
        return []
    reasons: list[str] = []
    reasons.append(
        "root/bootstrap proposals are disabled. The harness must first run n_0000 root Level1 automatically; "
        "agent proposals begin only after the root anchor result is available."
    )
    return reasons


def validate_coarse_axis_proposal(db: AgentCampaignDB, proposal: dict[str, Any], patch: dict[str, Any]) -> list[str]:
    if parameter_search_stage(db) != "coarse_axis_probe":
        return []
    if str(proposal.get("parent_id", "")) != "n_0000":
        return []
    reasons: list[str] = []
    action_family = str(proposal.get("action_family", ""))
    if action_family not in COARSE_AXIS_ALLOWED_ACTION_FAMILIES:
        reasons.append(f"coarse axis probe does not allow action_family `{action_family}`")
    inferred_axes = infer_changed_axes(action_family, patch)
    if len(inferred_axes) != 1:
        reasons.append(
            f"coarse axis probe requires exactly one changed axis; inferred axes={inferred_axes or 'none'}"
        )
    elif inferred_axes[0] not in COARSE_AXIS_ALLOWED_AXES:
        reasons.append(f"coarse axis probe axis `{inferred_axes[0]}` is not allowed")
    if proposal.get("suggested_min_fidelity") != "level1":
        reasons.append("coarse axis probes must start at level1")
    if "mode" in patch and str(patch.get("mode", "")).strip().lower() not in {"full", "lora"}:
        reasons.append("coarse axis probes only allow mode full or lora")
    if action_family == "lora_branch" and str(patch.get("mode", "")).strip().lower() != "lora":
        reasons.append("LoRA coarse probes must set recipe_patch.mode='lora'")
    return reasons


def initial_fidelity_for_node(db: AgentCampaignDB, node_row: dict[str, Any]) -> str:
    payload = json.loads(node_row["payload_json"])
    suggested = str(payload.get("suggested_min_fidelity", "level1"))
    if suggested not in SEARCH_FIDELITIES:
        suggested = "level1"
    granularity = str(payload.get("granularity") or "meso").lower()
    if granularity not in SEARCH_GRANULARITIES:
        granularity = "meso"
    parent = db.get_node(str(payload.get("parent_id"))) if payload.get("parent_id") else None
    parent_has_level3 = bool(parent and parent.get("best_level3_mcc") is not None)
    if parameter_search_stage(db) == "coarse_axis_probe" and str(payload.get("parent_id", "")) == "n_0000":
        return "level1"
    if granularity == "macro":
        return "level1"
    if granularity == "meso":
        if suggested == "level1":
            return "level1"
        return "level2" if not (suggested == "level3" and is_late_search_stage(db)) else "level3"
    if granularity == "micro":
        if suggested == "level3" and (parent_has_level3 or is_late_search_stage(db)):
            return "level3"
        return "level2"
    if not is_late_search_stage(db):
        return "level1"
    action_family = str(payload.get("action_family", ""))
    if suggested == "level3" and action_family in LOCAL_FINE_TUNE_FAMILIES:
        return "level3"
    if suggested in {"level2", "level3"}:
        return "level2"
    return "level1"


def promotion_quota(config: dict[str, Any], fidelity: str, candidate_count: int) -> int:
    fraction_key = f"{fidelity}_promotion_fraction"
    max_key = f"{fidelity}_max_promotions_per_batch"
    default_fraction = 0.5
    default_max = 3 if fidelity == "level1" else 1
    fraction = max(0.0, min(1.0, config_float(config, fraction_key, default_fraction)))
    requested = int(candidate_count * fraction + 0.999)
    return max(1, min(config_int(config, max_key, default_max), requested, candidate_count))


def promote_evaluated_batch(db: AgentCampaignDB, fidelity: str) -> bool:
    if fidelity not in {"level1", "level2"}:
        return False
    candidates = db.nodes_with_status(f"{fidelity}_evaluated")
    if not candidates:
        return False
    next_status = "level1_promoted" if fidelity == "level1" else "level2_promoted"
    reject_status = "level1_rejected" if fidelity == "level1" else "level2_rejected"
    config = db.get("config", {}) or {}
    scored: list[tuple[float | None, dict[str, Any]]] = [
        (trial_score_for_node(db, node["node_id"], fidelity), node) for node in candidates
    ]
    with_scores = [(score, node) for score, node in scored if score is not None]
    ranked = sorted(with_scores, key=lambda item: item[0], reverse=True)
    if ranked:
        selected_nodes = [node for _, node in ranked[: promotion_quota(config, fidelity, len(ranked))]]
    else:
        selected_nodes = [node for _, node in scored[: promotion_quota(config, fidelity, len(scored))]]
    selected_ids = {node["node_id"] for node in selected_nodes}
    for _, node in scored:
        db.update_node_status(node["node_id"], next_status if node["node_id"] in selected_ids else reject_status)
    db.add_history(
        "promotion",
        f"{fidelity} promotion batch",
        {
            "fidelity": fidelity,
            "promoted": sorted(selected_ids),
            "rejected": [node["node_id"] for _, node in scored if node["node_id"] not in selected_ids],
        },
    )
    return True


def promote_ready_batches(db: AgentCampaignDB) -> bool:
    if db.count_nodes_with_status("proposal_accepted", "level1_running") == 0:
        if db.count_nodes_with_status("level1_evaluated") > 0:
            gate = broad_axis_gate_status(db)
            if not gate["satisfied"]:
                db.set("current_search_phase", "coarse_axis_probe")
                signature = stable_hash(gate)
                if db.get("last_broad_axis_gate_signature") != signature:
                    db.set("last_broad_axis_gate_signature", signature)
                    db.add_history(
                        "promotion_gate",
                        "delayed Level1->Level2 promotion until broad scout axis coverage is sufficient",
                        gate,
                    )
                return False
        if promote_evaluated_batch(db, "level1"):
            return True
    if db.count_nodes_with_status("proposal_accepted", "level1_running", "level1_promoted", "level2_running") == 0:
        if promote_evaluated_batch(db, "level2"):
            return True
    return False


def has_pending_search_work(db: AgentCampaignDB) -> bool:
    return db.count_nodes_with_status(*SEARCH_IN_FLIGHT_STATUSES) > 0


def ready_search_trials(db: AgentCampaignDB) -> list[tuple[dict[str, Any], str]]:
    ready: list[tuple[dict[str, Any], str]] = []
    root_refs = db.nodes_with_status("root_reference_requested")
    ready.extend((node, "level1") for node in root_refs)
    accepted = db.nodes_with_status("proposal_accepted")
    if accepted:
        ready.extend((node, initial_fidelity_for_node(db, node)) for node in accepted)
        return ready
    if ready:
        return ready
    level2 = db.nodes_with_status("level1_promoted")
    if level2:
        return [(node, "level2") for node in level2]
    level3 = db.nodes_with_status("level3_requested")
    if level3:
        return [(node, "level3") for node in level3]
    return []


def init_campaign_dirs(campaign_dir: Path) -> None:
    for name in ("packets", "proposals", "repairs", "trials", "reports"):
        (campaign_dir / name).mkdir(parents=True, exist_ok=True)


def preflight_campaign(campaign_arg: str | Path) -> dict[str, Any]:
    campaign_dir, config_path = resolve_campaign_paths(campaign_arg)
    init_campaign_dirs(campaign_dir)
    config = load_text_config(config_path)
    parsed_config = {**DEFAULT_CONTROL_CONFIG, **(config["parsed"] or {})}
    parsed_config["search_mode"] = "full_l3_async"
    config["parsed"] = parsed_config
    db = AgentCampaignDB(campaign_dir)
    try:
        db.set("config_path", str(config_path))
        db.set("config_hash", config["hash"])
        db.set("config", config["parsed"])
        policy = resource_allocation_policy(config["parsed"], db=db)
        db.set("resource_policy", policy)
        db.set("hardware_inventory", {"gpu_policy_at_preflight": policy})
        if db.phase() == "INIT":
            db.set_phase("PREFLIGHT_PASSED")
        db.add_history("preflight", "preflight passed", {"config_path": str(config_path), "config_hash": config["hash"]})
        return {"status": "PREFLIGHT_PASSED", **db.status()}
    finally:
        db.close()


def create_decision_packet(db: AgentCampaignDB, event: dict[str, Any]) -> Path:
    packet_json = db.campaign_dir / "packets" / f"decision_{event['event_id']}.json"
    packet_md = db.campaign_dir / "packets" / f"decision_{event['event_id']}.md"
    config = db.get("config", {}) or {}
    selected_parent, parent_reason = selected_parent_for_decision(db)
    root_bootstrap = is_root_bootstrap_context(db, selected_parent)
    search_stage = parameter_search_stage(db)
    launch_window = search_launch_window_status(db)
    if launch_window["closed"]:
        selected_action_family = "freeze_best_recipe"
    elif search_stage == "coarse_axis_probe":
        selected_action_family = "coarse_axis_probe"
    elif root_bootstrap:
        selected_action_family = "root_anchor"
    else:
        selected_action_family = "lr_local_refine"
    parent_pool = recommended_parent_pool(db)
    best_level1 = scored_trial_summaries(db, fidelities={"level1"}, limit=5)
    best_level2 = scored_trial_summaries(db, fidelities={"level2"}, limit=5)
    cheap_leaderboard = scored_trial_summaries(db, fidelities={"level1", "level2"}, limit=10)
    context = {
        "event_id": event["event_id"],
        "decision_version": event["decision_version"],
        "phase": "NEED_DECISION",
        "current_search_phase": search_stage,
        "launch_window": {
            **launch_window,
            "rule": "When closed, do not submit new search proposals. Decide freeze after all launched trials are ingested.",
        },
        "agent_monitoring": agent_monitoring_status(db),
        "parameter_axis_policy": {
            "root_anchor": "Harness runs n_0000 root Level1 automatically before asking for proposals.",
            "coarse_axis_probe": (
                "Propose one-axis Level1 probes around root. Allowed axes: lr, batch, scheduler, precision, "
                "warmup, weight_decay, training_length, lora, optimizer, layerwise_lr_decay, classifier_dropout."
            ),
            "axis_sensitivity_refine": "Analyze root-relative Level1 deltas, refine best axes, or promote top1/top2 to Level2.",
            "level2_to_level3_selection": "Promote only the strongest Level2 candidate to Level3 when justified.",
            "local_refinement": "Use Level2/Level3 for small numeric changes around validated candidates.",
            "allowed_axes": sorted(SEARCH_AXES),
            "disabled_axes": ["pooling", "loss", "reverse_complement_augmentation", "partial_unfreeze"],
            "root_anchor_node": "n_0000",
            "broad_axis_gate": broad_axis_gate_status(db),
            "first_promotion_rule": (
                "Before the first Level2/Level3 promotion, complete at least 4 distinct supported Level1 axes "
                "when budget/time allows. This prevents premature deepening into lr/LoRA-only evidence."
            ),
        },
        "granularity_policy": {
            "macro": "large direction edits such as LoRA family; start at Level1 and promote only with evidence",
            "meso": "recipe-family refinements such as scheduler, batch/GAS, precision, layerwise LR decay, classifier dropout, weight decay, training length, or LoRA rank; usually Level1/Level2",
            "micro": f"small numeric edits such as exact lr, warmup, weight_decay, or max_steps/epochs (effective epochs <= {MAX_EFFECTIVE_TRAIN_EPOCHS:g}); use Level2/Level3 because Level1 is too noisy",
            "rule": "search should spend early budget on diverse strategy scouts before Level3; move macro/meso -> micro as evidence accumulates",
        },
        "initial_scout_guidance": {
            "rule": "After the root anchor, prefer a fast 3-4 proposal scout batch covering distinct axes before local refinement.",
            "strong_default_axes": ["precision", "scheduler", "warmup", "weight_decay", "training_length"],
            "training_length_limit": f"epochs and max_steps are allowed, but effective training is capped at {MAX_EFFECTIVE_TRAIN_EPOCHS:g} epochs.",
        },
        "root_bootstrap_policy": {
            "active": root_bootstrap,
            "rule": (
                "At root/bootstrap, agent proposals are disabled. The harness schedules the default full fine-tune "
                "root reference automatically and only asks for proposals after root Level1 finishes."
            ),
            "allowed_root_action_families": sorted(ROOT_BOOTSTRAP_ALLOWED_ACTION_FAMILIES),
            "strategy_fields": sorted(COARSE_AXIS_FIELDS),
            "required_lora_mode": ROOT_BOOTSTRAP_REQUIRED_MODE,
            "disabled_modes": sorted(DISABLED_ADAPTATION_MODES),
            "disabled_actions": sorted(DISABLED_ACTION_FAMILIES),
            "automatic_reference": "n_0000 full fine-tune default recipe at Level1",
            "example_valid_root_proposals": None,
        },
        "fidelity_policy": {
            "early_stage": "root and early strategy proposals should enter level1; meso/micro proposals may start at level2 after cheap evidence",
            "cheap_loop": "level2-promoted cheap finalists return to NEED_DECISION before any level3 validation",
            "late_stage": "Level3 validation is explicit and should be reserved for cheap finalists after enough strategy exploration or packet-declared late local refinements.",
            "level_train_data_fraction": {
                fidelity: level_train_fraction(fidelity, config) for fidelity in SEARCH_FIDELITIES
            },
            "subset_strategy": "deterministic stratified nested train subsets: S_level1 subset S_level2 subset S_level3(full train)",
            "promotion": {
                "level1_to_level2": "top scored candidates in the level1 batch",
                "level2_to_decision": "top scored candidates in the level2 batch become cheap finalists for the next agent decision",
            },
        },
        "locked_protocol": {
            "search_seed": 42,
            "primary_metric": "MCC",
            "test_policy": "final_only_after_frozen_recipe",
            "level1_level2": "promotion_only",
            "level3": "search_global_best_only",
        },
        "selected_parent": {
            "node_id": selected_parent,
            "action_family": selected_action_family,
            "reason": parent_reason,
        },
        "branch_diagnosis": {
            "current_parent_id": selected_parent,
            "current_parent_trial_summary": current_parent_trial_summary(db, selected_parent),
            "sibling_branch_summary": sibling_branch_summary(db, selected_parent),
            "best_level1_nodes": best_level1,
            "best_level2_nodes": best_level2,
            "cheap_leaderboard": cheap_leaderboard,
            "recent_action_family_outcomes": recent_action_family_outcomes(db),
            "search_family_summary": search_family_summary(db),
            "recommended_parent_pool": parent_pool,
        },
        "proposal_count_guidance": {
            "breadth": "1-4 normally; add queued proposals only when distinct, evidence-backed strategy families justify them",
            "local_refinement": "1-2; one strong patch is acceptable",
            "rule": "do not generate proposals to fill GPUs; extra proposals wait behind the 4-GPU cap",
        },
        "token_budget_guidance": {
            "mode": config.get("token_budget_mode", DEFAULT_CONTROL_CONFIG["token_budget_mode"]),
            "rule": "minimize token use: compact rationales, short evidence refs, no repeated tables or copied logs",
        },
        "allowed_patch_fields": sorted(ALLOWED_PATCH_FIELDS),
        "forbidden": sorted(FORBIDDEN_TOP_LEVEL | {"test", "split", "metric", "labels", "trainer_code"}),
        "output_schema": {
            "event_id": event["event_id"],
            "decision_version": event["decision_version"],
            "branch_decision": {
                "current_parent_id": selected_parent,
                "target_parent_id": selected_parent,
                "decision": "refine_current_branch",
                "rationale": (
                    "Root bootstrap strategy scouts; default full fine-tune reference is automatic."
                    if root_bootstrap
                    else "Evidence-backed branch diagnosis before proposing recipes."
                ),
                "evidence_refs": ["cheap_leaderboard"],
            },
            "proposals": [],
            "required_proposal_fields": [
                "parent_id",
                "action_family",
                "proposal_name",
                "axis",
                "granularity",
                "family_key",
                "edit_radius",
                "changed_axes",
                "changed_fields",
                "edit",
                "recipe_patch",
                "rationale",
                "evidence_refs",
                "expected_effect",
                "risk",
                "suggested_min_fidelity",
            ],
        },
    }
    packet_json.write_text(json.dumps(context, indent=2, sort_keys=True), encoding="utf-8")
    lines = [
        f"# GenomeFT Decision Packet {event['event_id']}",
        "",
        f"- Phase: NEED_DECISION",
        f"- Decision version: {event['decision_version']}",
        f"- Parent: `{selected_parent}`",
        f"- Action family: `{selected_action_family}`",
        f"- Agent check interval: `{agent_check_interval_seconds(db)}s`",
        "",
        "## Root Bootstrap Policy",
        "",
        (
            "- Active: yes. The harness will automatically schedule `n_0000` as the full fine-tune Level1 reference. "
            "Do not submit proposals until that root anchor finishes."
            if root_bootstrap
            else "- Active: no. Use the parameter axis policy and branch diagnosis to decide coarse/meso/micro proposals."
        ),
        "- Disabled directions: frozen head, linear probe, last-layer/partial-unfreeze proposals.",
        "- Pooling, loss, reverse-complement augmentation, and partial-unfreeze exploration are disabled in the current official search.",
        "- After root anchor, coarse probes must be one-axis Level1 proposals around root.",
        "- Initial scout should be fast and diverse: prefer 3-4 distinct axes such as precision, scheduler, warmup, weight_decay, or training_length before local refinement.",
        "",
        "## Fidelity Policy",
        "",
        "- Search is coarse-to-fine, not fixed-quota progressive widening.",
        f"- Macro edits start at Level1; meso edits usually use Level1/Level2; micro numeric refinements use Level2/Level3. Training length is capped at {MAX_EFFECTIVE_TRAIN_EPOCHS:g} effective epochs.",
        (
            f"- Level1 uses {level_train_fraction_label('level1', config)} of train data, "
            f"Level2 uses {level_train_fraction_label('level2', config)}, "
            f"Level3 uses {level_train_fraction_label('level3', config)}; subsets are deterministic, stratified, and nested."
        ),
        "- Level1/Level2 are promotion-only and do not update global best.",
        "- Before the first Level2/Level3 promotion, complete at least 4 distinct supported Level1 axes when budget/time allows.",
        "- Level2 cheap finalists return to NEED_DECISION; Level3 is not automatic in early search and should not be the first response to one cheap win.",
        "- To explicitly validate a Level2 cheap finalist at Level3, submit an empty proposals list with branch_decision.decision=`continue_current_branch` and target_parent_id set to that node only after the broad-axis gate is satisfied.",
        "",
        "## Branch Diagnosis",
        "",
        "Before proposing, inspect the JSON context sections: current_parent_trial_summary, sibling_branch_summary, best_level1_nodes, best_level2_nodes, cheap_leaderboard, recent_action_family_outcomes, search_family_summary, and recommended_parent_pool.",
        "Every proposal JSON must include `branch_decision` with current_parent_id, decision, rationale, and evidence_refs. Include target_parent_id when switching or continuing a cheap finalist.",
        "Every proposal should include granularity (`macro|meso|micro`), family_key, edit_radius (`large|medium|small`), and changed_fields matching recipe_patch keys.",
        "",
        "## Core Rule",
        "",
        "Propose only scientifically justified recipe patches. Do not generate weak proposals to fill GPUs.",
        "Keep proposal rationale concise: use short evidence refs instead of copying tables/logs.",
        "",
        "## Resource Policy",
        "",
        "- Search uses at most 4 selected GPUs by default; additional valid proposals remain queued.",
        "- Default GPU eligibility requires enough free memory, utilization at or below threshold, and no active compute process.",
        "",
        "## Output",
        "",
        "Write JSON with `event_id`, `decision_version`, `branch_decision`, and `proposals`.",
        "",
        f"Context JSON: `{packet_json}`",
    ]
    packet_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return packet_md


def recipe_from_node_payload(
    *,
    node_row: dict[str, Any],
    config: dict[str, Any],
    benchmark_root: Path = DEFAULT_BENCHMARK_ROOT,
    fidelity: str = "level3",
    seed: int = 42,
    eval_split: str = "validation",
    checkpoint_selection_split: str | None = None,
    init_checkpoint_path: str | None = None,
    evaluate_only: bool = False,
    trial_dir: Path | None = None,
) -> Recipe:
    payload = json.loads(node_row["payload_json"])
    patch = dict(payload.get("recipe_patch") or {})
    model = resolve_model_path(config.get("model"))
    benchmark_id = str(config.get("benchmark") or config.get("benchmark_id") or "nt/H2AFZ")
    registry = BenchmarkRegistry(benchmark_root)
    task = registry.get(benchmark_id)
    per_device_train_batch = int(patch.pop("per_device_train_batch_size", config_int(config, "per_device_train_batch_size", 32)))
    grad_accum = int(patch.pop("gradient_accumulation_steps", config_int(config, "gradient_accumulation_steps", 1)))
    requested_epochs = float(patch.pop("epochs", config_float(config, "epochs", 3.0)))
    execution_epochs = min(requested_epochs, MAX_EFFECTIVE_TRAIN_EPOCHS)
    train_subset_indices_path: str | None = None
    subset_metadata = {"train_data_fraction": level_train_fraction(fidelity, config)}
    if not evaluate_only and trial_dir is not None:
        train_subset_indices_path, subset_metadata = write_train_subset_indices(
            task=task,
            fidelity=fidelity,
            seed=seed,
            trial_dir=trial_dir,
            config=config,
        )
    elif not evaluate_only and level_train_fraction(fidelity, config) < 1.0:
        raise ValueError(f"{fidelity} requires a trial_dir so fixed-seed train subset indices can be written")
    train_rows_selected = int(subset_metadata.get("train_rows_selected") or count_csv_data_rows(task.require_split("train")))
    requested_max_steps = patch.pop("max_steps", None)
    if requested_max_steps is None:
        execution_max_steps = config_int(config, "max_steps", -1)
    else:
        execution_max_steps = int(requested_max_steps)
    max_epoch_steps = max_steps_for_effective_epochs(
        train_rows_selected=train_rows_selected,
        per_device_train_batch_size=per_device_train_batch,
        gradient_accumulation_steps=grad_accum,
    )
    if execution_max_steps > 0:
        execution_max_steps = min(execution_max_steps, max_epoch_steps)
    if config_bool(config, "smoke_test", False):
        execution_max_steps = 1
    eval_steps = level_eval_steps(config, fidelity, execution_max_steps)
    use_bf16 = bool(patch.pop("bf16", config_bool(config, "bf16", False)))
    exec_config = ExecutionConfig(
        max_steps=execution_max_steps,
        num_train_epochs=execution_epochs,
        logging_steps=config_int(config, "logging_steps", 50),
        eval_steps=eval_steps,
        save_steps=eval_steps,
        warmup_steps=patch.pop("warmup_steps", config_int(config, "warmup_steps", 50)),
        optimizer=str(config.get("optimizer", "adamw_torch")),
        max_grad_norm=config_float(config, "max_grad_norm", 1.0),
        max_train_samples=64 if config_bool(config, "smoke_test", False) else None,
        max_eval_samples=64 if config_bool(config, "smoke_test", False) else None,
        train_subset_indices_path=train_subset_indices_path,
        save_best_checkpoint=True,
        metric_for_best_model="eval_matthews_correlation",
        greater_is_better=True,
        fp16=not use_bf16,
        bf16=use_bf16,
        init_checkpoint_path=init_checkpoint_path,
        evaluate_only=evaluate_only,
    )
    mode = str(patch.pop("mode", config.get("mode", "full")))
    lora = LoraConfig(
        r=int(patch.pop("lora_r", 8)),
        alpha=int(patch.pop("lora_alpha", 16)),
        dropout=float(patch.pop("lora_dropout", 0.05)),
        target_modules=tuple(config.get("lora_target_modules") or ("Wqkv", "dense", "wo")),
    )
    pooling_type = str(patch.pop("pooling_type", config.get("pooling_type", "mean")))
    loss_type = str(patch.pop("loss_type", config.get("loss_type", "cross_entropy")))
    layerwise_lr_decay_raw = patch.pop("layerwise_lr_decay", config.get("layerwise_lr_decay", None))
    classifier_dropout_raw = patch.pop("classifier_dropout", config.get("classifier_dropout", None))
    recipe = Recipe(
        schema_version="0.1",
        recipe_id=f"{node_row['node_id']}-{fidelity}",
        parent_id=payload.get("parent_id"),
        model_name_or_path=model,
        benchmark_id=task.benchmark_id,
        mode=mode,
        train_splits=("train",),
        eval_split=eval_split,
        checkpoint_selection_split=checkpoint_selection_split,
        metric=task.primary_metric,
        seed=seed,
        max_length=None,
        length_policy="benchmark_token_profile",
        token_profile_path=str(default_profile_path(task.benchmark_id, model)),
        pooling_type=pooling_type,
        learning_rate=float(patch.pop("learning_rate", config_float(config, "learning_rate", 1e-4))),
        per_device_train_batch_size=per_device_train_batch,
        per_device_eval_batch_size=int(patch.pop("per_device_eval_batch_size", config_int(config, "per_device_eval_batch_size", 32))),
        gradient_accumulation_steps=grad_accum,
        warmup_ratio=float(patch.pop("warmup_ratio", config_float(config, "warmup_ratio", 0.0))),
        weight_decay=float(patch.pop("weight_decay", config_float(config, "weight_decay", 0.01))),
        scheduler=str(patch.pop("scheduler", config.get("lr_scheduler", config.get("scheduler", "cosine")))),
        reverse_complement_augmentation=bool(
            patch.pop("reverse_complement_augmentation", config_bool(config, "reverse_complement_augmentation", False))
        ),
        loss_type=loss_type,
        layerwise_lr_decay=float(layerwise_lr_decay_raw) if layerwise_lr_decay_raw is not None else None,
        classifier_dropout=float(classifier_dropout_raw) if classifier_dropout_raw is not None else None,
        num_labels=task.num_labels,
        trainable_last_layers=patch.pop("trainable_last_layers", None),
        lora=lora,
        execution=exec_config,
        notes=(
            f"v14 proposal node {node_row['node_id']} {fidelity}; "
            f"train_data_fraction={subset_metadata['train_data_fraction']}; "
            f"effective_epoch_cap={MAX_EFFECTIVE_TRAIN_EPOCHS:g}; max_steps_cap={max_epoch_steps}"
        ),
    ).with_stable_id()
    recipe.validate(final_test=(eval_split == "test"))
    return recipe


def score_from_record(record: dict[str, Any]) -> float | None:
    metrics = record.get("metrics") or {}
    for key in ("eval_matthews_correlation", "matthews_correlation", "eval_f1", "f1"):
        value = metrics.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    return None


def record_search_trial_result(
    db: AgentCampaignDB,
    *,
    node_id: str,
    trial_id: str,
    fidelity: str,
    record_payload: dict[str, Any],
) -> None:
    score = score_from_record(record_payload)
    if record_payload.get("status") in {"completed", "dry_run"}:
        if node_id == "n_0000" and fidelity == "level1":
            db.update_node_status(node_id, "root_anchor_evaluated")
            db.set("root_level1_mcc", score)
        elif fidelity == "level3" and score is not None:
            db.update_node_status(node_id, "level3_evaluated", best_level3_mcc=score)
            best_node, best_score = db.best_level3()
            db.set("best_node_id", best_node)
            db.set("best_level3_mcc", best_score)
        else:
            db.update_node_status(node_id, f"{fidelity}_evaluated")
    else:
        db.update_node_status(node_id, f"{fidelity}_failed")
    db.add_history(
        "trial",
        f"{fidelity} trial {record_payload.get('status', 'unknown')}",
        {"trial_id": trial_id, "node_id": node_id, "score": score},
    )


def start_one_search_trial(
    db: AgentCampaignDB,
    node_row: dict[str, Any],
    fidelity: str,
    gpu_ids: list[str],
) -> SearchTrialHandle:
    config = db.get("config", {}) or {}
    dry_run = not config_bool(config, "execute", False)
    python_executable = Path(config.get("python", str(DEFAULT_CONDA_PYTHON)))
    node_id = node_row["node_id"]
    if not db.get("search_launch_started_at"):
        launch_started_at = utc_now()
        cap_seconds = parse_duration_seconds(
            config.get("search_active_wall_time_cap"),
            parse_duration_seconds(DEFAULT_CONTROL_CONFIG["search_active_wall_time_cap"], 3600.0),
        )
        launch_start = parse_utc_timestamp(launch_started_at) or datetime.now(timezone.utc)
        deadline = datetime.fromtimestamp(launch_start.timestamp() + cap_seconds, tz=timezone.utc)
        db.set("search_launch_started_at", launch_started_at)
        db.set("search_launch_deadline_at", deadline.isoformat(timespec="seconds"))
        db.add_history(
            "scheduler",
            "search launch wall-clock deadline set",
            {
                "search_launch_started_at": launch_started_at,
                "search_launch_deadline_at": deadline.isoformat(timespec="seconds"),
                "cap_seconds": cap_seconds,
                "rule": "Stop launching new search trials/proposals at this wall-clock deadline, then drain already-started trials.",
            },
        )
    trial_count = db.conn.execute("SELECT COUNT(*) AS n FROM trials").fetchone()["n"]
    trial_id = f"t_{int(trial_count) + 1:04d}_{node_id}_{fidelity}_s42"
    trial_dir = db.campaign_dir / "trials" / trial_id
    recipe = recipe_from_node_payload(node_row=node_row, config=config, fidelity=fidelity, seed=42, trial_dir=trial_dir)
    recipe_path = trial_dir / "recipe.json"
    write_recipe(recipe, recipe_path)
    metadata = {
        "node_id": node_id,
        "fidelity": fidelity,
        "train_data_fraction": level_train_fraction(fidelity, config),
        "train_subset_indices_path": recipe.execution.train_subset_indices_path,
        "protocol": "search_train_val",
        "cuda_visible_devices": ",".join(gpu_ids) if gpu_ids else None,
    }
    lease_id = db.create_resource_lease(
        trial_id=trial_id,
        gpu_ids=gpu_ids,
        payload={
            "phase": "SEARCH_RUNNING",
            "policy": config.get("gpus", "auto"),
            "allow_high_utilization": config_bool(config, "allow_high_utilization", bool(DEFAULT_CONTROL_CONFIG["allow_high_utilization"])),
            "max_gpu_utilization_percent": config_int(
                config, "max_gpu_utilization_percent", int(DEFAULT_CONTROL_CONFIG["max_gpu_utilization_percent"])
            ),
            "max_search_gpus": config_int(config, "max_search_gpus", int(DEFAULT_CONTROL_CONFIG["max_search_gpus"])),
        },
    )
    metadata["resource_lease_id"] = lease_id
    db.update_node_status(node_id, f"{fidelity}_running")
    try:
        proc, record, started = start_trial_process(
            recipe=recipe,
            recipe_path=recipe_path,
            trial_dir=trial_dir,
            dry_run=dry_run,
            python_executable=python_executable,
            cuda_visible_devices=",".join(gpu_ids) if gpu_ids else None,
            metadata=metadata,
        )
    except Exception:
        db.release_resource_lease(lease_id)
        db.update_node_status(node_id, f"{fidelity}_failed")
        raise
    db.insert_trial_record(
        node_id=node_id,
        trial_id=trial_id,
        record=record.__dict__,
        fidelity=fidelity,
        seed=42,
        protocol="search_train_val",
    )
    return SearchTrialHandle(
        node_id=node_id,
        fidelity=fidelity,
        trial_id=trial_id,
        lease_id=lease_id,
        proc=proc,
        record=record,
        started=started,
    )


def complete_search_trial(db: AgentCampaignDB, handle: SearchTrialHandle) -> None:
    try:
        record = (
            handle.record
            if handle.proc is None
            else finish_trial_process(proc=handle.proc, record=handle.record, started=handle.started)
        )
    finally:
        db.release_resource_lease(handle.lease_id)
    record_payload = record.__dict__
    db.insert_trial_record(
        node_id=handle.node_id,
        trial_id=handle.trial_id,
        record=record_payload,
        fidelity=handle.fidelity,
        seed=42,
        protocol="search_train_val",
    )
    record_search_trial_result(
        db,
        node_id=handle.node_id,
        trial_id=handle.trial_id,
        fidelity=handle.fidelity,
        record_payload=record_payload,
    )


def run_one_search_trial(db: AgentCampaignDB, node_row: dict[str, Any], fidelity: str) -> None:
    handle = start_one_search_trial(db, node_row, fidelity, select_trial_gpus(db.get("config", {}) or {}, db=db))
    complete_search_trial(db, handle)


def run_ready_search_trials(db: AgentCampaignDB) -> bool:
    launch_reason = search_launch_stop_reason(db)
    if launch_reason:
        enter_stop_launch_and_drain(db, launch_reason)
        return False
    pending = ready_search_trials(db)
    if not pending:
        return False
    config = db.get("config", {}) or {}
    handles: list[SearchTrialHandle] = []

    def launch_available() -> None:
        nonlocal pending
        if not pending:
            return
        assignments = search_trial_gpu_assignments(config, len(pending), db=db)
        if not assignments:
            return
        selected = pending[: len(assignments)]
        pending = pending[len(assignments) :]
        db.add_history(
            "scheduler",
            "search trial launch/refill batch",
            {
                "trials": len(selected),
                "gpu_assignments": assignments,
                "ready_nodes": [node["node_id"] for node, _ in selected],
                "deferred_after_launch": len(pending),
            },
        )
        for (node, fidelity), gpu_ids in zip(selected, assignments):
            db.heartbeat()
            handles.append(start_one_search_trial(db, node, fidelity, gpu_ids))

    try:
        launch_available()
        heartbeat_interval = config_int(config, "runner_trial_heartbeat_interval_seconds", 60)
        next_heartbeat = time.time() + max(1.0, heartbeat_interval)
        while handles or pending:
            for handle in list(handles):
                if handle.proc is None or handle.proc.poll() is not None:
                    complete_search_trial(db, handle)
                    handles.remove(handle)
                    launch_available()
            if not handles and not pending:
                break
            now = time.time()
            if now >= next_heartbeat:
                db.heartbeat()
                next_heartbeat = now + max(1.0, heartbeat_interval)
            time.sleep(1.0)
    except BaseException:
        for handle in handles:
            if handle.proc is not None and handle.proc.poll() is None:
                handle.proc.terminate()
            db.release_resource_lease(handle.lease_id)
            db.update_node_status(handle.node_id, f"{handle.fidelity}_failed")
        raise
    return True


def refresh_best_level3(db: AgentCampaignDB) -> None:
    best_node, best_score = db.best_level3()
    db.set("best_node_id", best_node)
    db.set("best_level3_mcc", best_score)


def run_one_level3_trial(db: AgentCampaignDB, node_row: dict[str, Any]) -> None:
    run_one_search_trial(db, node_row, "level3")


def update_search_bookkeeping(db: AgentCampaignDB) -> bool:
    changed = promote_ready_batches(db)
    refresh_best_level3(db)
    return changed


def search_active_wall_time_seconds(db: AgentCampaignDB, now: datetime | None = None) -> float:
    current = now or datetime.now(timezone.utc)
    rows = db.conn.execute(
        """
        SELECT started_at, finished_at, status
        FROM trials
        WHERE protocol='search_train_val'
        ORDER BY started_at, finished_at, trial_id
        """
    ).fetchall()
    intervals: list[tuple[datetime, datetime]] = []
    for row in rows:
        start = parse_utc_timestamp(row["started_at"])
        if start is None:
            continue
        end = parse_utc_timestamp(row["finished_at"])
        if end is None and row["status"] == "running":
            end = current
        if end is None or end <= start:
            continue
        intervals.append((start, end))
    if not intervals:
        return 0.0
    intervals.sort(key=lambda item: item[0])
    merged: list[list[datetime]] = [[intervals[0][0], intervals[0][1]]]
    for start, end in intervals[1:]:
        last = merged[-1]
        if start <= last[1]:
            if end > last[1]:
                last[1] = end
        else:
            merged.append([start, end])
    return sum((end - start).total_seconds() for start, end in merged)


def search_launch_window_status(db: AgentCampaignDB, now: datetime | None = None) -> dict[str, Any]:
    config = db.get("config", {}) or {}
    started_at = db.get("search_launch_started_at")
    if not started_at:
        row = db.conn.execute(
            """
            SELECT started_at
            FROM trials
            WHERE protocol='search_train_val' AND started_at IS NOT NULL
            ORDER BY started_at ASC
            LIMIT 1
            """
        ).fetchone()
        started_at = row["started_at"] if row else None
    start = parse_utc_timestamp(started_at)
    cap_seconds = parse_duration_seconds(
        config.get("search_active_wall_time_cap"),
        parse_duration_seconds(DEFAULT_CONTROL_CONFIG["search_active_wall_time_cap"], 3600.0),
    )
    current = now or datetime.now(timezone.utc)
    if start is None:
        return {
            "started_at": None,
            "cap_seconds": cap_seconds,
            "elapsed_seconds": 0.0,
            "deadline_at": None,
            "closed": False,
        }
    elapsed = max(0.0, (current - start).total_seconds())
    stored_deadline = parse_utc_timestamp(db.get("search_launch_deadline_at"))
    deadline_dt = stored_deadline or datetime.fromtimestamp(start.timestamp() + cap_seconds, tz=timezone.utc)
    return {
        "started_at": start.isoformat(timespec="seconds"),
        "cap_seconds": cap_seconds,
        "elapsed_seconds": round(elapsed, 3),
        "deadline_at": deadline_dt.isoformat(timespec="seconds"),
        "closed": current >= deadline_dt,
    }


def search_launch_stop_reason(db: AgentCampaignDB) -> dict[str, Any] | None:
    config = db.get("config", {}) or {}
    max_trials = config_int(config, "search_max_trials", config_int(config, "max_trials", 200))
    row = db.conn.execute(
        "SELECT COUNT(*) AS n FROM trials WHERE protocol='search_train_val'"
    ).fetchone()
    trial_count = int(row["n"]) if row else 0
    if trial_count >= max_trials:
        return {"reason": "search_trial_cap", "trial_count": trial_count, "max_trials": max_trials}
    window = search_launch_window_status(db)
    if window["closed"]:
        return {"reason": "search_launch_wall_time_cap", **window}
    return None


def enter_stop_launch_and_drain(db: AgentCampaignDB, reason: dict[str, Any]) -> None:
    if db.phase() == "STOP_LAUNCH_AND_DRAIN":
        return
    db.set("search_launch_stop_reason", reason)
    db.set_phase("STOP_LAUNCH_AND_DRAIN")
    db.add_history("scheduler", "search launch window closed; draining started trials", reason)


def active_search_running_count(db: AgentCampaignDB) -> int:
    row = db.conn.execute(
        """
        SELECT COUNT(*) AS n
        FROM nodes
        WHERE status IN ('level1_running', 'level2_running', 'level3_running')
        """
    ).fetchone()
    return int(row["n"]) if row else 0


def level3_plateau_status(db: AgentCampaignDB) -> dict[str, Any]:
    config = db.get("config", {}) or {}
    min_delta = config_float(config, "min_delta", 0.001)
    patience = config_int(config, "patience", int(DEFAULT_CONTROL_CONFIG["patience"]))
    rows = db.conn.execute(
        """
        SELECT trial_id, node_id, payload_json, finished_at, started_at
        FROM trials
        WHERE protocol='search_train_val'
          AND fidelity='level3'
          AND status IN ('completed', 'dry_run')
        ORDER BY finished_at, started_at, trial_id
        """
    ).fetchall()
    best_score: float | None = None
    best_node_id: str | None = None
    plateau_count = 0
    scored_trials = 0
    last_improvement_trial: str | None = None
    for row in rows:
        score = score_from_record(json.loads(row["payload_json"]))
        if score is None:
            continue
        scored_trials += 1
        if best_score is None or score >= best_score + min_delta:
            best_score = score
            best_node_id = str(row["node_id"])
            plateau_count = 0
            last_improvement_trial = str(row["trial_id"])
        else:
            plateau_count += 1
    return {
        "best_node_id": best_node_id,
        "best_score": best_score,
        "last_improvement_trial": last_improvement_trial,
        "min_delta": min_delta,
        "patience": patience,
        "plateau_count": plateau_count,
        "scored_level3_trials": scored_trials,
    }


def search_stop_reason(db: AgentCampaignDB) -> dict[str, Any] | None:
    best_node_id = db.get("best_node_id")
    plateau = level3_plateau_status(db)
    if best_node_id and plateau["scored_level3_trials"] > 0 and plateau["plateau_count"] >= plateau["patience"]:
        return {"reason": "level3_plateau", **plateau}
    return None


def best_available_node_for_freeze(db: AgentCampaignDB) -> str | None:
    best_level3 = db.get("best_node_id")
    if best_level3 and db.node_exists(str(best_level3)):
        return str(best_level3)
    for fidelity in ("level2", "level1"):
        rows = scored_trial_summaries(db, fidelities={fidelity}, limit=1)
        if rows:
            return str(rows[0]["node_id"])
    if db.node_exists("n_0000"):
        return "n_0000"
    return None


# ---------------------------------------------------------------------------
# GenomeHarness v15: full_l3_async slot-based UCT runtime.
# The old v14 helpers above are intentionally left in the file for migration
# compatibility, but the active runner/submit path is routed through these
# v15 helpers.


def v15_config(db: AgentCampaignDB) -> dict[str, Any]:
    config = dict(db.get("config", {}) or {})
    config.setdefault("search_mode", "full_l3_async")
    for key, value in DEFAULT_CONTROL_CONFIG.items():
        config.setdefault(key, value)
    return config


def v15_target_slots(config: dict[str, Any]) -> int:
    return max(1, min(4, config_int(config, "target_active_search_slots", 4)))


def v15_request_timeout(config: dict[str, Any]) -> int:
    return max(1, config_int(config, "proposal_request_timeout_seconds", 120))


def v15_freeze_timeout(config: dict[str, Any]) -> int:
    return max(1, config_int(config, "freeze_request_timeout_seconds", 300))


def v15_init_slots(db: AgentCampaignDB) -> None:
    config = v15_config(db)
    now = utc_now()
    for slot_id in range(v15_target_slots(config)):
        db.conn.execute(
            """
            INSERT INTO search_slots (slot_id, status, current_request_id, current_trial_id, updated_at)
            VALUES (?, 'idle', NULL, NULL, ?)
            ON CONFLICT(slot_id) DO NOTHING
            """,
            (slot_id, now),
        )
    db.conn.commit()


def v15_slot_row(db: AgentCampaignDB, slot_id: int) -> dict[str, Any] | None:
    row = db.conn.execute("SELECT * FROM search_slots WHERE slot_id=?", (int(slot_id),)).fetchone()
    return dict(row) if row else None


def v15_set_slot(
    db: AgentCampaignDB,
    slot_id: int,
    status: str,
    *,
    request_id: str | None = None,
    trial_id: str | None = None,
) -> None:
    db.conn.execute(
        """
        INSERT INTO search_slots (slot_id, status, current_request_id, current_trial_id, updated_at)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(slot_id) DO UPDATE SET
          status=excluded.status,
          current_request_id=excluded.current_request_id,
          current_trial_id=excluded.current_trial_id,
          updated_at=excluded.updated_at
        """,
        (int(slot_id), status, request_id, trial_id, utc_now()),
    )
    db.conn.commit()


def v15_next_request_id(db: AgentCampaignDB) -> str:
    row = db.conn.execute("SELECT COUNT(*) AS n FROM proposal_requests").fetchone()
    return f"req_{int(row['n']) + 1:04d}"


def v15_next_freeze_decision_id(db: AgentCampaignDB) -> str:
    row = db.conn.execute("SELECT COUNT(*) AS n FROM freeze_decisions").fetchone()
    return f"freeze_{int(row['n']) + 1:04d}"


def v15_node_payload(db: AgentCampaignDB, node_id: str) -> dict[str, Any]:
    row = db.get_node(node_id)
    if row is None:
        raise ValueError(f"node does not exist: {node_id}")
    return json.loads(row["payload_json"])


def v15_ancestor_ids(db: AgentCampaignDB, node_id: str | None) -> list[str]:
    if not node_id:
        return []
    ancestors: list[str] = []
    current = str(node_id)
    seen: set[str] = set()
    while current and current not in seen:
        seen.add(current)
        row = db.get_node(current)
        if row is None:
            break
        ancestors.append(current)
        current = str(row["parent_id"] or "")
    return ancestors


def v15_adjust_counter(db: AgentCampaignDB, node_ids: list[str], column: str, delta: int) -> None:
    if column not in {"pending_subtree_count", "running_subtree_count"}:
        raise ValueError(f"invalid v15 counter: {column}")
    for node_id in node_ids:
        db.conn.execute(
            f"UPDATE nodes SET {column}=MAX(0, COALESCE({column}, 0) + ?) WHERE node_id=?",
            (int(delta), node_id),
        )
    db.conn.commit()


def v15_completed_reward_count(db: AgentCampaignDB) -> int:
    row = db.conn.execute("SELECT COUNT(*) AS n FROM nodes WHERE mcts_n > 0").fetchone()
    return int(row["n"]) if row else 0


def v15_best_completed_node(db: AgentCampaignDB) -> dict[str, Any] | None:
    row = db.conn.execute(
        """
        SELECT *
        FROM nodes
        WHERE val_mcc IS NOT NULL AND status='completed'
        ORDER BY val_mcc DESC, completed_at ASC, node_id ASC
        LIMIT 1
        """
    ).fetchone()
    return dict(row) if row else None


def v15_completed_candidate_nodes(db: AgentCampaignDB, *, limit: int) -> list[dict[str, Any]]:
    rows = db.conn.execute(
        """
        SELECT *
        FROM nodes
        WHERE val_mcc IS NOT NULL AND status='completed' AND node_id!='n_0000'
        ORDER BY val_mcc DESC, completed_at ASC, node_id ASC
        LIMIT ?
        """,
        (max(1, int(limit)),),
    ).fetchall()
    return [dict(row) for row in rows]


def v15_validation_mcc(record: dict[str, Any]) -> float | None:
    metrics = record.get("metrics") or {}
    for key in ("eval_matthews_correlation", "matthews_correlation"):
        value = metrics.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    return None


def v15_backprop_reward(db: AgentCampaignDB, node_id: str, reward: float) -> None:
    for ancestor_id in v15_ancestor_ids(db, node_id):
        row = db.get_node(ancestor_id)
        if row is None:
            continue
        n = int(row.get("mcts_n") or 0) + 1
        w = float(row.get("mcts_w") or 0.0) + float(reward)
        q = w / max(1, n)
        db.conn.execute(
            "UPDATE nodes SET mcts_n=?, mcts_w=?, mcts_q=? WHERE node_id=?",
            (n, w, q, ancestor_id),
        )
    db.conn.commit()


def v15_children(db: AgentCampaignDB, node_id: str) -> list[dict[str, Any]]:
    rows = db.conn.execute(
        "SELECT * FROM nodes WHERE parent_id=? ORDER BY created_at, node_id",
        (node_id,),
    ).fetchall()
    return [dict(row) for row in rows]


def v15_can_expand(db: AgentCampaignDB, node: dict[str, Any], config: dict[str, Any]) -> bool:
    n = int(node.get("mcts_n") or 0)
    child_count = len(v15_children(db, str(node["node_id"])))
    k = config_float(config, "progressive_widening_k", 2.0)
    alpha = config_float(config, "progressive_widening_alpha", 0.5)
    return child_count < k * ((n + 1) ** alpha)


def v15_child_uct(parent: dict[str, Any], child: dict[str, Any], config: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    c = config_float(config, "mcts_ucb_c", 0.05)
    beta = config_float(config, "mcts_reservation_beta", 1.0)
    parent_n = int(parent.get("mcts_n") or 0)
    child_n = int(child.get("mcts_n") or 0)
    exploration = c * math.sqrt(math.log(parent_n + 1) / (child_n + 1)) if parent_n > 0 else 0.0
    reservations = int(child.get("pending_subtree_count") or 0) + int(child.get("running_subtree_count") or 0)
    penalty = beta * exploration * reservations
    score = float(child.get("mcts_q") or 0.0) + exploration - penalty
    return score, {
        "child_id": child["node_id"],
        "q": float(child.get("mcts_q") or 0.0),
        "n": child_n,
        "parent_n": parent_n,
        "exploration_bonus": exploration,
        "reservation_count": reservations,
        "reservation_penalty": penalty,
        "uct": score,
    }


def v15_select_parent(db: AgentCampaignDB, *, bootstrap: bool = False) -> tuple[str, list[str], list[dict[str, Any]]]:
    db.ensure_root_node()
    if bootstrap or v15_completed_reward_count(db) == 0:
        return "n_0000", ["n_0000"], [{"node_id": "n_0000", "reason": "bootstrap_or_no_completed_reward"}]
    config = v15_config(db)
    current = db.get_node("n_0000")
    if current is None:
        return "n_0000", ["n_0000"], [{"node_id": "n_0000", "reason": "missing_root_fallback"}]
    path = [str(current["node_id"])]
    trace: list[dict[str, Any]] = []
    while True:
        if v15_can_expand(db, current, config):
            trace.append({"node_id": current["node_id"], "decision": "expand", "can_expand": True})
            return str(current["node_id"]), path, trace
        eligible = [child for child in v15_children(db, str(current["node_id"])) if int(child.get("mcts_n") or 0) > 0]
        if not eligible:
            trace.append({"node_id": current["node_id"], "decision": "expand_no_eligible_children"})
            return str(current["node_id"]), path, trace
        scored = []
        for child in eligible:
            score, details = v15_child_uct(current, child, config)
            scored.append((score, child, details))
        scored.sort(key=lambda item: (item[0], str(item[1]["node_id"])), reverse=True)
        best_score, best_child, details = scored[0]
        trace.append({"node_id": current["node_id"], "decision": "select_child", "selected": best_child["node_id"], "children": [item[2] for item in scored]})
        current = best_child
        path.append(str(current["node_id"]))


def v15_request_packet_paths(db: AgentCampaignDB, request_id: str, request_type: str) -> tuple[Path, Path]:
    stem = request_type.lower()
    return (
        db.campaign_dir / "packets" / f"{stem}_{request_id}.json",
        db.campaign_dir / "packets" / f"{stem}_{request_id}.md",
    )


def v15_create_propose_request(
    db: AgentCampaignDB,
    slot_id: int,
    *,
    bootstrap: bool = False,
    rejection_reasons: list[str] | None = None,
) -> dict[str, Any]:
    config = v15_config(db)
    request_id = v15_next_request_id(db)
    bootstrap_group_id = db.get("bootstrap_group_id")
    if bootstrap and not bootstrap_group_id:
        bootstrap_group_id = f"boot_{stable_hash([db.campaign_dir, 'bootstrap'])}"
        db.set("bootstrap_group_id", bootstrap_group_id)
    parent_id, selected_path, uct_trace = v15_select_parent(db, bootstrap=bootstrap)
    v15_adjust_counter(db, v15_ancestor_ids(db, parent_id), "pending_subtree_count", +1)
    payload = {
        "schema_version": "genomeharness-propose-v15",
        "request_id": request_id,
        "request_type": "PROPOSE",
        "slot_id": int(slot_id),
        "bootstrap_group_id": bootstrap_group_id if bootstrap else None,
        "selected_parent_id": parent_id,
        "selected_path": selected_path,
        "uct_trace": uct_trace,
        "search_mode": "full_l3_async",
        "idle_slots": len([row for row in v15_slots(db) if row["status"] == "idle"]),
        "remaining_time": search_launch_window_status(db),
        "allowed_patch_fields": sorted(ALLOWED_PATCH_FIELDS),
        "forbidden_changes": ["split", "labels", "metric", "test", "trainer_code"],
        "root": proposal_payload_summary(db.get_node("n_0000")),
        "best_node": v15_best_completed_node(db),
        "leaderboard": v15_leaderboard(db, limit=10),
        "running_trials": v15_running_trials(db),
        "pending_requests": v15_pending_requests(db),
        "accepted_waiting_gpu": v15_waiting_gpu_requests(db),
        "duplicate_recipe_hashes": v15_recipe_hashes(db, limit=30),
        "rejection_reasons_for_replacement": rejection_reasons or [],
    }
    packet_json, packet_md = v15_request_packet_paths(db, request_id, "PROPOSE")
    packet_json.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")
    packet_md.write_text(
        "\n".join(
            [
                f"# GenomeHarness PROPOSE Request {request_id}",
                "",
                f"- Slot: `{slot_id}`",
                f"- Selected parent: `{parent_id}`",
                f"- Bootstrap group: `{bootstrap_group_id or 'none'}`",
                f"- Packet JSON: `{packet_json}`",
                "",
                "Return JSON with `responses`, where each response is tied to this request_id and slot_id.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    now = utc_now()
    db.conn.execute(
        """
        INSERT INTO proposal_requests
        (request_id, slot_id, request_type, status, bootstrap_group_id, selected_parent_id,
         selected_path_json, uct_trace_json, payload_json, rejection_reasons, timeout_seconds,
         idle_slot_created_at, created_at)
        VALUES (?, ?, 'PROPOSE', 'pending', ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            request_id,
            int(slot_id),
            bootstrap_group_id if bootstrap else None,
            parent_id,
            json.dumps(selected_path, sort_keys=True, default=str),
            json.dumps(uct_trace, sort_keys=True, default=str),
            json.dumps({**payload, "packet_json": str(packet_json), "packet_md": str(packet_md)}, sort_keys=True, default=str),
            "; ".join(rejection_reasons or []),
            v15_request_timeout(config),
            now,
            now,
        ),
    )
    db.conn.commit()
    v15_set_slot(db, slot_id, "pending_request", request_id=request_id)
    db.add_history("proposal_request", "created PROPOSE request", {"request_id": request_id, "slot_id": slot_id, "selected_parent_id": parent_id})
    return {"request_id": request_id, "slot_id": int(slot_id), "packet_json": str(packet_json), "packet_md": str(packet_md)}


def v15_slots(db: AgentCampaignDB) -> list[dict[str, Any]]:
    rows = db.conn.execute("SELECT * FROM search_slots ORDER BY slot_id").fetchall()
    return [dict(row) for row in rows]


def v15_pending_requests(db: AgentCampaignDB) -> list[dict[str, Any]]:
    rows = db.conn.execute(
        "SELECT request_id, slot_id, request_type, status, selected_parent_id, bootstrap_group_id, created_at FROM proposal_requests WHERE status='pending' ORDER BY slot_id"
    ).fetchall()
    return [dict(row) for row in rows]


def v15_waiting_gpu_requests(db: AgentCampaignDB) -> list[dict[str, Any]]:
    rows = db.conn.execute(
        "SELECT request_id, slot_id, request_type, status, selected_parent_id, accepted_node_id, created_at FROM proposal_requests WHERE status='accepted_waiting_gpu' ORDER BY slot_id"
    ).fetchall()
    return [dict(row) for row in rows]


def v15_running_trials(db: AgentCampaignDB) -> list[dict[str, Any]]:
    rows = db.conn.execute(
        "SELECT trial_id, node_id, status, started_at FROM trials WHERE protocol='search_train_val' AND status='running' ORDER BY started_at"
    ).fetchall()
    return [dict(row) for row in rows]


def v15_leaderboard(db: AgentCampaignDB, limit: int = 12) -> list[dict[str, Any]]:
    rows = db.conn.execute(
        """
        SELECT node_id, parent_id, proposal_name, primary_focus, val_mcc, mcts_n, mcts_w, mcts_q, status
        FROM nodes
        WHERE val_mcc IS NOT NULL
        ORDER BY val_mcc DESC, completed_at ASC
        LIMIT ?
        """,
        (int(limit),),
    ).fetchall()
    return [dict(row) for row in rows]


def v15_recipe_hashes(db: AgentCampaignDB, limit: int = 50) -> list[str]:
    rows = db.conn.execute("SELECT recipe_hash FROM recipes ORDER BY created_at DESC LIMIT ?", (int(limit),)).fetchall()
    return [str(row["recipe_hash"]) for row in rows]


def v15_has_pending_or_waiting_requests(db: AgentCampaignDB) -> bool:
    row = db.conn.execute(
        "SELECT COUNT(*) AS n FROM proposal_requests WHERE status IN ('pending', 'accepted_waiting_gpu')"
    ).fetchone()
    return bool(row and int(row["n"]) > 0)


def v15_bootstrap_focus_reserved(db: AgentCampaignDB, bootstrap_group_id: str, primary_focus: str) -> bool:
    rows = db.conn.execute(
        """
        SELECT payload_json
        FROM proposal_requests
        WHERE bootstrap_group_id=? AND status IN ('accepted_waiting_gpu', 'resolved')
        """,
        (bootstrap_group_id,),
    ).fetchall()
    for row in rows:
        payload = json.loads(row["payload_json"])
        accepted = payload.get("accepted_response") or {}
        if str(accepted.get("primary_focus", "")) == primary_focus:
            return True
    return False


def v15_bootstrap_duplicate_rejections(db: AgentCampaignDB, slot_id: int, bootstrap_group_id: str) -> int:
    row = db.conn.execute(
        """
        SELECT COUNT(*) AS n
        FROM proposal_requests
        WHERE slot_id=? AND bootstrap_group_id=? AND status='rejected'
          AND rejection_reasons LIKE '%duplicate bootstrap primary_focus%'
        """,
        (int(slot_id), bootstrap_group_id),
    ).fetchone()
    return int(row["n"]) if row else 0


def v15_validate_response(db: AgentCampaignDB, request: dict[str, Any], response: dict[str, Any]) -> tuple[bool, list[str], str | None]:
    reasons: list[str] = []
    required = {"request_id", "slot_id", "parent_node_id", "proposal_name", "primary_focus", "recipe_patch", "rationale"}
    missing = sorted(required - set(response))
    if missing:
        reasons.append(f"missing fields: {', '.join(missing)}")
    if response.get("request_id") != request["request_id"]:
        reasons.append("request_id mismatch")
    if int(response.get("slot_id", -1)) != int(request["slot_id"]):
        reasons.append("slot_id mismatch")
    if str(response.get("parent_node_id", "")) != str(request["selected_parent_id"]):
        reasons.append("parent_node_id must match selected parent")
    slot = v15_slot_row(db, int(request["slot_id"]))
    if not slot or slot["status"] != "pending_request" or slot["current_request_id"] != request["request_id"]:
        reasons.append("slot is not pending this request")
    parent_id = str(response.get("parent_node_id", ""))
    if parent_id and not db.node_exists(parent_id):
        reasons.append(f"parent node does not exist: {parent_id}")
    patch = response.get("recipe_patch")
    if not isinstance(patch, dict):
        reasons.append("recipe_patch must be an object")
        patch = {}
    if not patch:
        reasons.append("recipe_patch must contain at least one concrete change")
    illegal = sorted(set(patch) - ALLOWED_PATCH_FIELDS)
    if illegal:
        reasons.append(f"illegal recipe_patch fields: {', '.join(illegal)}")
    if any(key in patch for key in ("test", "split", "metric", "labels", "trainer_code")):
        reasons.append("forbidden protocol/data field in recipe_patch")
    reasons.extend(validate_disabled_adaptation(patch, ""))
    disabled_fields = sorted(set(patch) & DISABLED_SEARCH_PATCH_FIELDS)
    if disabled_fields:
        reasons.append(f"disabled search patch fields: {', '.join(disabled_fields)}")
    for numeric_key in ("learning_rate", "weight_decay", "epochs", "warmup_ratio", "lora_dropout", "layerwise_lr_decay", "classifier_dropout"):
        if numeric_key in patch:
            try:
                value = float(patch[numeric_key])
            except Exception:
                reasons.append(f"{numeric_key} must be numeric")
                continue
            if numeric_key == "learning_rate" and value <= 0:
                reasons.append("learning_rate must be positive")
            if numeric_key in {"weight_decay", "warmup_ratio", "lora_dropout"} and value < 0:
                reasons.append(f"{numeric_key} must be non-negative")
            if numeric_key == "epochs" and not (0 < value <= MAX_EFFECTIVE_TRAIN_EPOCHS):
                reasons.append(f"epochs must be >0 and <= {MAX_EFFECTIVE_TRAIN_EPOCHS:g}")
    for integer_key in ("warmup_steps", "max_steps", "per_device_train_batch_size", "per_device_eval_batch_size", "gradient_accumulation_steps", "lora_r", "lora_alpha"):
        if integer_key in patch:
            try:
                value = int(patch[integer_key])
            except Exception:
                reasons.append(f"{integer_key} must be an integer")
                continue
            if integer_key == "warmup_steps" and value < 0:
                reasons.append("warmup_steps must be non-negative")
            elif integer_key != "warmup_steps" and value <= 0:
                reasons.append(f"{integer_key} must be positive")
    focus = str(response.get("primary_focus", "")).strip()
    if not focus:
        reasons.append("primary_focus must be non-empty")
    bootstrap_group_id = request.get("bootstrap_group_id")
    if bootstrap_group_id and focus:
        retry_count = v15_bootstrap_duplicate_rejections(db, int(request["slot_id"]), str(bootstrap_group_id))
        max_retries = config_int(v15_config(db), "max_bootstrap_focus_retries", 2)
        if retry_count < max_retries and v15_bootstrap_focus_reserved(db, str(bootstrap_group_id), focus):
            reasons.append(f"duplicate bootstrap primary_focus: {focus}")
    parent_effective = db.effective_patch_for_node(parent_id) if parent_id else {}
    effective_patch = {**parent_effective, **patch}
    if parent_id and effective_patch == parent_effective:
        reasons.append("recipe_patch does not change the selected parent recipe")
    recipe_hash = stable_hash(effective_patch)
    if db.recipe_hash_exists(recipe_hash):
        reasons.append("duplicate recipe hash")
    existing_rows = db.conn.execute("SELECT payload_json FROM recipes").fetchall()
    for row in existing_rows:
        try:
            if json.loads(row["payload_json"]) == effective_patch:
                reasons.append("duplicate effective recipe")
                break
        except Exception:
            continue
    return not reasons, reasons, recipe_hash


def v15_create_child_node(db: AgentCampaignDB, request: dict[str, Any], response: dict[str, Any], recipe_hash: str) -> str:
    parent_id = str(response["parent_node_id"])
    node_id = db.next_node_id()
    patch_delta = dict(response.get("recipe_patch") or {})
    effective_patch = db.compose_effective_patch(parent_id, patch_delta)
    payload = {
        "node_id": node_id,
        "parent_id": parent_id,
        "proposal_name": response.get("proposal_name"),
        "primary_focus": response.get("primary_focus"),
        "recipe_patch": effective_patch,
        "recipe_patch_delta": patch_delta,
        "request_id": request["request_id"],
        "slot_id": int(request["slot_id"]),
        "rationale": response.get("rationale"),
    }
    now = utc_now()
    db.conn.execute(
        """
        INSERT INTO nodes
        (node_id, parent_id, recipe_hash, status, proposal_name, primary_focus, payload_json, created_at)
        VALUES (?, ?, ?, 'accepted_waiting_gpu', ?, ?, ?, ?)
        """,
        (
            node_id,
            parent_id,
            recipe_hash,
            response.get("proposal_name"),
            response.get("primary_focus"),
            json.dumps(payload, sort_keys=True, default=str),
            now,
        ),
    )
    db.conn.execute(
        """
        INSERT INTO recipes (recipe_hash, node_id, payload_json, created_at)
        VALUES (?, ?, ?, ?)
        """,
        (recipe_hash, node_id, json.dumps(effective_patch, sort_keys=True, default=str), now),
    )
    db.conn.execute(
        """
        INSERT INTO proposals
        (proposal_id, event_id, node_id, parent_id, recipe_hash, status, reject_reasons, payload_json, created_at)
        VALUES (?, ?, ?, ?, ?, 'accepted', '', ?, ?)
        """,
        (
            f"prop_{stable_hash([request['request_id'], node_id, response])}",
            request["request_id"],
            node_id,
            parent_id,
            recipe_hash,
            json.dumps(response, sort_keys=True, default=str),
            now,
        ),
    )
    db.conn.commit()
    return node_id


def v15_update_request_payload(db: AgentCampaignDB, request_id: str, updates: dict[str, Any]) -> None:
    row = db.conn.execute("SELECT payload_json FROM proposal_requests WHERE request_id=?", (request_id,)).fetchone()
    payload = json.loads(row["payload_json"]) if row else {}
    payload.update(updates)
    db.conn.execute("UPDATE proposal_requests SET payload_json=? WHERE request_id=?", (json.dumps(payload, sort_keys=True, default=str), request_id))
    db.conn.commit()


def v15_mark_request_rejected_and_replace(db: AgentCampaignDB, request: dict[str, Any], reasons: list[str]) -> dict[str, Any]:
    v15_adjust_counter(db, v15_ancestor_ids(db, str(request["selected_parent_id"])), "pending_subtree_count", -1)
    db.conn.execute(
        "UPDATE proposal_requests SET status='rejected', rejection_reasons=?, resolved_at=? WHERE request_id=?",
        ("; ".join(reasons), utc_now(), request["request_id"]),
    )
    db.conn.commit()
    db.add_history("proposal_request", "proposal rejected", {"request_id": request["request_id"], "reasons": reasons})
    replacement = v15_create_propose_request(db, int(request["slot_id"]), bootstrap=bool(request.get("bootstrap_group_id")), rejection_reasons=reasons)
    return {"status": "REJECTED_REPLACED", "replacement": replacement, "reasons": reasons}


def v15_accept_response(db: AgentCampaignDB, request: dict[str, Any], response: dict[str, Any], recipe_hash: str) -> dict[str, Any]:
    node_id = v15_create_child_node(db, request, response, recipe_hash)
    v15_update_request_payload(db, request["request_id"], {"accepted_response": response})
    db.conn.execute(
        "UPDATE proposal_requests SET status='accepted_waiting_gpu', accepted_node_id=?, resolved_at=? WHERE request_id=?",
        (node_id, utc_now(), request["request_id"]),
    )
    db.conn.commit()
    v15_set_slot(db, int(request["slot_id"]), "accepted_waiting_gpu", request_id=request["request_id"])
    db.add_history("proposal_request", "proposal accepted waiting for GPU", {"request_id": request["request_id"], "node_id": node_id})
    return {"status": "ACCEPTED_WAITING_GPU", "node_id": node_id, "request_id": request["request_id"]}


def v15_full_search_recipe(db: AgentCampaignDB, node_row: dict[str, Any], slot_id: int, trial_dir: Path) -> Recipe:
    recipe = recipe_from_node_payload(
        node_row=node_row,
        config=v15_config(db),
        fidelity="level3",
        seed=42,
        trial_dir=trial_dir,
    )
    return recipe


def v15_start_node_trial(db: AgentCampaignDB, node_id: str, slot_id: int, gpu_ids: list[str]) -> SearchTrialHandle:
    config = v15_config(db)
    dry_run = not config_bool(config, "execute", False)
    python_executable = Path(config.get("python", str(DEFAULT_CONDA_PYTHON)))
    node_row = db.get_node(node_id)
    if node_row is None:
        raise ValueError(f"node not found: {node_id}")
    if not db.get("search_launch_started_at"):
        launch_started_at = utc_now()
        cap_seconds = parse_duration_seconds(config.get("search_active_wall_time_cap"), 3600.0)
        launch_start = parse_utc_timestamp(launch_started_at) or datetime.now(timezone.utc)
        deadline = datetime.fromtimestamp(launch_start.timestamp() + cap_seconds, tz=timezone.utc)
        db.set("search_launch_started_at", launch_started_at)
        db.set("search_launch_deadline_at", deadline.isoformat(timespec="seconds"))
    trial_count = db.conn.execute("SELECT COUNT(*) AS n FROM trials").fetchone()["n"]
    trial_id = f"t_{int(trial_count) + 1:04d}_{node_id}_search_s42"
    trial_dir = db.campaign_dir / "trials" / trial_id
    recipe = v15_full_search_recipe(db, node_row, slot_id, trial_dir)
    recipe_path = trial_dir / "recipe.json"
    write_recipe(recipe, recipe_path)
    lease_id = db.create_resource_lease(
        trial_id=trial_id,
        gpu_ids=gpu_ids,
        payload={"phase": "RUNNING", "slot_id": slot_id, "policy": config.get("gpus", "auto")},
    )
    metadata = {
        "node_id": node_id,
        "slot_id": slot_id,
        "protocol": "search_train_val",
        "search_mode": "full_l3_async",
        "cuda_visible_devices": ",".join(gpu_ids) if gpu_ids else None,
        "resource_lease_id": lease_id,
    }
    db.conn.execute(
        "UPDATE nodes SET status='running', launched_at=? WHERE node_id=?",
        (utc_now(), node_id),
    )
    db.conn.commit()
    v15_set_slot(db, slot_id, "running", trial_id=trial_id)
    try:
        proc, record, started = start_trial_process(
            recipe=recipe,
            recipe_path=recipe_path,
            trial_dir=trial_dir,
            dry_run=dry_run,
            python_executable=python_executable,
            cuda_visible_devices=",".join(gpu_ids) if gpu_ids else None,
            metadata=metadata,
        )
    except Exception:
        db.release_resource_lease(lease_id)
        v15_set_slot(db, slot_id, "idle")
        db.conn.execute("UPDATE nodes SET status='failed' WHERE node_id=?", (node_id,))
        db.conn.commit()
        raise
    db.insert_trial_record(
        node_id=node_id,
        trial_id=trial_id,
        record=record.__dict__,
        fidelity="full",
        seed=42,
        protocol="search_train_val",
    )
    v15_adjust_counter(db, v15_ancestor_ids(db, node_id), "running_subtree_count", +1)
    return SearchTrialHandle(node_id=node_id, fidelity="full", trial_id=trial_id, lease_id=lease_id, proc=proc, record=record, started=started)


def v15_complete_search_trial(db: AgentCampaignDB, handle: SearchTrialHandle, slot_id: int) -> None:
    try:
        record = handle.record if handle.proc is None else finish_trial_process(proc=handle.proc, record=handle.record, started=handle.started)
    finally:
        db.release_resource_lease(handle.lease_id)
    record_payload = record.__dict__
    db.insert_trial_record(
        node_id=handle.node_id,
        trial_id=handle.trial_id,
        record=record_payload,
        fidelity="full",
        seed=42,
        protocol="search_train_val",
    )
    v15_adjust_counter(db, v15_ancestor_ids(db, handle.node_id), "running_subtree_count", -1)
    status = record_payload.get("status")
    val_mcc = v15_validation_mcc(record_payload)
    if status in {"completed", "dry_run"} and val_mcc is not None:
        db.conn.execute(
            "UPDATE nodes SET status='completed', val_mcc=?, completed_at=? WHERE node_id=?",
            (val_mcc, utc_now(), handle.node_id),
        )
        db.conn.commit()
        v15_backprop_reward(db, handle.node_id, val_mcc)
        best = v15_best_completed_node(db)
        if best:
            db.set("best_node_id", best["node_id"])
            db.set("best_level3_mcc", best["val_mcc"])
    elif status in {"completed", "dry_run"}:
        db.conn.execute("UPDATE nodes SET status='metric_failed', completed_at=? WHERE node_id=?", (utc_now(), handle.node_id))
        db.conn.commit()
        db.add_history("metric", "validation MCC missing; no backprop", {"trial_id": handle.trial_id, "node_id": handle.node_id})
    else:
        db.conn.execute("UPDATE nodes SET status='failed', completed_at=? WHERE node_id=?", (utc_now(), handle.node_id))
        db.conn.commit()
    v15_set_slot(db, slot_id, "idle")
    db.add_history("trial", "v15 search trial terminal", {"trial_id": handle.trial_id, "node_id": handle.node_id, "status": status, "val_mcc": val_mcc})


def v15_ready_waiting_requests(db: AgentCampaignDB) -> list[dict[str, Any]]:
    rows = db.conn.execute(
        """
        SELECT *
        FROM proposal_requests
        WHERE status='accepted_waiting_gpu'
        ORDER BY created_at, request_id
        """
    ).fetchall()
    return [dict(row) for row in rows]


def v15_launch_waiting_requests(db: AgentCampaignDB, handles: dict[str, tuple[int, SearchTrialHandle]]) -> None:
    if search_launch_window_status(db)["closed"]:
        return
    waiting = v15_ready_waiting_requests(db)
    if not waiting:
        return
    try:
        assignments = search_trial_gpu_assignments(v15_config(db), len(waiting), db=db)
    except GPUAutodetectError as exc:
        db.add_history("scheduler", "no eligible GPU for accepted v15 proposal yet", {"reason": str(exc)})
        return
    if not assignments:
        return
    for request, gpu_ids in zip(waiting, assignments):
        node_id = str(request["accepted_node_id"] or "")
        if not node_id:
            continue
        slot_id = int(request["slot_id"])
        selected_parent = str(request["selected_parent_id"])
        v15_adjust_counter(db, v15_ancestor_ids(db, selected_parent), "pending_subtree_count", -1)
        handle = v15_start_node_trial(db, node_id, slot_id, gpu_ids)
        handles[handle.trial_id] = (slot_id, handle)
        db.conn.execute(
            "UPDATE proposal_requests SET status='resolved', resolved_at=? WHERE request_id=?",
            (utc_now(), request["request_id"]),
        )
        db.conn.commit()
        db.add_history("scheduler", "launched accepted v15 proposal", {"request_id": request["request_id"], "node_id": node_id, "slot_id": slot_id, "gpus": gpu_ids})


def v15_cancel_pending_request(db: AgentCampaignDB, request: dict[str, Any], status: str, reason: str) -> None:
    if request["status"] == "pending":
        v15_adjust_counter(db, v15_ancestor_ids(db, str(request["selected_parent_id"])), "pending_subtree_count", -1)
    db.conn.execute(
        "UPDATE proposal_requests SET status=?, rejection_reasons=?, resolved_at=? WHERE request_id=?",
        (status, reason, utc_now(), request["request_id"]),
    )
    db.conn.commit()
    slot = v15_slot_row(db, int(request["slot_id"]))
    if slot and slot.get("current_request_id") == request["request_id"] and slot.get("status") != "running":
        v15_set_slot(db, int(request["slot_id"]), "idle")


def v15_handle_request_timeouts(db: AgentCampaignDB) -> None:
    config = v15_config(db)
    now_dt = datetime.now(timezone.utc)
    timeout_seconds = v15_request_timeout(config)
    rows = db.conn.execute(
        "SELECT * FROM proposal_requests WHERE status='pending' AND request_type='PROPOSE'"
    ).fetchall()
    for row in rows:
        request = dict(row)
        created = parse_utc_timestamp(request["created_at"])
        if created is None:
            continue
        if (now_dt - created).total_seconds() >= timeout_seconds:
            v15_cancel_pending_request(db, request, "timeout", "proposal_request_timeout")
            if not search_launch_window_status(db)["closed"]:
                v15_create_propose_request(db, int(request["slot_id"]), bootstrap=bool(request.get("bootstrap_group_id")), rejection_reasons=["previous request timed out"])


def v15_cancel_pending_for_deadline(db: AgentCampaignDB) -> None:
    rows = db.conn.execute(
        "SELECT * FROM proposal_requests WHERE status IN ('pending', 'accepted_waiting_gpu') AND request_type='PROPOSE'"
    ).fetchall()
    for row in rows:
        request = dict(row)
        if request["status"] in {"pending", "accepted_waiting_gpu"}:
            v15_adjust_counter(db, v15_ancestor_ids(db, str(request["selected_parent_id"])), "pending_subtree_count", -1)
        db.conn.execute(
            "UPDATE proposal_requests SET status='expired_due_to_deadline', rejection_reasons=?, resolved_at=? WHERE request_id=?",
            ("search launch deadline reached", utc_now(), request["request_id"]),
        )
        if request.get("accepted_node_id"):
            db.conn.execute("UPDATE nodes SET status='cancelled' WHERE node_id=?", (request["accepted_node_id"],))
        slot = v15_slot_row(db, int(request["slot_id"]))
        if slot and slot.get("current_request_id") == request["request_id"] and slot.get("status") != "running":
            v15_set_slot(db, int(request["slot_id"]), "idle")
    db.conn.commit()


def v15_running_slot_count(db: AgentCampaignDB) -> int:
    row = db.conn.execute("SELECT COUNT(*) AS n FROM search_slots WHERE status='running'").fetchone()
    return int(row["n"]) if row else 0


def v15_busy_slot_count(db: AgentCampaignDB) -> int:
    row = db.conn.execute("SELECT COUNT(*) AS n FROM search_slots WHERE status IN ('running','pending_request','accepted_waiting_gpu')").fetchone()
    return int(row["n"]) if row else 0


def v15_create_requests_for_idle_slots(db: AgentCampaignDB) -> None:
    if search_launch_window_status(db)["closed"]:
        return
    config = v15_config(db)
    rows = db.conn.execute("SELECT * FROM search_slots WHERE status='idle' ORDER BY slot_id").fetchall()
    for row in rows:
        slot_id = int(row["slot_id"])
        if slot_id == 0 and not v15_any_search_trial_started(db):
            continue
        bootstrap = bool(db.get("bootstrap_open", False)) and v15_completed_reward_count(db) == 0
        v15_create_propose_request(db, slot_id, bootstrap=bootstrap)
        if v15_busy_slot_count(db) >= v15_target_slots(config):
            break


def v15_any_search_trial_started(db: AgentCampaignDB) -> bool:
    row = db.conn.execute("SELECT COUNT(*) AS n FROM trials WHERE protocol='search_train_val'").fetchone()
    return bool(row and int(row["n"]) > 0)


def v15_launch_root_if_needed(db: AgentCampaignDB, handles: dict[str, tuple[int, SearchTrialHandle]]) -> None:
    db.ensure_root_node()
    row = db.conn.execute("SELECT COUNT(*) AS n FROM trials WHERE node_id='n_0000' AND protocol='search_train_val'").fetchone()
    if row and int(row["n"]) > 0:
        return
    try:
        assignments = search_trial_gpu_assignments(v15_config(db), 1, db=db)
    except GPUAutodetectError as exc:
        db.add_history("scheduler", "root launch waiting for eligible GPU", {"reason": str(exc)})
        return
    if not assignments:
        return
    v15_adjust_counter(db, v15_ancestor_ids(db, "n_0000"), "running_subtree_count", +0)
    handle = v15_start_node_trial(db, "n_0000", 0, assignments[0])
    handles[handle.trial_id] = (0, handle)
    db.set("bootstrap_open", True)
    for slot_id in range(1, v15_target_slots(v15_config(db))):
        slot = v15_slot_row(db, slot_id)
        if slot and slot["status"] == "idle":
            v15_create_propose_request(db, slot_id, bootstrap=True)


def v15_freeze_request_row(db: AgentCampaignDB) -> dict[str, Any] | None:
    row = db.conn.execute(
        "SELECT * FROM proposal_requests WHERE request_type='FREEZE' AND status='pending' ORDER BY created_at DESC LIMIT 1"
    ).fetchone()
    return dict(row) if row else None


def v15_create_freeze_request(db: AgentCampaignDB) -> None:
    if v15_freeze_request_row(db):
        return
    best = v15_best_completed_node(db)
    if best is None:
        db.set_phase("FAILED")
        db.add_history("freeze", "failed: no completed node with validation MCC available to freeze", {})
        return
    request_id = v15_next_request_id(db)
    packet_json, packet_md = v15_request_packet_paths(db, request_id, "FREEZE")
    payload = {
        "schema_version": "genomeharness-freeze-v15",
        "request_id": request_id,
        "request_type": "FREEZE",
        "default_recommendation": best["node_id"],
        "leaderboard": v15_leaderboard(db, limit=30),
        "completed_nodes_only": True,
        "forbidden": ["test_access", "recipe_mutation", "new_search_launch"],
    }
    packet_json.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")
    packet_md.write_text(
        f"# GenomeHarness FREEZE Request {request_id}\n\n"
        f"- Default recommendation: `{best['node_id']}`\n"
        f"- Packet JSON: `{packet_json}`\n",
        encoding="utf-8",
    )
    now = utc_now()
    db.conn.execute(
        """
        INSERT INTO proposal_requests
        (request_id, slot_id, request_type, status, selected_parent_id, payload_json, timeout_seconds, created_at)
        VALUES (?, -1, 'FREEZE', 'pending', ?, ?, ?, ?)
        """,
        (
            request_id,
            best["node_id"],
            json.dumps({**payload, "packet_json": str(packet_json), "packet_md": str(packet_md)}, sort_keys=True, default=str),
            v15_freeze_timeout(v15_config(db)),
            now,
        ),
    )
    db.conn.commit()
    db.set_phase("FREEZE")
    db.add_history("freeze", "FREEZE request created", {"request_id": request_id, "default_node_id": best["node_id"]})


def v15_apply_freeze(db: AgentCampaignDB, request: dict[str, Any], selected_node_id: str | None, reason: str | None, *, timeout_default: bool = False) -> dict[str, Any]:
    payload = json.loads(request["payload_json"])
    default_node_id = str(payload.get("default_recommendation") or request.get("selected_parent_id") or "")
    selected = selected_node_id or default_node_id
    node = db.get_node(selected)
    if node is None or node["status"] != "completed" or node.get("val_mcc") is None:
        raise ValueError(f"FREEZE selected node must be a completed search node with validation MCC: {selected}")
    if selected != default_node_id and not (reason and reason.strip()):
        raise ValueError("FREEZE override requires an explicit validation/protocol reason")
    decision_id = v15_next_freeze_decision_id(db)
    db.conn.execute(
        """
        INSERT INTO freeze_decisions
        (decision_id, request_id, selected_node_id, default_node_id, is_override, override_reason,
         freeze_timeout_default_used, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            decision_id,
            request["request_id"],
            selected,
            default_node_id,
            1 if selected != default_node_id else 0,
            reason or "",
            1 if timeout_default else 0,
            utc_now(),
        ),
    )
    db.conn.execute(
        "UPDATE proposal_requests SET status='resolved', resolved_at=? WHERE request_id=?",
        (utc_now(), request["request_id"]),
    )
    db.conn.commit()
    db.set("frozen_node_id", selected)
    db.set_phase("CONFIRMATION")
    db.add_history("freeze", "node frozen for confirmation", {"selected_node_id": selected, "default_node_id": default_node_id, "timeout_default": timeout_default})
    return {"status": "FROZEN_FOR_CONFIRMATION", "frozen_node_id": selected, **db.status()}


def v15_handle_freeze_timeout(db: AgentCampaignDB) -> None:
    request = v15_freeze_request_row(db)
    if not request:
        return
    created = parse_utc_timestamp(request["created_at"])
    if created is None:
        return
    if (datetime.now(timezone.utc) - created).total_seconds() >= v15_freeze_timeout(v15_config(db)):
        v15_apply_freeze(db, request, None, "freeze_request_timeout_default_used", timeout_default=True)


def v15_recompute_counters(db: AgentCampaignDB) -> None:
    db.conn.execute("UPDATE nodes SET pending_subtree_count=0, running_subtree_count=0")
    rows = db.conn.execute(
        "SELECT * FROM proposal_requests WHERE status IN ('pending', 'accepted_waiting_gpu') AND request_type='PROPOSE'"
    ).fetchall()
    for row in rows:
        selected = str(dict(row).get("selected_parent_id") or "")
        v15_adjust_counter(db, v15_ancestor_ids(db, selected), "pending_subtree_count", +1)
    rows = db.conn.execute(
        """
        SELECT node_id FROM trials
        WHERE protocol='search_train_val' AND status='running'
        """
    ).fetchall()
    for row in rows:
        v15_adjust_counter(db, v15_ancestor_ids(db, str(row["node_id"])), "running_subtree_count", +1)
    db.conn.commit()


def v15_process_finished_handles(db: AgentCampaignDB, handles: dict[str, tuple[int, SearchTrialHandle]]) -> None:
    for trial_id, (slot_id, handle) in list(handles.items()):
        if handle.proc is None or handle.proc.poll() is not None:
            v15_complete_search_trial(db, handle, slot_id)
            handles.pop(trial_id, None)


def v15_running_db_count(db: AgentCampaignDB) -> int:
    row = db.conn.execute(
        "SELECT COUNT(*) AS n FROM trials WHERE protocol='search_train_val' AND status='running'"
    ).fetchone()
    return int(row["n"]) if row else 0


def v15_runner_loop(campaign_arg: str | Path, poll_seconds: float = 2.0) -> None:
    campaign_dir, _ = resolve_campaign_paths(campaign_arg)
    db = AgentCampaignDB(campaign_dir)
    handles: dict[str, tuple[int, SearchTrialHandle]] = {}
    try:
        db.set("runner_pid", os.getpid())
        db.set("runner_backend", db.get("runner_backend", "foreground"))
        db.add_history("runner", "GenomeHarness v15 runner loop started", {"pid": os.getpid()})
        while True:
            db.heartbeat()
            phase = db.phase()
            if phase in TERMINAL_PHASES:
                break
            if phase in {"INIT", "PREFLIGHT_PASSED"}:
                v15_init_slots(db)
                db.ensure_root_node()
                db.set("current_search_phase", "full_l3_async")
                db.set_phase("RUNNING")
                phase = "RUNNING"
            if phase == "RUNNING":
                v15_process_finished_handles(db, handles)
                launch_window = search_launch_window_status(db)
                if launch_window["closed"]:
                    v15_cancel_pending_for_deadline(db)
                    db.set_phase("DRAINING")
                    db.add_history("scheduler", "v15 deadline reached; entered DRAINING", launch_window)
                    continue
                v15_handle_request_timeouts(db)
                v15_launch_root_if_needed(db, handles)
                v15_launch_waiting_requests(db, handles)
                v15_create_requests_for_idle_slots(db)
                v15_process_finished_handles(db, handles)
            elif phase == "DRAINING":
                v15_process_finished_handles(db, handles)
                if handles or v15_running_db_count(db) > 0:
                    time.sleep(max(0.1, min(float(poll_seconds), 2.0)))
                    continue
                v15_create_freeze_request(db)
            elif phase == "FREEZE":
                v15_handle_freeze_timeout(db)
            elif phase in {"CONFIRMATION", "FINAL", "CONFIRMATION_RUNNING", "FINAL_RUNNING"}:
                run_confirmation_and_final(db)
            time.sleep(max(0.1, min(float(poll_seconds), 2.0)))
    finally:
        db.close()


def v15_actionable_status(db: AgentCampaignDB) -> str | None:
    if db.phase() in TERMINAL_PHASES:
        return db.phase()
    freeze = v15_freeze_request_row(db)
    if freeze:
        return "FREEZE"
    row = db.conn.execute(
        "SELECT COUNT(*) AS n FROM proposal_requests WHERE request_type='PROPOSE' AND status='pending'"
    ).fetchone()
    if row and int(row["n"]) > 0:
        return "PROPOSE"
    return None


def v15_submit_freeze(db: AgentCampaignDB, payload: dict[str, Any]) -> dict[str, Any]:
    request = v15_freeze_request_row(db)
    if request is None:
        return {"status": "STALE_FREEZE", "reason": "no pending FREEZE request", **db.status()}
    if payload.get("request_id") != request["request_id"]:
        return {"status": "STALE_FREEZE", "reason": "request_id mismatch", **db.status()}
    selected = payload.get("selected_node_id") or payload.get("selected_node") or payload.get("node_id")
    reason = payload.get("override_reason") or payload.get("rationale")
    return v15_apply_freeze(db, request, str(selected) if selected else None, str(reason) if reason else None)


def v15_submit_proposals(campaign_arg: str | Path, proposal_path: str | Path) -> dict[str, Any]:
    campaign_dir, _ = resolve_campaign_paths(campaign_arg)
    payload = json.loads(Path(proposal_path).read_text(encoding="utf-8"))
    db = AgentCampaignDB(campaign_dir)
    try:
        if payload.get("request_type") == "FREEZE" or "selected_node_id" in payload:
            return v15_submit_freeze(db, payload)
        responses = payload.get("responses", payload.get("proposals"))
        if responses is None and {"request_id", "slot_id", "parent_node_id", "recipe_patch"} <= set(payload):
            responses = [payload]
        if not isinstance(responses, list):
            raise ValueError("v15 proposal JSON requires `responses` list")
        top_request_id = str(payload.get("request_id", ""))
        results: list[dict[str, Any]] = []
        for response in responses:
            if not isinstance(response, dict):
                results.append({"status": "REJECTED", "reasons": ["response must be an object"]})
                continue
            response = dict(response)
            if top_request_id and not response.get("request_id"):
                response["request_id"] = top_request_id
            request_id = str(response.get("request_id", ""))
            row = db.conn.execute("SELECT * FROM proposal_requests WHERE request_id=?", (request_id,)).fetchone()
            if not row:
                results.append({"request_id": request_id, "status": "STALE_PROPOSAL", "reason": "request not found"})
                continue
            request = dict(row)
            if "slot_id" not in response:
                response["slot_id"] = int(request["slot_id"])
            if request["status"] == "expired_due_to_deadline":
                results.append({"request_id": request_id, "status": "EXPIRED", "reason": "expired_due_to_deadline"})
                continue
            if request["status"] != "pending":
                results.append({"request_id": request_id, "status": "STALE_PROPOSAL", "reason": f"request status is {request['status']}"})
                continue
            if search_launch_window_status(db)["closed"]:
                v15_cancel_pending_request(db, request, "expired_due_to_deadline", "search launch deadline reached")
                results.append({"request_id": request_id, "status": "EXPIRED", "reason": "expired_due_to_deadline"})
                continue
            ok, reasons, recipe_hash = v15_validate_response(db, request, response)
            if ok and recipe_hash:
                results.append(v15_accept_response(db, request, response, recipe_hash))
            else:
                results.append(v15_mark_request_rejected_and_replace(db, request, reasons))
        return {"status": "SUBMITTED", "results": results, **db.status()}
    finally:
        db.close()


def freeze_best_for_confirmation(db: AgentCampaignDB, reason: dict[str, Any], node_id: str | None = None) -> None:
    refresh_best_level3(db)
    frozen_node_id = node_id or best_available_node_for_freeze(db)
    db.set("frozen_node_id", frozen_node_id)
    db.set_phase("CONFIRMATION_RUNNING")
    db.add_history("confirmation", "search stop triggered; frozen best node", {"frozen_node_id": frozen_node_id, **reason})


def next_trial_index(db: AgentCampaignDB, offset: int = 1) -> int:
    row = db.conn.execute("SELECT COUNT(*) AS n FROM trials").fetchone()
    return int(row["n"]) + offset


def stdout_has_consecutive_zero_eval_mcc(stdout_path: Path, *, required: int = 2) -> bool:
    if not stdout_path.exists():
        return False
    try:
        lines = stdout_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception:
        return False
    consecutive = 0
    markers = ("'eval_matthews_correlation':", '"eval_matthews_correlation":')
    for line in lines:
        marker = next((item for item in markers if item in line), None)
        if marker is None:
            continue
        fragment = line.split(marker, 1)[1].split(",", 1)[0].split("}", 1)[0].strip()
        try:
            value = float(fragment)
        except Exception:
            continue
        if abs(value) <= 1e-12:
            consecutive += 1
            if consecutive >= required:
                return True
        else:
            consecutive = 0
    return False


def run_managed_trial_specs(
    db: AgentCampaignDB,
    specs: list[ManagedTrialSpec],
    *,
    phase: str,
    dry_run: bool,
    python_executable: Path,
) -> list[dict[str, Any]]:
    if not specs:
        return []
    config = db.get("config", {}) or {}
    pending = list(specs)
    completed: list[dict[str, Any]] = []
    heartbeat_interval = config_int(config, "runner_trial_heartbeat_interval_seconds", 60)
    collapse_check_interval = config_int(config, "confirmation_collapse_check_interval_seconds", 30)
    while pending:
        assignments = final_trial_gpu_assignments(config, len(pending), db=db)
        selected = pending[: len(assignments)]
        if not selected:
            break
        pending = pending[len(selected) :]
        running: list[tuple[ManagedTrialSpec, str, Any, float]] = []
        db.add_history(
            "scheduler",
            f"parallel {phase.lower()} trial batch",
            {
                "phase": phase,
                "trials": len(selected),
                "trial_ids": [spec.trial_id for spec in selected],
                "gpu_assignments": assignments,
            },
        )
        try:
            for spec, gpu_ids in zip(selected, assignments):
                write_recipe(spec.recipe, spec.recipe_path)
                lease_id = db.create_resource_lease(
                    trial_id=spec.trial_id,
                    gpu_ids=gpu_ids,
                    payload={
                        **spec.lease_payload,
                        "phase": phase,
                        "policy": config.get("gpus", "auto"),
                        "allow_high_utilization": config_bool(
                            config, "allow_high_utilization", bool(DEFAULT_CONTROL_CONFIG["allow_high_utilization"])
                        ),
                        "max_gpu_utilization_percent": config_int(
                            config,
                            "max_gpu_utilization_percent",
                            int(DEFAULT_CONTROL_CONFIG["max_gpu_utilization_percent"]),
                        ),
                        "max_search_gpus": config_int(
                            config, "max_search_gpus", int(DEFAULT_CONTROL_CONFIG["max_search_gpus"])
                        ),
                    },
                )
                cuda_visible_devices = ",".join(gpu_ids) if gpu_ids else None
                metadata = {
                    **spec.metadata,
                    "node_id": spec.node_id,
                    "fidelity": spec.fidelity,
                    "protocol": spec.protocol,
                    "resource_lease_id": lease_id,
                    "cuda_visible_devices": cuda_visible_devices,
                }
                proc, record, started = start_trial_process(
                    recipe=spec.recipe,
                    recipe_path=spec.recipe_path,
                    trial_dir=spec.trial_dir,
                    dry_run=dry_run,
                    python_executable=python_executable,
                    cuda_visible_devices=cuda_visible_devices,
                    env_overrides=spec.env_overrides,
                    metadata=metadata,
                )
                running.append((spec, lease_id, (proc, record), started))
            next_heartbeat = time.time() + max(1.0, heartbeat_interval)
            next_collapse_check = time.time() + max(1.0, collapse_check_interval)
            early_stopped: set[str] = set()
            while running:
                for spec, lease_id, process_record, started in list(running):
                    proc, record = process_record
                    if proc is None or proc.poll() is not None:
                        if proc is not None:
                            record = finish_trial_process(proc=proc, record=record, started=started)
                        if spec.trial_id in early_stopped:
                            record.status = "failed"
                            record.error = "Early stopped after consecutive eval_matthews_correlation=0 during confirmation"
                            record.metadata = {
                                **(record.metadata or {}),
                                "early_stopped_collapse": True,
                            }
                        db.release_resource_lease(lease_id)
                        record_payload = record.__dict__
                        db.insert_trial_record(
                            node_id=spec.node_id,
                            trial_id=spec.trial_id,
                            record=record_payload,
                            fidelity=spec.fidelity,
                            seed=spec.seed,
                            protocol=spec.protocol,
                        )
                        completed.append(
                            {
                                "trial_id": spec.trial_id,
                                "node_id": spec.node_id,
                                "seed": spec.seed,
                                "protocol": spec.protocol,
                                "fidelity": spec.fidelity,
                                "record": record_payload,
                            }
                        )
                        running.remove((spec, lease_id, process_record, started))
                if not running:
                    break
                now = time.time()
                if now >= next_heartbeat:
                    db.heartbeat()
                    next_heartbeat = now + max(1.0, heartbeat_interval)
                if phase == "CONFIRMATION" and now >= next_collapse_check:
                    for spec, _lease_id, process_record, _started in list(running):
                        proc, record = process_record
                        if proc is None or proc.poll() is not None or spec.trial_id in early_stopped:
                            continue
                        stdout_path = Path(record.stdout_path) if record.stdout_path else spec.trial_dir / "stdout.log"
                        if stdout_has_consecutive_zero_eval_mcc(stdout_path):
                            early_stopped.add(spec.trial_id)
                            db.add_history(
                                "confirmation",
                                "early stopped collapsed confirmation trial",
                                {
                                    "trial_id": spec.trial_id,
                                    "node_id": spec.node_id,
                                    "seed": spec.seed,
                                    "protocol": spec.protocol,
                                },
                            )
                            proc.terminate()
                    next_collapse_check = now + max(1.0, collapse_check_interval)
                time.sleep(1.0)
        except BaseException:
            for spec, lease_id, process_record, _started in running:
                proc, _record = process_record
                if proc is not None and proc.poll() is None:
                    proc.terminate()
                db.release_resource_lease(lease_id)
            raise
    return completed


def begin_deadline_decision(db: AgentCampaignDB) -> None:
    if db.pending():
        return
    event = db.begin_event("NEED_DECISION", None)
    packet_path = create_decision_packet(db, event)
    db.update_event_packet(event["event_id"], packet_path)


def maybe_schedule_next_decision(db: AgentCampaignDB) -> None:
    if db.pending():
        return
    if has_pending_search_work(db):
        return
    launch_reason = search_launch_stop_reason(db)
    if launch_reason:
        enter_stop_launch_and_drain(db, launch_reason)
        return
    reason = search_stop_reason(db)
    if reason:
        freeze_best_for_confirmation(db, reason)
        return
    db.set("current_search_phase", parameter_search_stage(db))
    event = db.begin_event("NEED_DECISION", None)
    packet_path = create_decision_packet(db, event)
    db.update_event_packet(event["event_id"], packet_path)


def run_confirmation_and_final(db: AgentCampaignDB) -> None:
    config = db.get("config", {}) or {}
    dry_run = not config_bool(config, "execute", False)
    python_executable = Path(config.get("python", str(DEFAULT_CONDA_PYTHON)))
    phase_at_entry = db.phase()
    initial_frozen_node_id = db.get("frozen_node_id") or db.get("best_node_id")
    initial_frozen_node = db.get_node(initial_frozen_node_id) if initial_frozen_node_id else None

    def completed_record(*, node_id: str, seed: int, protocol: str) -> dict[str, Any] | None:
        row = db.conn.execute(
            """
            SELECT payload_json
            FROM trials
            WHERE node_id=? AND seed=? AND protocol=? AND status IN ('completed', 'dry_run')
            ORDER BY finished_at DESC, started_at DESC
            LIMIT 1
            """,
            (node_id, seed, protocol),
        ).fetchone()
        if row is None:
            return None
        try:
            return json.loads(row["payload_json"])
        except Exception:
            return None

    def early_stopped_collapse_record(*, node_id: str, seed: int, protocol: str) -> dict[str, Any] | None:
        row = db.conn.execute(
            """
            SELECT payload_json
            FROM trials
            WHERE node_id=? AND seed=? AND protocol=? AND status='failed'
            ORDER BY finished_at DESC, started_at DESC
            LIMIT 1
            """,
            (node_id, seed, protocol),
        ).fetchone()
        if row is None:
            return None
        try:
            record = json.loads(row["payload_json"])
        except Exception:
            return None
        metadata = record.get("metadata") or {}
        return record if metadata.get("early_stopped_collapse") else None

    def terminal_confirmation_record(*, node_id: str, seed: int, protocol: str) -> dict[str, Any] | None:
        return completed_record(
            node_id=node_id,
            seed=seed,
            protocol=protocol,
        ) or early_stopped_collapse_record(node_id=node_id, seed=seed, protocol=protocol)

    def search_seed42_record_for_confirmation(node_id: str) -> dict[str, Any] | None:
        row = db.conn.execute(
            """
            SELECT trial_id, payload_json
            FROM trials
            WHERE node_id=? AND seed=42 AND protocol='search_train_val' AND status IN ('completed', 'dry_run')
            ORDER BY finished_at DESC, started_at DESC
            LIMIT 1
            """,
            (node_id,),
        ).fetchone()
        if row is None:
            return None
        try:
            record = json.loads(row["payload_json"])
        except Exception:
            return None
        if v15_validation_mcc(record) is None:
            return None
        record = dict(record)
        metadata = dict(record.get("metadata") or {})
        metadata["reused_as_confirmation_seed42"] = True
        metadata["source_search_trial_id"] = row["trial_id"]
        record["metadata"] = metadata
        record["status"] = "completed"
        return record

    def root_reference_validation_mean() -> tuple[float | None, str | None]:
        final_values = [
            v15_validation_mcc(record)
            for seed in (42, 43, 44)
            if (record := completed_record(node_id="n_0000", seed=seed, protocol="final_baseline_train_val_test"))
        ]
        final_values = [value for value in final_values if value is not None]
        if len(final_values) == 3:
            return sum(final_values) / len(final_values), "root_final_validation_mean"
        search = completed_record(node_id="n_0000", seed=42, protocol="search_train_val")
        search_value = v15_validation_mcc(search or {})
        if search_value is not None:
            return search_value, "root_search_seed42_validation"
        return None, None

    def record_has_eval_collapse(record: dict[str, Any]) -> bool:
        if not record or record.get("status") not in {"completed", "dry_run"}:
            return True
        value = v15_validation_mcc(record)
        if value is not None and abs(value) <= 1e-12:
            return True
        metrics = record.get("metrics") or {}
        history_path = metrics.get("log_history_path")
        if not history_path:
            return False
        path = Path(str(history_path))
        if not path.exists():
            return False
        try:
            history = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return False
        consecutive_zero = 0
        for entry in history if isinstance(history, list) else []:
            if not isinstance(entry, dict) or "eval_matthews_correlation" not in entry:
                continue
            try:
                eval_mcc = float(entry["eval_matthews_correlation"])
            except Exception:
                continue
            if abs(eval_mcc) <= 1e-12:
                consecutive_zero += 1
                if consecutive_zero >= 2:
                    return True
            else:
                consecutive_zero = 0
        return False

    def ensure_seed42_confirmation(node_id: str) -> None:
        if completed_record(node_id=node_id, seed=42, protocol="confirmation_train_val") is not None:
            return
        reused = search_seed42_record_for_confirmation(node_id)
        if reused is None:
            return
        reuse_trial_id = f"t_{next_trial_index(db):04d}_{node_id}_confirmation_s42_reuse"
        db.insert_trial_record(
            node_id=node_id,
            trial_id=reuse_trial_id,
            record=reused,
            fidelity="level4",
            seed=42,
            protocol="confirmation_train_val",
        )
        db.add_history(
            "confirmation",
            "reused search checkpoint as confirmation seed 42",
            {
                "node_id": node_id,
                "trial_id": reuse_trial_id,
                "source": reused.get("metadata", {}).get("source_search_trial_id"),
            },
        )

    def confirmation_records_for_policy(node_id: str) -> dict[int, dict[str, Any]]:
        records: dict[int, dict[str, Any]] = {}
        for seed in (42, 43, 44):
            records[seed] = terminal_confirmation_record(
                node_id=node_id,
                seed=seed,
                protocol="confirmation_train_val",
            ) or {}
        return records

    def summarize_confirmation_attempt(
        *,
        node_id: str,
        seed_policy: str,
        records: dict[int, dict[str, Any]],
        root_reference_mean: float | None,
        root_reference_source: str | None,
    ) -> dict[str, Any]:
        values_by_seed: dict[int, float] = {}
        for seed, record in records.items():
            value = v15_validation_mcc(record)
            if value is not None:
                values_by_seed[seed] = value
        values = [values_by_seed[seed] for seed in (42, 43, 44) if seed in values_by_seed]
        mean_value = sum(values) / len(values) if values else None
        missing_seeds = [seed for seed in (42, 43, 44) if seed not in values_by_seed]
        collapsed_seeds = [seed for seed, record in records.items() if record_has_eval_collapse(record)]
        below_root_seeds: list[int] = []
        if root_reference_mean is not None:
            below_root_seeds = [
                seed
                for seed, value in values_by_seed.items()
                if value < root_reference_mean
            ]
        passes = (
            len(values_by_seed) == 3
            and not collapsed_seeds
            and (root_reference_mean is None or (mean_value is not None and mean_value >= root_reference_mean))
        )
        reasons: list[str] = []
        if missing_seeds:
            reasons.append("missing_confirmation_seed")
        if collapsed_seeds:
            reasons.append("collapse_detected")
        if root_reference_mean is not None and mean_value is not None and mean_value < root_reference_mean:
            reasons.append("mean_below_root_reference")
        if root_reference_mean is not None and len(below_root_seeds) >= 2:
            reasons.append("multiple_seeds_below_root_reference")
        return {
            "node_id": node_id,
            "seed_policy": seed_policy,
            "records": records,
            "values_by_seed": values_by_seed,
            "mean": mean_value,
            "missing_seeds": missing_seeds,
            "collapsed_seeds": collapsed_seeds,
            "below_root_seeds": below_root_seeds,
            "root_reference_mean": root_reference_mean,
            "root_reference_source": root_reference_source,
            "passes": passes,
            "reasons": reasons,
        }

    def history_summary(summary: dict[str, Any]) -> dict[str, Any]:
        return {
            "node_id": summary["node_id"],
            "seed_policy": summary["seed_policy"],
            "mean": summary["mean"],
            "values_by_seed": summary["values_by_seed"],
            "missing_seeds": summary["missing_seeds"],
            "collapsed_seeds": summary["collapsed_seeds"],
            "below_root_seeds": summary["below_root_seeds"],
            "root_reference_mean": summary["root_reference_mean"],
            "root_reference_source": summary["root_reference_source"],
            "passes": summary["passes"],
            "reasons": summary["reasons"],
        }

    def run_confirmation_attempt(
        *,
        node: dict[str, Any],
        seed_policy: str,
        root_reference_mean: float | None,
        root_reference_source: str | None,
    ) -> dict[str, Any]:
        node_id = str(node["node_id"])
        if seed_policy != "fixed":
            raise ValueError(f"unknown confirmation seed policy: {seed_policy}")
        ensure_seed42_confirmation(node_id)
        specs: list[ManagedTrialSpec] = []
        protocol = "confirmation_train_val"
        for seed in (42, 43, 44):
            if terminal_confirmation_record(node_id=node_id, seed=seed, protocol=protocol) is not None:
                continue
            suffix = f"confirmation_s{seed}"
            trial_id = f"t_{next_trial_index(db, len(specs) + 1):04d}_{node_id}_{suffix}"
            trial_dir = db.campaign_dir / "trials" / trial_id
            recipe = recipe_from_node_payload(node_row=node, config=config, seed=seed)
            specs.append(
                ManagedTrialSpec(
                    node_id=node_id,
                    trial_id=trial_id,
                    trial_dir=trial_dir,
                    recipe_path=trial_dir / "recipe.json",
                    recipe=recipe,
                    fidelity="level4",
                    seed=seed,
                    protocol=protocol,
                    metadata={
                        "protocol": protocol,
                        "seed_policy": seed_policy,
                    },
                    lease_payload={"phase": "CONFIRMATION", "seed": seed, "seed_policy": seed_policy},
                )
            )
        run_managed_trial_specs(
            db,
            specs,
            phase="CONFIRMATION",
            dry_run=dry_run,
            python_executable=python_executable,
        )
        records = confirmation_records_for_policy(node_id)
        summary = summarize_confirmation_attempt(
            node_id=node_id,
            seed_policy=seed_policy,
            records=records,
            root_reference_mean=root_reference_mean,
            root_reference_source=root_reference_source,
        )
        db.add_history("confirmation", "confirmation attempt evaluated", history_summary(summary))
        return summary

    def attempt_rank(summary: dict[str, Any]) -> tuple[int, float, float]:
        values = summary.get("values_by_seed") or {}
        mean_value = summary.get("mean")
        complete = 1 if len(values) == 3 else 0
        collapsed_penalty = -float(len(summary.get("collapsed_seeds") or []))
        score = float(mean_value) if mean_value is not None else float("-inf")
        return complete, score, collapsed_penalty

    candidate_limit = config_int(config, "stable_confirmation_max_recipe_candidates", 3)
    candidate_nodes = v15_completed_candidate_nodes(db, limit=candidate_limit)
    if not candidate_nodes and initial_frozen_node is not None and str(initial_frozen_node["node_id"]) != "n_0000":
        candidate_nodes = [initial_frozen_node]
    if not candidate_nodes:
        raise RuntimeError("No non-root recipe candidate available for confirmation/final.")

    selected_summary: dict[str, Any] | None = None
    if phase_at_entry not in {"FINAL", "FINAL_RUNNING"}:
        root_reference_mean, root_reference_source = root_reference_validation_mean()
        db.add_history(
            "confirmation",
            "stable confirmation started",
            {
                "candidate_node_ids": [str(node["node_id"]) for node in candidate_nodes],
                "max_recipe_candidates": candidate_limit,
                "root_reference_mean": root_reference_mean,
                "root_reference_source": root_reference_source,
            },
        )
        attempts: list[dict[str, Any]] = []
        for node in candidate_nodes:
            fixed_summary = run_confirmation_attempt(
                node=node,
                seed_policy="fixed",
                root_reference_mean=root_reference_mean,
                root_reference_source=root_reference_source,
            )
            attempts.append(fixed_summary)
            if fixed_summary["passes"]:
                selected_summary = fixed_summary
                break
        if selected_summary is None and attempts:
            selected_summary = max(attempts, key=attempt_rank)
            db.add_history(
                "confirmation",
                "no confirmation attempt passed threshold; selected best attempted recipe",
                history_summary(selected_summary),
            )
        if selected_summary is None:
            raise RuntimeError("No confirmation attempt produced usable metrics.")
        db.set("frozen_node_id", selected_summary["node_id"])
        db.set("selected_confirmation_seed_policy", selected_summary["seed_policy"])
        db.set("selected_confirmation_summary", history_summary(selected_summary))
        db.add_history("confirmation", "recipe selected for final", history_summary(selected_summary))

    frozen_node_id = str(db.get("frozen_node_id") or candidate_nodes[0]["node_id"])
    frozen_node = db.get_node(frozen_node_id)
    if frozen_node is None:
        raise RuntimeError(f"Selected node not found for final: {frozen_node_id}")
    selected_seed_policy = "fixed"
    confirmation_records = confirmation_records_for_policy(frozen_node_id)

    db.set_phase("FINAL")
    db.add_history(
        "final",
        "final started",
        {"frozen_node_id": frozen_node_id, "selected_confirmation_seed_policy": selected_seed_policy},
    )
    final_failures: list[str] = []

    final_specs: list[ManagedTrialSpec] = []
    # Default baseline final: train -> validation checkpoint selection -> test once.
    root_node = db.get_node("n_0000") or frozen_node
    for seed in (42, 43, 44):
        if completed_record(node_id="n_0000", seed=seed, protocol="final_baseline_train_val_test") is not None:
            continue
        trial_id = f"t_{next_trial_index(db, len(final_specs) + 1):04d}_baseline_final_s{seed}"
        trial_dir = db.campaign_dir / "trials" / trial_id
        recipe = recipe_from_node_payload(
            node_row=root_node,
            config=config,
            seed=seed,
            eval_split="test",
            checkpoint_selection_split="validation",
        )
        final_specs.append(
            ManagedTrialSpec(
                node_id="n_0000",
                trial_id=trial_id,
                trial_dir=trial_dir,
                recipe_path=trial_dir / "recipe.json",
                recipe=recipe,
                fidelity="final",
                seed=seed,
                protocol="final_baseline_train_val_test",
                metadata={
                    "method": "default_baseline",
                    "protocol": "final_train_val_test",
                },
                lease_payload={"phase": "FINAL", "method": "default_baseline", "seed": seed},
            )
        )

    # Harness final: reuse confirmation best-validation checkpoints when available.
    def completed_final_record(seed: int) -> dict[str, Any] | None:
        record = completed_record(node_id=frozen_node_id, seed=seed, protocol="final_harness_test_once")
        if record is None:
            return None
        metadata = record.get("metadata") or {}
        existing_policy = metadata.get("seed_policy") or "fixed"
        return record if existing_policy == "fixed" else None

    for seed in (42, 43, 44):
        final_seed_policy = "fixed"
        if completed_final_record(seed) is not None:
            continue
        confirmation = confirmation_records.get(seed, {})
        metrics = confirmation.get("metrics") or {}
        checkpoint = metrics.get("best_model_checkpoint")
        suffix = f"harness_final_s{seed}"
        trial_id = f"t_{next_trial_index(db, len(final_specs) + 1):04d}_{frozen_node_id}_{suffix}"
        trial_dir = db.campaign_dir / "trials" / trial_id
        recipe = recipe_from_node_payload(
            node_row=frozen_node,
            config=config,
            seed=seed,
            eval_split="test",
            checkpoint_selection_split="validation",
            init_checkpoint_path=checkpoint,
            evaluate_only=bool(checkpoint),
        )
        harness_protocol = "final_reuse_confirmation_checkpoint" if checkpoint else "final_train_val_test_no_checkpoint"
        final_specs.append(
            ManagedTrialSpec(
                node_id=frozen_node_id,
                trial_id=trial_id,
                trial_dir=trial_dir,
                recipe_path=trial_dir / "recipe.json",
                recipe=recipe,
                fidelity="final",
                seed=seed,
                protocol="final_harness_test_once",
                metadata={
                    "method": "genomeharness",
                    "protocol": harness_protocol,
                    "seed_policy": final_seed_policy,
                },
                lease_payload={
                    "phase": "FINAL",
                    "method": "genomeharness",
                    "seed": seed,
                    "seed_policy": final_seed_policy,
                },
            )
        )

    final_results = run_managed_trial_specs(
        db,
        final_specs,
        phase="FINAL",
        dry_run=dry_run,
        python_executable=python_executable,
    )
    for result in final_results:
        status = result["record"].get("status")
        if status not in {"completed", "dry_run"}:
            final_failures.append(str(result["trial_id"]))

    if final_failures:
        db.set_phase("FAILED")
        db.add_history("final", "final failed; campaign cannot be marked DONE", {"final_failures": final_failures})
        return

    db.set_phase("DONE")
    db.add_history("done", "campaign completed", {"frozen_node_id": frozen_node_id})


def runner_loop(campaign_arg: str | Path, poll_seconds: float = 2.0) -> None:
    v15_runner_loop(campaign_arg, poll_seconds=poll_seconds)


def start_campaign(campaign_arg: str | Path) -> dict[str, Any]:
    campaign_dir, config_path = resolve_campaign_paths(campaign_arg)
    if not (campaign_dir / "state.sqlite").exists():
        preflight_campaign(config_path)
    db = AgentCampaignDB(campaign_dir)
    try:
        status = db.status()
        pid = status["runner"]["pid"]
        if pid and status["runner"]["alive"]:
            return {"status": "ATTACHED", **status}
        if status["phase"] in TERMINAL_PHASES:
            return {"status": status["phase"], **status}
        if pid and status["phase"] in RUNNING_PHASES:
            return {"status": "NEED_RECOVER", **status}

        session = safe_session_name(campaign_dir)
        runner_log = campaign_dir / "runner.log"
        runner_err = campaign_dir / "runner.err"
        command = (
            f"cd {shlex.quote(str(PROJECT_ROOT))} && "
            f"PYTHONPATH={shlex.quote(str(PROJECT_ROOT))} "
            f"{shlex.quote(sys.executable)} -m genomeft.cli runner --campaign {shlex.quote(str(campaign_dir))}"
        )
        tmux = shutil.which("tmux")
        pid_value: int | None = None
        backend = "nohup"
        if tmux:
            subprocess.run(
                ["tmux", "new-session", "-d", "-s", session, "bash", "-lc", command],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            display = subprocess.run(
                ["tmux", "display-message", "-p", "-t", session, "#{pane_pid}"],
                check=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            if display.returncode == 0 and display.stdout.strip().isdigit():
                pid_value = int(display.stdout.strip())
            backend = "tmux"
        else:
            out = runner_log.open("ab")
            err = runner_err.open("ab")
            proc = subprocess.Popen(
                ["bash", "-lc", command],
                stdout=out,
                stderr=err,
                start_new_session=True,
            )
            pid_value = proc.pid
            backend = "nohup"
        db.set("runner_pid", pid_value)
        db.set("runner_backend", backend)
        db.set("runner_session", session if backend == "tmux" else None)
        db.set("runner_started_at", utc_now())
        db.add_history("runner", f"runner started via {backend}", {"pid": pid_value, "session": session})
        time.sleep(0.5)
        return {"status": "STARTED", **db.status()}
    finally:
        db.close()


def advance_campaign(
    campaign_arg: str | Path,
    wait: bool = False,
    timeout_seconds: int = 86400,
    poll_seconds: float | None = None,
) -> dict[str, Any]:
    campaign_dir, _ = resolve_campaign_paths(campaign_arg)
    started = time.time()
    while True:
        sleep_seconds = 1.0
        db = AgentCampaignDB(campaign_dir)
        try:
            status = db.status()
            phase = status["phase"]
            actionable = v15_actionable_status(db)
            if actionable:
                return {"status": actionable, **status}
            if phase in RUNNING_PHASES and not status["runner"]["alive"]:
                return {"status": "NEED_RECOVER", **status}
            if not wait:
                return {"status": phase, **status}
            if phase in RUNNING_PHASES:
                sleep_seconds = max(0.2, poll_seconds) if poll_seconds is not None else 1.0
            elif poll_seconds is not None:
                sleep_seconds = max(0.1, poll_seconds)
        finally:
            db.close()
        elapsed = time.time() - started
        if elapsed > timeout_seconds:
            return {"status": "TIMEOUT", "campaign_dir": str(campaign_dir), "timeout_seconds": timeout_seconds}
        remaining = max(0.0, timeout_seconds - elapsed)
        time.sleep(max(0.1, min(float(sleep_seconds), remaining if remaining else float(sleep_seconds))))


def validate_proposal(db: AgentCampaignDB, proposal: dict[str, Any]) -> tuple[bool, list[str], str | None]:
    reasons: list[str] = []
    extra = sorted(set(proposal) - PROPOSAL_ALLOWED_FIELDS)
    if extra:
        reasons.append(f"schema-external fields: {', '.join(extra)}")
    for key in FORBIDDEN_TOP_LEVEL:
        if key in proposal:
            reasons.append(f"forbidden top-level action: {key}")
    missing = sorted(PROPOSAL_REQUIRED_FIELDS - set(proposal))
    if missing:
        reasons.append(f"missing fields: {', '.join(missing)}")
    parent_id = str(proposal.get("parent_id", ""))
    if parent_id and not db.node_exists(parent_id):
        reasons.append(f"parent node does not exist: {parent_id}")
    patch = proposal.get("recipe_patch")
    if not isinstance(patch, dict):
        reasons.append("recipe_patch must be an object")
        patch = {}
    illegal = sorted(set(patch) - ALLOWED_PATCH_FIELDS)
    if illegal:
        reasons.append(f"illegal recipe_patch fields: {', '.join(illegal)}")
    if any(name in patch for name in ("test", "split", "metric", "labels", "trainer_code")):
        reasons.append("recipe_patch attempts to modify forbidden protocol/data field")
    action_family = proposal.get("action_family")
    allowed_families = {
        "lr_local_refine",
        "training_length_refine",
        "warmup_refine",
        "weight_decay_refine",
        "batch_refine",
        "scheduler_refine",
        "regularization_or_aug",
        "layerwise_lr_decay_strategy",
        "classifier_dropout_strategy",
        "lora_branch",
        "optimizer_precision_repair",
    }
    if action_family not in allowed_families:
        reasons.append(f"unknown action_family: {action_family}")
    action_family_str = str(action_family or "")
    reasons.extend(validate_disabled_adaptation(patch, action_family_str))
    disabled_fields = sorted(set(patch) & DISABLED_SEARCH_PATCH_FIELDS)
    if disabled_fields:
        reasons.append(f"disabled search patch fields: {', '.join(disabled_fields)}")
    reasons.extend(validate_root_bootstrap_proposal(db, proposal, patch))
    reasons.extend(validate_coarse_axis_proposal(db, proposal, patch))
    granularity = proposal.get("granularity")
    if granularity is not None and str(granularity).lower() not in SEARCH_GRANULARITIES:
        reasons.append("granularity must be one of macro, meso, micro")
    edit_radius = proposal.get("edit_radius")
    if edit_radius is not None and str(edit_radius).lower() not in EDIT_RADII:
        reasons.append("edit_radius must be one of large, medium, small")
    family_key = proposal.get("family_key")
    if family_key is not None and (not isinstance(family_key, str) or not family_key.strip()):
        reasons.append("family_key must be a non-empty string")
    changed_fields = proposal.get("changed_fields")
    if changed_fields is not None:
        if not isinstance(changed_fields, list):
            reasons.append("changed_fields must be a list")
        elif sorted(str(item) for item in changed_fields) != sorted(str(key) for key in patch):
            reasons.append("changed_fields must exactly match recipe_patch keys")
    inferred_axes = infer_changed_axes(action_family_str, patch)
    axis = proposal.get("axis")
    if axis is not None and str(axis) not in SEARCH_AXES and str(axis) != "multi_axis":
        reasons.append(f"axis must be one of {', '.join(sorted(SEARCH_AXES))}")
    elif axis is not None and inferred_axes and str(axis) != (inferred_axes[0] if len(inferred_axes) == 1 else "multi_axis"):
        reasons.append(f"axis does not match inferred changed axes: {inferred_axes}")
    changed_axes = proposal.get("changed_axes")
    if changed_axes is not None:
        if not isinstance(changed_axes, list):
            reasons.append("changed_axes must be a list")
        elif sorted(str(item) for item in changed_axes) != inferred_axes:
            reasons.append(f"changed_axes must exactly match inferred axes: {inferred_axes}")
    edit = proposal.get("edit")
    if edit is not None and not isinstance(edit, dict):
        reasons.append("edit must be an object when provided")
    if not isinstance(proposal.get("evidence_refs"), list):
        reasons.append("evidence_refs must be a list")
    if proposal.get("suggested_min_fidelity") not in SEARCH_FIDELITIES:
        reasons.append("suggested_min_fidelity must be one of level1, level2, level3")
    if "bf16" in patch and not isinstance(patch["bf16"], bool):
        reasons.append("bf16 must be a boolean")
    for numeric_key in (
        "learning_rate",
        "weight_decay",
        "epochs",
        "warmup_ratio",
        "lora_dropout",
        "layerwise_lr_decay",
        "classifier_dropout",
    ):
        if numeric_key in patch:
            try:
                value = float(patch[numeric_key])
            except Exception:
                reasons.append(f"{numeric_key} must be numeric")
                continue
            if numeric_key == "learning_rate" and value <= 0:
                reasons.append("learning_rate must be positive")
            if numeric_key in {"weight_decay", "warmup_ratio", "lora_dropout"} and value < 0:
                reasons.append(f"{numeric_key} must be non-negative")
            if numeric_key == "epochs" and not (0 < value <= MAX_EFFECTIVE_TRAIN_EPOCHS):
                reasons.append(f"epochs must be >0 and <= {MAX_EFFECTIVE_TRAIN_EPOCHS:g}")
            if numeric_key == "layerwise_lr_decay" and value not in {0.90, 0.95}:
                reasons.append("layerwise_lr_decay must be one of 0.90 or 0.95")
            if numeric_key == "classifier_dropout" and value not in {0.0, 0.1, 0.2}:
                reasons.append("classifier_dropout must be one of 0.0, 0.1, or 0.2")
    for integer_key in (
        "warmup_steps",
        "max_steps",
        "per_device_train_batch_size",
        "per_device_eval_batch_size",
        "gradient_accumulation_steps",
        "lora_r",
        "lora_alpha",
    ):
        if integer_key in patch:
            try:
                value = int(patch[integer_key])
            except Exception:
                reasons.append(f"{integer_key} must be an integer")
                continue
            if integer_key == "warmup_steps" and value < 0:
                reasons.append("warmup_steps must be non-negative")
            elif integer_key == "max_steps" and value <= 0:
                reasons.append("max_steps must be positive when set as a training_length proposal")
            elif integer_key != "warmup_steps" and value <= 0:
                reasons.append(f"{integer_key} must be positive")
    effective_patch = db.compose_effective_patch(parent_id, patch) if parent_id else patch
    recipe_hash = stable_hash({"parent_id": parent_id, "patch": effective_patch})
    if db.recipe_hash_exists(recipe_hash):
        reasons.append("duplicate recipe hash")
    return not reasons, reasons, recipe_hash


def validate_branch_decision(db: AgentCampaignDB, branch_decision: Any) -> list[str]:
    reasons: list[str] = []
    if not isinstance(branch_decision, dict):
        return ["branch_decision must be an object"]
    allowed = {"current_parent_id", "target_parent_id", "decision", "rationale", "evidence_refs"}
    extra = sorted(set(branch_decision) - allowed)
    if extra:
        reasons.append(f"branch_decision has schema-external fields: {', '.join(extra)}")
    current_parent_id = str(branch_decision.get("current_parent_id", ""))
    if not current_parent_id:
        reasons.append("branch_decision.current_parent_id is required")
    elif not db.node_exists(current_parent_id):
        reasons.append(f"branch_decision current_parent_id does not exist: {current_parent_id}")
    decision = branch_decision.get("decision")
    if decision not in BRANCH_DECISION_CHOICES:
        reasons.append(f"branch_decision.decision must be one of {', '.join(sorted(BRANCH_DECISION_CHOICES))}")
    target_parent_id = branch_decision.get("target_parent_id")
    if decision == "switch_to_better_branch" and not target_parent_id:
        reasons.append("branch_decision.target_parent_id is required when switching branches")
    if target_parent_id and not db.node_exists(str(target_parent_id)):
        reasons.append(f"branch_decision target_parent_id does not exist: {target_parent_id}")
    rationale = branch_decision.get("rationale")
    if not isinstance(rationale, str) or not rationale.strip():
        reasons.append("branch_decision.rationale must be a non-empty string")
    if not isinstance(branch_decision.get("evidence_refs"), list):
        reasons.append("branch_decision.evidence_refs must be a list")
    return reasons


def explicit_level3_request_target(
    db: AgentCampaignDB,
    branch_decision: dict[str, Any],
    proposals: list[Any],
) -> str | None:
    if proposals:
        return None
    if branch_decision.get("decision") != "continue_current_branch":
        return None
    target_id = str(branch_decision.get("target_parent_id") or branch_decision.get("current_parent_id") or "")
    if not target_id:
        return None
    target = db.get_node(target_id)
    if target and target["status"] == "level2_promoted":
        return target_id
    return None


def validate_proposal_batch_policy(db: AgentCampaignDB, proposals: list[Any]) -> list[str]:
    reasons: list[str] = []
    if parameter_search_stage(db) != "coarse_axis_probe":
        return reasons
    proposal_dicts = [proposal for proposal in proposals if isinstance(proposal, dict)]
    root_proposals = [proposal for proposal in proposal_dicts if str(proposal.get("parent_id", "")) == "n_0000"]
    if not root_proposals:
        return reasons
    axes: list[str] = []
    axis_counts: dict[str, int] = {}
    for proposal in root_proposals:
        patch = proposal.get("recipe_patch") if isinstance(proposal.get("recipe_patch"), dict) else {}
        inferred = infer_changed_axes(str(proposal.get("action_family", "")), patch)
        if len(inferred) == 1:
            axes.append(inferred[0])
            axis_counts[inferred[0]] = axis_counts.get(inferred[0], 0) + 1
    if len(root_proposals) >= 2 and len(set(axes)) < 2:
        reasons.append("coarse axis batch must cover at least two distinct axes when submitting multiple root proposals")
    if len(root_proposals) >= 4:
        required_batch_axes = min(4, len(COARSE_AXIS_ALLOWED_AXES), len(root_proposals))
        if len(set(axes)) < required_batch_axes:
            reasons.append(
                f"coarse axis batch with {len(root_proposals)} root proposals must cover at least "
                f"{required_batch_axes} distinct axes; inferred axes={sorted(set(axes))}"
            )
    repeated = sorted(axis for axis, count in axis_counts.items() if count > 2)
    if repeated:
        reasons.append(f"coarse axis batch repeats axes too many times: {', '.join(repeated)}")
    return reasons


def submit_proposals(campaign_arg: str | Path, proposal_path: str | Path) -> dict[str, Any]:
    return v15_submit_proposals(campaign_arg, proposal_path)


def submit_proposals_legacy_v14(campaign_arg: str | Path, proposal_path: str | Path) -> dict[str, Any]:
    campaign_dir, _ = resolve_campaign_paths(campaign_arg)
    payload = json.loads(Path(proposal_path).read_text(encoding="utf-8"))
    db = AgentCampaignDB(campaign_dir)
    try:
        extra_payload_fields = sorted(set(payload) - PROPOSAL_PAYLOAD_FIELDS)
        if extra_payload_fields:
            raise ValueError(f"proposal JSON has schema-external fields: {', '.join(extra_payload_fields)}")
        pending = db.pending()
        if db.phase() != "NEED_DECISION" or not pending:
            return {"status": "STALE_PROPOSAL", "reason": "campaign is not waiting for a decision", **db.status()}
        if payload.get("event_id") != pending["event_id"]:
            return {"status": "STALE_PROPOSAL", "reason": "event_id mismatch", **db.status()}
        if int(payload.get("decision_version", -1)) != int(pending["decision_version"]):
            return {"status": "STALE_PROPOSAL", "reason": "decision_version mismatch", **db.status()}
        branch_decision = payload.get("branch_decision")
        branch_errors = validate_branch_decision(db, branch_decision)
        if branch_errors:
            raise ValueError("; ".join(branch_errors))
        db.set("last_branch_decision", branch_decision)
        db.add_history("branch_decision", "agent branch decision", branch_decision)
        proposals = payload.get("proposals", [])
        if not isinstance(proposals, list):
            raise ValueError("proposal JSON field `proposals` must be a list")
        launch_window = search_launch_window_status(db)
        no_valid_reason = payload.get("no_valid_proposal_reason")
        decision = str(branch_decision.get("decision", ""))
        if launch_window["closed"] and proposals:
            raise ValueError("search launch window is closed; new proposals are not allowed after drain")
        if launch_window["closed"] and not proposals:
            if decision not in {"freeze_best_recipe", "freeze_root"}:
                raise ValueError("closed launch window requires branch_decision.decision freeze_best_recipe or freeze_root")
            frozen = "n_0000" if decision == "freeze_root" else best_available_node_for_freeze(db)
            if not frozen:
                raise ValueError("no node available to freeze")
            db.set("invalid_proposal_count", 0)
            db.resolve_event(pending["event_id"])
            freeze_best_for_confirmation(db, {"reason": decision, "launch_window": launch_window}, node_id=frozen)
            return {"status": "FROZEN_FOR_CONFIRMATION", "frozen_node_id": frozen, **db.status()}
        if (
            not launch_window["closed"]
            and not proposals
            and decision == "freeze_best_recipe"
            and isinstance(no_valid_reason, str)
            and no_valid_reason.strip()
        ):
            frozen = best_available_node_for_freeze(db)
            if not frozen or frozen == "n_0000":
                raise ValueError("early freeze_best_recipe requires a non-root agent candidate")
            db.set("invalid_proposal_count", 0)
            db.resolve_event(pending["event_id"])
            freeze_best_for_confirmation(
                db,
                {
                    "reason": "agent_no_valid_proposal_early_freeze",
                    "no_valid_proposal_reason": no_valid_reason,
                    "launch_window": launch_window,
                },
                node_id=frozen,
            )
            return {"status": "FROZEN_FOR_CONFIRMATION", "frozen_node_id": frozen, **db.status()}
        batch_errors = validate_proposal_batch_policy(db, proposals)
        if batch_errors:
            raise ValueError("; ".join(batch_errors))
        level3_target = explicit_level3_request_target(db, branch_decision, proposals)
        if not proposals and level3_target is None and not (isinstance(no_valid_reason, str) and no_valid_reason.strip()):
            raise ValueError(
                "empty proposal JSON requires non-empty `no_valid_proposal_reason` or an explicit "
                "branch_decision continue_current_branch targeting a level2_promoted node"
            )
        accepted: list[str] = []
        rejected = 0
        for proposal in proposals:
            if not isinstance(proposal, dict):
                db.insert_rejected_proposal(pending["event_id"], {"raw": proposal}, ["proposal must be an object"])
                rejected += 1
                continue
            ok, reasons, recipe_hash = validate_proposal(db, proposal)
            if ok and recipe_hash:
                node_id = db.insert_accepted_proposal(pending["event_id"], proposal, recipe_hash)
                accepted.append(node_id)
            else:
                db.insert_rejected_proposal(pending["event_id"], proposal, reasons)
                rejected += 1
        if accepted:
            scheduled_root_reference = False
            if completed_or_started_search_trial_count(db) == 0:
                accepted_from_root = any(
                    (db.get_node(node_id) and json.loads(db.get_node(node_id)["payload_json"]).get("parent_id") == "n_0000")
                    for node_id in accepted
                )
                if accepted_from_root:
                    scheduled_root_reference = schedule_root_reference_if_needed(db)
            db.set("invalid_proposal_count", 0)
            db.resolve_event(pending["event_id"])
            db.set_phase("SEARCH_RUNNING")
            db.add_history(
                "proposal",
                "accepted proposals",
                {
                    "accepted_nodes": accepted,
                    "rejected": rejected,
                    "branch_decision": branch_decision,
                    "scheduled_root_reference": scheduled_root_reference,
                },
            )
            return {
                "status": "ACCEPTED",
                "accepted_nodes": accepted,
                "rejected_count": rejected,
                "scheduled_root_reference": scheduled_root_reference,
                **db.status(),
            }
        if level3_target is not None:
            gate = broad_axis_gate_status(db)
            if not gate["satisfied"]:
                raise ValueError(
                    "Level3 validation is blocked until the broad Level1 axis gate is satisfied "
                    f"or the search deadline is near/closed: {gate}"
                )
            db.set("invalid_proposal_count", 0)
            db.update_node_status(level3_target, "level3_requested")
            db.resolve_event(pending["event_id"])
            db.set_phase("SEARCH_RUNNING")
            db.add_history(
                "scheduler",
                "explicit level3 validation requested",
                {"node_id": level3_target, "branch_decision": branch_decision},
            )
            return {"status": "LEVEL3_REQUESTED", "level3_node": level3_target, "rejected_count": rejected, **db.status()}

        invalid_count = int(db.get("invalid_proposal_count", 0)) + 1
        db.set("invalid_proposal_count", invalid_count)
        db.add_history(
            "proposal",
            "no accepted proposals",
            {
                "rejected": rejected,
                "invalid_proposal_count": invalid_count,
                "no_valid_proposal_reason": no_valid_reason,
                "branch_decision": branch_decision,
            },
        )
        if invalid_count >= 3:
            db.resolve_event(pending["event_id"])
            event = db.begin_event("NEED_REPAIR", None)
            repair_packet = db.campaign_dir / "packets" / f"repair_{event['event_id']}.md"
            repair_packet.write_text(
                "# GenomeFT Repair Packet\n\n"
                f"Event: `{event['event_id']}`\n\n"
                f"Decision version: `{event['decision_version']}`\n\n"
                "Repeated invalid or empty proposals reached threshold. Provide repair guidance or ask user.\n\n"
                "Return JSON with `event_id`, `decision_version`, `repair_level`, `action`, and `rationale`.\n",
                encoding="utf-8",
            )
            db.update_event_packet(event["event_id"], repair_packet)
            return {"status": "NEED_REPAIR", **db.status()}
        return {"status": "NO_ACCEPTED_PROPOSAL", "invalid_proposal_count": invalid_count, **db.status()}
    finally:
        db.close()


def validate_repair_payload(payload: Any) -> list[str]:
    reasons: list[str] = []
    if not isinstance(payload, dict):
        return ["repair JSON must be an object"]
    extra = sorted(set(payload) - REPAIR_PAYLOAD_FIELDS)
    if extra:
        reasons.append(f"repair JSON has schema-external fields: {', '.join(extra)}")
    missing = sorted(REPAIR_REQUIRED_FIELDS - set(payload))
    if missing:
        reasons.append(f"missing repair fields: {', '.join(missing)}")
    if not isinstance(payload.get("action"), str) or not str(payload.get("action", "")).strip():
        reasons.append("repair action must be a non-empty string")
    if not isinstance(payload.get("rationale"), str) or not str(payload.get("rationale", "")).strip():
        reasons.append("repair rationale must be a non-empty string")
    repair_level = str(payload.get("repair_level", "")).strip().lower()
    allowed_levels = {
        "a",
        "b",
        "c",
        "level_a",
        "level_b",
        "level_c",
        "runtime",
        "config",
        "code",
        "level_a_runtime",
        "level_b_config",
        "level_c_code",
    }
    if repair_level not in allowed_levels:
        reasons.append("repair_level must be one of runtime/config/code or level_a/level_b/level_c")
    forbidden = sorted((FORBIDDEN_TOP_LEVEL | {"test", "split", "metric", "labels"}) & set(payload))
    if forbidden:
        reasons.append(f"repair JSON includes forbidden protocol fields: {', '.join(forbidden)}")
    return reasons


def submit_repair(campaign_arg: str | Path, repair_path: str | Path) -> dict[str, Any]:
    campaign_dir, _ = resolve_campaign_paths(campaign_arg)
    payload = json.loads(Path(repair_path).read_text(encoding="utf-8"))
    reasons = validate_repair_payload(payload)
    if reasons:
        raise ValueError("; ".join(reasons))
    db = AgentCampaignDB(campaign_dir)
    try:
        pending = db.pending()
        if db.phase() != "NEED_REPAIR" or not pending:
            return {"status": "STALE_REPAIR", "reason": "campaign is not waiting for repair", **db.status()}
        if payload.get("event_id") != pending["event_id"]:
            return {"status": "STALE_REPAIR", "reason": "event_id mismatch", **db.status()}
        if int(payload.get("decision_version", -1)) != int(pending["decision_version"]):
            return {"status": "STALE_REPAIR", "reason": "decision_version mismatch", **db.status()}
        repair_id = f"repair_{stable_hash(payload)}"
        db.conn.execute(
            """
            INSERT OR REPLACE INTO repairs
            (repair_id, event_id, status, payload_json, created_at)
            VALUES (?, ?, 'submitted', ?, ?)
            """,
            (repair_id, pending["event_id"], json.dumps(payload, sort_keys=True, default=str), utc_now()),
        )
        db.conn.commit()
        db.resolve_event(pending["event_id"])
        db.set_phase("SEARCH_RUNNING")
        db.add_history("repair", "repair submitted", {"repair_id": repair_id})
        return {"status": "REPAIR_ACCEPTED", "repair_id": repair_id, **db.status()}
    finally:
        db.close()


def trial_process_alive(trial_id: str) -> bool:
    try:
        completed = subprocess.run(
            ["pgrep", "-af", trial_id],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except FileNotFoundError:
        return False
    return any("genomeft.trainers.hf_sequence" in line for line in completed.stdout.splitlines())


def v15_finalize_recovered_full_trial(
    db: AgentCampaignDB,
    *,
    node_id: str,
    trial_id: str,
    record: dict[str, Any],
) -> None:
    node_row = db.get_node(node_id)
    node_was_running = bool(node_row and str(node_row["status"]) == "running")
    status = str(record.get("status") or "")
    val_mcc = v15_validation_mcc(record)
    if node_was_running:
        if status == "completed" and val_mcc is not None:
            db.conn.execute(
                "UPDATE nodes SET status='completed', val_mcc=?, completed_at=? WHERE node_id=?",
                (val_mcc, utc_now(), node_id),
            )
            db.conn.commit()
            v15_backprop_reward(db, node_id, val_mcc)
            best = v15_best_completed_node(db)
            if best:
                db.set("best_node_id", best["node_id"])
                db.set("best_level3_mcc", best["val_mcc"])
        elif status == "completed":
            db.conn.execute("UPDATE nodes SET status='metric_failed', completed_at=? WHERE node_id=?", (utc_now(), node_id))
            db.conn.commit()
        else:
            db.conn.execute("UPDATE nodes SET status='failed', completed_at=? WHERE node_id=?", (utc_now(), node_id))
            db.conn.commit()
        v15_adjust_counter(db, v15_ancestor_ids(db, node_id), "running_subtree_count", -1)
    rows = db.conn.execute(
        "SELECT slot_id FROM search_slots WHERE status='running' AND current_trial_id=?",
        (trial_id,),
    ).fetchall()
    for row in rows:
        v15_set_slot(db, int(row["slot_id"]), "idle")
    db.release_trial_resources(trial_id)


def reconcile_interrupted_running_trials(db: AgentCampaignDB) -> list[str]:
    recovered: list[str] = []
    rows = db.conn.execute(
        """
        SELECT trial_id, node_id, fidelity, seed, protocol, payload_json
        FROM trials
        WHERE status='running'
        ORDER BY trial_id
        """
    ).fetchall()
    for row in rows:
        trial_id = str(row["trial_id"])
        if trial_process_alive(trial_id):
            continue
        record = json.loads(row["payload_json"])
        metrics_path = Path(record.get("metrics_path") or db.campaign_dir / "trials" / trial_id / "metrics.json")
        if metrics_path.exists():
            record["status"] = "completed"
            with metrics_path.open("r", encoding="utf-8") as handle:
                record["metrics"] = json.load(handle)
        else:
            record["status"] = "failed"
            record["error"] = "Recovered after runner/process exit before metrics were written"
        record["finished_at_utc"] = utc_now()
        db.insert_trial_record(
            node_id=str(row["node_id"]),
            trial_id=trial_id,
            record=record,
            fidelity=str(row["fidelity"]),
            seed=int(row["seed"]),
            protocol=str(row["protocol"]),
        )
        if str(row["protocol"]) == "search_train_val" and str(row["fidelity"]) == "full":
            v15_finalize_recovered_full_trial(db, node_id=str(row["node_id"]), trial_id=trial_id, record=record)
        else:
            record_search_trial_result(
                db,
                node_id=str(row["node_id"]),
                trial_id=trial_id,
                fidelity=str(row["fidelity"]),
                record_payload=record,
            )
            db.release_trial_resources(trial_id)
        recovered.append(trial_id)
    return recovered


def reconcile_stale_search_slots(db: AgentCampaignDB) -> list[str]:
    recovered: list[str] = []
    rows = db.conn.execute(
        """
        SELECT slot.slot_id, slot.current_trial_id, trial.node_id, trial.fidelity, trial.protocol, trial.payload_json
        FROM search_slots AS slot
        JOIN trials AS trial ON trial.trial_id = slot.current_trial_id
        WHERE slot.status='running' AND trial.status!='running'
        ORDER BY slot.slot_id
        """
    ).fetchall()
    for row in rows:
        trial_id = str(row["current_trial_id"])
        record = json.loads(row["payload_json"] or "{}")
        if str(row["protocol"]) == "search_train_val" and str(row["fidelity"]) == "full":
            v15_finalize_recovered_full_trial(db, node_id=str(row["node_id"]), trial_id=trial_id, record=record)
        else:
            v15_set_slot(db, int(row["slot_id"]), "idle")
            db.release_trial_resources(trial_id)
        recovered.append(trial_id)
    return recovered


def parse_search_trial_id(trial_id: str) -> tuple[str | None, str | None]:
    parts = trial_id.split("_")
    if len(parts) >= 5 and parts[0] == "t" and parts[2] == "n":
        return f"n_{parts[3]}", parts[4]
    return None, None


def reconcile_orphan_active_resources(db: AgentCampaignDB) -> list[str]:
    recovered: list[str] = []
    rows = db.conn.execute(
        """
        SELECT resource.trial_id
        FROM resources AS resource
        LEFT JOIN trials AS trial ON trial.trial_id = resource.trial_id
        WHERE resource.status!='released' AND trial.trial_id IS NULL
        ORDER BY resource.created_at
        """
    ).fetchall()
    for row in rows:
        trial_id = str(row["trial_id"])
        if trial_process_alive(trial_id):
            continue
        node_id, fidelity = parse_search_trial_id(trial_id)
        trial_dir = db.campaign_dir / "trials" / trial_id
        recipe_path = trial_dir / "recipe.json"
        recipe_payload: dict[str, Any] = {}
        if recipe_path.exists():
            recipe_payload = json.loads(recipe_path.read_text(encoding="utf-8"))
        metrics_path = trial_dir / "metrics.json"
        status = "failed"
        metrics: dict[str, Any] = {}
        error = "Recovered active resource without a trial row after runner/process exit"
        if metrics_path.exists():
            status = "completed"
            error = None
            with metrics_path.open("r", encoding="utf-8") as handle:
                metrics = json.load(handle)
        record = {
            "trial_id": trial_id,
            "recipe_id": recipe_payload.get("recipe_id", trial_id),
            "parent_id": recipe_payload.get("parent_id"),
            "benchmark_id": recipe_payload.get("benchmark_id", (db.get("config", {}) or {}).get("benchmark")),
            "mode": recipe_payload.get("mode", "unknown"),
            "eval_split": recipe_payload.get("eval_split", "validation"),
            "status": status,
            "command": [],
            "recipe_path": str(recipe_path),
            "trial_dir": str(trial_dir),
            "metrics_path": str(metrics_path),
            "metrics": metrics,
            "metadata": {"recovered_orphan_resource": True},
            "error": error,
            "started_at_utc": None,
            "finished_at_utc": utc_now(),
        }
        if node_id and fidelity:
            db.insert_trial_record(
                node_id=node_id,
                trial_id=trial_id,
                record=record,
                fidelity=fidelity,
                seed=42,
                protocol="search_train_val",
            )
            record_search_trial_result(db, node_id=node_id, trial_id=trial_id, fidelity=fidelity, record_payload=record)
        db.release_trial_resources(trial_id)
        recovered.append(trial_id)
    return recovered


def recover_campaign(campaign_arg: str | Path) -> dict[str, Any]:
    campaign_dir, _ = resolve_campaign_paths(campaign_arg)
    db = AgentCampaignDB(campaign_dir)
    try:
        status = db.status()
        pid = status["runner"]["pid"]
        if pid and not status["runner"]["alive"]:
            db.set("runner_pid", None)
            db.set("runner_backend", None)
            db.add_history("recover", "cleared dead runner pid", {"old_pid": pid})
        recovered_trials = reconcile_interrupted_running_trials(db)
        recovered_slots = reconcile_stale_search_slots(db)
        recovered_orphans = reconcile_orphan_active_resources(db)
        db.add_history(
            "recover",
            "state reconciliation complete",
            {
                "phase": db.phase(),
                "recovered_trials": recovered_trials,
                "recovered_slots": recovered_slots,
                "recovered_orphans": recovered_orphans,
            },
        )
        v15_recompute_counters(db)
        return {
            "status": "RECOVERED",
            "recovered_trials": recovered_trials,
            "recovered_slots": recovered_slots,
            "recovered_orphans": recovered_orphans,
            **db.status(),
        }
    finally:
        db.close()


def export_brief(campaign_arg: str | Path) -> str:
    campaign_dir, _ = resolve_campaign_paths(campaign_arg)
    db = AgentCampaignDB(campaign_dir)
    try:
        status = db.status()
        pending = status.get("pending_event")
        lines = [
            "# GenomeHarness Campaign Brief",
            "",
            f"- Campaign: `{status['campaign_dir']}`",
            f"- Phase: `{status['phase']}`",
            f"- Search mode: `{status.get('search_mode')}`",
            f"- Runner alive: `{status['runner']['alive']}`",
            f"- Current search phase: `{status.get('current_search_phase')}`",
            f"- Counts: `{status['counts']}`",
            f"- Next command: `{status['next_command']}`",
        ]
        pending_requests = status.get("pending_requests") or []
        if pending_requests:
            lines.extend(["", "## Pending Requests", ""])
            for request in pending_requests:
                lines.append(
                    f"- `{request['request_type']}` `{request['request_id']}` slot=`{request['slot_id']}` "
                    f"parent=`{request.get('selected_parent_id')}` status=`{request['status']}`"
                )
        if pending:
            lines.extend(
                [
                    "",
                    "## Pending Event",
                    "",
                    f"- Event: `{pending['event_id']}`",
                    f"- Type: `{pending['event_type']}`",
                    f"- Packet: `{pending.get('packet_path')}`",
                ]
            )
        return "\n".join(lines) + "\n"
    finally:
        db.close()


def status_campaign(campaign_arg: str | Path) -> dict[str, Any]:
    campaign_dir, _ = resolve_campaign_paths(campaign_arg)
    db = AgentCampaignDB(campaign_dir)
    try:
        return db.status()
    finally:
        db.close()


PRIMARY_METRIC = "eval_matthews_correlation"
FINAL_METRIC = "test_matthews_correlation"
FINAL_EXPECTED_SEEDS = (42, 43, 44)


def trial_record_from_row(row: dict[str, Any]) -> dict[str, Any]:
    try:
        payload = row.get("payload_json") if isinstance(row, dict) else row["payload_json"]
        parsed = json.loads(payload or "{}")
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def trial_metric_value(
    row: dict[str, Any],
    metric_name: str = PRIMARY_METRIC,
    *,
    allow_metric_fallback: bool = False,
) -> float | None:
    record = trial_record_from_row(row)
    metrics = record.get("metrics") if isinstance(record.get("metrics"), dict) else {}
    candidates = [metric_name]
    if allow_metric_fallback:
        if metric_name.startswith("eval_"):
            candidates.append(metric_name.replace("eval_", "test_", 1))
        elif metric_name.startswith("test_"):
            candidates.append(metric_name.replace("test_", "eval_", 1))
    value = None
    for candidate in candidates:
        value = metrics.get(candidate)
        if value is not None:
            break
    if value is None:
        return None
    try:
        return float(value)
    except Exception:
        return None


def final_method_for_trial(row: dict[str, Any]) -> str | None:
    trial_id = str(row.get("trial_id", ""))
    protocol = str(row.get("protocol", ""))
    record = trial_record_from_row(row)
    metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    method = str(metadata.get("method", ""))
    if method == "default_baseline" or protocol == "final_baseline_train_val_test" or "_baseline_final_" in trial_id:
        return "root"
    if method in {"genomeft_harness", "genomeharness"} or protocol == "final_harness_test_once" or "_harness_final_" in trial_id:
        return "agent"
    return None


def summarize_final_method(
    trials: list[dict[str, Any]],
    method: str,
    metric_name: str = FINAL_METRIC,
) -> dict[str, Any]:
    by_seed: dict[int, dict[str, Any]] = {}
    for row in trials:
        if final_method_for_trial(row) != method:
            continue
        if str(row.get("status")) not in {"completed", "dry_run"}:
            continue
        score = trial_metric_value(row, metric_name)
        if score is None:
            continue
        seed = int(row.get("seed") or 0)
        by_seed[seed] = {
            "seed": seed,
            "trial_id": str(row.get("trial_id", "")),
            "score": score,
            "status": str(row.get("status", "")),
        }
    rows = [by_seed[seed] for seed in sorted(by_seed)]
    values = [row["score"] for row in rows]
    mean_value = sum(values) / len(values) if values else None
    if len(values) > 1:
        variance = sum((value - mean_value) ** 2 for value in values) / (len(values) - 1)  # type: ignore[operator]
        std_value = variance ** 0.5
    elif values:
        std_value = 0.0
    else:
        std_value = None
    observed = {row["seed"] for row in rows}
    missing = [seed for seed in FINAL_EXPECTED_SEEDS if seed not in observed]
    return {
        "method": method,
        "metric": metric_name,
        "rows": rows,
        "count": len(rows),
        "expected_count": len(FINAL_EXPECTED_SEEDS),
        "missing_seeds": missing,
        "complete": not missing,
        "mean": mean_value,
        "std": std_value,
    }


def final_comparison_summary(trials: list[dict[str, Any]]) -> dict[str, Any]:
    root = summarize_final_method(trials, "root")
    agent = summarize_final_method(trials, "agent")
    root_by_seed = {row["seed"]: row for row in root["rows"]}
    agent_by_seed = {row["seed"]: row for row in agent["rows"]}
    seed_rows = []
    for seed in FINAL_EXPECTED_SEEDS:
        root_row = root_by_seed.get(seed)
        agent_row = agent_by_seed.get(seed)
        root_score = root_row["score"] if root_row else None
        agent_score = agent_row["score"] if agent_row else None
        delta = agent_score - root_score if root_score is not None and agent_score is not None else None
        seed_rows.append(
            {
                "seed": seed,
                "root_score": root_score,
                "agent_score": agent_score,
                "delta": delta,
                "root_trial_id": root_row["trial_id"] if root_row else "",
                "agent_trial_id": agent_row["trial_id"] if agent_row else "",
                "improved": bool(delta is not None and delta > 0),
            }
        )
    complete = bool(root["complete"] and agent["complete"])
    delta_mean = None
    relative_gain = None
    improved_count = sum(1 for row in seed_rows if row["delta"] is not None and row["delta"] > 0)
    paired_count = sum(1 for row in seed_rows if row["delta"] is not None)
    if root["mean"] is not None and agent["mean"] is not None:
        delta_mean = float(agent["mean"]) - float(root["mean"])
        if abs(float(root["mean"])) > 1e-12:
            relative_gain = delta_mean / abs(float(root["mean"])) * 100.0
    return {
        "root": root,
        "agent": agent,
        "seed_rows": seed_rows,
        "complete": complete,
        "delta_mean": delta_mean,
        "relative_gain_percent": relative_gain,
        "improved_count": improved_count,
        "paired_count": paired_count,
    }


def cleanup_campaign_checkpoints(campaign_dir: Path) -> dict[str, Any]:
    trials_dir = campaign_dir / "trials"
    removed: list[dict[str, Any]] = []
    if not trials_dir.exists():
        return {"removed_count": 0, "removed": removed, "bytes_removed": 0}
    checkpoint_dirs = []
    for path in trials_dir.rglob("*"):
        if not path.is_dir():
            continue
        if path.name == "checkpoints":
            checkpoint_dirs.append(path)
        elif path.name.startswith("checkpoint-") and not any(parent.name == "checkpoints" for parent in path.parents):
            checkpoint_dirs.append(path)
    checkpoint_dirs.sort(key=lambda path: len(path.parts))
    seen: set[Path] = set()
    bytes_removed = 0
    for path in checkpoint_dirs:
        if path in seen or not path.exists():
            continue
        if any(parent in seen for parent in path.parents):
            continue
        size = 0
        for file_path in path.rglob("*"):
            if file_path.is_file():
                try:
                    size += file_path.stat().st_size
                except OSError:
                    pass
        shutil.rmtree(path, ignore_errors=True)
        seen.add(path)
        bytes_removed += size
        removed.append({"path": str(path), "bytes": size})
    return {"removed_count": len(removed), "removed": removed, "bytes_removed": bytes_removed}


def fmt_report_number(value: float | None, digits: int = 4, *, signed: bool = False, suffix: str = "") -> str:
    if value is None:
        return "pending"
    prefix = "+" if signed and value > 0 else ""
    return f"{prefix}{value:.{digits}f}{suffix}"


def fmt_report_mean_std(summary: dict[str, Any]) -> str:
    if summary.get("mean") is None:
        return "pending"
    return f"{fmt_report_number(summary.get('mean'))} +/- {fmt_report_number(summary.get('std'))}"


def fmt_report_mean_std_html(summary: dict[str, Any]) -> str:
    if summary.get("mean") is None:
        return "pending"
    return f"{fmt_report_number(summary.get('mean'))} &plusmn; {fmt_report_number(summary.get('std'))}"


def report_campaign_v14(campaign_arg: str | Path) -> dict[str, Any]:
    campaign_dir, _ = resolve_campaign_paths(campaign_arg)
    reports = campaign_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    db = AgentCampaignDB(campaign_dir)
    try:
        status = db.status()
        config = db.get("config", {}) or {}
        config_overrides = config.get("config_overrides") or collect_config_overrides(config)
        nodes = [dict(row) for row in db.conn.execute("SELECT * FROM nodes ORDER BY node_id").fetchall()]
        trials = [dict(row) for row in db.conn.execute("SELECT * FROM trials ORDER BY trial_id").fetchall()]
        proposals = [dict(row) for row in db.conn.execute("SELECT * FROM proposals ORDER BY created_at").fetchall()]
        repairs = [dict(row) for row in db.conn.execute("SELECT * FROM repairs ORDER BY created_at").fetchall()]
        final_summary = final_comparison_summary(trials)
        root_final = final_summary["root"]
        agent_final = final_summary["agent"]
        final_ready = bool(final_summary["complete"])
        evolution_path = reports / "evolution_tree.json"
        evolution_tree = write_evolution_tree(campaign_dir, evolution_path)
        final_status_text = (
            "complete: root and agent final each have seeds 42/43/44"
            if final_ready
            else (
                "incomplete: root missing seeds "
                f"{root_final['missing_seeds']}; agent missing seeds {agent_final['missing_seeds']}"
            )
        )
        seed_delta_md = [
            "| Seed | Root baseline MCC | Agent final MCC | Delta MCC | Root trial | Agent trial |",
            "| --- | ---: | ---: | ---: | --- | --- |",
        ]
        for seed_row in final_summary["seed_rows"]:
            seed_delta_md.append(
                "| "
                f"{seed_row['seed']} | "
                f"{fmt_report_number(seed_row['root_score'])} | "
                f"{fmt_report_number(seed_row['agent_score'])} | "
                f"{fmt_report_number(seed_row['delta'], signed=True)} | "
                f"`{seed_row['root_trial_id'] or 'pending'}` | "
                f"`{seed_row['agent_trial_id'] or 'pending'}` |"
            )
        evolution_path_md = " -> ".join(f"`{node_id}`" for node_id in evolution_tree.get("best_path", [])) or "`pending`"
        evolution_trace_md = [
            "| Step | Node | Evolution parent | Val MCC | Delta vs root | Focus | Recipe change |",
            "| ---: | --- | --- | ---: | ---: | --- | --- |",
        ]
        trace_rows = evolution_tree.get("trace_rows") or []
        if trace_rows:
            for row in trace_rows:
                recipe_change = str(row.get("recipe_change") or "").replace("|", "/")
                evolution_trace_md.append(
                    "| "
                    f"{row.get('rank')} | "
                    f"`{row.get('node_id')}` | "
                    f"`{row.get('semantic_parent_id') or 'n_0000'}` | "
                    f"{fmt_report_number(row.get('val_mcc'))} | "
                    f"{fmt_report_number(row.get('delta_vs_root'), signed=True)} | "
                    f"{row.get('primary_focus') or 'unknown'} | "
                    f"{recipe_change} |"
                )
        else:
            evolution_trace_md.append("|  | pending |  |  |  |  | No completed non-root recipe yet. |")
        md = reports / "report_v15.md"
        html_path = reports / "report_v15.html"
        md_text = "\n".join(
            [
                "# GenomeHarness Report v15",
                "",
                "## Executive Summary",
                "",
                f"- Phase: `{status['phase']}`",
                f"- Nodes: `{status['counts']['nodes']}`",
                f"- Trials: `{status['counts']['trials']}`",
                f"- Proposals: `{status['counts']['proposals']}`",
                f"- Repairs: `{status['counts']['repairs']}`",
                "",
                "## Root vs Agent Final",
                "",
                f"- Status: `{final_status_text}`",
                f"- Root baseline final MCC: `{fmt_report_mean_std(root_final)}` ({root_final['count']}/3 seeds)",
                f"- Agent final MCC: `{fmt_report_mean_std(agent_final)}` ({agent_final['count']}/3 seeds)",
                f"- Absolute MCC delta: `{fmt_report_number(final_summary['delta_mean'], signed=True)}`",
                f"- Relative gain: `{fmt_report_number(final_summary['relative_gain_percent'], signed=True, suffix='%')}`",
                f"- Improved paired seeds: `{final_summary['improved_count']}/{final_summary['paired_count']}`",
                "",
                *seed_delta_md,
                "",
                "## Evolutionary Recipe Tree",
                "",
                f"- Derived tree artifact: `{evolution_path}`",
                f"- Raw root children: `{evolution_tree.get('raw_root_child_count')}`",
                f"- Evolutionary root children: `{evolution_tree.get('semantic_root_child_count')}`",
                f"- Max evolutionary depth: `{evolution_tree.get('max_semantic_depth')}`",
                f"- Best evolutionary path: {evolution_path_md}",
                f"- Parent assignment reasons: `{json.dumps(evolution_tree.get('semantic_reason_counts', {}), sort_keys=True)}`",
                "",
                "### Winning Path Evolution",
                "",
                *evolution_trace_md,
                "",
                "## Protocol Audit",
                "",
                "- Search/confirmation test access: enforced by protocol checks.",
                f"- Final comparison completeness: `{final_status_text}`.",
                "- Final gain is marked pending unless both root and agent final have three completed seeds.",
                "",
                "## Config Overrides",
                "",
                *(
                    [
                        f"- `{item['setting']}`: default `{item['default']}` -> actual `{item['actual']}` ({item.get('source', 'override')})"
                        for item in config_overrides
                    ]
                    if config_overrides
                    else ["- None; campaign used v15 defaults for search-control settings."]
                ),
                "",
                "## Agent Decision Evidence",
                "",
                f"- Pending event: `{status.get('pending_event')}`",
                "",
                "## Nodes",
                "",
                *[f"- `{row['node_id']}` status=`{row['status']}` parent=`{row['parent_id']}`" for row in nodes],
                "",
                "## Repairs",
                "",
                *[f"- `{row['repair_id']}` status=`{row['status']}`" for row in repairs],
                "",
                "## Trials",
                "",
                *[
                    f"- `{row['trial_id']}` node=`{row['node_id']}` fidelity=`{row['fidelity']}` protocol=`{row['protocol']}` status=`{row['status']}`"
                    for row in trials
                ],
            ]
        )
        md.write_text(md_text + "\n", encoding="utf-8")
        def node_payload_value(row: dict[str, Any], key: str) -> Any:
            try:
                return json.loads(row["payload_json"]).get(key)
            except Exception:
                return None

        rows = "".join(
            f"<tr><td>{html.escape(row['node_id'])}</td><td>{html.escape(str(row['parent_id']))}</td>"
            f"<td>{html.escape(str(node_payload_value(row, 'family_key')))}</td>"
            f"<td>{html.escape(str(node_payload_value(row, 'granularity')))}</td>"
            f"<td>{html.escape(row['status'])}</td><td>{html.escape(str(row['best_level3_mcc']))}</td></tr>"
            for row in nodes
        )
        proposal_rows = "".join(
            f"<tr><td>{html.escape(row['proposal_id'])}</td><td>{html.escape(row['status'])}</td>"
            f"<td>{html.escape(row['reject_reasons'] or '')}</td></tr>"
            for row in proposals
        )
        trial_rows = "".join(
            f"<tr><td>{html.escape(row['trial_id'])}</td><td>{html.escape(str(row['node_id']))}</td>"
            f"<td>{html.escape(str(row['fidelity']))}</td><td>{html.escape(str(row['protocol']))}</td>"
            f"<td>{html.escape(row['status'])}</td><td>{html.escape(str(row['runtime_seconds']))}</td></tr>"
            for row in trials
        )
        override_rows = "".join(
            f"<tr><td>{html.escape(str(item.get('setting')))}</td><td>{html.escape(str(item.get('default')))}</td>"
            f"<td>{html.escape(str(item.get('actual')))}</td><td>{html.escape(str(item.get('source', 'override')))}</td></tr>"
            for item in config_overrides
        )
        if not override_rows:
            override_rows = "<tr><td colspan=\"4\">None; campaign used v15 defaults for search-control settings.</td></tr>"
        evolution_reason_rows = "".join(
            f"<tr><td>{html.escape(str(reason))}</td><td>{count}</td></tr>"
            for reason, count in sorted((evolution_tree.get("semantic_reason_counts") or {}).items())
        ) or "<tr><td colspan=\"2\">No derived edge yet.</td></tr>"
        evolution_path_html = " &rarr; ".join(
            f"<code>{html.escape(str(node_id))}</code>" for node_id in evolution_tree.get("best_path", [])
        ) or "<code>pending</code>"
        evolution_trace_rows = "".join(
            "<tr>"
            f"<td>{html.escape(str(row.get('rank')))}</td>"
            f"<td>{html.escape(str(row.get('node_id')))}</td>"
            f"<td>{html.escape(str(row.get('semantic_parent_id') or 'n_0000'))}</td>"
            f"<td>{fmt_report_number(row.get('val_mcc'))}</td>"
            f"<td>{fmt_report_number(row.get('delta_vs_root'), signed=True)}</td>"
            f"<td>{html.escape(str(row.get('primary_focus') or 'unknown'))}</td>"
            f"<td>{html.escape(str(row.get('recipe_change') or ''))}</td>"
            "</tr>"
            for row in trace_rows
        )
        if not evolution_trace_rows:
            evolution_trace_rows = "<tr><td colspan=\"7\">No completed non-root recipe yet.</td></tr>"
        completion_class = "pass" if final_ready else "warn"
        delta_class = "gain-pos" if (final_summary["delta_mean"] or 0.0) > 0 else "gain-neg"
        final_method_rows = "".join(
            [
                "<tr><td>Root baseline final</td>"
                f"<td>{root_final['count']}/3</td>"
                f"<td>{fmt_report_mean_std_html(root_final)}</td>"
                f"<td>{html.escape(', '.join(str(seed) for seed in root_final['missing_seeds']) or 'none')}</td></tr>",
                "<tr><td>Agent final</td>"
                f"<td>{agent_final['count']}/3</td>"
                f"<td>{fmt_report_mean_std_html(agent_final)}</td>"
                f"<td>{html.escape(', '.join(str(seed) for seed in agent_final['missing_seeds']) or 'none')}</td></tr>",
            ]
        )
        seed_delta_rows = "".join(
            "<tr>"
            f"<td>{row['seed']}</td>"
            f"<td>{fmt_report_number(row['root_score'])}</td>"
            f"<td>{fmt_report_number(row['agent_score'])}</td>"
            f"<td class=\"{'gain-pos' if row['delta'] is not None and row['delta'] > 0 else 'gain-neg'}\">{fmt_report_number(row['delta'], signed=True)}</td>"
            f"<td>{html.escape(row['root_trial_id'] or 'pending')}</td>"
            f"<td>{html.escape(row['agent_trial_id'] or 'pending')}</td>"
            "</tr>"
            for row in final_summary["seed_rows"]
        )
        html_text = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>GenomeHarness Report v15</title>
<style>
body {{ font-family: Inter, Arial, sans-serif; margin: 32px; color: #1f2937; background: #f8fafc; }}
.grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }}
.card {{ background: white; border: 1px solid #e5e7eb; border-radius: 8px; padding: 14px; }}
.label {{ color: #64748b; font-size: 12px; text-transform: uppercase; }}
.value {{ font-size: 24px; font-weight: 700; margin-top: 6px; }}
section {{ background: white; border: 1px solid #e5e7eb; border-radius: 8px; padding: 18px; margin-top: 16px; }}
table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
th, td {{ border-bottom: 1px solid #e5e7eb; padding: 8px; text-align: left; }}
code {{ background: #f1f5f9; padding: 2px 5px; border-radius: 4px; }}
.pass {{ color: #047857; }}
.warn {{ color: #b45309; }}
.gain-pos {{ color: #047857; font-weight: 700; }}
.gain-neg {{ color: #b91c1c; font-weight: 700; }}
.muted {{ color: #64748b; }}
</style>
</head>
<body>
<h1>GenomeHarness Report v15</h1>
<div class="grid">
  <div class="card"><div class="label">Phase</div><div class="value">{html.escape(status['phase'])}</div></div>
  <div class="card"><div class="label">Nodes</div><div class="value">{status['counts']['nodes']}</div></div>
  <div class="card"><div class="label">Trials</div><div class="value">{status['counts']['trials']}</div></div>
  <div class="card"><div class="label">Proposals</div><div class="value">{status['counts']['proposals']}</div></div>
</div>
<section>
  <h2>Root Baseline vs Agent Final</h2>
  <div class="grid">
    <div class="card"><div class="label">Root final MCC</div><div class="value">{fmt_report_mean_std_html(root_final)}</div><div class="muted">{root_final['count']}/3 seeds</div></div>
    <div class="card"><div class="label">Agent final MCC</div><div class="value">{fmt_report_mean_std_html(agent_final)}</div><div class="muted">{agent_final['count']}/3 seeds</div></div>
    <div class="card"><div class="label">Delta MCC</div><div class="value {delta_class}">{fmt_report_number(final_summary['delta_mean'], signed=True)}</div><div class="muted">agent - root</div></div>
    <div class="card"><div class="label">Relative gain</div><div class="value {delta_class}">{fmt_report_number(final_summary['relative_gain_percent'], signed=True, suffix='%')}</div><div class="muted">mean MCC</div></div>
  </div>
  <p class="{completion_class}"><strong>Final comparison status:</strong> {html.escape(final_status_text)}. Improved paired seeds: {final_summary['improved_count']}/{final_summary['paired_count']}.</p>
  <h3>Method Summary</h3>
  <table><thead><tr><th>Method</th><th>Completed seeds</th><th>MCC mean &plusmn; std</th><th>Missing seeds</th></tr></thead><tbody>{final_method_rows}</tbody></table>
  <h3>Per-seed Delta</h3>
  <table><thead><tr><th>Seed</th><th>Root baseline MCC</th><th>Agent final MCC</th><th>Delta MCC</th><th>Root trial</th><th>Agent trial</th></tr></thead><tbody>{seed_delta_rows}</tbody></table>
</section>
<section>
  <h2>Evolutionary Recipe Tree</h2>
  <p>This derived tree is report-only: it reorganizes recipe nodes by semantic recipe proximity while preserving the raw execution/MCTS parent table below for audit.</p>
  <div class="grid">
    <div class="card"><div class="label">Raw root children</div><div class="value">{evolution_tree.get('raw_root_child_count')}</div></div>
    <div class="card"><div class="label">Evolution root children</div><div class="value">{evolution_tree.get('semantic_root_child_count')}</div></div>
    <div class="card"><div class="label">Evolution depth</div><div class="value">{evolution_tree.get('max_semantic_depth')}</div></div>
    <div class="card"><div class="label">Best node</div><div class="value">{html.escape(str(evolution_tree.get('best_node') or 'pending'))}</div></div>
  </div>
  <h3>Best Evolutionary Path</h3>
  <p>{evolution_path_html}</p>
  <h3>Winning Path Evolution</h3>
  <table><thead><tr><th>Step</th><th>Node</th><th>Evolution parent</th><th>Val MCC</th><th>Delta vs root</th><th>Focus</th><th>Recipe change</th></tr></thead><tbody>{evolution_trace_rows}</tbody></table>
  <h3>Parent Assignment Reasons</h3>
  <table><thead><tr><th>Reason</th><th>Edges</th></tr></thead><tbody>{evolution_reason_rows}</tbody></table>
  <p class="muted">Artifact: <code>{html.escape(str(evolution_path))}</code></p>
</section>
<section><h2>Protocol Audit</h2><p>Test metrics are final-only. Final gain is marked pending unless root and agent final each have three completed seeds.</p></section>
<section><h2>Config Overrides</h2><table><thead><tr><th>Setting</th><th>Default</th><th>Actual</th><th>Source</th></tr></thead><tbody>{override_rows}</tbody></table></section>
<section><h2>Agent Decision Evidence</h2><pre>{html.escape(json.dumps(status.get('pending_event'), indent=2, sort_keys=True, default=str))}</pre></section>
<section><h2>Search Tree Nodes</h2><table><thead><tr><th>Node</th><th>Parent</th><th>Family</th><th>Granularity</th><th>Status</th><th>Best Level3 MCC</th></tr></thead><tbody>{rows}</tbody></table></section>
<section><h2>Proposal Records</h2><table><thead><tr><th>Proposal</th><th>Status</th><th>Reject Reasons</th></tr></thead><tbody>{proposal_rows}</tbody></table></section>
<section><h2>Trial Records</h2><table><thead><tr><th>Trial</th><th>Node</th><th>Fidelity</th><th>Protocol</th><th>Status</th><th>Runtime sec</th></tr></thead><tbody>{trial_rows}</tbody></table></section>
<section><h2>Reproducibility</h2><p>State database: <code>{html.escape(str(db.db_path))}</code></p></section>
</body>
</html>
"""
        html_path.write_text(html_text, encoding="utf-8")
        cleanup_summary = {"removed_count": 0, "removed": [], "bytes_removed": 0, "skipped": True}
        cleanup_enabled = config_bool(config, "cleanup_checkpoints_after_report", bool(DEFAULT_CONTROL_CONFIG["cleanup_checkpoints_after_report"]))
        keep_checkpoints = config_bool(config, "keep_checkpoints", False)
        if status["phase"] == "DONE" and cleanup_enabled and not keep_checkpoints:
            cleanup_summary = cleanup_campaign_checkpoints(campaign_dir)
            cleanup_summary["skipped"] = False
            cleanup_path = reports / "checkpoint_cleanup.json"
            cleanup_path.write_text(json.dumps(cleanup_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            db.add_history("cleanup", "deleted checkpoint directories after report", cleanup_summary)
        return {
            "report_md": str(md),
            "report_html": str(html_path),
            "evolution_tree": str(evolution_path),
            "checkpoint_cleanup": cleanup_summary,
            "status": status,
        }
    finally:
        db.close()


def suite_config_path(suite_dir: Path) -> Path:
    return suite_dir / "suite_config.json"


def suite_summary_path(suite_dir: Path) -> Path:
    return suite_dir / "suite_summary.csv"


def suite_campaigns_dir(suite_dir: Path) -> Path:
    return suite_dir / "campaigns"


def init_suite(
    *,
    suite_dir: str | Path,
    model: str,
    benchmark_family: str,
    benchmark_root: Path = DEFAULT_BENCHMARK_ROOT,
    benchmarks: list[str] | None = None,
    execute: bool = False,
    smoke_test: bool = False,
    gpus: str = "auto",
    search_mode: str = str(DEFAULT_CONTROL_CONFIG["search_mode"]),
    search_active_wall_time_cap: str = str(DEFAULT_CONTROL_CONFIG["search_active_wall_time_cap"]),
    search_max_trials: int = int(DEFAULT_CONTROL_CONFIG["search_max_trials"]),
    search_max_parallel_trials: int | str = int(DEFAULT_CONTROL_CONFIG["search_max_parallel_trials"]),
    target_active_search_slots: int = int(DEFAULT_CONTROL_CONFIG["target_active_search_slots"]),
    proposal_request_timeout_seconds: int = int(DEFAULT_CONTROL_CONFIG["proposal_request_timeout_seconds"]),
    freeze_request_timeout_seconds: int = int(DEFAULT_CONTROL_CONFIG["freeze_request_timeout_seconds"]),
    mcts_ucb_c: float = float(DEFAULT_CONTROL_CONFIG["mcts_ucb_c"]),
    mcts_reservation_beta: float = float(DEFAULT_CONTROL_CONFIG["mcts_reservation_beta"]),
    progressive_widening_k: float = float(DEFAULT_CONTROL_CONFIG["progressive_widening_k"]),
    progressive_widening_alpha: float = float(DEFAULT_CONTROL_CONFIG["progressive_widening_alpha"]),
    max_bootstrap_focus_retries: int = int(DEFAULT_CONTROL_CONFIG["max_bootstrap_focus_retries"]),
    min_delta: float = float(DEFAULT_CONTROL_CONFIG["min_delta"]),
    patience: int = int(DEFAULT_CONTROL_CONFIG["patience"]),
    level1_train_data_fraction: float = float(DEFAULT_CONTROL_CONFIG["level1_train_data_fraction"]),
    level2_train_data_fraction: float = float(DEFAULT_CONTROL_CONFIG["level2_train_data_fraction"]),
    level3_train_data_fraction: float = float(DEFAULT_CONTROL_CONFIG["level3_train_data_fraction"]),
    level1_promotion_fraction: float = float(DEFAULT_CONTROL_CONFIG["level1_promotion_fraction"]),
    level1_max_promotions_per_batch: int = int(DEFAULT_CONTROL_CONFIG["level1_max_promotions_per_batch"]),
    level2_promotion_fraction: float = float(DEFAULT_CONTROL_CONFIG["level2_promotion_fraction"]),
    level2_max_promotions_per_batch: int = int(DEFAULT_CONTROL_CONFIG["level2_max_promotions_per_batch"]),
    late_level3_density_window: int = int(DEFAULT_CONTROL_CONFIG["late_level3_density_window"]),
    late_level3_min_count: int = int(DEFAULT_CONTROL_CONFIG["late_level3_min_count"]),
    agent_early_check_interval_seconds: int = int(DEFAULT_CONTROL_CONFIG["agent_early_check_interval_seconds"]),
    agent_late_check_interval_seconds: int = int(DEFAULT_CONTROL_CONFIG["agent_late_check_interval_seconds"]),
    min_free_gpu_memory_mb: int = int(DEFAULT_CONTROL_CONFIG["min_free_gpu_memory_mb"]),
    reserve_gpu_memory_mb: int = int(DEFAULT_CONTROL_CONFIG["reserve_gpu_memory_mb"]),
    max_search_gpus: int = int(DEFAULT_CONTROL_CONFIG["max_search_gpus"]),
    allow_high_utilization: bool = bool(DEFAULT_CONTROL_CONFIG["allow_high_utilization"]),
    max_gpu_utilization_percent: int = int(DEFAULT_CONTROL_CONFIG["max_gpu_utilization_percent"]),
) -> dict[str, Any]:
    suite = Path(suite_dir).expanduser().resolve()
    suite.mkdir(parents=True, exist_ok=True)
    registry = BenchmarkRegistry(benchmark_root)
    if benchmarks:
        benchmark_ids = benchmarks
    else:
        benchmark_ids = [task.benchmark_id for task in registry.list_tasks() if task.benchmark == benchmark_family]
    if not benchmark_ids:
        raise ValueError(f"No benchmarks found for family {benchmark_family!r}")
    campaigns_dir = suite_campaigns_dir(suite)
    campaigns_dir.mkdir(parents=True, exist_ok=True)
    resolved_model = resolve_model_path(model)
    tasks = []
    for order, benchmark_id in enumerate(benchmark_ids, start=1):
        task_dir = campaigns_dir / safe_slug(benchmark_id)
        task_dir.mkdir(parents=True, exist_ok=True)
        config = {
            "model": resolved_model,
            "benchmark": benchmark_id,
            "agent_mode": "interactive",
            "search_mode": search_mode,
            "execute": execute,
            "smoke_test": smoke_test,
            "gpus": gpus,
            "gpu_selection": "tiered_process_lease_memory",
            "allow_high_utilization": allow_high_utilization,
            "max_gpu_utilization_percent": max_gpu_utilization_percent,
            "max_search_gpus": max_search_gpus,
            "min_free_gpu_memory_mb": min_free_gpu_memory_mb,
            "reserve_gpu_memory_mb": reserve_gpu_memory_mb,
            "search_max_parallel_trials": search_max_parallel_trials,
            "target_active_search_slots": target_active_search_slots,
            "proposal_request_timeout_seconds": proposal_request_timeout_seconds,
            "freeze_request_timeout_seconds": freeze_request_timeout_seconds,
            "mcts_ucb_c": mcts_ucb_c,
            "mcts_reservation_beta": mcts_reservation_beta,
            "progressive_widening_k": progressive_widening_k,
            "progressive_widening_alpha": progressive_widening_alpha,
            "max_bootstrap_focus_retries": max_bootstrap_focus_retries,
            "per_device_train_batch_size": 32,
            "gradient_accumulation_steps": 1,
            "pooling_type": "mean",
            "loss_type": "cross_entropy",
            "layerwise_lr_decay": None,
            "classifier_dropout": None,
            "search_active_wall_time_cap": search_active_wall_time_cap,
            "search_max_trials": search_max_trials,
            "runner_trial_heartbeat_interval_seconds": 60,
            "token_budget_mode": "concise",
            "python": str(DEFAULT_CONDA_PYTHON),
            "stable_confirmation_max_recipe_candidates": DEFAULT_CONTROL_CONFIG[
                "stable_confirmation_max_recipe_candidates"
            ],
            "confirmation_collapse_check_interval_seconds": DEFAULT_CONTROL_CONFIG[
                "confirmation_collapse_check_interval_seconds"
            ],
            "final_policy": "stable_confirmation_fixed_seeds_then_test_once",
            "cleanup_checkpoints_after_report": True,
        }
        config["config_overrides"] = collect_config_overrides(config)
        config_path = task_dir / "config.yaml"
        try:
            import yaml  # type: ignore

            config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        except Exception:
            config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tasks.append(
            {
                "order": order,
                "benchmark_id": benchmark_id,
                "campaign_dir": str(task_dir),
                "config_path": str(config_path),
            }
        )
    suite_payload = {
        "schema_version": "genomeharness-suite-v15",
        "model": resolved_model,
        "benchmark_family": benchmark_family,
        "benchmark_root": str(Path(benchmark_root).resolve()),
        "execute": execute,
        "smoke_test": smoke_test,
        "gpus": gpus,
        "config_overrides": collect_config_overrides(
            {
                "search_active_wall_time_cap": search_active_wall_time_cap,
                "search_mode": search_mode,
                "search_max_trials": search_max_trials,
                "search_max_parallel_trials": search_max_parallel_trials,
                "target_active_search_slots": target_active_search_slots,
                "proposal_request_timeout_seconds": proposal_request_timeout_seconds,
                "freeze_request_timeout_seconds": freeze_request_timeout_seconds,
                "mcts_ucb_c": mcts_ucb_c,
                "mcts_reservation_beta": mcts_reservation_beta,
                "progressive_widening_k": progressive_widening_k,
                "progressive_widening_alpha": progressive_widening_alpha,
                "max_bootstrap_focus_retries": max_bootstrap_focus_retries,
                "min_free_gpu_memory_mb": min_free_gpu_memory_mb,
                "reserve_gpu_memory_mb": reserve_gpu_memory_mb,
                "max_search_gpus": max_search_gpus,
                "allow_high_utilization": allow_high_utilization,
                "max_gpu_utilization_percent": max_gpu_utilization_percent,
                "token_budget_mode": "concise",
            }
        ),
        "tasks": tasks,
    }
    suite_config_path(suite).write_text(json.dumps(suite_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_suite_summary(suite)
    return suite_status(suite)


def read_suite_config(suite_dir: str | Path) -> dict[str, Any]:
    path = suite_config_path(Path(suite_dir).expanduser().resolve())
    if not path.exists():
        raise FileNotFoundError(f"Suite config not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def suite_task_status(task: dict[str, Any]) -> dict[str, Any]:
    campaign_dir = Path(task["campaign_dir"])
    db_path = campaign_dir / "state.sqlite"
    if not db_path.exists():
        return {**task, "phase": "NOT_STARTED", "pending_event": None, "counts": {}, "runner_alive": False}
    db = AgentCampaignDB(campaign_dir)
    try:
        status = db.status()
        return {
            **task,
            "phase": status["phase"],
            "pending_event": status.get("pending_event"),
            "counts": status["counts"],
            "runner_alive": status["runner"]["alive"],
            "next_command": status.get("next_command"),
            "best_node_id": status.get("best_node_id"),
            "frozen_node_id": status.get("frozen_node_id"),
        }
    finally:
        db.close()


def suite_status(suite_dir: str | Path) -> dict[str, Any]:
    suite = Path(suite_dir).expanduser().resolve()
    config = read_suite_config(suite)
    tasks = [suite_task_status(task) for task in config["tasks"]]
    by_phase: dict[str, int] = {}
    for task in tasks:
        by_phase[task["phase"]] = by_phase.get(task["phase"], 0) + 1
    current = next((task for task in tasks if task["phase"] not in {"DONE", "FAILED"}), tasks[-1] if tasks else None)
    payload = {
        "suite_dir": str(suite),
        "model": config["model"],
        "benchmark_family": config["benchmark_family"],
        "num_tasks": len(tasks),
        "by_phase": by_phase,
        "current_task": current,
        "tasks": tasks,
        "next_command": suite_next_command(suite, current),
    }
    write_suite_summary(suite, status_payload=payload)
    return payload


def suite_next_command(suite: Path, current: dict[str, Any] | None) -> str:
    if not current or current["phase"] in {"DONE", "FAILED"}:
        return "suite complete"
    if current["phase"] == "NOT_STARTED":
        return f"genharness suite-start-next --suite {suite}"
    return current.get("next_command") or f"genharness advance --campaign {current['campaign_dir']} --wait"


def write_suite_summary(suite_dir: str | Path, status_payload: dict[str, Any] | None = None) -> None:
    suite = Path(suite_dir).expanduser().resolve()
    payload = status_payload or {
        "tasks": [suite_task_status(task) for task in read_suite_config(suite)["tasks"]],
    }
    path = suite_summary_path(suite)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "order",
        "benchmark_id",
        "phase",
        "campaign_dir",
        "runner_alive",
        "nodes",
        "trials",
        "proposals",
        "best_node_id",
        "frozen_node_id",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for task in payload["tasks"]:
            counts = task.get("counts") or {}
            writer.writerow(
                {
                    "order": task.get("order"),
                    "benchmark_id": task.get("benchmark_id"),
                    "phase": task.get("phase"),
                    "campaign_dir": task.get("campaign_dir"),
                    "runner_alive": task.get("runner_alive"),
                    "nodes": counts.get("nodes"),
                    "trials": counts.get("trials"),
                    "proposals": counts.get("proposals"),
                    "best_node_id": task.get("best_node_id"),
                    "frozen_node_id": task.get("frozen_node_id"),
                }
            )


def suite_start_next(suite_dir: str | Path) -> dict[str, Any]:
    status = suite_status(suite_dir)
    current = status.get("current_task")
    if not current:
        return {**status, "status": "SUITE_EMPTY"}
    if current["phase"] in {"DONE", "FAILED"}:
        return {**status, "status": "SUITE_COMPLETE"}
    if current["phase"] == "NOT_STARTED":
        preflight_campaign(current["config_path"])
        start_payload = start_campaign(current["config_path"])
    else:
        start_payload = start_campaign(current["campaign_dir"])
    updated = suite_status(suite_dir)
    return {"status": "STARTED_TASK", "task": current, "campaign_start": start_payload, "suite": updated}


def gpu_inventory() -> dict[str, Any]:
    return resource_allocation_policy({"gpus": "auto"}, db=None)


def existing_run_inventory(project: Path) -> dict[str, Any]:
    runs_dir = project / "runs"
    suites_dir = runs_dir / "suites"
    suite_records = []
    if suites_dir.exists():
        for path in sorted(suites_dir.iterdir(), key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)[:10]:
            if path.is_symlink():
                continue
            if (path / "suite_config.json").exists():
                suite_records.append({"path": str(path), "kind": "genomeharness_suite", "has_summary": (path / "suite_summary.csv").exists()})
            elif (path / "agent_runtime.sqlite").exists():
                suite_records.append({"path": str(path), "kind": "legacy_supervisor_suite"})
    campaign_records = []
    if runs_dir.exists():
        for path in sorted(runs_dir.iterdir(), key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)[:10]:
            if path.is_symlink() or not path.is_dir() or path.name == "suites":
                continue
            if (path / "state.sqlite").exists():
                campaign_records.append({"path": str(path), "kind": "genomeharness_campaign"})
            elif (path / "campaign_state.json").exists():
                campaign_records.append({"path": str(path), "kind": "legacy_campaign"})
    return {"suites": suite_records, "campaigns": campaign_records}


def build_plan_preview(
    *,
    project: str | Path,
    model: str,
    benchmark: str,
    scope: str = "auto",
    benchmark_root: Path = DEFAULT_BENCHMARK_ROOT,
    gpus: str = "auto",
    search_mode: str = str(DEFAULT_CONTROL_CONFIG["search_mode"]),
    search_active_wall_time_cap: str = str(DEFAULT_CONTROL_CONFIG["search_active_wall_time_cap"]),
    search_max_trials: int = int(DEFAULT_CONTROL_CONFIG["search_max_trials"]),
    search_max_parallel_trials: int | str = int(DEFAULT_CONTROL_CONFIG["search_max_parallel_trials"]),
    target_active_search_slots: int = int(DEFAULT_CONTROL_CONFIG["target_active_search_slots"]),
    proposal_request_timeout_seconds: int = int(DEFAULT_CONTROL_CONFIG["proposal_request_timeout_seconds"]),
    freeze_request_timeout_seconds: int = int(DEFAULT_CONTROL_CONFIG["freeze_request_timeout_seconds"]),
    mcts_ucb_c: float = float(DEFAULT_CONTROL_CONFIG["mcts_ucb_c"]),
    mcts_reservation_beta: float = float(DEFAULT_CONTROL_CONFIG["mcts_reservation_beta"]),
    progressive_widening_k: float = float(DEFAULT_CONTROL_CONFIG["progressive_widening_k"]),
    progressive_widening_alpha: float = float(DEFAULT_CONTROL_CONFIG["progressive_widening_alpha"]),
    max_bootstrap_focus_retries: int = int(DEFAULT_CONTROL_CONFIG["max_bootstrap_focus_retries"]),
    min_delta: float = float(DEFAULT_CONTROL_CONFIG["min_delta"]),
    patience: int = int(DEFAULT_CONTROL_CONFIG["patience"]),
    level1_train_data_fraction: float = float(DEFAULT_CONTROL_CONFIG["level1_train_data_fraction"]),
    level2_train_data_fraction: float = float(DEFAULT_CONTROL_CONFIG["level2_train_data_fraction"]),
    level3_train_data_fraction: float = float(DEFAULT_CONTROL_CONFIG["level3_train_data_fraction"]),
    level1_promotion_fraction: float = float(DEFAULT_CONTROL_CONFIG["level1_promotion_fraction"]),
    level1_max_promotions_per_batch: int = int(DEFAULT_CONTROL_CONFIG["level1_max_promotions_per_batch"]),
    level2_promotion_fraction: float = float(DEFAULT_CONTROL_CONFIG["level2_promotion_fraction"]),
    level2_max_promotions_per_batch: int = int(DEFAULT_CONTROL_CONFIG["level2_max_promotions_per_batch"]),
    late_level3_density_window: int = int(DEFAULT_CONTROL_CONFIG["late_level3_density_window"]),
    late_level3_min_count: int = int(DEFAULT_CONTROL_CONFIG["late_level3_min_count"]),
    agent_early_check_interval_seconds: int = int(DEFAULT_CONTROL_CONFIG["agent_early_check_interval_seconds"]),
    agent_late_check_interval_seconds: int = int(DEFAULT_CONTROL_CONFIG["agent_late_check_interval_seconds"]),
    min_free_gpu_memory_mb: int = int(DEFAULT_CONTROL_CONFIG["min_free_gpu_memory_mb"]),
    reserve_gpu_memory_mb: int = int(DEFAULT_CONTROL_CONFIG["reserve_gpu_memory_mb"]),
    max_search_gpus: int = int(DEFAULT_CONTROL_CONFIG["max_search_gpus"]),
    allow_high_utilization: bool = bool(DEFAULT_CONTROL_CONFIG["allow_high_utilization"]),
    max_gpu_utilization_percent: int = int(DEFAULT_CONTROL_CONFIG["max_gpu_utilization_percent"]),
) -> dict[str, Any]:
    project_path = Path(project).expanduser().resolve()
    registry = BenchmarkRegistry(benchmark_root)
    benchmark_aliases = {
        "nt-suite": "nt",
        "nucleotide-transformer-suite": "nt",
        "nt-benchmark-suite": "nt",
        "gb-suite": "gb",
        "genomic-benchmarks-suite": "gb",
        "genomic_benchmarks-suite": "gb",
    }
    if benchmark == "nt":
        raise ValueError(
            "Bare 'nt' is ambiguous and reserved for model naming. "
            "Use --benchmark nt-suite for the NT benchmark family, gb-suite for the GB subset, "
            "or a full task id like nt/H2AFZ."
        )
    if scope == "auto":
        resolved_scope = "campaign" if "/" in benchmark else "suite"
    else:
        resolved_scope = scope
    if resolved_scope == "campaign":
        if "/" not in benchmark:
            raise ValueError("Campaign scope requires a full benchmark id such as nt/H2AFZ.")
        task = registry.get(benchmark)
        tasks = [task.benchmark_id]
        family = task.benchmark
    else:
        family = benchmark_aliases.get(benchmark, benchmark)
        if "/" in family:
            raise ValueError("Suite scope requires a suite alias such as nt-suite, not a single task id.")
        tasks = [task.benchmark_id for task in registry.list_tasks() if task.benchmark == family]
        if not tasks:
            raise ValueError(
                f"Unknown benchmark suite alias {benchmark!r}. Use nt-suite, gb-suite, "
                "or a full task id like nt/H2AFZ."
            )
    resolved_model = resolve_model_path(model)
    model_path = Path(resolved_model)
    suite_name = f"{safe_slug(Path(resolved_model).name)}_{safe_slug(benchmark)}_v15"
    planned_suite_dir = DEFAULT_RUNS_DIR / "suites" / suite_name
    planned_campaign_dir = DEFAULT_RUNS_DIR / "campaigns" / f"{safe_slug(Path(resolved_model).name)}_{safe_slug(tasks[0])}_v15"
    command_plan = []
    if resolved_scope == "suite":
        suite_init_parts = [
            "genharness suite-init",
            f"--suite {planned_suite_dir}",
            f"--model {shlex.quote(resolved_model)}",
            f"--benchmark-family {family}",
            f"--search-mode {search_mode}",
            f"--gpus {gpus}",
            f"--search-active-wall-time-cap {search_active_wall_time_cap}",
            f"--search-max-trials {search_max_trials}",
            f"--search-max-parallel-trials {search_max_parallel_trials}",
            f"--target-active-search-slots {target_active_search_slots}",
            f"--max-search-gpus {max_search_gpus}",
            f"--max-gpu-utilization-percent {max_gpu_utilization_percent}",
            "--execute",
        ]
        if allow_high_utilization:
            suite_init_parts.insert(-2, "--allow-high-utilization")
        command_plan = [
            " ".join(suite_init_parts),
            f"genharness suite-start-next --suite {planned_suite_dir}",
            f"resolve PROPOSE/FREEZE/REPAIR requests through skills until each task is DONE or FAILED",
        ]
    else:
        command_plan = [
            f"write config.yaml under {planned_campaign_dir}",
            f"genharness preflight --campaign {planned_campaign_dir / 'config.yaml'}",
            f"genharness start --campaign {planned_campaign_dir / 'config.yaml'}",
            f"resolve PROPOSE/FREEZE/REPAIR requests through skills until DONE or FAILED",
        ]
    budget = {
        "search_mode": search_mode,
        "search_active_wall_time_cap": search_active_wall_time_cap,
        "search_active_wall_time_cap_semantics": "search launch window; at deadline stop new launches/proposals, drain started trials, then freeze",
        "search_max_trials": search_max_trials,
        "search_max_parallel_trials": search_max_parallel_trials,
        "target_active_search_slots": target_active_search_slots,
        "max_search_gpus": max_search_gpus,
        "scope_note": "For suite runs, the search launch wall-time cap and search trial cap apply per benchmark task.",
        "multi_fidelity": "disabled; every search node is full-data train->validation",
        "promotion": "disabled; async UCT chooses expansion targets, FREEZE selects completed raw validation MCC node",
        "stop_rule": {
            "meaning": "wall-time launch deadline + drain only; patience/min_delta plateau stop is disabled in v15",
        },
        "mcts": {
            "mcts_ucb_c": mcts_ucb_c,
            "mcts_reservation_beta": mcts_reservation_beta,
            "progressive_widening_k": progressive_widening_k,
            "progressive_widening_alpha": progressive_widening_alpha,
            "proposal_request_timeout_seconds": proposal_request_timeout_seconds,
            "freeze_request_timeout_seconds": freeze_request_timeout_seconds,
            "max_bootstrap_focus_retries": max_bootstrap_focus_retries,
        },
        "confirmation_time": "separate",
        "final_time": "separate",
        "token_budget_mode": "concise: proposal packets and proposal JSON should use compact rationales and evidence refs.",
    }
    control_config = {
        "search_mode": search_mode,
        "search_active_wall_time_cap": search_active_wall_time_cap,
        "search_max_trials": search_max_trials,
        "search_max_parallel_trials": search_max_parallel_trials,
        "target_active_search_slots": target_active_search_slots,
        "proposal_request_timeout_seconds": proposal_request_timeout_seconds,
        "freeze_request_timeout_seconds": freeze_request_timeout_seconds,
        "mcts_ucb_c": mcts_ucb_c,
        "mcts_reservation_beta": mcts_reservation_beta,
        "progressive_widening_k": progressive_widening_k,
        "progressive_widening_alpha": progressive_widening_alpha,
        "max_bootstrap_focus_retries": max_bootstrap_focus_retries,
        "min_free_gpu_memory_mb": min_free_gpu_memory_mb,
        "reserve_gpu_memory_mb": reserve_gpu_memory_mb,
        "max_search_gpus": max_search_gpus,
        "allow_high_utilization": allow_high_utilization,
        "max_gpu_utilization_percent": max_gpu_utilization_percent,
        "token_budget_mode": "concise",
    }
    return {
        "schema_version": "genomeharness-plan-v15",
        "dry_run": True,
        "project": {
            "path": str(project_path),
            "exists": project_path.exists(),
            "agents_md": str(project_path / "AGENTS.md"),
            "agents_md_exists": (project_path / "AGENTS.md").exists(),
            "pyproject_exists": (project_path / "pyproject.toml").exists(),
        },
        "model": {
            "requested": model,
            "resolved": resolved_model,
            "exists": model_path.exists(),
            "config_exists": (model_path / "config.json").exists(),
        },
        "benchmark": {
            "requested": benchmark,
            "scope": resolved_scope,
            "benchmark_root": str(Path(benchmark_root).resolve()),
            "num_tasks": len(tasks),
            "tasks": tasks,
        },
        "protocol": {
            "primary_metric": "MCC",
            "search_seed": 42,
            "confirmation_seeds": [42, 43, 44],
            "min_delta": None,
            "patience": None,
            "search_confirmation_test_policy": "test forbidden",
            "final_policy": "try each top recipe with fixed confirmation seeds 42/43/44; choose best attempted recipe if none pass; test once",
        },
        "defaults": {
            key: DEFAULT_CONTROL_CONFIG[key]
            for key in (
                "search_mode",
                "search_active_wall_time_cap",
                "search_max_trials",
                "search_max_parallel_trials",
                "target_active_search_slots",
                "max_search_gpus",
                "proposal_request_timeout_seconds",
                "freeze_request_timeout_seconds",
                "mcts_ucb_c",
                "mcts_reservation_beta",
                "progressive_widening_k",
                "progressive_widening_alpha",
                "max_bootstrap_focus_retries",
                "max_concurrent_final_trials",
                "stable_confirmation_max_recipe_candidates",
                "confirmation_collapse_check_interval_seconds",
                "cleanup_checkpoints_after_report",
                "min_free_gpu_memory_mb",
                "reserve_gpu_memory_mb",
                "allow_high_utilization",
                "max_gpu_utilization_percent",
                "token_budget_mode",
            )
        },
        "config_overrides": collect_config_overrides(control_config),
        "budget": budget,
        "resources": {
            "gpu_policy": (
                "tiered dynamic local GPU pool: idle enough-memory GPUs first, then low-util/memory fallback; "
                "lease-aware, one trial per selected GPU, capped by max_search_gpus"
            ),
            "requested_gpus": gpus,
            "inventory": resource_allocation_policy(
                {
                    "gpus": gpus,
                    "min_free_gpu_memory_mb": min_free_gpu_memory_mb,
                    "reserve_gpu_memory_mb": reserve_gpu_memory_mb,
                    "max_search_gpus": max_search_gpus,
                    "allow_high_utilization": allow_high_utilization,
                    "max_gpu_utilization_percent": max_gpu_utilization_percent,
                },
                db=None,
            ),
        },
        "existing_runs": existing_run_inventory(project_path),
        "planned_paths": {
            "suite_dir": str(planned_suite_dir) if resolved_scope == "suite" else None,
            "campaign_dir": str(planned_campaign_dir) if resolved_scope == "campaign" else None,
        },
        "agent_next_step": "Show this Campaign Plan Preview to the user and wait for confirmation before preflight/start.",
        "preview_must_include": [
            "search_active_wall_time_cap",
            "search_max_trials",
            "search_max_parallel_trials",
            "target_active_search_slots",
            "max_search_gpus",
            "async UCT settings",
            "proposal/freezer request timeouts",
            "token_budget_mode",
            "final/test policy",
        ],
        "internal_commands_after_confirmation": command_plan,
    }
