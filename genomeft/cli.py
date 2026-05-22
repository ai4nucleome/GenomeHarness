from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable

from genomeft.benchmarks.registry import BenchmarkRegistry
from genomeft.core.paths import (
    DEFAULT_BENCHMARK_ROOT,
    DEFAULT_MODEL_ROOT,
    prepend_python_nvjitlink_lib,
)
from genomeft.models.profile import build_model_profile, default_model_profile_path, write_model_profile
from genomeft.profiling.model_task_profile import (
    build_model_task_profile,
    default_model_task_profile_path,
    write_model_task_profile,
)
from genomeft.profiling.token_profile import build_token_profile, default_profile_path, write_profile
from genomeft.runtime.agent_campaign import (
    DEFAULT_CONTROL_CONFIG,
    advance_campaign,
    build_plan_preview,
    export_brief,
    init_suite,
    preflight_campaign,
    recover_campaign,
    report_campaign_v14,
    runner_loop,
    start_campaign,
    status_campaign,
    suite_start_next,
    suite_status,
    submit_proposals,
    submit_repair,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="genharness", description="GenomeHarness v15 official CLI")
    parser.add_argument("--benchmark-root", type=Path, default=DEFAULT_BENCHMARK_ROOT)
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser("inspect", help="Inspect benchmark registry and optional model path.")
    inspect_parser.add_argument("--benchmark", default=None)
    inspect_parser.add_argument("--model", type=Path, default=None)
    inspect_parser.add_argument("--json", action="store_true")
    inspect_parser.add_argument("--profile-tokenizer", action="store_true")
    inspect_parser.add_argument("--profile-output", type=Path, default=None)
    inspect_parser.add_argument("--profile-sample-per-split", type=int, default=None)

    model_parser = subparsers.add_parser("profile-model", help="Create a static model intake profile.")
    model_parser.add_argument("--model", default=str(DEFAULT_MODEL_ROOT / "DNABERT-2-117M"))
    model_parser.add_argument("--output", type=Path, default=None)
    model_parser.add_argument("--no-scan-weights", action="store_true")
    model_parser.add_argument("--json", action="store_true")

    model_task_parser = subparsers.add_parser(
        "profile-model-task",
        help="Create a joined model/task compatibility profile.",
    )
    model_task_parser.add_argument("--model", default=str(DEFAULT_MODEL_ROOT / "DNABERT-2-117M"))
    model_task_parser.add_argument("--benchmark", default="nt/H2AFZ")
    model_task_parser.add_argument("--model-profile", type=Path, default=None)
    model_task_parser.add_argument("--token-profile", type=Path, default=None)
    model_task_parser.add_argument("--output", type=Path, default=None)
    model_task_parser.add_argument("--profile-sample-per-split", type=int, default=None)
    model_task_parser.add_argument("--json", action="store_true")

    plan_parser = subparsers.add_parser("plan", help="Build a read-only GenomeHarness campaign/suite plan preview.")
    plan_parser.add_argument("--project", type=Path, default=Path.cwd())
    plan_parser.add_argument("--model", default=str(DEFAULT_MODEL_ROOT / "DNABERT-2-117M"))
    plan_parser.add_argument(
        "--benchmark",
        default="nt-suite",
        help="Use explicit benchmark id like nt/H2AFZ, or suite aliases nt-suite/gb-suite. Bare 'nt' is reserved for model naming and rejected.",
    )
    plan_parser.add_argument("--scope", choices=["auto", "suite", "campaign"], default="auto")
    plan_parser.add_argument("--gpus", default="auto")
    plan_parser.add_argument("--search-active-wall-time-cap", default=DEFAULT_CONTROL_CONFIG["search_active_wall_time_cap"])
    plan_parser.add_argument("--search-mode", default=DEFAULT_CONTROL_CONFIG["search_mode"], choices=["full_l3_async"])
    plan_parser.add_argument("--search-max-trials", type=int, default=DEFAULT_CONTROL_CONFIG["search_max_trials"])
    plan_parser.add_argument("--search-max-parallel-trials", default=DEFAULT_CONTROL_CONFIG["search_max_parallel_trials"])
    plan_parser.add_argument("--max-search-gpus", type=int, default=DEFAULT_CONTROL_CONFIG["max_search_gpus"])
    plan_parser.add_argument("--target-active-search-slots", type=int, default=DEFAULT_CONTROL_CONFIG["target_active_search_slots"])
    plan_parser.add_argument("--proposal-request-timeout-seconds", type=int, default=DEFAULT_CONTROL_CONFIG["proposal_request_timeout_seconds"])
    plan_parser.add_argument("--freeze-request-timeout-seconds", type=int, default=DEFAULT_CONTROL_CONFIG["freeze_request_timeout_seconds"])
    plan_parser.add_argument("--mcts-ucb-c", type=float, default=DEFAULT_CONTROL_CONFIG["mcts_ucb_c"])
    plan_parser.add_argument("--mcts-reservation-beta", type=float, default=DEFAULT_CONTROL_CONFIG["mcts_reservation_beta"])
    plan_parser.add_argument("--progressive-widening-k", type=float, default=DEFAULT_CONTROL_CONFIG["progressive_widening_k"])
    plan_parser.add_argument("--progressive-widening-alpha", type=float, default=DEFAULT_CONTROL_CONFIG["progressive_widening_alpha"])
    plan_parser.add_argument("--max-bootstrap-focus-retries", type=int, default=DEFAULT_CONTROL_CONFIG["max_bootstrap_focus_retries"])
    plan_parser.add_argument("--allow-high-utilization", action="store_true")
    plan_parser.add_argument(
        "--max-gpu-utilization-percent",
        type=int,
        default=DEFAULT_CONTROL_CONFIG["max_gpu_utilization_percent"],
    )
    plan_parser.add_argument("--min-delta", type=float, default=0.001)
    plan_parser.add_argument("--patience", type=int, default=3)
    plan_parser.add_argument("--level1-train-data-fraction", type=float, default=0.1)
    plan_parser.add_argument("--level2-train-data-fraction", type=float, default=0.3)
    plan_parser.add_argument("--level3-train-data-fraction", type=float, default=1.0)
    plan_parser.add_argument("--level1-promotion-fraction", type=float, default=0.5)
    plan_parser.add_argument("--level1-max-promotions-per-batch", type=int, default=3)
    plan_parser.add_argument("--level2-promotion-fraction", type=float, default=0.5)
    plan_parser.add_argument("--level2-max-promotions-per-batch", type=int, default=1)
    plan_parser.add_argument("--late-level3-density-window", type=int, default=10)
    plan_parser.add_argument("--late-level3-min-count", type=int, default=3)
    plan_parser.add_argument(
        "--agent-early-check-interval-seconds",
        type=int,
        default=DEFAULT_CONTROL_CONFIG["agent_early_check_interval_seconds"],
    )
    plan_parser.add_argument(
        "--agent-late-check-interval-seconds",
        type=int,
        default=DEFAULT_CONTROL_CONFIG["agent_late_check_interval_seconds"],
    )
    plan_parser.add_argument("--min-free-gpu-memory-mb", type=int, default=DEFAULT_CONTROL_CONFIG["min_free_gpu_memory_mb"])
    plan_parser.add_argument("--reserve-gpu-memory-mb", type=int, default=DEFAULT_CONTROL_CONFIG["reserve_gpu_memory_mb"])
    plan_parser.add_argument("--dry-run", action="store_true", help="Accepted for explicitness; plan never mutates state.")
    plan_parser.add_argument("--json", action="store_true")

    preflight_parser = subparsers.add_parser("preflight", help="Initialize a v15 campaign state database.")
    preflight_parser.add_argument("--campaign", type=Path, required=True)
    preflight_parser.add_argument("--json", action="store_true")

    start_parser = subparsers.add_parser("start", help="Start or attach a v15 durable campaign runner.")
    start_parser.add_argument("--campaign", type=Path, required=True)
    start_parser.add_argument("--json", action="store_true")

    advance_parser = subparsers.add_parser("advance", help="Wait for the next v15 actionable campaign request.")
    advance_parser.add_argument("--campaign", type=Path, required=True)
    advance_parser.add_argument("--wait", action="store_true")
    advance_parser.add_argument("--timeout-seconds", type=int, default=86400)
    advance_parser.add_argument("--poll-seconds", type=float, default=None)
    advance_parser.add_argument("--json", action="store_true")

    submit_parser = subparsers.add_parser("submit-proposals", help="Submit proposals for the current decision event.")
    submit_parser.add_argument("--campaign", type=Path, required=True)
    submit_parser.add_argument("--proposal", type=Path, required=True)
    submit_parser.add_argument("--json", action="store_true")

    repair_parser = subparsers.add_parser("submit-repair", help="Submit repair guidance for the current repair event.")
    repair_parser.add_argument("--campaign", type=Path, required=True)
    repair_parser.add_argument("--repair", type=Path, required=True)
    repair_parser.add_argument("--json", action="store_true")

    status_parser = subparsers.add_parser("status", help="Read v15 campaign status from state.sqlite.")
    status_parser.add_argument("--campaign", type=Path, required=True)
    status_parser.add_argument("--json", action="store_true")
    status_parser.add_argument("--brief", action="store_true")

    recover_parser = subparsers.add_parser("recover", help="Reconcile v15 campaign state.")
    recover_parser.add_argument("--campaign", type=Path, required=True)
    recover_parser.add_argument("--json", action="store_true")

    report_parser = subparsers.add_parser("report", help="Render a v15 campaign report from state.sqlite.")
    report_parser.add_argument("--campaign", type=Path, required=True)
    report_parser.add_argument("--json", action="store_true")

    suite_init_parser = subparsers.add_parser("suite-init", help="Create a v15 sequential suite.")
    suite_init_parser.add_argument("--suite", type=Path, required=True)
    suite_init_parser.add_argument("--model", default=str(DEFAULT_MODEL_ROOT / "DNABERT-2-117M"))
    suite_init_parser.add_argument("--benchmark-family", default="nt", help="Benchmark family, e.g. nt or gb.")
    suite_init_parser.add_argument("--benchmarks", default=None, help="Optional comma-separated benchmark ids.")
    suite_init_parser.add_argument("--gpus", default="auto")
    suite_init_parser.add_argument("--execute", action="store_true")
    suite_init_parser.add_argument("--smoke-test", action="store_true")
    suite_init_parser.add_argument("--search-active-wall-time-cap", default=DEFAULT_CONTROL_CONFIG["search_active_wall_time_cap"])
    suite_init_parser.add_argument("--search-mode", default=DEFAULT_CONTROL_CONFIG["search_mode"], choices=["full_l3_async"])
    suite_init_parser.add_argument("--search-max-trials", type=int, default=DEFAULT_CONTROL_CONFIG["search_max_trials"])
    suite_init_parser.add_argument("--search-max-parallel-trials", default=DEFAULT_CONTROL_CONFIG["search_max_parallel_trials"])
    suite_init_parser.add_argument("--max-search-gpus", type=int, default=DEFAULT_CONTROL_CONFIG["max_search_gpus"])
    suite_init_parser.add_argument("--target-active-search-slots", type=int, default=DEFAULT_CONTROL_CONFIG["target_active_search_slots"])
    suite_init_parser.add_argument("--proposal-request-timeout-seconds", type=int, default=DEFAULT_CONTROL_CONFIG["proposal_request_timeout_seconds"])
    suite_init_parser.add_argument("--freeze-request-timeout-seconds", type=int, default=DEFAULT_CONTROL_CONFIG["freeze_request_timeout_seconds"])
    suite_init_parser.add_argument("--mcts-ucb-c", type=float, default=DEFAULT_CONTROL_CONFIG["mcts_ucb_c"])
    suite_init_parser.add_argument("--mcts-reservation-beta", type=float, default=DEFAULT_CONTROL_CONFIG["mcts_reservation_beta"])
    suite_init_parser.add_argument("--progressive-widening-k", type=float, default=DEFAULT_CONTROL_CONFIG["progressive_widening_k"])
    suite_init_parser.add_argument("--progressive-widening-alpha", type=float, default=DEFAULT_CONTROL_CONFIG["progressive_widening_alpha"])
    suite_init_parser.add_argument("--max-bootstrap-focus-retries", type=int, default=DEFAULT_CONTROL_CONFIG["max_bootstrap_focus_retries"])
    suite_init_parser.add_argument("--allow-high-utilization", action="store_true")
    suite_init_parser.add_argument(
        "--max-gpu-utilization-percent",
        type=int,
        default=DEFAULT_CONTROL_CONFIG["max_gpu_utilization_percent"],
    )
    suite_init_parser.add_argument("--min-delta", type=float, default=0.001)
    suite_init_parser.add_argument("--patience", type=int, default=3)
    suite_init_parser.add_argument("--level1-train-data-fraction", type=float, default=0.1)
    suite_init_parser.add_argument("--level2-train-data-fraction", type=float, default=0.3)
    suite_init_parser.add_argument("--level3-train-data-fraction", type=float, default=1.0)
    suite_init_parser.add_argument("--level1-promotion-fraction", type=float, default=0.5)
    suite_init_parser.add_argument("--level1-max-promotions-per-batch", type=int, default=3)
    suite_init_parser.add_argument("--level2-promotion-fraction", type=float, default=0.5)
    suite_init_parser.add_argument("--level2-max-promotions-per-batch", type=int, default=1)
    suite_init_parser.add_argument("--late-level3-density-window", type=int, default=10)
    suite_init_parser.add_argument("--late-level3-min-count", type=int, default=3)
    suite_init_parser.add_argument(
        "--agent-early-check-interval-seconds",
        type=int,
        default=DEFAULT_CONTROL_CONFIG["agent_early_check_interval_seconds"],
    )
    suite_init_parser.add_argument(
        "--agent-late-check-interval-seconds",
        type=int,
        default=DEFAULT_CONTROL_CONFIG["agent_late_check_interval_seconds"],
    )
    suite_init_parser.add_argument("--min-free-gpu-memory-mb", type=int, default=DEFAULT_CONTROL_CONFIG["min_free_gpu_memory_mb"])
    suite_init_parser.add_argument("--reserve-gpu-memory-mb", type=int, default=DEFAULT_CONTROL_CONFIG["reserve_gpu_memory_mb"])
    suite_init_parser.add_argument("--json", action="store_true")

    suite_status_parser = subparsers.add_parser("suite-status", help="Read a v15 sequential suite status.")
    suite_status_parser.add_argument("--suite", type=Path, required=True)
    suite_status_parser.add_argument("--json", action="store_true")

    suite_start_parser = subparsers.add_parser("suite-start-next", help="Start or attach the next incomplete suite task.")
    suite_start_parser.add_argument("--suite", type=Path, required=True)
    suite_start_parser.add_argument("--json", action="store_true")

    runner_parser = subparsers.add_parser("runner", help="Internal v15 durable runner loop.")
    runner_parser.add_argument("--campaign", type=Path, required=True)
    runner_parser.add_argument("--poll-seconds", type=float, default=2.0)

    return parser.parse_args()


def ensure_nvjitlink_reexec() -> None:
    if os.environ.get("GENOMEFT_NVJITLINK_REEXEC") == "1":
        return
    nvjitlink_lib = prepend_python_nvjitlink_lib(sys.executable)
    if nvjitlink_lib is None:
        return
    entries = [entry for entry in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep) if entry]
    if entries and entries[0] == str(nvjitlink_lib):
        os.environ["GENOMEFT_NVJITLINK_REEXEC"] = "1"
        os.execvpe(sys.executable, [sys.executable, "-m", "genomeft.cli", *sys.argv[1:]], os.environ)


def print_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True, default=str))


def task_to_dict(task: Any) -> dict[str, Any]:
    return {
        "benchmark_id": task.benchmark_id,
        "source_dataset": task.source_dataset,
        "splits": {split: str(path) for split, path in sorted(task.splits.items())},
        "rows": dict(sorted(task.rows.items())),
        "sequence_column": task.sequence_column,
        "label_column": task.label_column,
        "num_labels": task.num_labels,
        "primary_metric": task.primary_metric,
    }


def inspect_command(args: argparse.Namespace) -> int:
    registry = BenchmarkRegistry(args.benchmark_root)
    tasks = [registry.get(args.benchmark)] if args.benchmark else registry.list_tasks()
    payload: dict[str, Any] = {
        "benchmark_root": str(Path(args.benchmark_root).resolve()),
        "num_tasks": len(tasks),
        "tasks": [task_to_dict(task) for task in tasks],
    }
    if args.model:
        payload["model"] = {
            "path": str(args.model),
            "exists": Path(args.model).exists(),
            "config_exists": (Path(args.model) / "config.json").exists(),
        }
    if args.profile_tokenizer:
        if not args.benchmark or not args.model:
            raise ValueError("--profile-tokenizer requires --benchmark and --model.")
        profile = build_token_profile(
            benchmark=tasks[0],
            model_name_or_path=str(args.model),
            sample_per_split=args.profile_sample_per_split,
        )
        profile_path = args.profile_output or default_profile_path(tasks[0].benchmark_id, str(args.model))
        write_profile(profile, profile_path)
        payload["token_profile"] = {**profile.to_dict(), "path": str(profile_path)}
    if args.json:
        print_json(payload)
        return 0
    print(f"Benchmark root: {payload['benchmark_root']}")
    if "model" in payload:
        model = payload["model"]
        print(f"Model: {model['path']} exists={model['exists']} config={model['config_exists']}")
    for task in tasks:
        print(
            f"{task.benchmark_id}: rows={task.rows} "
            f"seq_col={task.sequence_column} labels={task.num_labels} metric={task.primary_metric}"
        )
    if "token_profile" in payload:
        profile = payload["token_profile"]
        print(
            "Token profile: "
            f"path={profile['path']} recommended_max_length={profile['recommended_max_length']} "
            f"token_max={profile['token_length']['max']} dynamic_padding={profile['dynamic_padding']}"
        )
    return 0


def profile_model_command(args: argparse.Namespace) -> int:
    output = args.output or default_model_profile_path(args.model)
    profile = build_model_profile(args.model, scan_weights=not args.no_scan_weights)
    write_model_profile(profile, output)
    payload = {**profile.to_dict(), "path": str(output)}
    if args.json:
        print_json(payload)
        return 0
    print(f"Model profile: {output}")
    print(f"Model: {args.model}")
    print(f"Architecture: {payload['architecture']['family']}")
    print(f"Effective token capacity: {payload['capacity']['effective_token_capacity']}")
    print(f"Suggested LoRA targets: {payload['suggested_lora']['target_modules']}")
    return 0


def profile_model_task_command(args: argparse.Namespace) -> int:
    registry = BenchmarkRegistry(args.benchmark_root)
    task = registry.get(args.benchmark)
    model_profile_path = args.model_profile or default_model_profile_path(args.model)
    token_profile_path = args.token_profile or default_profile_path(task.benchmark_id, args.model)
    if not model_profile_path.exists():
        model_profile = build_model_profile(args.model)
        write_model_profile(model_profile, model_profile_path)
    if not token_profile_path.exists():
        token_profile = build_token_profile(
            benchmark=task,
            model_name_or_path=args.model,
            sample_per_split=args.profile_sample_per_split,
        )
        write_profile(token_profile, token_profile_path)
    output = args.output or default_model_task_profile_path(task.benchmark_id, args.model)
    profile = build_model_task_profile(
        benchmark=task,
        model_name_or_path=args.model,
        model_profile_path=model_profile_path,
        token_profile_path=token_profile_path,
    )
    write_model_task_profile(profile, output)
    payload = {**profile.to_dict(), "path": str(output)}
    if args.json:
        print_json(payload)
        return 0
    length = payload["compatibility"]["length"]
    labels = payload["task"]["label_distribution"]
    print(f"Model-task profile: {output}")
    print(f"Benchmark: {task.benchmark_id}")
    print(
        "Length: "
        f"status={length['status']} observed_max={length['observed_token_max']} "
        f"capacity={length['effective_token_capacity']} strategy={length['length_strategy']}"
    )
    print(f"Labels: counts={labels['counts']} min_to_max_ratio={labels['min_to_max_ratio']}")
    print(f"Test policy: {payload['protocol']['test_split_policy']}")
    return 0


def plan_command(args: argparse.Namespace) -> int:
    payload = build_plan_preview(
        project=args.project,
        model=args.model,
        benchmark=args.benchmark,
        scope=args.scope,
        benchmark_root=args.benchmark_root,
        gpus=args.gpus,
        search_mode=args.search_mode,
        search_active_wall_time_cap=args.search_active_wall_time_cap,
        search_max_trials=args.search_max_trials,
        search_max_parallel_trials=args.search_max_parallel_trials,
        max_search_gpus=args.max_search_gpus,
        target_active_search_slots=args.target_active_search_slots,
        proposal_request_timeout_seconds=args.proposal_request_timeout_seconds,
        freeze_request_timeout_seconds=args.freeze_request_timeout_seconds,
        mcts_ucb_c=args.mcts_ucb_c,
        mcts_reservation_beta=args.mcts_reservation_beta,
        progressive_widening_k=args.progressive_widening_k,
        progressive_widening_alpha=args.progressive_widening_alpha,
        max_bootstrap_focus_retries=args.max_bootstrap_focus_retries,
        allow_high_utilization=args.allow_high_utilization,
        max_gpu_utilization_percent=args.max_gpu_utilization_percent,
        min_delta=args.min_delta,
        patience=args.patience,
        level1_train_data_fraction=args.level1_train_data_fraction,
        level2_train_data_fraction=args.level2_train_data_fraction,
        level3_train_data_fraction=args.level3_train_data_fraction,
        level1_promotion_fraction=args.level1_promotion_fraction,
        level1_max_promotions_per_batch=args.level1_max_promotions_per_batch,
        level2_promotion_fraction=args.level2_promotion_fraction,
        level2_max_promotions_per_batch=args.level2_max_promotions_per_batch,
        late_level3_density_window=args.late_level3_density_window,
        late_level3_min_count=args.late_level3_min_count,
        agent_early_check_interval_seconds=args.agent_early_check_interval_seconds,
        agent_late_check_interval_seconds=args.agent_late_check_interval_seconds,
        min_free_gpu_memory_mb=args.min_free_gpu_memory_mb,
        reserve_gpu_memory_mb=args.reserve_gpu_memory_mb,
    )
    if args.json:
        print_json(payload)
        return 0
    benchmark = payload["benchmark"]
    model = payload["model"]
    resources = payload["resources"]
    inventory = resources.get("inventory") or {}
    eligible_order = inventory.get("eligible_order") or []
    print("GenomeHarness Campaign Plan Preview")
    print(f"Project: {payload['project']['path']}")
    print(f"Model: {model['resolved']} exists={model['exists']} config={model['config_exists']}")
    print(f"Benchmark: {benchmark['requested']} scope={benchmark['scope']} tasks={benchmark['num_tasks']}")
    print(f"Primary metric: {payload['protocol']['primary_metric']}")
    budget = payload["budget"]
    mcts = budget["mcts"]
    print(
        "Search budget: "
        f"{budget['search_active_wall_time_cap']} active wall time, "
        f"max_trials={budget['search_max_trials']}, "
        f"parallel_trials={budget['search_max_parallel_trials']}, "
        f"active_slots={budget['target_active_search_slots']}, "
        f"max_search_gpus={budget['max_search_gpus']}"
    )
    print("Search mode: full_l3_async; all search trials use full train data and raw validation MCC reward")
    print("Stop rule: launch deadline + drain only; patience/min_delta/promotion are disabled")
    print(
        "UCT: "
        f"C={mcts['mcts_ucb_c']}, beta={mcts['mcts_reservation_beta']}, "
        f"progressive_widening=({mcts['progressive_widening_k']}, {mcts['progressive_widening_alpha']})"
    )
    print(f"Budget scope: {budget['scope_note']}")
    print(f"GPU policy: {resources['gpu_policy']} requested={resources['requested_gpus']}")
    print(f"Eligible GPU order: {','.join(eligible_order) if eligible_order else 'none'}")
    print(
        "Default GPU selection is tiered and dynamic: idle enough-memory cards first, then low-util/memory fallback; "
        "no automatic killing of external processes."
    )
    print(f"Token budget: {budget['token_budget_mode']}")
    overrides = payload.get("config_overrides") or []
    if overrides:
        print("User overrides:")
        for item in overrides:
            print(f"  {item['setting']}: {item['default']} -> {item['actual']}")
    print(f"Final policy: {payload['protocol']['final_policy']}")
    print("Next: show this preview to the user and wait for confirmation before starting.")
    return 0


def preflight_command(args: argparse.Namespace) -> int:
    payload = preflight_campaign(args.campaign)
    if args.json:
        print_json(payload)
    else:
        print(f"Preflight: {payload['status']}")
        print(f"Campaign: {payload['campaign_dir']}")
        print(f"State DB: {payload['state_db']}")
    return 0


def start_command(args: argparse.Namespace) -> int:
    payload = start_campaign(args.campaign)
    if args.json:
        print_json(payload)
    else:
        print(f"Start: {payload['status']}")
        print(f"Campaign: {payload['campaign_dir']}")
        print(f"Runner: {payload['runner']}")
        print(f"Next: {payload['next_command']}")
    return 0


def advance_command(args: argparse.Namespace) -> int:
    payload = advance_campaign(
        args.campaign,
        wait=args.wait,
        timeout_seconds=args.timeout_seconds,
        poll_seconds=args.poll_seconds,
    )
    if args.json:
        print_json(payload)
    else:
        print(f"Advance: {payload['status']}")
        if payload.get("pending_event"):
            print(f"Pending: {payload['pending_event']}")
        if payload.get("next_command"):
            print(f"Next: {payload['next_command']}")
    return 0


def submit_proposals_command(args: argparse.Namespace) -> int:
    payload = submit_proposals(args.campaign, args.proposal)
    if args.json:
        print_json(payload)
    else:
        print(f"Submit proposals: {payload['status']}")
        if payload.get("accepted_nodes"):
            print(f"Accepted nodes: {', '.join(payload['accepted_nodes'])}")
        if payload.get("reason"):
            print(f"Reason: {payload['reason']}")
        if payload.get("next_command"):
            print(f"Next: {payload['next_command']}")
    return 0 if payload["status"] not in {"STALE_PROPOSAL"} else 1


def submit_repair_command(args: argparse.Namespace) -> int:
    payload = submit_repair(args.campaign, args.repair)
    if args.json:
        print_json(payload)
    else:
        print(f"Submit repair: {payload['status']}")
        if payload.get("repair_id"):
            print(f"Repair: {payload['repair_id']}")
        if payload.get("reason"):
            print(f"Reason: {payload['reason']}")
    return 0 if payload["status"] not in {"STALE_REPAIR"} else 1


def status_command(args: argparse.Namespace) -> int:
    if args.brief:
        print(export_brief(args.campaign))
        return 0
    payload = status_campaign(args.campaign)
    if args.json:
        print_json(payload)
    else:
        print(export_brief(args.campaign))
    return 0


def recover_command(args: argparse.Namespace) -> int:
    payload = recover_campaign(args.campaign)
    if args.json:
        print_json(payload)
    else:
        print(f"Recover: {payload['status']}")
        print(f"Phase: {payload['phase']}")
        print(f"Next: {payload['next_command']}")
    return 0


def report_command(args: argparse.Namespace) -> int:
    payload = report_campaign_v14(args.campaign)
    if args.json:
        print_json(payload)
    else:
        print(f"GenomeHarness report v15 HTML: {payload['report_html']}")
        print(f"GenomeHarness report v15 MD: {payload['report_md']}")
    return 0


def suite_init_command(args: argparse.Namespace) -> int:
    benchmarks = [item.strip() for item in args.benchmarks.split(",") if item.strip()] if args.benchmarks else None
    payload = init_suite(
        suite_dir=args.suite,
        model=args.model,
        benchmark_family=args.benchmark_family,
        benchmark_root=args.benchmark_root,
        benchmarks=benchmarks,
        execute=args.execute,
        smoke_test=args.smoke_test,
        gpus=args.gpus,
        search_active_wall_time_cap=args.search_active_wall_time_cap,
        search_mode=args.search_mode,
        search_max_trials=args.search_max_trials,
        search_max_parallel_trials=args.search_max_parallel_trials,
        max_search_gpus=args.max_search_gpus,
        target_active_search_slots=args.target_active_search_slots,
        proposal_request_timeout_seconds=args.proposal_request_timeout_seconds,
        freeze_request_timeout_seconds=args.freeze_request_timeout_seconds,
        mcts_ucb_c=args.mcts_ucb_c,
        mcts_reservation_beta=args.mcts_reservation_beta,
        progressive_widening_k=args.progressive_widening_k,
        progressive_widening_alpha=args.progressive_widening_alpha,
        max_bootstrap_focus_retries=args.max_bootstrap_focus_retries,
        allow_high_utilization=args.allow_high_utilization,
        max_gpu_utilization_percent=args.max_gpu_utilization_percent,
        min_delta=args.min_delta,
        patience=args.patience,
        level1_train_data_fraction=args.level1_train_data_fraction,
        level2_train_data_fraction=args.level2_train_data_fraction,
        level3_train_data_fraction=args.level3_train_data_fraction,
        level1_promotion_fraction=args.level1_promotion_fraction,
        level1_max_promotions_per_batch=args.level1_max_promotions_per_batch,
        level2_promotion_fraction=args.level2_promotion_fraction,
        level2_max_promotions_per_batch=args.level2_max_promotions_per_batch,
        late_level3_density_window=args.late_level3_density_window,
        late_level3_min_count=args.late_level3_min_count,
        agent_early_check_interval_seconds=args.agent_early_check_interval_seconds,
        agent_late_check_interval_seconds=args.agent_late_check_interval_seconds,
        min_free_gpu_memory_mb=args.min_free_gpu_memory_mb,
        reserve_gpu_memory_mb=args.reserve_gpu_memory_mb,
    )
    if args.json:
        print_json(payload)
    else:
        print(f"Suite initialized: {payload['suite_dir']}")
        print(f"Tasks: {payload['num_tasks']}")
        print(f"Current: {payload.get('current_task', {}).get('benchmark_id')}")
        print(f"Next: {payload['next_command']}")
    return 0


def suite_status_command(args: argparse.Namespace) -> int:
    payload = suite_status(args.suite)
    if args.json:
        print_json(payload)
    else:
        print(f"Suite: {payload['suite_dir']}")
        print(f"Tasks: {payload['num_tasks']} {payload['by_phase']}")
        current = payload.get("current_task") or {}
        if current:
            print(f"Current: {current.get('benchmark_id')} phase={current.get('phase')}")
        print(f"Next: {payload['next_command']}")
    return 0


def suite_start_next_command(args: argparse.Namespace) -> int:
    payload = suite_start_next(args.suite)
    if args.json:
        print_json(payload)
    else:
        print(f"Suite start-next: {payload['status']}")
        task = payload.get("task") or {}
        if task:
            print(f"Task: {task.get('benchmark_id')}")
            print(f"Campaign: {task.get('campaign_dir')}")
        suite = payload.get("suite") or {}
        if suite:
            print(f"Next: {suite.get('next_command')}")
    return 0


def runner_command(args: argparse.Namespace) -> int:
    runner_loop(args.campaign, poll_seconds=args.poll_seconds)
    return 0


COMMANDS: dict[str, Callable[[argparse.Namespace], int]] = {
    "inspect": inspect_command,
    "profile-model": profile_model_command,
    "profile-model-task": profile_model_task_command,
    "plan": plan_command,
    "preflight": preflight_command,
    "start": start_command,
    "advance": advance_command,
    "submit-proposals": submit_proposals_command,
    "submit-repair": submit_repair_command,
    "status": status_command,
    "recover": recover_command,
    "report": report_command,
    "suite-init": suite_init_command,
    "suite-status": suite_status_command,
    "suite-start-next": suite_start_next_command,
    "runner": runner_command,
}


def main() -> int:
    ensure_nvjitlink_reexec()
    args = parse_args()
    try:
        return COMMANDS[args.command](args)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
