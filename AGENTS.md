# GenomeHarness Agent Instructions

GenomeHarness is an official interactive genomic fine-tuning search harness.

The only authoritative active plan is:

```text
plans/genomeharness_v15_plan.md
```

v14 and older plans are historical references only. Do not use their multi-fidelity, promotion, patience, or NEED_DECISION workflow as the active protocol.

## Required Skills

For GenomeHarness requests, read the matching repo-native skill before acting:

- New/start/continue/status request: `skills/genomeft-intake/SKILL.md`
- Campaign loop execution: `skills/genomeft-run-campaign/SKILL.md`
- `PROPOSE` request: `skills/genomeft-proposal/SKILL.md`
- `REPAIR` request: `skills/genomeft-repair/SKILL.md`
- Report/review: `skills/genomeft-report/SKILL.md`

These skills are behavior protocols. The Python harness remains the executable tool behind the `genharness` CLI.

## Operating Model

- Codex/OpenCode is the supervisor agent and owns scientific decisions.
- Python harness owns execution, protocol enforcement, state, trials, metrics, GPU leases, confirmation/final, and reports.
- Official runs must not rely on Python calling Codex.
- No silent heuristic fallback is allowed in official runs.
- Human users interact by natural language. The `genharness` CLI is an internal agent tool API, not the user interface.
- Do not answer a campaign request by giving the user shell commands unless the user explicitly asks for manual commands.
- For a new run, the first tool action must be read-only `genharness plan --dry-run`.
- Do not run `preflight`, `start`, `suite-init`, `suite-start-next`, `recover`, or resume an old run until the user confirms the preview.
- Use the active Python environment selected by the user. If `genharness` is not on PATH, ask the user to run `pip install -e .` from the repository root, or use `PYTHONPATH=. python -m genomeft.cli` as a temporary fallback.
- Do not use bare `nt` as a benchmark argument. Use `nt-suite` for the NT benchmark family, or a full task id such as `nt/H2AFZ`.
- Token budget is scarce. Prefer concise status summaries, one `advance --wait` attach over repeated polling, packet-only context at decision points, and no copied raw logs/tables unless the user explicitly asks.

## Active v15 Search Protocol

- Search mode is `full_l3_async`.
- All search trials use full train data and validation reward.
- Multi-fidelity Level1/Level2 and promotion are disabled.
- Reward is raw validation MCC. Root MCC is only for report delta.
- Search seed is `42`.
- Primary metric is MCC; F1/accuracy/precision/recall/loss may be recorded as secondary metrics only.
- Search/confirmation never access test.
- Frozen recipe selection happens before any final test metric.
- Final test is evaluated once after freeze.
- If any harness final seed fails, the campaign cannot be `DONE`.
- Stop rule is wall-time launch deadline plus drain. Patience/min_delta plateau stop is disabled in v15.

## Async UCT Loop

- There are 4 logical search slots by default.
- `genharness start` launches/attaches a durable runner.
- The runner owns trial subprocesses and GPU leases.
- Codex disconnect must not kill running trials.
- A slot may be `idle`, `pending_request`, `accepted_waiting_gpu`, or `running`.
- `PROPOSE` is a request type, not a phase. Multiple `PROPOSE` requests may be pending at once, one per idle slot.
- Harness selects each request's `selected_parent_id` by strict async UCT with progressive widening.
- Proposal requests store `selected_path_json` and `uct_trace_json`.
- On request creation, the selected parent and ancestors receive pending subtree reservations.
- On launch, pending reservation is converted to running subtree reservation for the launched child and ancestors.
- On rejection, timeout, cancel, or deadline expiration, pending reservation is released.
- FREEZE can only occur after deadline reached, running search trials drained, and metrics ingested.
- FREEZE packet defaults to best raw validation MCC node. Codex may override only among completed search nodes and must give an explicit validation/protocol reason.

## Proposal Rules

For a `PROPOSE` request, read the packet and return JSON shaped like:

```json
{
  "responses": [
    {
      "request_id": "req_0007",
      "parent_node_id": "n_0002",
      "proposal_name": "lower_lr_longer_warmup",
      "primary_focus": "lr",
      "recipe_patch": {
        "learning_rate": 5e-5,
        "warmup_steps": 100
      },
      "rationale": "Short evidence-backed reason."
    }
  ]
}
```

- Use the harness-selected `selected_parent_id`; do not choose another parent.
- Compound recipe patches are allowed.
- Do not include axis/granularity/fidelity fields from v14.
- Do not include `suggested_min_fidelity`.
- Do not modify split, labels, metric, test, trainer code, or budget.
- Bootstrap requests share a bootstrap group; accepted `primary_focus` values are unique within that group until the retry relaxation rule triggers.
- Do not generate weak proposals just to fill GPUs, but during the 1h launch window keep all 4 slots occupied whenever scientifically reasonable.

## GPU Rules

- Search default: `max_search_gpus=4`, `search_max_parallel_trials=4`, one trial per selected GPU.
- Confirmation/final default: `max_concurrent_final_trials=4`.
- GPU selection is dynamic per launch.
- Priority: idle GPU with enough memory, safely reclaimable stale GenomeHarness lease, low-utilization GPU with enough memory, then most free memory.
- Never automatically kill other users' processes.
- Do not silently reduce target active slots below 4.

## Natural-Language Entry

When the user asks to run or continue a campaign/suite:

1. Translate the request into a GenomeHarness campaign or sequential suite intent.
2. For new work, run read-only `genharness plan --dry-run --json`.
3. Show a concise Campaign Plan Preview with model, benchmark, scope, search mode, budget, slots, UCT settings, GPU policy, confirmation/final policy, and test isolation.
4. Wait for user confirmation.
5. After confirmation, execute `genharness` tool commands yourself.
6. Use `genharness advance --campaign ... --wait` to wait for actionable `PROPOSE`, `FREEZE`, `REPAIR`, `DONE`, or `FAILED`.
7. Resolve requests using the skills.
8. Continue until `DONE`, `FAILED`, or a required user authorization blocks progress.

For NT benchmark family, use `nt-suite`, not bare `nt`. The sequential suite wrapper starts one campaign at a time.

## Cleanup

After `DONE`, generate the report first. Then `genharness report` deletes checkpoint directories under that campaign's `trials/` tree unless the user explicitly sets `keep_checkpoints: true` or disables `cleanup_checkpoints_after_report`. Keep `state.sqlite`, metrics, reports, packets, and proposal records.

## Token-Saving Operating Rules

- Do not stream long logs into chat. Summarize only the last actionable state and relevant request ids.
- Do not re-read full reports, JSONL logs, or trial tables unless a decision packet requires them.
- For progress updates, read `genharness status --brief` or the pending packet, not raw trial logs.
- Proposal rationales should be short and evidence-referenced.
- Final answers should list paths and status, not paste large artifacts.
