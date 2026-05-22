# GenomeHarness v15 Plan: Slot-Based Full-L3 Async UCT

## Summary

GenomeHarness v15 replaces the active v14 search runtime. The old multi-fidelity/promotion path is no longer active; v14 remains only as historical plan/documentation.

The active search behavior is `full_l3_async`:

- all search trials are full train -> validation;
- reward = raw validation MCC only;
- harness performs async UCT with progressive widening;
- Codex proposes concrete recipe patches for harness-selected expansion targets;
- 4 logical search slots keep search running asynchronously;
- GPU selection is dynamic per launch;
- deadline is launch deadline, followed by drain and FREEZE;
- final/test protocol remains locked.

## Rename And Entry Points

Official product name:

```text
GenomeHarness
```

Canonical CLI:

```bash
genharness
```

`genomeft` may remain temporarily as a compatibility alias, but docs, AGENTS, skills, plan preview, and official examples should use `genharness`.

## Invariants

- Python harness never calls Codex.
- `state.sqlite` is the only mutable truth source.
- Search/confirmation never use test.
- Frozen recipe is selected before final test.
- Final test is evaluated once.
- Search seed = 42.
- Confirmation seeds = 42/43/44.
- Primary metric = MCC.
- If any harness final seed fails, campaign cannot be DONE.
- After DONE, report generation runs before checkpoint cleanup.
- Checkpoint directories under `trials/` are deleted after report by default to save disk, unless `keep_checkpoints: true` or `cleanup_checkpoints_after_report: false`.
- Agent/runtime communication must minimize token use: concise packets, concise status, no pasted raw logs/tables unless explicitly needed.

## Removed Active v14 Behavior

Remove/bypass active v14 behavior:

- Level1/Level2/multi-fidelity trial types;
- promotion logic and promotion quotas;
- broad axis gate / late Level3 gate;
- patience / min_delta stopping;
- `NEED_DECISION` and `NEED_REPAIR` as phases;
- single pending event model;
- decision_version stale proposal machinery;
- one-axis proposal restriction;
- axis/granularity/action_family-heavy validation.

## State Machine

Phases:

```text
INIT
RUNNING
DRAINING
FREEZE
CONFIRMATION
FINAL
DONE
FAILED
```

Request types:

```text
PROPOSE
REPAIR
FREEZE
```

Request types are not phases.

State flow:

```text
INIT -> RUNNING

RUNNING:
  launch root immediately
  maintain 4 logical search slots
  on trial completion:
    ingest metrics
    update reward
    backprop UCT stats
    release GPU lease
    if before deadline:
      create replacement PROPOSE request for freed slot
    if deadline reached:
      cancel pending PROPOSE requests
      stop launching
      enter DRAINING

DRAINING:
  wait all running search trials finish
  ingest metrics and backprop
  emit FREEZE request

FREEZE:
  Codex chooses one completed search node
  default recommendation = best raw validation MCC node
  no test, no new search launch, no recipe mutation
  -> CONFIRMATION

CONFIRMATION -> FINAL -> DONE/FAILED
```

FREEZE can only be emitted after deadline reached, all running search trials drained, and all metrics ingested. v15 cannot stop before deadline due to plateau/no improvement.

## Slot-Based Proposal Requests

Defaults:

```yaml
target_active_search_slots: 4
max_search_gpus: 4
search_max_parallel_trials: 4
max_concurrent_final_trials: 4
proposal_request_timeout_seconds: 120
freeze_request_timeout_seconds: 300
```

Each slot has at most one active item:

```text
running trial
pending proposal_request
accepted_waiting_gpu / ready_to_launch proposal
idle
```

Multiple proposal requests may be pending at the same time.

Request lifecycle:

```text
pending -> accepted_waiting_gpu -> launched/resolved
pending -> rejected | cancelled | timeout | expired_due_to_deadline
```

Do not cancel old proposal requests just because new trial results arrive. If a request is pending for an idle slot, its response is accepted unless the slot has already been filled, the request status is not pending, the request_id does not match, the request timed out, the request expired due to deadline, or validation fails.

If a proposal is valid but no eligible GPU is immediately available:

- mark slot/request `accepted_waiting_gpu` or `ready_to_launch`;
- keep the accepted proposal attached to that slot;
- launch as soon as an eligible GPU becomes available;
- do not create a replacement request.

If a proposal is rejected:

- mark request rejected with reasons;
- remove that request's pending reservation;
- immediately create a replacement request for the same slot;
- include rejection reasons in the replacement packet;
- do not wait for another trial to finish;
- do not let harness invent fallback recipes.

When deadline is reached:

- cancel all pending PROPOSE requests;
- decrement pending reservations;
- reject late proposal submissions as `expired_due_to_deadline`;
- do not launch new search trials.

## Proposal Response Schema

`submit-proposals` accepts one or more responses:

```yaml
responses:
  - request_id: req_0012
    slot_id: 2
    parent_node_id: n_0007
    proposal_name: lower_lr_longer_warmup
    primary_focus: lr
    recipe_patch:
      learning_rate: 5e-5
      warmup_steps: 100
    rationale: "Selected parent has strong MCC but unstable curve; this tests stabilization."
```

Validation:

- request exists and status is pending;
- slot_id matches request;
- slot is still idle/pending for that request;
- parent_node_id matches request.selected_parent_id;
- recipe_patch uses allowed fields;
- recipe_hash is not duplicate;
- no split/label/metric/test/trainer protocol change;
- bootstrap batch primary_focus not repeated unless retry relaxation applies;
- after bootstrap, repeated primary_focus is allowed.

## Bootstrap

Bootstrap requests share `bootstrap_group_id`.

Rules:

- root launches immediately in slot 0;
- up to 3 bootstrap PROPOSE requests are created for slots 1-3;
- all bootstrap requests use root as selected parent;
- accepted bootstrap primary_focus values are reserved within the bootstrap group;
- a later bootstrap proposal repeating an accepted focus is rejected and replaced for the same slot;
- proposal cannot duplicate root;
- compound patches are allowed;
- no deterministic axis sweep.

Config:

```yaml
max_bootstrap_focus_retries: 2
```

After a slot has hit repeated duplicate primary_focus rejection `max_bootstrap_focus_retries` times, relax only the bootstrap focus uniqueness rule for that slot. All other validation remains active.

Root is not a barrier. Root MCC may be pending while bootstrap proposals run.

## Async UCT

For each idle slot, harness starts from root and recursively selects children by UCT until it reaches an expansion target.

UCT:

```text
UCT(child) =
  Q(child)
  + C * sqrt(log(N(parent) + 1) / (N(child) + 1))
  - reservation_penalty(child)
```

Reservation penalty:

```text
exploration_bonus =
  C * sqrt(log(N(parent) + 1) / (N(child) + 1))

reservation_penalty =
  beta * exploration_bonus * (pending_subtree_count(child) + running_subtree_count(child))
```

Progressive widening:

```text
can_expand(node) =
  num_children(node) < progressive_widening_k * (N(node) + 1) ^ progressive_widening_alpha
```

Defaults:

```yaml
mcts_ucb_c: 0.05
mcts_reservation_beta: 1.0
progressive_widening_k: 2
progressive_widening_alpha: 0.5
```

Selection behavior:

- if no completed reward exists, do not compute UCT;
- bootstrap selects root as parent;
- after rewards exist, use subtree N/W/Q;
- nodes with N=0 are not eligible traversal candidates except root during bootstrap;
- if `can_expand(node)` is true, node may be selected as expansion target;
- otherwise recurse into child with highest UCT.

Store and expose for every proposal_request:

```text
selected_path_json
uct_trace_json
```

## UCT Stats And Reservations

For every node, store:

```text
N
W
Q
pending_subtree_count
running_subtree_count
```

Metric strictness:

- validation MCC is required;
- if validation MCC is missing, mark trial `metric_failed`;
- do not backprop metric_failed trials;
- do not fallback to F1/accuracy/loss for reward.

On completion with MCC:

```text
reward = raw validation MCC
for completed node and all ancestors up to root:
  N += 1
  W += reward
  Q = W / N
```

Reservation conversion:

```text
On proposal request creation:
  add pending_subtree_count to selected_parent and ancestors

On valid proposal launch:
  remove pending_subtree_count from selected_parent and ancestors
  create launched child node
  add running_subtree_count to launched child and all ancestors

On rejection/timeout/cancel/expiration:
  remove pending_subtree_count from selected_parent and ancestors

On trial complete/fail:
  remove running_subtree_count from launched child and all ancestors
  if completed with MCC, backprop N/W/Q
```

Counters must never be negative. Recover must recompute counters from requests/trials and repair mismatches.

## GPU Scheduling

During RUNNING, keep all 4 logical slots occupied whenever possible.

Occupied means:

```text
running trial
pending proposal_request
accepted_waiting_gpu / ready_to_launch proposal
```

Do not silently reduce target_active_slots below 4.

GPU selection is dynamic per launch:

```text
Tier 1: idle GPU with enough memory
Tier 2: safely reclaimable stale/zombie GPU
Tier 3: low-utilization GPU with enough free memory
Tier 4: GPU with the most remaining free memory
```

Safety:

- do not wait for 4 idle GPUs;
- launch whenever one slot has an accepted proposal and one eligible GPU exists;
- do not automatically kill non-GenomeHarness/non-current-user active processes;
- Tier 2 auto-reclaim applies only to stale GenomeHarness leases with no live process, or current-user stale processes allowed by configured policy;
- never kill other users' processes automatically;
- each trial remains single-GPU;
- multi-GPU usage means multiple independent single-GPU trials.

## Timeout Watchdog

Add a lightweight request-timeout watchdog. It only handles:

- proposal request timeout;
- deadline expiration;
- accepted_waiting_gpu launch attempts;
- stale reservation cleanup.

It must not reintroduce old polling-based decision strategy or Codex-calling behavior.

Timeout behavior:

```text
pending PROPOSE older than proposal_request_timeout_seconds:
  mark timeout
  release pending reservation
  create replacement request for same slot if before deadline

FREEZE older than freeze_request_timeout_seconds:
  freeze default_recommendation automatically
  record freeze_timeout_default_used
```

## Deadline And FREEZE

Use only wall-time launch deadline for search.

Disable:

```text
patience
min_delta plateau stop
```

After all running search trials finish, emit FREEZE request:

```yaml
request_type: FREEZE
default_recommendation: best raw validation MCC node
completed_nodes_only: true
leaderboard: completed search nodes
forbidden:
  - test access
  - recipe mutation
  - new search launch
```

Codex may choose only among completed search nodes.

If Codex chooses a node other than default best raw validation MCC node:

- require explicit validation/protocol reason;
- store it in campaign_state or freeze_decisions;
- record the override reason in report;
- reject if reason references test, future performance, or unavailable evidence.

If FREEZE request times out:

- harness freezes default_recommendation;
- record `freeze_timeout_default_used`;
- continue to CONFIRMATION.

## Confirmation And Final

Confirmation uses seeds 42/43/44.

For seed 42:

- reuse frozen search node checkpoint/artifact if complete and protocol-compatible;
- otherwise rerun seed 42 confirmation.

Seeds 43/44 run normally.

Final:

- after frozen selection;
- test once;
- no recipe choice using test;
- failed harness final seed blocks DONE.

## SQLite Schema

Minimum required additions:

```text
proposal_requests:
  request_id
  slot_id
  request_type
  status
  bootstrap_group_id
  selected_parent_id
  selected_path_json
  uct_trace_json
  accepted_node_id
  idle_slot_created_at
  payload_json
  rejection_reasons
  timeout_seconds
  created_at
  resolved_at

search_slots:
  slot_id
  status: idle | pending_request | accepted_waiting_gpu | running
  current_request_id
  current_trial_id
  updated_at

nodes:
  node_id
  parent_id
  recipe_hash
  status
  proposal_name
  primary_focus
  val_mcc
  mcts_n
  mcts_w
  mcts_q
  pending_subtree_count
  running_subtree_count
  created_at
  launched_at
  completed_at

freeze_decisions:
  decision_id
  request_id
  selected_node_id
  default_node_id
  is_override
  override_reason
  freeze_timeout_default_used
  created_at
```

Existing trials, metrics, resources/gpu_leases, repairs, artifacts, and events_history remain or migrate compatibly.

## Packets And Skills

Update AGENTS and skills:

- use GenomeHarness / `genharness`;
- no v14 multi-fidelity instructions;
- no NEED_DECISION phase language;
- no one-axis/axis-heavy proposal schema;
- no suggested_min_fidelity;
- no broad-axis gate;
- proposal response is tied to slot request_id;
- Codex must propose for harness-selected parent;
- Codex may return fewer responses than pending requests; unresolved requests remain pending until timeout/deadline/cancel/fill.

PROPOSE packet includes:

```text
request_id
slot_id
bootstrap_group_id if applicable
selected_parent_id
selected_path_json
uct_trace_json
selected_parent_mcts_stats
root status / root val_mcc
best node
leaderboard
running trials
pending requests
accepted_waiting_gpu proposals
failed/rejected recent items
reserved bootstrap primary_focus values
duplicate recipe hashes summary
allowed patch fields
forbidden changes
remaining launch time
GPU/resource summary
```

FREEZE packet includes completed-node leaderboard, default recommendation, timeout behavior, override rules, and no-test/no-mutation constraints.

## Tests

Unit tests:

- CLI exposes `genharness` as canonical command.
- v15 config has no active Level1/Level2/promotion/patience/min_delta path.
- v15 cannot stop before deadline due to plateau/no improvement.
- four search slots initialize.
- root launches immediately.
- bootstrap creates at most 3 root proposal_requests.
- bootstrap primary_focus reservation and retry relaxation work.
- repeated primary_focus after bootstrap is allowed.
- valid proposal without GPU enters accepted_waiting_gpu and does not create replacement.
- timeout releases pending reservation and creates replacement.
- FREEZE timeout freezes default recommendation.
- validation MCC missing marks metric_failed and does not backprop.
- UCT traversal/progressive widening/reservation penalty work.
- counters never go negative and can be recomputed.
- seed 42 confirmation reuses complete frozen search checkpoint.

Event/protocol tests:

- multiple proposal_requests may be pending.
- trial completion does not cancel pending requests.
- freed slot creates replacement request before deadline.
- deadline cancels pending requests and stops new launches.
- DRAINING waits for running trials.
- FREEZE only after drain/metrics.
- search/confirmation never read test.
- final only after frozen node exists.
- failed final seed prevents DONE.
- Python never calls Codex.
- no automatic killing of non-GenomeHarness/non-current-user processes.

Smoke test:

```text
Run one task for 1 hour with v15.
target_active_slots = 4 when proposal/GPU availability allows
harness-caused idle time < 10%
trial-finish-to-request latency < 5s
valid-proposal-to-launch latency < 5s
report shows UCT path/trace, N/W/Q, reservations, freeze override/timeout, best validation trajectory
```
