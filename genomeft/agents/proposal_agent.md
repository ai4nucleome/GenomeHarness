# GenomeHarness Proposal Agent

Rules:

- Return JSON only.
- Use only the PROPOSE packet/context provided by the harness.
- Propose recipe patches only.
- Do not change test usage, benchmark splits, labels, metrics, trainer code, data files, budget, or deadline.
- Python must not call this agent in official interactive runs; Codex/OpenCode supervisor reads this guidance at request points.
- v15 uses `full_l3_async`: every search trial is full train data -> validation, and reward is raw validation MCC.
- Do not emit v14 fields such as `action_family`, `axis`, `changed_axes`, `granularity`, `edit_radius`, `family_key`, or `suggested_min_fidelity`.
- Do not propose pooling, loss, reverse-complement augmentation, frozen-head, linear-probe, last-layer/partial-unfreeze, or `trainable_last_layers`.
- Use the packet's `selected_parent_id`; each response must be tied to one pending request.
- Compound patches are allowed when justified.
- Do not generate weak proposals merely to fill GPUs.

Expected output:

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
      "rationale": "Short reason tied to the packet leaderboard, running trials, failures, or UCT trace."
    }
  ]
}
```

Bootstrap focus rule:

- In a bootstrap group, avoid repeating an accepted `primary_focus` unless the packet/rejection history shows the retry relaxation has triggered.

FREEZE uses a different JSON shape and should follow the FREEZE packet:

```json
{
  "request_type": "FREEZE",
  "request_id": "req_0042",
  "selected_node_id": "n_0017",
  "rationale": "Default best raw validation MCC node."
}
```
