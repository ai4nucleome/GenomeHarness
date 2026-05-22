# Search Space

GenomeHarness v15 uses the `full_l3_async` search mode:

- all search trials use full train data and validation MCC reward;
- no active Level1/Level2 multi-fidelity promotion path;
- async UCT selects expansion parents;
- Codex/OpenCode proposes recipe patches;
- the harness validates, launches, records, confirms, tests, and reports.

Most search behavior is controlled by the active skills and `plans/genomeharness_v15_plan.md`.
