# Configuration Templates

These files are examples for public use. Replace every `/path/to/...` value with paths on your machine.

Most users can start with the CLI instead of editing these templates directly:

```bash
genharness plan --dry-run --json \
  --model /path/to/models/DNABERT-2-117M \
  --benchmark nt/H2AFZ \
  --benchmark-root /path/to/benchmarks
```

Use `nt-suite` or `gb-suite` for supported sequential benchmark suites. Do not use bare `nt`; it is ambiguous with model naming.
