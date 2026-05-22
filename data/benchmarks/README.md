# Benchmark Data

This directory is intentionally lightweight in the public repository.

GenomeHarness expects a benchmark root with:

```text
data/benchmarks/
  manifests/
    all_benchmarks.summary.csv
  processed/
    <benchmark>/
      tasks/
        <task>/
          train.csv
          validation.csv
          test.csv
```

Each split CSV must contain:

- `sequence` or `seq`
- `label`

The manifest must contain:

```csv
benchmark,source_dataset,task,split,source_split,path,rows,sha256
```

Use `scripts/prepare_benchmarks.py` to download and normalize supported public datasets, or create the manifest manually from the template in `configs/templates/benchmark_summary.template.csv`.
