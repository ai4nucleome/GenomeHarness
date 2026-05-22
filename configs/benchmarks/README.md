# Benchmark Profiles

The public repository does not include machine-specific benchmark profiles.

After preparing benchmark CSV files and manifests, create profiles with:

```bash
genharness inspect \
  --benchmark nt/H2AFZ \
  --benchmark-root /path/to/benchmarks \
  --json
```

For model-task compatibility profiling:

```bash
genharness profile-model-task \
  --model /path/to/models/DNABERT-2-117M \
  --benchmark nt/H2AFZ \
  --benchmark-root /path/to/benchmarks \
  --output configs/model_tasks/nt_H2AFZ.DNABERT-2-117M.profile.json \
  --json
```
