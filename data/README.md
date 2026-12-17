# Data

Versioned training corpus for `Qwen3.8-27B-akarui`. Raw Kaggle competition files are never committed; this directory stores schemas, manifests, and the internally generated `data/train.jsonl` trajectory corpus.

## Layout

```text
data/
├── README.md                    # this file
├── train.jsonl                  # committed trajectory corpus (v1: 71 rows)
├── manifests/                   # version manifests (v0.json, v1.json, build records)
└── schemas/
    ├── trajectory.schema.json   # JSON Schema for one trajectory record
    └── manifest.schema.json     # JSON Schema for a dataset manifest
```

## Trajectory schema

Each line in `data/train.jsonl` is a JSON object matching `data/schemas/trajectory.schema.json`:

- Provenance: `competition_id`, `source_url`, `dataset_provenance`, `license`, `dataset_version`, `collected_at`.
- Task: `task_description`, `input_schema`, `target_definition`, `evaluation_metric`, `training_validation_strategy`.
- Execution: `reasoning_summary`, `generated_code`, `execution_environment`, `execution_output`, `errors_and_debugging`, `validation_score`, `final_outcome`.
- `category`: one of `competition_analysis`, `programming_debugging`, `feature_engineering_modeling`, `validation_statistics`, `experiment_optimization`, `ensembling_postprocessing`, `submission_workflows`.

## Manifest and licensing rules

- Every dataset version has a manifest (`data/manifests/<version>.json`) recording sources, licenses, category counts, file SHA-256 (`src/publishing/provenance.compute_file_hash`), and excluded held-out competitions.
- Only material licensed for redistribution and training may enter the corpus.
- Never include private competition data, hidden test labels, private notebooks, leaked solutions, restricted datasets, future leaderboard data, or any of the 12 held-out competitions in `evaluation/benchmark_manifest.json`.

## Weekly rows

`.github/workflows/weekly-data.yml` runs Tuesdays at 08:00 UTC (the day before training) in two jobs:

1. **Generate (`scripts/weekly_data.py generate`):**
   - Creates deterministic synthetic tabular tasks seeded by ISO week (`src/data/synthetic_tasks.py`).
   - Runs candidate template solutions (`src/data/solution_templates.py`) in the executor sandbox on an 80/20 split using the same prompt builder and scorer as the benchmark solver.
   - Keeps only rows with valid submissions that beat the trivial reference predictor by at least 5%. Runs with read-only permissions and no secrets.
2. **Validate and merge (`scripts/weekly_data.py merge`):**
   - Executes no generated code. Validates schema, synthetic task ID, leakage exclusions, AST/import allowlist (`numpy`, `pandas`, `scikit-learn`), measured score, and length.
   - Deduplicates against existing rows, appends passing rows to `data/train.jsonl`, writes `data/manifests/vN.json` and `vN-build.json`, updates `configs/base.yaml`, and commits. Any invalid row aborts the entire merge.

Defaults: 60 tasks per week, stopping at 600 total rows (one SFT run reads up to 360 examples). All synthetic rows are internally generated and licensed under Apache 2.0.

### Running locally

```bash
pip install "pandas~=3.1.2" "scikit-learn~=1.9.1"
python3 scripts/weekly_data.py generate --count 60 --out out/new_rows.jsonl
python3 scripts/weekly_data.py merge --new out/new_rows.jsonl --dry-run
```
