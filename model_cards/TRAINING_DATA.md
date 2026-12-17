# Training data

`Qwen3.8-27B-akarui` trains on structured competition-solving trajectories (task, reasoning, executable code, sandbox output, debugging steps, and measured validation score) rather than memorized notebooks.

## Dataset versions

| Version | Rows | Source | Manifest |
| --- | --- | --- | --- |
| `v0` | 12 | Internally generated synthetic competition tasks (Apache 2.0) | `data/manifests/v0.json` |
| `v1` | 71 | `v0` + weekly synthetic batch `2026-W51` (59 rows) | `data/manifests/v1.json` |

New batches are generated every Tuesday by `.github/workflows/weekly-data.yml` and appended to `data/train.jsonl` with updated manifests and SHA-256 hashes.

## Permitted sources

- Internally generated synthetic competition tasks and Akarui execution trajectories.
- Public Kaggle competition descriptions, datasets, notebooks, and discussions where licensing permits training use.
- Public GitHub ML repos and Hugging Face datasets with compatible licenses.

## Target category mix

| Category | Target |
| --- | --- |
| Competition analysis and planning | 20% |
| Programming and debugging | 20% |
| Feature engineering and modeling | 20% |
| Validation and statistics | 15% |
| Experiment optimization | 10% |
| Ensembling and post-processing | 10% |
| Competition submission workflows | 5% |

## Exclusions and format

- Never includes private competition data, hidden test labels, private notebooks, leaked solutions, restricted datasets, future leaderboard data, or any of the 12 held-out benchmark competitions in `evaluation/benchmark_manifest.json` (enforced by `src/evaluation/leakage_detection.py`).
- Stored as JSONL matching `data/schemas/trajectory.schema.json`. See `data/README.md` for schema and weekly generation details.
