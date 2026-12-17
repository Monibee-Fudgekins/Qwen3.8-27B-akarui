# Provenance

How every `Qwen3.8-27B-akarui` release traces back to its exact code, data, and configuration.

## Provenance manifest

Every promoted variation includes `provenance.json` with these required fields:

| Field | Meaning |
| --- | --- |
| `model` | `Qwen3.8-27B-akarui` |
| `base_model` | `Qwen/Qwen3.8-27B` |
| `base_revision` | Pinned base-model revision (`37561816e66b5b9153b1b64c10968c18c1e6f4a0`) |
| `training_method` | e.g. `QLoRA-SFT`, `QLoRA+DPO` |
| `training_date` | ISO date of the training run |
| `training_dataset_version` | Dataset version, e.g. `v1` |
| `training_dataset_hash` | SHA-256 of the dataset file |
| `training_config_hash` | SHA-256 of the training config |
| `source_repository` | GitHub repository URL |
| `source_commit` | Git commit that produced the release |
| `training_environment` | e.g. `Kaggle` |
| `gpu_configuration` | Detected GPUs (model, count, VRAM) |
| `evaluation_results` | Measured benchmark results |
| `artifact_hashes` | SHA-256 of each published artifact |
| `release_version` | Kaggle model version number |

`src/publishing/provenance.py` (`validate_provenance`) rejects missing or empty fields, and `src/publishing/kaggle_publisher.py` refuses to upload an incomplete manifest.

## Base model and releases

- Every cycle starts from `Qwen/Qwen3.8-27B` at revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0` (Apache 2.0).
- No model version has been promoted yet. Promoted versions are recorded in `model_cards/RELEASE_HISTORY.md` and `releases/`.
