# Release history

Repository versions use semantic versioning (managed by `release-please`); private Kaggle Model versions increment on each promoted variation.

## Repository 0.2.0 (current; no promoted model yet)

- Automated weekly data generation (`weekly-data.yml`) assembled `data/train.jsonl` `v0` (12 rows) and `v1` (71 rows) with manifests under `data/manifests/`.
- Automated Kaggle training and eval orchestration (`weekly-training.yml`, `check-training.yml`) and private Kaggle Model enforcement are in place.
- No model has been promoted yet (awaiting first measured base-model baseline).

## Repository 0.1.0

- Initial repository structure, training/eval configs, schemas, and CI checks.

## Planned model milestones

- **First SFT adapter (`qlora-sft-v1`):** requires a measured baseline, completed training run, passing promotion gate, and validated `provenance.json`.
- **DPO candidate:** preference pairs built from verified execution outcomes.
- **Stable 1.0.0:** validated competition-solving release.

Failing candidates are never listed as releases; their gate outcomes are recorded in `releases/gate-decisions/`.
