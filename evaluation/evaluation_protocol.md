# Evaluation protocol

How `Qwen3.8-27B-akarui` candidates are scored, compared against the current reference, and promoted or held back.

## Held-out benchmark

`evaluation/benchmark_manifest.json` (`akarui-held-out-benchmark-v1`) defines 12 held-out public Kaggle competitions across tabular classification, tabular regression, computer vision, NLP, and time series. Training data must exclude all 12 competitions, verified by `src/evaluation/leakage_detection.py`.

## Solver (`src/evaluation/solver.py`)

- **Generation:** one fixed prompt per competition (schema, target/ID columns, metric, output contract), greedy decoding (`do_sample=False`), seed 42, `max_new_tokens=4096`. Base and candidate receive identical prompts.
- **Local 80/20 split (no leaderboard):** downloads each competition's `train.csv` with the Kaggle CLI and splits it locally (chronological last 20% for time series; deterministic hash/stratified split for the rest). True validation labels stay outside the solution's working directory.
- **Sandboxed execution:** `src/agent/executor.py` enforces a 600s timeout, 4 GB address-space cap, restricted working directory, and scrubbed credentials (`KAGGLE_*`, `HF_TOKEN`, `AWS_*`). Note: network isolation is not enforced because the kernel requires internet for base weights.
- **Normalized scoring:** each competition computes a deterministic reference predictor on the exact same local validation split (`normalized_score = candidate / reference` for higher-is-better, or `reference / candidate` for lower-is-better). Timeouts, crashes, download failures, or invalid `predictions.csv` produce `status: "not_run"` with null scores.

### Per-competition scoring table

| Competition | Metric | Target | Split | Deterministic reference |
| --- | --- | --- | --- | --- |
| `titanic` | Accuracy | `Survived` | stratified | Sex rule (female -> 1, else 0) |
| `house-prices-advanced-regression-techniques` | RMSLE | `SalePrice` | random | median `SalePrice` |
| `digit-recognizer` | Accuracy | `label` | stratified | majority digit |
| `spaceship-titanic` | Accuracy | `Transported` | stratified | CryoSleep rule |
| `playground-series-s3e11` | RMSLE | auto-detected (last column) | random | median target |
| `store-sales-time-series-forecasting` | RMSLE | `sales` | chronological | median `sales` |
| `nlp-getting-started` | F1 | `target` | stratified | disaster-keyword rule |
| `petfinder-pawpularity-score` | RMSE | `Pawpularity` | random | median `Pawpularity` |
| `playground-series-s4e1` | ROC AUC | auto-detected (last column) | stratified | constant 0.5 (AUC 0.5) |
| `forest-cover-type-prediction` | Accuracy | `Cover_Type` | stratified | majority class |
| `bike-sharing-demand` | RMSLE | `count` | chronological | median `count` |
| `commonlitreadabilityprize` | RMSE | `target` | random | median target |

### Known first-run risks

- `store-sales-time-series-forecasting` (3M+ rows) and `digit-recognizer` (42k x 785) may hit the 600s execution timeout if a generated script fits slowly.
- `petfinder-pawpularity-score` uses tabular metadata only (image features are not scored).
- Downloading requires accepting each competition's rules on kaggle.com and attaching `KAGGLE_TOKEN` (or `KAGGLE_USERNAME` and `KAGGLE_KEY`) as Kaggle User Secrets to the eval kernels.

## Configurations and runtime

- **Compared configurations:** **A** (pinned base `Qwen/Qwen3.8-27B`) vs **B** (`Qwen3.8-27B-akarui` candidate adapter).
- **Where it runs:** dedicated private Kaggle GPU kernels (`akarui-eval-baseline` and `akarui-eval-candidate`), submitted asynchronously (`--submit-only`) by `weekly-training.yml` or `check-training.yml` and collected every 6 hours. Estimated runtime is 1.5h typical (up to 3.5h worst case), drawn from Kaggle's 30h/week GPU quota.

## Baseline and promotion gates (`scripts/verify_release.py`)

Before any candidate can promote, `evaluation/baseline_results.json` must hold a measured base-model score (recorded automatically by `check-training.yml` via `scripts/record_baseline.py` after a `base`-mode eval run).

A candidate replaces the current champion and publishes to **private** Kaggle Models (`monibeefudgekins/qwen3-8-27b-akarui`) only if all of the following pass:

1. All 12 held-out competitions have measured scores.
2. Leakage checks pass (no held-out competition or prohibited data in training).
3. Normalized competition score beats the current reference (champion, or baseline on first promotion) by at least `min_normalized_score_improvement`. Ties never promote.
4. Submission validity is at least `min_submission_validity` (`0.90`).
5. Base-capability regression probes (`src/evaluation/regression_tests.py`) meet the thresholds in `configs/evaluation.yaml`.
6. Provenance manifest (`provenance.json`) validates with zero errors.

Failing candidates stay unpublished (`stay_private`) and are logged under `releases/gate-decisions/`.
