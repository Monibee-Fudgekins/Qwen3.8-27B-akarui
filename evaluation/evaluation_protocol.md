# Evaluation protocol

How `Qwen3.8-27B-akarui` candidates are scored, compared against the current reference, and promoted or held back.

## Held-out benchmark

`evaluation/benchmark_manifest.json` (`akarui-held-out-benchmark-v2`) defines 12 held-out public Kaggle Datasets across tabular classification, tabular regression, computer vision, NLP, and time series. Benchmark v1 used 12 Kaggle competitions; it was replaced because competition downloads are gated behind rules acceptance (only 3 of 12 downloaded without entering) and Kaggle is training-only. Public datasets download with the same token and no rules gate; all 12 were downloaded and header-checked 2026-12-27. Training data must exclude all 12 datasets, verified by `src/evaluation/leakage_detection.py`.

## Solver (`src/evaluation/solver.py`)

- **Generation:** one fixed prompt per task (schema, target/ID columns, metric, output contract), greedy decoding (`do_sample=False`), seed 42, `max_new_tokens=4096`. Base and candidate receive identical prompts.
- **Local 80/20 split (no leaderboard):** downloads each public dataset with the Kaggle CLI (`kaggle datasets download --unzip`), normalizes its CSV to `train.csv`, and splits it locally (chronological last 20% for time series; deterministic hash/stratified split for the rest). String targets (`income`, `Churn`, `class`, `v1`) are encoded to 0/1 at split time via the spec's `target_map`. True validation labels stay outside the solution's working directory.
- **Sandboxed execution:** `src/agent/executor.py` enforces a 600s timeout, 4 GB address-space cap, restricted working directory, and scrubbed credentials (`KAGGLE_*`, `HF_TOKEN`, `AWS_*`). Note: network isolation is not enforced because the kernel requires internet for base weights.
- **Normalized scoring:** each task computes a deterministic reference predictor on the exact same local validation split (`normalized_score = candidate / reference` for higher-is-better, or `reference / candidate` for lower-is-better). Timeouts, crashes, download failures, or invalid `predictions.csv` produce `status: "not_run"` with null scores.

### Per-task scoring table

| Task | Dataset | Metric | Target | Split | Deterministic reference |
| --- | --- | --- | --- | --- | --- |
| `adult-census-income` | `uciml/adult-census-income` | Accuracy | `income` (<=50K=0, >50K=1) | stratified | majority class |
| `heart-disease` | `johnsmith88/heart-disease-dataset` | Accuracy | `target` | stratified | majority class |
| `telco-churn` | `blastchar/telco-customer-churn` | ROC AUC | `Churn` (No=0, Yes=1) | stratified | constant 0.5 (AUC 0.5) |
| `mushroom-classification` | `uciml/mushroom-classification` | Accuracy | `class` (e=0, p=1) | stratified | majority class |
| `california-housing` | `camnugent/california-housing-prices` | RMSLE | `median_house_value` | random | median target |
| `diamonds` | `shivam2503/diamonds` | RMSLE | `price` | random | median target |
| `abalone` | `rodolfomendes/abalone-dataset` | RMSE | `Rings` | random | median target |
| `wine-quality` | `uciml/red-wine-quality-cortez-et-al-2009` | RMSE | `quality` | random | median target |
| `sms-spam` | `uciml/sms-spam-collection-dataset` | F1 | `v1` (ham=0, spam=1) | stratified | spam-keyword rule on `v2` text |
| `bike-sharing` | `lakshmi25npathi/bike-sharing-dataset` | RMSLE | `cnt` | chronological | median target |
| `mnist` | `oddrationale/mnist-in-csv` | Accuracy | `label` | stratified | majority digit |
| `heart-failure` | `fedesoriano/heart-failure-prediction` | Accuracy | `HeartDisease` | stratified | majority class |

### Known first-run risks

- `mnist` (60k x 785) may hit the 600s execution timeout if a generated script fits slowly.
- `bike-sharing` source CSV carries `casual` and `registered` columns that sum to the `cnt` target. A solution using them leaks; the reference ignores them, and a suspiciously perfect score there should be read as leakage, not skill.
- `diamonds` CSV's first column is an unnamed row index; solutions must not treat it as a feature with meaning.
- Downloading needs only the workflow's `KAGGLE_TOKEN` (baked into the private eval notebook at package time). No competition rules acceptance and no Kaggle User Secret.

## Configurations and runtime

- **Compared configurations:** **A** (pinned base `Qwen/Qwen3.8-27B`) vs **B** (`Qwen3.8-27B-akarui` candidate adapter).
- **Where it runs:** dedicated private Kaggle GPU kernels (`akarui-eval-baseline` and `akarui-eval-candidate`), submitted asynchronously (`--submit-only`) by `weekly-training.yml` or `check-training.yml` and collected every 6 hours. Estimated runtime is 1.5h typical (up to 3.5h worst case), drawn from Kaggle's 30h/week GPU quota.

## Baseline and promotion gates (`scripts/verify_release.py`)

Before any candidate can promote, `evaluation/baseline_results.json` must hold a measured base-model score (recorded automatically by `check-training.yml` via `scripts/record_baseline.py` after a `base`-mode eval run).

A candidate replaces the current champion and publishes to **private** Kaggle Models (`monibeefudgekins/qwen3-8-27b-akarui`) only if all of the following pass:

1. All 12 held-out benchmark tasks have measured scores.
2. Leakage checks pass (no held-out dataset or prohibited data in training).
3. Normalized benchmark score beats the current reference (champion, or baseline on first promotion) by at least `min_normalized_score_improvement`. Ties never promote.
4. Submission validity is at least `min_submission_validity` (`0.90`).
5. Base-capability regression probes (`src/evaluation/regression_tests.py`) meet the thresholds in `configs/evaluation.yaml`.
6. Provenance manifest (`provenance.json`) validates with zero errors.

Failing candidates stay unpublished (`stay_private`) and are logged under `releases/gate-decisions/`.
