# Packaged eval kernel (`kernels/eval/`)

Build directory generated at push time by `scripts/package_eval_kernel.py` (git-ignored except for this README, which the packager preserves). Do not hand-edit generated files here.

## How it runs on Kaggle

Evaluation requires a GPU for the 27B model and runs separately from the 10h training kernel. Because `kaggle kernels push` uploads only `07_evaluation.ipynb`:

- `package_eval_kernel.py` bakes the requested mode (`base` or `candidate`) directly into `07_evaluation.ipynb` and writes `kernel-metadata.json` (`monibeefudgekins/akarui-eval-baseline` or `monibeefudgekins/akarui-eval-candidate`, both private).
- At runtime on Kaggle, the notebook clones this public GitHub repo, installs `requirements-kaggle.txt`, and runs `scripts/evaluate.py`.
- In `candidate` mode, `kernel_sources` mounts `monibeefudgekins/akarui-sft-training` under `/kaggle/input/`, where notebook 07 locates `adapter_config.json`.
- To download the benchmark datasets inside Kaggle, the packager bakes the workflow's `KAGGLE_TOKEN` repository secret into the packaged notebook copy (private kernel, never committed); packaging refuses when it is unset. No Kaggle User Secret needs attaching. Benchmark v2 tasks are public Kaggle Datasets: no competition entry and no rules acceptance.

## Packaging and submitting

```bash
# Base model evaluation (for baseline measurement)
python3 scripts/package_eval_kernel.py --mode base --out kernels/eval
python3 scripts/trigger_kaggle.py --notebook-dir kernels/eval \
    --kernel monibeefudgekins/akarui-eval-baseline \
    --run-record output/kaggle-eval-run.json --submit-only

# Candidate adapter evaluation
python3 scripts/package_eval_kernel.py --mode candidate --out kernels/eval
python3 scripts/trigger_kaggle.py --notebook-dir kernels/eval \
    --kernel monibeefudgekins/akarui-eval-candidate \
    --run-record output/kaggle-eval-run.json --submit-only
```

## Outputs and quota

The kernel writes `output/evaluation-results.json`. `check-training.yml` polls every 6 hours, downloads the output on completion, and runs `scripts/record_baseline.py` (`base` mode) or `scripts/evaluate_and_promote.py` (`candidate` mode). Eval draws from Kaggle's 30h/week shared GPU quota; any failure leaves the gate closed and keeps the candidate unpublished.
