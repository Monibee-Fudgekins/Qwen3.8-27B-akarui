# Packaged SFT kernel (`kernels/sft/`)

Build directory generated at push time by `scripts/package_kernel.py` (git-ignored except for this README, which the packager preserves). Do not hand-edit generated files here.

## How it runs on Kaggle

`kaggle kernels push` uploads only `05_sft_training.ipynb` (the `code_file` in `kernel-metadata.json`). At runtime on Kaggle, the notebook:

1. Clones `https://github.com/Monibee-Fudgekins/Qwen3.8-27B-akarui` into the working directory (`enable_internet: true`) so `src/`, `scripts/`, `configs/`, and `data/train.jsonl` resolve directly from the repo.
2. Installs pinned GPU dependencies from `requirements-kaggle.txt` (including `torchaudio==2.11.1` for CUDA 13.2 compatibility).
3. Downloads `Qwen/Qwen3.8-27B` at pinned revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0` from Hugging Face and quantizes it to 4-bit NF4 in-kernel via `src/training/model_loader.py` (`AutoModelForImageTextToText` + BitsAndBytes). Third-party vLLM-oriented pre-quantized variants (such as `RedHatAI/Qwen3.8-27B-MXFP4xFP8`) are intentionally not used.

## Packaging and submitting

```bash
python3 scripts/package_kernel.py --out kernels/sft
python3 scripts/trigger_kaggle.py --run-record output/kaggle-run.json --submit-only
```

`package_kernel.py` fails closed if `data/train.jsonl` is missing, malformed, or mentions any held-out benchmark competition. `weekly-training.yml` runs this automatically on Kaggle and `check-training.yml` polls status every 6 hours.

## Runtime guard

`src/training/runtime_guard.py` bounds training to `runtime.max_runtime_hours` (default 10h) and `training.max_steps` (90). If the time limit triggers, training saves a checkpoint, writes `output/akarui-sft-v0/partial_complete.json`, and exits 0 cleanly.
