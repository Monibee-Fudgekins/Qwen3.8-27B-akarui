# Qwen3.8-27B-akarui

A competition-solving fine-tune of **Qwen/Qwen3.8-27B**, trained on Kaggle and stored on private Kaggle Models. Akarui targets autonomous data science workflows: analyzing competitions, planning validation and features, writing executable Python solutions, debugging, and iterating on measured scores.

This is not a general-purpose chatbot fine-tune.

> **Status (0.2.0):** Infrastructure, weekly data generation (`data/train.jsonl`, `v1`, 71 rows), and automated Kaggle orchestration are live. No model has been promoted yet because the base-model baseline (`evaluation/baseline_results.json`) is not yet measured.

## Model overview

| Attribute | Value |
| --- | --- |
| Base model | `Qwen/Qwen3.8-27B` (revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`) |
| Architecture | Dense vision-language transformer (`Qwen3_5ForConditionalGeneration`, 27B, 262,144 context) |
| Methods | Stage 1 QLoRA SFT, Stage 2 DPO, Stage 3 GRPO (experimental) |
| Framework | PyTorch, Transformers, PEFT, TRL |
| Training and eval host | Private Kaggle GPU kernels |
| Model publication | Private Kaggle Models (`monibeefudgekins/qwen3-8-27b-akarui`) |
| GitHub repository | Public (`Monibee-Fudgekins/Qwen3.8-27B-akarui`) |
| License | Apache 2.0 |

The original tokenizer, chat template, and architecture are kept unmodified.

## Intended use

- Analyze Kaggle competitions (task type, metric, schema, validation strategy).
- Build features, select models, ensemble, and debug executable Python solutions in a sandbox.
- Learn from verified execution trajectories rather than memorized notebooks.

Out of scope: general-purpose chat, medical or legal advice, and any use involving private competition data or hidden test labels.

## Training pipeline

Each weekly cycle trains from the pinned `Qwen/Qwen3.8-27B` base revision on the latest approved dataset instead of chaining unverified adapters:

- **Stage 1 (SFT, QLoRA):** 4-bit NF4, double quantization, BF16 compute, LoRA `r=32`, `alpha=64`, dropout `0.05`, lr `1e-4`, cosine schedule, 3% warmup, gradient checkpointing.
- **Stage 2 (DPO):** preference pairs built strictly from verified execution results, never from another LLM's judgment alone.
- **Stage 3 (GRPO, experimental):** isolated execution rewards on measured validation scores (not required for initial releases).

See `configs/` for exact training and evaluation settings.

## Repository layout

```text
Qwen3.8-27B-akarui/
├── .github/workflows/  # weekly data, weekly training, check cycle, eval, publish, CI
├── configs/            # base, SFT, DPO, GRPO, and evaluation YAML configs
├── data/               # train.jsonl (v1, 71 rows), manifests/, schemas/
├── evaluation/         # benchmark_manifest.json, baseline_results.json, cycle state, protocol
├── kernels/            # sft/ and eval/ packaging docs (build outputs are git-ignored)
├── model_cards/        # model card, provenance, training data, limitations, release history
├── notebooks/          # Kaggle SFT (05), eval (07), and helper notebooks
├── scripts/            # packaging, Kaggle auth/trigger, cycle state, evaluation, publishing
├── src/                # data, training, evaluation, publishing, and agent modules
└── tests/              # pytest suite (no GPU or network required)
```

## Weekly automation (GitHub Actions + Kaggle)

GitHub-hosted runners never load the 27B model; they orchestrate private Kaggle GPU kernels via `KAGGLE_TOKEN`:

1. **Weekly data (`weekly-data.yml`, Tuesdays 08:00 UTC):** generates synthetic tabular tasks, executes and scores template solutions in the sandbox, validates rows, appends passing trajectories to `data/train.jsonl`, and commits the new manifest (`data/manifests/vN.json`). See [`data/README.md`](data/README.md).
2. **Weekly trigger (`weekly-training.yml`, Wednesdays 08:00 UTC):** picks `base` mode while `evaluation/baseline_results.json` is unmeasured, or `candidate` mode once a baseline or champion exists. Submits the Kaggle kernel (`--submit-only`) and commits `evaluation/akarui-cycle.json`.
3. **Cycle monitor (`check-training.yml`, every 6 hours):** checks `evaluation/akarui-cycle.json`. When training finishes, it triggers `akarui-eval-candidate`. When eval finishes, it downloads `evaluation-results.json`, records the baseline (`base` mode) or runs `evaluate_and_promote.py` (`candidate` mode), and commits the result.
4. **Manual workflows:** `evaluate-model.yml` submits a Kaggle eval kernel on demand (`base` or `candidate`); `publish-model.yml` runs a manually approved, gate-verified private Kaggle Models upload.

### How Kaggle kernels run

`scripts/package_kernel.py` and `scripts/package_eval_kernel.py` validate the repo and build `kernels/sft/` or `kernels/eval/`. Because `kaggle kernels push` uploads only the notebook (`code_file`), the first code cell in `05_sft_training.ipynb` and `07_evaluation.ipynb` clones this public GitHub repo at runtime, installs `requirements-kaggle.txt`, and downloads `Qwen/Qwen3.8-27B` in-kernel at the pinned revision.

For the evaluation kernel to download benchmark competitions inside Kaggle, attach `KAGGLE_TOKEN` (or `KAGGLE_USERNAME` and `KAGGLE_KEY`) as Kaggle User Secrets to `akarui-eval-baseline` and `akarui-eval-candidate`, and accept the 12 competition rules on kaggle.com.

## Installation and local tests

```bash
git clone https://github.com/Monibee-Fudgekins/Qwen3.8-27B-akarui.git
cd Qwen3.8-27B-akarui
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 -m pytest -q tests
```

Python 3.10+. ML dependencies in `requirements.txt` and `requirements-kaggle.txt` are pinned; Dependabot ignores those 13 ML packages so Kaggle runs stay reproducible.

## Loading an adapter

Adapter releases are not standalone models; load the pinned base model with `AutoModelForImageTextToText` and apply the local/downloaded adapter path with PEFT:

```python
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

base = "Qwen/Qwen3.8-27B"
revision = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"

tokenizer = AutoTokenizer.from_pretrained(base, revision=revision)
model = AutoModelForImageTextToText.from_pretrained(
    base, revision=revision, torch_dtype=torch.bfloat16, device_map="auto",
)
model = PeftModel.from_pretrained(model, "./path/to/akarui-adapter")

messages = [
    {"role": "user", "content": "Plan a validation strategy for a time-series forecasting competition scored by RMSLE."}
]
inputs = tokenizer.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
).to(model.device)
out = model.generate(**inputs, max_new_tokens=512)
print(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Evaluation and promotion

- **Benchmark:** 12 held-out public Kaggle competitions (`evaluation/benchmark_manifest.json`, excluded from all training data).
- **Compared configurations:** **A** (pinned base `Qwen/Qwen3.8-27B`) vs **B** (`Qwen3.8-27B-akarui` candidate adapter).
- **Measured gates (`scripts/verify_release.py`):** all 12 competitions measured, leakage check clean, normalized score beats the current reference by `min_normalized_score_improvement`, submission validity >= `0.90`, base-capability regression probes above thresholds, and complete provenance manifest (`provenance.json`).
- **Private model publication:** promoted candidates publish to private Kaggle Models (`monibeefudgekins/qwen3-8-27b-akarui`, verified `isPrivate: true`). Failing candidates stay unpublished (`stay_private`) and are logged under `releases/gate-decisions/`.

See [`evaluation/evaluation_protocol.md`](evaluation/evaluation_protocol.md), [`model_cards/MODEL_CARD.md`](model_cards/MODEL_CARD.md), and [`model_cards/LIMITATIONS.md`](model_cards/LIMITATIONS.md).

## License, authors, and releases

- **License:** Apache 2.0 (see `LICENSE`). Base model `Qwen/Qwen3.8-27B` is Apache 2.0 by the Qwen team (`https://huggingface.co/Qwen/Qwen3.8-27B`).
- **Author:** Monibee-Fudgekins (GitHub) / `monibeefudgekins` (Kaggle). See `CITATION.cff`.
- **Releases:** automated with `release-please` from Conventional Commits (see `CHANGELOG.md`, `CONTRIBUTING.md`, and `model_cards/RELEASE_HISTORY.md`).
