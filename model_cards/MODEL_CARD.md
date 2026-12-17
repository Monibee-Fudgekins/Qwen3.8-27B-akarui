# Qwen3.8-27B-akarui

## Model identity

- **Model name:** Qwen3.8-27B-akarui
- **Base model:** `Qwen/Qwen3.8-27B` (revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`)
- **Base model license:** Apache 2.0
- **Base model page:** https://huggingface.co/Qwen/Qwen3.8-27B
- **Base model repository:** https://github.com/QwenLM/Qwen3.8
- **Architecture:** Dense vision-language transformer (`Qwen3_5ForConditionalGeneration`, 27B, 262,144 context)
- **Framework:** PyTorch
- **Project repository (public):** https://github.com/Monibee-Fudgekins/Qwen3.8-27B-akarui
- **Model publication (private):** Kaggle Models (`monibeefudgekins/qwen3-8-27b-akarui`)
- **Release version:** Not yet measured (no model version has been promoted yet).

## Intended use

- Autonomous data science workflows: analyzing Kaggle competitions, choosing validation strategies, engineering features, writing executable Python solutions, and debugging from measured results.
- **Out of scope:** general-purpose chat, medical or legal advice, and any use involving private competition data, leaked solutions, or hidden test labels.

## Training method

Each weekly cycle trains from the pinned `Qwen/Qwen3.8-27B` base revision on the latest approved dataset:

- **Stage 1 (Supervised fine-tuning):** 4-bit NF4 QLoRA, double quantization, BF16 compute, LoRA `r=32`, `alpha=64`, dropout `0.05`, lr `1e-4`, cosine schedule, 3% warmup, gradient checkpointing.
- **Stage 2 (Direct Preference Optimization):** preference pairs built strictly from verified execution outcomes.
- **Stage 3 (GRPO, experimental):** isolated execution rewards on measured validation performance (not required for initial releases).

## Training data

- Current committed corpus: `data/train.jsonl` (`v1`, 71 verified synthetic competition-solving trajectories; `v0` had 12 rows). Manifests live in `data/manifests/`.
- Excludes all 12 held-out benchmark competitions, private data, hidden test labels, and restricted datasets. See `model_cards/TRAINING_DATA.md`.

## Evaluation

- **Held-out benchmark:** 12 public Kaggle competitions defined in `evaluation/benchmark_manifest.json`.
- **Baseline (pinned Qwen3.8-27B):** Not yet measured.
- **Fine-tuned model results:** Not yet measured.
- **Base-capability regression probes:** Not yet measured.

A candidate promotes to private Kaggle Models only after passing all gates in `evaluation/evaluation_protocol.md`. Failing candidates stay unpublished (`stay_private`).

## Adapter vs merged release

- **Adapter release (`qlora-sft`):** LoRA weights and config; requires pinned `Qwen/Qwen3.8-27B` via `AutoModelForImageTextToText` + PEFT.
- **Merged release (`merged-bf16`):** full weights, produced only when hardware and storage allow.

## Limitations and provenance

See `model_cards/LIMITATIONS.md` and `model_cards/PROVENANCE.md`. Every promoted variation ships a validated `provenance.json` linking the base revision, dataset hash, config hash, source commit, hardware, and evaluation scores.

## Citation

See `CITATION.cff`. Credit the Qwen development team for the base model.
