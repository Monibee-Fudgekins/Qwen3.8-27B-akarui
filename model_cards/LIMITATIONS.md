# Limitations

Known limitations of `Qwen3.8-27B-akarui`, updated as measurements arrive.

## No promoted model yet

- No candidate has completed the full train-and-evaluate promotion gate yet, and no weights have been published to Kaggle Models.
- `evaluation/baseline_results.json` is still unmeasured (`status: "not_measured"`), so no performance claims apply yet.

## Capability retention is unproven

- General reasoning, coding, instruction-following, and vision-language retention must be verified by regression probes before promotion; QLoRA can shift base behavior.

## Hardware and runtime limits

- Target hardware is 4 x NVIDIA L4 (24 GB each), but Kaggle notebooks typically provide a single GPU within a shared 30h/week quota. Training adapts to detected hardware and stops cleanly under the 10h runtime guard.
- GRPO is experimental and disabled until compute and reward reliability justify it.

## Data and sandbox limits

- Benchmark downloads require accepting each competition's rules on kaggle.com and attaching Kaggle User Secrets to the eval kernels.
- Preference (DPO) trajectories have not been collected yet.
- `src/agent/executor.py` enforces timeouts, memory caps, and credential scrubbing, but does not enforce network or full filesystem isolation (internet is enabled for model downloads). Always review generated code before running it outside the sandbox.

## Scope

- Specialized for data science competitions, not general chat. Treat model plans and code as proposals until verified by execution.
