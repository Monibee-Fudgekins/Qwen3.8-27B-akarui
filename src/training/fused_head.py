"""Force trl's fused LM head to project in fp32 on pre-Ampere GPUs.

trl 1.19's SFT/DPO/GRPO trainers patch the model with a fused LM head
(``trl.trainer.utils.add_fused_lm_head``) that scores tokens with a
chunked log-probability kernel instead of materializing the full
``[batch, seq, vocab]`` logits. Its backward accumulates the two
projection gradients with ``torch.addmm(..., out_dtype=torch.float32)``
from bf16 inputs (``trl/kernels/chunked_logprob.py::_addmm_fp32``).
cuBLAS implements that mixed-dtype GEMM only on CUDA devices with
compute capability 8.0 or higher; Kaggle's T4 is Turing, compute
capability 7.5. The forward pass (plain bf16 ``torch.mm``) works, so
the run loads the model, starts training, and dies on the first
backward pass with::

    RuntimeError: gemm input type at::BFloat16 and output type float is
    only supported for CUDA devices ...

(sft-training v7, Dec 11, 2026 -- 14m47s in, before any loss was logged.)

``add_fused_lm_head`` has a ``cast_lm_head_to_fp32`` parameter that runs
the projection in fp32 outside autocast; with fp32 inputs the kernel
takes its plain-fp32 branch and never calls the capability-gated op.
GRPO exposes it as a config flag, but SFTConfig and DPOConfig do not,
and the trainers call the function with defaults -- so this module wraps
the call-site binding in each trainer module (``trl.trainer.sft_trainer``
etc. bind the name at import time) and forces the flag on. The loss is
unchanged (same chunked NLL); the logits are computed slightly more
precisely, and the only cost is the fp32 tile buffers.

The wrapper is idempotent and fails fast if a future trl layout removes
the binding, so a silent no-op is impossible.
"""

from __future__ import annotations

import functools
import importlib

#: trl trainer modules that bind ``add_fused_lm_head`` at import time
#: and call it (with defaults) when a trainer is constructed.
_TRL_TRAINER_MODULES = (
    "trl.trainer.sft_trainer",
    "trl.trainer.dpo_trainer",
    "trl.trainer.grpo_trainer",
)


def force_fp32_fused_lm_head() -> None:
    """Patch trl's trainer modules so the fused LM head runs in fp32.

    Wraps each trainer module's ``add_fused_lm_head`` binding with a
    wrapper that forces ``cast_lm_head_to_fp32=True``. Call once, after
    trl is imported and before the trainer is constructed. Idempotent:
    a second call leaves the existing wrapper in place. Raises
    :class:`RuntimeError` if a trainer module no longer exposes the
    binding (a trl layout change), instead of training unpatched.
    """
    for module_name in _TRL_TRAINER_MODULES:
        module = importlib.import_module(module_name)
        original = getattr(module, "add_fused_lm_head", None)
        if original is None:
            raise RuntimeError(
                f"trl layout changed: {module_name} no longer exposes "
                "add_fused_lm_head; the fp32 fused-head patch cannot be "
                "applied. Refusing to train without it on this hardware."
            )
        if getattr(original, "_akarui_fp32_patched", False):
            continue

        @functools.wraps(original)
        def _patched(*args, _original=original, **kwargs):
            kwargs["cast_lm_head_to_fp32"] = True
            return _original(*args, **kwargs)

        _patched._akarui_fp32_patched = True
        setattr(module, "add_fused_lm_head", _patched)
