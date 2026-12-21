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

The fused head's Triton kernels are also forced off (see
``force_fp32_fused_lm_head``): they launch on the Trainer's current CUDA
device while the head's tensors live on the LM head's device, and on
Kaggle's T4 x2 ``device_map="auto"`` can put the head on the second GPU,
so the launch dies with ``ValueError: Pointer argument cannot be accessed
from Triton (cpu tensor?)`` (sft-training v8, Dec 11, 2026). trl's own
pure-torch tiles compute the same chunked NLL without launching Triton.
The loss the fused head returns also lands on the wrong device (see
``force_loss_onto_trainer_device``): the head scores on cuda:1 under
``device_map="auto"`` while the Trainer's loss accumulator is on cuda:0,
so the first step dies with ``ValueError: Calculated loss must be on the
original device`` (sft-training v9, Dec 12, 2026). Moving just the
returned scalar onto the Trainer's device fixes it; the copy carries the
gradient back, so training is unchanged.

That copy node is where sft-training v10 stalled (Dec 12, 2026): after
the v9 fix the kernel ran 4h13m on Kaggle's T4 x2 with no error, no
loss and no new log line since ~794s (model loading). The first backward
is the first time gradients flow across the cuda:0/cuda:1 split through
that copy node -- the forward, the cuda:1 half of the backward, and the
backbone crossing were all proven working by v9, and the optimizer step
was never reached. The placement fix in ``model_loader.resolve_device_map``
removes the copy node entirely (LM head onto cuda:0, vision tower onto
cuda:1), so the loss is computed on the Trainer's device. The loss
wrapper below stays as a safety net, and it now carries flush-markers
(see ``_mark_loss_call``) that pinpoint any remaining hang to a single
phase: no ``compute_loss #1`` line means the hang is before the first
forward; a ``compute_loss #1`` line with no "backward: grad reached"
line means the hang is in the first backward; calls 1-4 with no call 5
means the hang is in the first optimizer step (call 5 is the first
micro-batch of optimizer step 2, so it proves step 1 completed).

The placement fix proved itself and then hit the next wall: sft-training
v11 (Dec 12, 2026) failed after 20m12s on a CUDA out-of-memory in the
backward, in ``trl/kernels/chunked_logprob.py::_backward_tile`` -- 0/600
steps, no loss, ``compute_loss #4`` never appeared. The markers prove the
placement fix worked (lm_head on cuda:0, ``compute_loss #1/#2/#3``, the
backward started, no copy node), so the V10 hang is gone; the backward
itself now runs out of memory on cuda:0. The mechanism, measured in the
venv (see ``probe_transient.py``): the torch-path ``_backward_tile``
allocates ~7-9 fp32 ``[n, chunk_size]`` tiles per vocabulary chunk plus
a dequantized ``[chunk_size, 5120]`` weight chunk -- ~910 KB per token
at the default chunk size 32768, i.e. a ~4.5 GB transient at seq 4096.
cuda:0 holds ~10.58 GB of weights after the placement fix (lm_head
stays bf16, 2.54 GB -- transformers' ``get_keys_to_not_convert`` skips
it, so the auto split is layers 0-27 on cuda:0, not 0-32), leaving
~3.2 GB free once boundaries, the LoRA adapter/grads and the framework
are counted. The fix is to shrink the tile, not the model: setting
``trl.trainer.utils._CHUNKED_LOGPROB_CHUNK_SIZE`` to 8192 quarters the
transient (~1.2 GB at seq 4096) with bit-identical log-probs and grads
(verified in the venv). Same math, same loss, same placement -- the loss
is still computed on cuda:0, so no copy node returns.

The chunk-size fix proved itself and then hit the next wall:
sft-training v12 (Dec 12, 2026) ran on Kaggle's T4 x2, printed the
chunk-size, placement and compute_loss #1-#4 markers, fired the
"grad reached moved loss" hook once -- and then sat silent for ~49
minutes with 0/600 steps, no loss, no OOM, no error, before being
killed. Per the ladder above, calls 1-4 with no call 5 means the hang
is inside the first optimizer step: all four micro-batch forwards
completed and the backward started, but step 1 never finished. The
mechanism, read from the real trl 1.19.0 / transformers 5.24.1 /
accelerate 1.16.0 / bitsandbytes 0.50.2 code in the venv (see
``notes.md``): the model is Qwen3_5, whose 48 of 64 layers are
GatedDeltaNet (linear attention). transformers 5.24.1 has no
flash-linear-attention installed, so its ``chunk_gated_delta_rule``
falls back to the pure-torch reference implementation -- a Python
scan over chunks with fp32 ``solve_triangular`` calls -- which the
library itself warns is "much slower" than the fused kernel. Measured
on CPU at the real shapes: ~2.5s forward, ~8.6s forward+backward per
layer, i.e. ~410s per micro-batch for the GDN core alone, ~530s with
gradient-checkpoint recompute, ~35 minutes for the four micro-batches
of step 1 -- and the T4's fp32 path is no faster per op than the CPU
for these launch-bound small ops, so the run was killed at 68 minutes
before step 1 completed. Whether it was extreme slowness or a true
deadlock cannot be distinguished from outside; the finer markers
below discriminate on the next run. The fix is to install
flash-linear-attention (``flash-linear-attention==0.6.1`` in both
requirements files) so the decorator resolves to fla's fused Triton
kernels, and to fail fast if fla is not importable -- the reference
path is known to stall step 1, so training without fla is a wasted
run. No optimizer or gradient-checkpointing change: the 8-bit AdamW
step's per-parameter ``sync_gpu`` waits on queued work, it does not
create it, and ``clip_grad_norm_`` is verified multi-device-safe.

The fla fix proved itself and then hit the next wall: sft-training
v13 (Dec 12, 2026) failed after 24m13s with ``OutOfResources shared
memory Required 73728 Hardware limit 65536 in fla backward Triton
kernel`` -- 0 steps, no loss. The markers prove fla installed and
resolved ("fla chunk_gated_delta_rule active: flash-linear-attention
0.6.1", compute_loss #1 tokens=(1,1221), backward MB#1 start) and the
forward passed; the first backward could not launch. The mechanism,
measured by compiling the real fla 0.6.1 kernels for sm75 headlessly
(see ``probe_smem.py``): the backward kernel
``chunk_gated_delta_rule_bwd_kernel_wy_dqkg`` needs 73728 bytes of
shared memory at chunk_size 64 with BK=16 -- exactly the error number
-- and 81920 with BK=32, for every autotune config (warps/stages do
not matter), while the T4 allows 65536. The other backward kernels
fit: ``chunk_bwd_kernel_dv_local`` 24576, the dhu kernel 24576. The
72 KB is the [BT, BT] fp32 tiles (b_A, b_dA, b_ds, b_g_diff) plus the
dot-operand staging, and it scales as BT squared: at chunk_size 32
the dqkg kernel needs 20480 bytes (BK=16) / 24576 (BK=32), dv_local
8192, dhu 10240-12288 (see ``probe_smem_bt32.py``). No autotune knob
can fix it -- fla's ``check_shared_mem`` already picks the smallest
BK/BV lists on sm75 ([16, 32]) and every config still exceeds the
limit; the autotuner cannot prune its way out because all configs
fail. The fix is to force chunk_size 32 (a supported fla value: 16,
32, 64; same GDN math, different tiling; no training-dynamics change)
-- see ``force_gdn_chunk_size_32`` below. A different fla version was
not used: 0.6.1 is current and the [BT, BT] structure is the
algorithm's, not a version quirk; the HF ``kernels`` package was not
used either (it needs an opt-in the model code does not make, and its
sm75 fit is unverified). The pure-torch reference stays unviable
(~35 min per optimizer step).
"""

from __future__ import annotations

import functools
import importlib
import inspect
import sys

import torch
from transformers import TrainerCallback

#: Vocabulary width of one chunked-logprob tile. trl's default is 32768;
#: the torch-path backward allocates ~7-9 fp32 [n, chunk] tiles per
#: vocab chunk plus a dequantized [chunk, 5120] weight chunk, which is
#: ~910 KB per scored token at 32768 -- a ~4.5 GB transient at seq 4096
#: that OOMs cuda:0 (sft-training v11, Dec 12, 2026). 8192 quarters it
#: (~1.2 GB at seq 4096) with bit-identical log-probs and grads
#: (probe_chunk_size.py). Only the tile width changes; the loss, the
#: placement and the training dynamics are unchanged.
_CHUNKED_LOGPROB_CHUNK_SIZE = 8192

#: trl trainer modules that bind ``add_fused_lm_head`` at import time
#: and call it (with defaults) when a trainer is constructed.
_TRL_TRAINER_MODULES = (
    "trl.trainer.sft_trainer",
    "trl.trainer.dpo_trainer",
    "trl.trainer.grpo_trainer",
)


def force_fp32_fused_lm_head() -> None:
    """Patch trl's fused LM head so it trains on the Kaggle T4.

    Wraps each trainer module's ``add_fused_lm_head`` binding with a
    wrapper that forces ``cast_lm_head_to_fp32=True``, and forces trl's
    chunked log-probability kernel onto its pure-torch tiles (no Triton
    launch). Call once, after trl is imported and before the trainer is
    constructed. Idempotent: a second call leaves the existing wrapper
    in place and re-sets the same flag. Raises :class:`RuntimeError` if
    a trainer module no longer exposes the binding, or if trl no longer
    exposes the Triton switch (a trl layout change), instead of
    training unpatched.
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

    # Triton's chunked-logprob kernels launch on the Trainer's current
    # CUDA device, but the fused head's tensors live on the LM head's
    # device (``_fused_forward`` moves hidden states and labels there);
    # with ``device_map="auto"`` on Kaggle's T4 x2 the head can sit on
    # the second GPU, and the launch then dies with ``ValueError:
    # Pointer argument cannot be accessed from Triton (cpu tensor?)``
    # (sft-training v8, Dec 11, 2026). Force trl's own pure-torch tiles
    # instead -- same chunked NLL math, no Triton launch, so the path is
    # immune to which GPU holds the head. The fp32 cast above stays: the
    # torch tiles' backward still uses ``_addmm_fp32``, which needs fp32
    # inputs on this hardware.
    import trl.kernels.chunked_logprob as _chunked_logprob

    if not hasattr(_chunked_logprob, "_TRITON_AVAILABLE"):
        raise RuntimeError(
            "trl layout changed: trl.kernels.chunked_logprob no longer "
            "exposes _TRITON_AVAILABLE; the torch-fallback patch cannot "
            "be applied. Refusing to train without it on this hardware."
        )
    _chunked_logprob._TRITON_AVAILABLE = False
    # trl's chunked log-probability kernel projects the vocabulary in
    # tiles of _CHUNKED_LOGPROB_CHUNK_SIZE columns (default 32768).
    # Its torch-path backward allocates ~7-9 fp32 [n, chunk] tiles per
    # vocab chunk plus a dequantized [chunk, 5120] weight chunk --
    # measured ~910 KB per scored token at 32768, i.e. a ~4.5 GB
    # transient at seq 4096 that OOMs cuda:0, where only ~3.2 GB is
    # free (sft-training v11, Dec 12, 2026). Shrink the tile to 8192:
    # the transient quarters (~1.2 GB at seq 4096) with bit-identical
    # log-probs and grads. _fused_forward reads this constant from
    # trl.trainer.utils at call time, so setting the module attribute
    # before trainer construction is enough; fail fast if a future
    # trl drops it, instead of training unpatched.
    import trl.trainer.utils as _trl_utils

    if not hasattr(_trl_utils, "_CHUNKED_LOGPROB_CHUNK_SIZE"):
        raise RuntimeError(
            "trl layout changed: trl.trainer.utils no longer exposes "
            "_CHUNKED_LOGPROB_CHUNK_SIZE; the chunk-size patch cannot "
            "be applied. Refusing to train without it on this hardware."
        )
    _old_chunk_size = _trl_utils._CHUNKED_LOGPROB_CHUNK_SIZE
    _trl_utils._CHUNKED_LOGPROB_CHUNK_SIZE = _CHUNKED_LOGPROB_CHUNK_SIZE
    print(
        f"[akarui] chunked logprob chunk_size: {_old_chunk_size} -> "
        f"{_CHUNKED_LOGPROB_CHUNK_SIZE}",
        flush=True,
    )


def require_flash_linear_attention() -> None:
    """Fail fast unless flash-linear-attention is installed and resolvable.

    Qwen3_5's 48 GatedDeltaNet layers are computed by transformers'
    ``torch_chunk_gated_delta_rule``, decorated with
    ``use_kernel_func_from_hub_with_fallback("chunk_gated_delta_rule",
    "fla")``. The decorator resolves, in order: the HF Hub ``kernels``
    package (only with ``use_kernels=True`` -- the model code does not
    opt in, so this stays inactive), the ``fla`` package, and finally
    the pure-torch reference implementation with a "much slower"
    warning. Without fla the reference runs: measured ~8.6s
    forward+backward per layer at the real shapes on CPU, ~35 minutes
    for the four micro-batches of optimizer step 1 -- and sft-training
    v12 (Dec 12, 2026) was killed at 68 minutes with 0 steps, all four
    micro-batch forwards done and the backward started. Training
    without fla is a wasted run, so refuse to start.

    Call after ``force_fp32_fused_lm_head()`` and before the model is
    loaded: the decorator resolves the kernel at modeling-module
    import time, which happens during model load, so importing fla here
    guarantees the resolution finds it (verified in the venv: with fla
    importable the decorated function binds fla's
    ``chunk_gated_delta_rule``; without it, the reference). Raises
    :class:`RuntimeError` if fla is not importable or does not expose
    the kernel.
    """
    try:
        import fla
        from fla.ops.gated_delta_rule.chunk import (
            chunk_gated_delta_rule as _fla_gdn,
        )
    except Exception as exc:
        raise RuntimeError(
            "flash-linear-attention is required to train Qwen3_5 on "
            "this hardware: without it transformers falls back to the "
            "pure-torch GatedDeltaNet reference, which stalled "
            "sft-training v12 inside the first optimizer step. "
            "Install flash-linear-attention==0.6.1 (it is pinned in "
            "requirements-kaggle.txt, which the notebook installs)."
        ) from exc
    if not _fla_gdn.__module__.startswith("fla."):
        raise RuntimeError(
            "flash-linear-attention resolved to an unexpected module "
            f"({_fla_gdn.__module__}); refusing to train on a kernel "
            "that is not fla's fused implementation."
        )
    print(
        "[akarui] fla chunk_gated_delta_rule active: "
        f"flash-linear-attention {getattr(fla, '__version__', 'unknown')}",
        flush=True,
    )


def force_gdn_chunk_size_32() -> None:
    """Force fla's GatedDeltaNet chunk_size to 32 so its backward fits a T4.

    fla 0.6.1's backward kernel ``chunk_gated_delta_rule_bwd_kernel_wy_dqkg``
    needs 73728 bytes of shared memory per block at the default chunk_size
    64 (measured by compiling the real kernel for sm75; every autotune
    config exceeds the T4's 65536-byte limit), so sft-training v13 died
    on the first backward with ``OutOfResources`` before any loss was
    logged. The requirement scales as chunk_size squared (the [BT, BT]
    fp32 tiles); at chunk_size 32 the same kernel needs 20480 bytes
    (BK=16) -- comfortably under the limit -- and the other backward
    kernels need 8192-12288 bytes (see ``probe_smem_bt32.py``).
    chunk_size 32 is a supported fla value (16, 32, 64); the GDN math
    is exact for any of them, so only the tiling changes and training
    dynamics are unchanged. The forward kernels ran at chunk_size 64,
    so they also fit at 32 (all their tiles shrink with BT).

    The model code never passes chunk_size, so fla's default 64 applies,
    and the value cannot be passed through transformers' decorated
    function: its decorator filters kwargs to the implementation's
    signature parameters, and fla takes chunk_size only via ``**kwargs``.
    The injection point is therefore fla's function itself, wrapped
    before the modeling module is first imported -- transformers'
    decorator resolves the kernel at decoration time (modeling-module
    import, during model load), so this must run before
    ``load_base_model`` (it does: the call sites sit next to
    ``require_flash_linear_attention``). If the modeling module is
    already imported, the decorator has already bound the original
    function, so the module attribute is patched instead (the wrapper
    then calls fla directly, bypassing the decorator's HF-kernels /
    torch-export / packed-sequence guards, none of which apply in
    training: no ``use_kernels`` opt-in, no export, ``cu_seqlens`` is
    None).

    Idempotent; fails fast with :class:`RuntimeError` if fla is not
    importable or the patch cannot be installed. The recurrent
    (seq_len == 1) path is generation-only and has no chunk_size, so
    it is left alone.
    """
    if getattr(force_gdn_chunk_size_32, "_akarui_installed", False):
        return
    try:
        import fla.ops.gated_delta_rule as _gdn_mod
        from fla.ops.gated_delta_rule.chunk import (
            chunk_gated_delta_rule as _fla_gdn,
        )
    except Exception as exc:
        raise RuntimeError(
            "flash-linear-attention is required to train Qwen3_5 on "
            "this hardware (see require_flash_linear_attention); the "
            "chunk_size-32 patch cannot be installed without it."
        ) from exc
    if not _fla_gdn.__module__.startswith("fla."):
        raise RuntimeError(
            "flash-linear-attention resolved to an unexpected module "
            f"({_fla_gdn.__module__}); refusing to patch a kernel "
            "that is not fla's fused implementation."
        )
    _applicable = tuple(inspect.signature(_fla_gdn).parameters)

    @functools.wraps(_fla_gdn)
    def _chunk_size_32(*args, **kwargs):
        # Mirror the decorator's kwargs filter, then force chunk_size.
        kwargs = {k: v for k, v in kwargs.items() if k in _applicable}
        kwargs["chunk_size"] = 32
        return _fla_gdn(*args, **kwargs)

    _chunk_size_32._akarui_chunk_size_32 = True
    modeling_mod_name = "transformers.models.qwen3_5.modeling_qwen3_5"
    if modeling_mod_name in sys.modules:
        # Decorator already resolved the original function at import
        # time; patch the module attribute the attention code calls.
        modeling_mod = sys.modules[modeling_mod_name]
        if getattr(
            modeling_mod.torch_chunk_gated_delta_rule,
            "_akarui_chunk_size_32",
            False,
        ):
            force_gdn_chunk_size_32._akarui_installed = True
            return
        modeling_mod.torch_chunk_gated_delta_rule = _chunk_size_32
    else:
        # Patch fla's function so the decorator resolves the wrapper
        # when the modeling module is first imported (during model
        # load). Patch both the package attribute the decorator reads
        # and the defining submodule, so either resolution path sees it.
        if getattr(
            _gdn_mod.chunk_gated_delta_rule, "_akarui_chunk_size_32", False
        ):
            force_gdn_chunk_size_32._akarui_installed = True
            return
        _gdn_mod.chunk_gated_delta_rule = _chunk_size_32
        try:
            import fla.ops.gated_delta_rule.chunk as _gdn_chunk_mod

            _gdn_chunk_mod.chunk_gated_delta_rule = _chunk_size_32
        except Exception:
            pass
    force_gdn_chunk_size_32._akarui_installed = True
    print(
        "[akarui] GDN chunk_size forced to 32 "
        "(fla dqkg backward smem 73728 -> 20480 bytes; T4 limit 65536)",
        flush=True,
    )


#: trl trainer classes whose ``compute_loss`` returns the fused-head loss
#: on the LM head's device.
_TRL_TRAINER_CLASSES = (
    ("trl.trainer.sft_trainer", "SFTTrainer"),
    ("trl.trainer.dpo_trainer", "DPOTrainer"),
    ("trl.trainer.grpo_trainer", "GRPOTrainer"),
)



#: Diagnostic state for the loss wrapper's flush-markers (see
#: ``_mark_loss_call``). ``calls`` counts compute_loss invocations;
#: ``hooks_armed`` is set once the one-shot backward hooks are attached.
_LOSS_MARKER = {"calls": 0, "hooks_armed": False}


def _mark_loss_call(original_loss, moved_loss, target, inputs=None) -> None:
    """Flush-markers that locate a first-step hang from the log.

    Called by the loss wrapper on every compute_loss return. Prints
    the first four calls (the first optimizer step's micro-batches)
    and then a heartbeat every 200 calls, so the log shows exactly
    where a hang sits: no call 1 = before the first forward; calls
    1-4 but no call 5 = inside the first optimizer step. On the first
    training call it also arms two one-shot backward hooks: one fires
    when the backward reaches the moved loss (backward started), the
    other -- only when a cross-device copy actually happened -- fires
    when the copy backward delivers the grad to the original loss. If
    the first fires but the second never does, the backward is stuck
    in the copy node. Markers never break training: hook arming is
    guarded and any failure is printed as a warning.
    """
    _LOSS_MARKER["calls"] += 1
    n = _LOSS_MARKER["calls"]
    copied = original_loss.device != target
    if n <= _VERBOSE_CALLS or n % 200 == 0:
        tokens = ""
        try:
            if isinstance(inputs, dict) and inputs.get("input_ids") is not None:
                tokens = f", tokens={tuple(inputs['input_ids'].shape)}"
        except Exception:  # noqa: BLE001 - markers must never break training
            tokens = ""
        print(
            f"[akarui] compute_loss #{n}: loss on {original_loss.device}, "
            f"target {target}"
            + (" (copy to trainer device)" if copied else " (already on trainer device)")
            + tokens,
            flush=True,
        )
    if n == 1:
        # First call only: settle the two numbers the v11 OOM turned
        # on -- the real tokens scored per micro-batch and the real
        # memory on the head's device -- so the next diagnosis reads
        # them off the log instead of re-deriving them. (The v11 OOM
        # is fully explained at seq 4096 and only partially at the
        # row lengths the collator should produce, so the true N is
        # worth printing rather than assuming.)
        try:
            detail = []
            if inputs is not None:
                ids = inputs.get("input_ids") if isinstance(inputs, dict) else None
                if ids is not None:
                    detail.append(f"tokens={tuple(ids.shape)}")
            try:
                import trl.trainer.utils as _trl_utils

                detail.append(f"chunk_size={_trl_utils._CHUNKED_LOGPROB_CHUNK_SIZE}")
            except Exception:  # noqa: BLE001 - the memory line is enough
                pass
            if torch.cuda.is_available():
                dev = target if isinstance(target, torch.device) else torch.device(target)
                alloc = torch.cuda.memory_allocated(dev) / 1e9
                reserved = torch.cuda.memory_reserved(dev) / 1e9
                total = torch.cuda.get_device_properties(dev).total_memory / 1e9
                detail.append(
                    f"cuda alloc={alloc:.2f} GB reserved={reserved:.2f} GB total={total:.2f} GB"
                )
            if detail:
                print("[akarui] compute_loss #1: " + ", ".join(detail), flush=True)
        except Exception as exc:  # noqa: BLE001 - markers must never break training
            print(f"[akarui] warning: could not print first-call details: {exc}", flush=True)
    if not _LOSS_MARKER["hooks_armed"] and original_loss.grad_fn is not None:
        _LOSS_MARKER["hooks_armed"] = True
        try:
            def _on_moved_grad(grad):
                print("[akarui] backward: grad reached moved loss (backward started)", flush=True)
                return grad

            moved_loss.register_hook(_on_moved_grad)
            if copied:
                def _on_original_grad(grad):
                    print("[akarui] backward: grad arrived on original loss -- copy node OK", flush=True)
                    return grad

                original_loss.register_hook(_on_original_grad)
        except Exception as exc:  # noqa: BLE001 - markers must never break training
            print(f"[akarui] warning: could not arm backward hooks: {exc}", flush=True)


def force_loss_onto_trainer_device() -> None:
    """Patch trl trainers so the loss they return sits on the Trainer's device.

    With ``device_map="auto"`` on Kaggle's T4 x2 the model spills its tail
    to the second GPU: the untied LM head lands on cuda:1 while the
    Trainer's device (and its ``_tr_loss`` accumulator) is cuda:0.
    trl's ``_fused_forward`` moves the hidden states and labels to the
    head's device, so ``compute_loss`` returns a loss on cuda:1 and
    transformers' inner loop raises::

        ValueError: Calculated loss must be on the original device: cuda:0
        but device in use is cuda:1

    (sft-training v9, Dec 12, 2026 -- first epoch, before any loss was
    logged.) The loss is a scalar, so this wrapper moves just the
    returned scalar onto ``self.args.device`` -- the copy carries the
    gradient back through the chunked kernel on cuda:1, so training is
    unchanged. Call once, after trl is imported and before the trainer
    is constructed. Idempotent: a second call leaves the existing
    wrapper in place. Raises :class:`RuntimeError` if a trainer class
    no longer exposes ``compute_loss`` (a trl layout change), instead
    of training unpatched.
    """
    for module_name, class_name in _TRL_TRAINER_CLASSES:
        module = importlib.import_module(module_name)
        cls = getattr(module, class_name, None)
        if cls is None:
            raise RuntimeError(
                f"trl layout changed: {module_name} no longer exposes "
                f"{class_name}; the loss-device patch cannot be applied. "
                "Refusing to train without it on this hardware."
            )
        original = cls.compute_loss
        if getattr(original, "_akarui_loss_device_patched", False):
            continue

        @functools.wraps(original)
        def _patched(self, model, inputs, return_outputs=False, num_items_in_batch=None, _original=original):
            result = _original(
                self, model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )
            target = self.args.device
            if return_outputs:
                loss, outputs = result
                if isinstance(loss, torch.Tensor):
                    moved_loss = loss.to(target)
                    _mark_loss_call(loss, moved_loss, target, inputs)
                    return moved_loss, outputs
                return result
            if isinstance(result, torch.Tensor):
                moved_loss = result.to(target)
                _mark_loss_call(result, moved_loss, target, inputs)
                return moved_loss
            return result

        _patched._akarui_loss_device_patched = True
        cls.compute_loss = _patched


#: Verbose horizon for the flush-markers. The first 10 optimizer steps
#: (40 micro-batches at grad-accum 4) print every compute_loss /
#: backward / substep line, and the StepMarkerCallback brackets every
#: optimizer step through step 15; after that only a heartbeat every
#: 100 steps (callback) or every 200 calls (loss/backward/substep).
#: V14 (Dec 12-13, 2026) stalled silently in steps 3-10 with no loss
#: and no marker, because the old horizon (first 4 calls / step 1
#: only) went dark after step 2 -- the only expected output before
#: step 100 was the step-10 loss, so a stall anywhere in steps 3-10
#: was indistinguishable from slow steps. The wider horizon makes the
#: next run's progress visible through the first loss print, and the
#: per-call token counts test whether long rows are slowing steps.
_VERBOSE_CALLS = 40
_VERBOSE_STEPS = 15

#: Diagnostic state for the backward wrapper's flush-markers (see
#: ``arm_training_step_markers``). ``calls`` counts
#: ``Accelerator.backward`` invocations (one per micro-batch);
#: ``armed`` is set once the class-level patch is installed.
_BACKWARD_MARKER = {"calls": 0, "armed": False}


def arm_training_step_markers() -> None:
    """Patch Accelerator.backward so the log brackets each micro-batch backward.

    The v10/v11 ladder only narrows a hang to "inside optimizer step
    1" (compute_loss calls 1-4 with no call 5). The next run needs the
    phase inside step 1, so this wraps
    ``accelerate.Accelerator.backward`` at class level (the same
    patching pattern as the other fixes in this module) and prints a
    start line before the original runs and a done line after it
    returns -- "done" means the CPU has launched all of that
    micro-batch's backward work; the GPU work itself is asynchronous
    and may still be running. Together with the loss wrapper's
    compute_loss markers and the callback below, the log then shows
    exactly where a hang sits: no "backward MB#1 start" means the hang
    is in the forward; a start with no done means the CPU is stuck
    launching that micro-batch's backward; all four done with no
    "pre-optimizer step" means the hang is in the clip; a
    pre-optimizer line with no "optimizer step done" means the hang is
    in the optimizer step itself.

    Call once, after trl is imported and before the trainer is
    constructed. Idempotent: a second call leaves the existing wrapper
    in place. The wrapper adds no device syncs and no ``.item()``
    calls -- the markers never slow the training path. Prints the
    first four backward calls (the first optimizer step's
    micro-batches) and then a heartbeat every 200 calls.
    """
    if _BACKWARD_MARKER["armed"]:
        return
    _BACKWARD_MARKER["armed"] = True
    import accelerate

    original = accelerate.Accelerator.backward
    if getattr(original, "_akarui_backward_marked", False):
        return

    @functools.wraps(original)
    def _marked(self, loss, **kwargs):
        _BACKWARD_MARKER["calls"] += 1
        n = _BACKWARD_MARKER["calls"]
        if n <= _VERBOSE_CALLS or n % 200 == 0:
            print(f"[akarui] backward MB#{n} start", flush=True)
        try:
            result = original(self, loss, **kwargs)
        except Exception:
            if n <= _VERBOSE_CALLS or n % 200 == 0:
                print(f"[akarui] backward MB#{n} raised", flush=True)
            raise
        if n <= _VERBOSE_CALLS or n % 200 == 0:
            print(f"[akarui] backward MB#{n} done (CPU launch complete)", flush=True)
        return result

    _marked._akarui_backward_marked = True
    accelerate.Accelerator.backward = _marked


class StepMarkerCallback(TrainerCallback):
    """Flush-markers that bracket the optimizer step from the log.

    Added to the trainer's ``callbacks`` list alongside the runtime
    guard callback. transformers' inner loop calls ``on_substep_end``
    after each micro-batch's backward, then -- on the last micro-batch
    of an optimizer step -- ``on_pre_optimizer_step`` (after the grad
    clip), ``on_optimizer_step`` (after ``optimizer.step()``) and
    ``on_step_end`` (after ``global_step`` is incremented). Printing
    on each of those events for the first fifteen optimizer steps
    brackets the clip and the optimizer step itself without patching
    either: a "substep #N end" line with no "pre-optimizer step" line
    means the hang is in the clip; a pre-optimizer line with no
    "optimizer step done" line means the hang is in ``optimizer.step()``;
    an "optimizer step done" line with no "optimizer step N complete"
    line means the hang is in the scheduler/zero-grad bookkeeping.
    After step 15 the callback prints only a heartbeat on every 100th
    step, so it never clutters the log. The prints are plain
    ``print(..., flush=True)`` with no device syncs and no ``.item()``
    calls, so the markers never slow or stall the training path.

    The horizon is fifteen steps (not one) because sft-training v14
    (Dec 12-13, 2026) stalled silently in steps 3-10: the old
    step-1-only horizon went dark after step 2 and the only expected
    output before step 100 was the step-10 loss, so the stall was
    indistinguishable from slow steps for 3h23m. With this horizon the
    log shows every optimizer step completing through the first loss
    print, and a stall's step number is read straight off the log.
    """

    def __init__(self) -> None:
        self._substeps = 0
        # The optimizer step about to run. Tracked explicitly because
        # transformers calls on_pre_optimizer_step / on_optimizer_step
        # with global_step still at its PRE-increment value (the count
        # of completed steps) but on_step_end AFTER the increment, so a
        # gate on global_step cannot mean the same step in all three
        # events. (V14, Dec 12-13, 2026: the old _first_step gate,
        # global_step <= 1, printed step 2's pre-optimizer and
        # optimizer-step lines but NOT its on_step_end line -- the
        # missing "optimizer step 2 complete" line was the gate, not
        # a stall. The next-step counter below makes all four events
        # print for the same steps.)
        self._next_step = 1

    def _verbose_step(self, step_number: int) -> bool:
        try:
            return step_number <= _VERBOSE_STEPS
        except Exception:  # noqa: BLE001 - markers must never break training
            return True

    def on_substep_end(self, args, state, control, **kwargs):
        self._substeps += 1
        n = self._substeps
        if n <= _VERBOSE_CALLS or n % 200 == 0:
            print(
                f"[akarui] substep #{n} end (micro-batch backward launched)",
                flush=True,
            )

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if self._verbose_step(self._next_step) or state.global_step % 100 == 0:
            print(
                "[akarui] pre-optimizer step (clip done, optimizer about to step)",
                flush=True,
            )

    def on_optimizer_step(self, args, state, control, **kwargs):
        if self._verbose_step(self._next_step) or state.global_step % 100 == 0:
            print("[akarui] optimizer step done", flush=True)

    def on_step_end(self, args, state, control, **kwargs):
        # global_step is POST-increment here, so it IS the number of
        # the step that just completed.
        completed = state.global_step
        if self._verbose_step(completed) or completed % 100 == 0:
            print(
                f"[akarui] optimizer step {completed} complete",
                flush=True,
            )
        self._next_step = completed + 1
