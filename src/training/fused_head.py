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
"""

from __future__ import annotations

import functools
import importlib

import torch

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
    if n <= 4 or n % 200 == 0:
        print(
            f"[akarui] compute_loss #{n}: loss on {original_loss.device}, "
            f"target {target}"
            + (" (copy to trainer device)" if copied else " (already on trainer device)"),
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
