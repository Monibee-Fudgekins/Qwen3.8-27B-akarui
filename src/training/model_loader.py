"""Load the pinned Qwen/Qwen3.8-27B base model and its tokenizer.

Base model facts (verified against the Hugging Face model card and
config):

* Model: ``Qwen/Qwen3.8-27B``, pinned revision
  ``37561816e66b5b9153b1b64c10968c18c1e6f4a0``.
* Architecture: ``Qwen3_5ForConditionalGeneration`` (``model_type``
  ``qwen3_5``), a dense vision-language causal LM.
* Text: hidden 5120, 64 layers, 24 attention heads, 4 KV heads,
  intermediate 17408, vocab 248320, max positions 262144.
* Vision: hidden 1152, patch size 16.
* License: Apache 2.0.

All heavy imports (torch, transformers, peft, bitsandbytes) happen
inside the functions, so importing this module works on a machine
without the GPU stack. ``trust_remote_code`` is always False: the
stock transformers implementation is used, never remote code.
"""

from __future__ import annotations

BASE_MODEL = "Qwen/Qwen3.8-27B"
BASE_REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
EXPECTED_MODEL_TYPE = "qwen3_5"

#: Verified architecture numbers, used for memory / LoRA estimates.
ARCH = {
    "params_billion": 27,
    "text_hidden_size": 5120,
    "num_hidden_layers": 64,
    "num_attention_heads": 24,
    "num_key_value_heads": 4,
    "intermediate_size": 17408,
    "vocab_size": 248320,
    "max_position_embeddings": 262144,
    "vision_hidden_size": 1152,
    "vision_patch_size": 16,
}

#: Head dimension assumed for the LoRA parameter estimate. Qwen3-family
#: models use head_dim 128; the estimate is labelled as such and is not
#: a substitute for counting the real model's parameters.
_ASSUMED_HEAD_DIM = 128

_DEFAULT_LORA_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def _quantization_config(config: dict):
    """Build a BitsAndBytesConfig from the ``quantization`` config block."""
    import torch
    from transformers import BitsAndBytesConfig

    quant = config.get("quantization", {})
    compute_dtype_name = str(
        quant.get("bnb_4bit_compute_dtype", "bfloat16")
    ).lower()
    compute_dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }.get(compute_dtype_name)
    if compute_dtype is None:
        raise ValueError(
            f"unsupported bnb_4bit_compute_dtype: {compute_dtype_name!r}"
        )
    return BitsAndBytesConfig(
        load_in_4bit=bool(quant.get("load_in_4bit", True)),
        bnb_4bit_quant_type=str(quant.get("bnb_4bit_quant_type", "nf4")),
        bnb_4bit_use_double_quant=bool(
            quant.get("bnb_4bit_use_double_quant", True)
        ),
        bnb_4bit_compute_dtype=compute_dtype,
    )


def resolve_device_map(config: dict, device_map: str | dict = "auto"):
    """Compute the device map, putting the LM head on the Trainer's device.

    With ``device_map="auto"`` on Kaggle's T4 x2, transformers' balanced
    split puts the untied LM head on cuda:1 while the Trainer's device
    (and its loss accumulator) is cuda:0. trl's fused head then scores
    on cuda:1, the loss has to be copied back to cuda:0, and the first
    backward crosses the device split through that copy node -- which
    is where sft-training v10 stalled for 4h13m with no error and no
    loss (Dec 12, 2026). The model cannot fit on one T4 (weights
    alone are ~17.9 GB vs ~16.1 GB free per T4, before activations,
    LoRA adapter/gradients and the 8-bit optimizer states), so the fix
    is placement, not single-GPU loading: compute the same balanced
    auto map from_pretrained would use, then move just the LM head to
    cuda:0 and the (never executed in text-only training) vision tower
    to cuda:1 to make room. The loss is then computed on cuda:0, the
    copy node disappears, and the only remaining device crossing is
    the backbone split between layers 27 and 28, which v9 proved works
    in the forward and in the cuda:1 half of the backward. (The split
    is 27/28, not 32/33: lm_head stays bf16, 2.54 GB, because
    transformers' get_keys_to_not_convert skips it, so the auto map
    puts layers 0-27 on cuda:0; post-fix cuda:0 holds 10.41 GB of
    weights. The v10 notes' 0-32 split came from a probe that replaced
    every linear with Linear4bit, including lm_head.)

    The map is computed on a meta-device model with the real 4-bit
    quantizer and the box's real free memory, using the same
    transformers functions from_pretrained uses, so it tracks the auto
    split exactly. On any failure this returns ``"auto"`` (current
    behaviour) with a loud warning -- the loss wrapper in
    ``fused_head`` and the flush-markers still apply, so the run is no
    worse than v10 and the log shows the fallback.
    """
    import logging

    if device_map != "auto":
        return device_map
    logger = logging.getLogger(__name__)
    try:
        import bitsandbytes as bnb
        import torch
        from transformers import AutoConfig, AutoModelForImageTextToText
        from transformers.integrations.accelerate import _get_device_map
        from transformers.quantizers.auto import get_hf_quantizer

        from accelerate.utils.modeling import check_device_map

        base_model = config.get("base_model", BASE_MODEL)
        base_revision = config.get("base_revision", BASE_REVISION)
        model_config = AutoConfig.from_pretrained(
            base_model, revision=base_revision, trust_remote_code=False
        )
        with torch.device("meta"):
            model = AutoModelForImageTextToText.from_config(
                model_config, dtype=torch.bfloat16, trust_remote_code=False
            )
        # Match from_pretrained's quant-aware sizing: a plain Linear
        # sizes as bf16, so replace the linears with Linear4bit before
        # computing the map (the same replacement the map probe uses).
        for name, module in list(model.named_modules()):
            if isinstance(module, torch.nn.Linear):
                parent = model
                for part in name.split(".")[:-1]:
                    parent = getattr(parent, part)
                setattr(
                    parent,
                    name.split(".")[-1],
                    bnb.nn.Linear4bit(
                        module.in_features,
                        module.out_features,
                        bias=module.bias is not None,
                        device="meta",
                    ),
                )
        hf_quantizer, _, _ = get_hf_quantizer(
            model_config, _quantization_config(config), "auto", True, {}
        )
        device_map_dict = _get_device_map(model, "auto", None, hf_quantizer)
        # Placement overrides: LM head onto the Trainer's device
        # (cuda:0); vision tower onto cuda:1 (never executed in
        # text-only training, so this costs nothing and frees the
        # head's room on cuda:0).
        if "lm_head" not in device_map_dict:
            raise RuntimeError("auto device map has no 'lm_head' entry")
        device_map_dict["lm_head"] = 0
        if "model.visual" in device_map_dict:
            device_map_dict["model.visual"] = 1
        check_device_map(model, device_map_dict)
        logger.info(
            "device map resolved: lm_head on cuda:0, model.visual on "
            "cuda:1; %s",
            device_map_dict,
        )
        return device_map_dict
    except Exception as exc:  # noqa: BLE001 - fall back to "auto"
        logger.warning(
            "could not resolve custom device map (%s); falling back to "
            'device_map="auto" (the loss will be copied to the Trainer '
            "device by fused_head)",
            exc,
        )
        return "auto"


def log_device_placement(model) -> None:
    """Print where the loaded model landed (flush marker for the log).

    Shows the LM head's device from the dispatch map and from the
    weight itself (ground truth), plus the module count per device,
    so the next Kaggle log proves the placement fix took effect.
    """
    device_map = getattr(model, "hf_device_map", None)
    if not device_map:
        print("[akarui] device map: unavailable (model not device-mapped)", flush=True)
        return
    per_device: dict[str, int] = {}
    for device in device_map.values():
        per_device[str(device)] = per_device.get(str(device), 0) + 1
    print(
        f"[akarui] device map: lm_head on {device_map.get('lm_head', 'unknown')}; "
        f"modules per device: {per_device}",
        flush=True,
    )
    try:
        weight_device = model.get_output_embeddings().weight.device
        print(f"[akarui] lm_head weight device: {weight_device}", flush=True)
    except Exception:  # noqa: BLE001 - the map line above is enough
        pass


def load_base_model(config: dict, device_map: str | dict = "auto"):
    """Load Qwen/Qwen3.8-27B at the pinned revision with 4-bit NF4
    double quantization and BF16 compute.

    Verifies that the installed transformers understands ``model_type``
    ``qwen3_5`` and raises a clear error otherwise (an old transformers
    cannot load this model -- upgrade it instead of working around it).
    The tokenizer and chat template are never modified.
    """
    import torch
    from transformers import AutoConfig, AutoModelForImageTextToText

    base_model = config.get("base_model", BASE_MODEL)
    base_revision = config.get("base_revision", BASE_REVISION)
    try:
        model_config = AutoConfig.from_pretrained(
            base_model, revision=base_revision, trust_remote_code=False
        )
    except Exception as exc:
        raise RuntimeError(
            f"transformers could not load the config of {base_model} "
            f"revision {base_revision}: {exc}. This usually means the "
            "installed transformers predates qwen3_5 support -- upgrade "
            "transformers instead of patching the model."
        ) from exc
    if getattr(model_config, "model_type", None) != EXPECTED_MODEL_TYPE:
        raise RuntimeError(
            f"unexpected model_type {getattr(model_config, 'model_type', None)!r} "
            f"for {base_model}; expected {EXPECTED_MODEL_TYPE!r}. Refusing "
            "to load a model that is not the pinned Qwen3.8-27B."
        )
    resolved_map = resolve_device_map(config, device_map)
    print("[akarui] loading base model ...", flush=True)
    model = AutoModelForImageTextToText.from_pretrained(
        base_model,
        revision=base_revision,
        quantization_config=_quantization_config(config),
        device_map=resolved_map,
        torch_dtype=torch.bfloat16,
        trust_remote_code=False,
    )
    model.config.use_cache = False
    print("[akarui] base model loaded", flush=True)
    log_device_placement(model)
    return model


def load_tokenizer(config: dict):
    """Load the original Qwen tokenizer, preserving it exactly.

    The tokenizer and its chat template are returned as shipped: this
    function never modifies the tokenizer, the vocabulary, or the chat
    template. Native reasoning / thinking behaviour is therefore kept.
    """
    from transformers import AutoTokenizer

    base_model = config.get("base_model", BASE_MODEL)
    base_revision = config.get("base_revision", BASE_REVISION)
    tokenizer = AutoTokenizer.from_pretrained(
        base_model, revision=base_revision, trust_remote_code=False
    )
    return tokenizer


def get_lora_config(config: dict):
    """Build a PEFT :class:`LoraConfig` from the ``lora`` config block."""
    from peft import LoraConfig, TaskType

    lora = config.get("lora", {})
    target_modules = list(
        lora.get("target_modules", _DEFAULT_LORA_TARGET_MODULES)
    )
    return LoraConfig(
        r=int(lora.get("r", 32)),
        lora_alpha=int(lora.get("alpha", 64)),
        lora_dropout=float(lora.get("dropout", 0.05)),
        target_modules=target_modules,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )


def estimate_memory(config: dict) -> dict:
    """Estimate memory for a 4-bit QLoRA run of the pinned base model.

    Returns a dict with ``weights_gb`` (4-bit weights), an estimated
    trainable-parameter count for the configured LoRA, a rough total
    (weights + adapter + gradients + 8-bit AdamW states + activations
    with gradient checkpointing + framework overhead), and
    ``fits_single_l4_24gb`` with a ``reasoning`` string. All numbers
    are estimates, clearly labelled as such -- they are for planning,
    not a guarantee.
    """
    lora = config.get("lora", {})
    r = int(lora.get("r", 32))
    training = config.get("training", {})
    seq_len = int(training.get("max_seq_length", 4096))

    hidden = ARCH["text_hidden_size"]
    intermediate = ARCH["intermediate_size"]
    layers = ARCH["num_hidden_layers"]
    q_out = ARCH["num_attention_heads"] * _ASSUMED_HEAD_DIM
    kv_out = ARCH["num_key_value_heads"] * _ASSUMED_HEAD_DIM

    # LoRA params per layer: r * (in + out) summed over target modules.
    per_layer = r * (
        (hidden + q_out)  # q_proj
        + (hidden + kv_out)  # k_proj
        + (hidden + kv_out)  # v_proj
        + (q_out + hidden)  # o_proj
        + (hidden + intermediate)  # gate_proj
        + (hidden + intermediate)  # up_proj
        + (intermediate + hidden)  # down_proj
    )
    trainable_params = per_layer * layers

    weights_gb = ARCH["params_billion"] * 0.5  # 4-bit: 0.5 bytes/param
    adapter_gb = trainable_params * 2 / 1e9  # BF16 adapter weights
    grads_gb = trainable_params * 2 / 1e9  # BF16 gradients
    optimizer_gb = trainable_params * 2 / 1e9  # 8-bit AdamW: 2 x 1 byte/param
    # Activations with gradient checkpointing scale ~linearly with seq len;
    # ~1.5 GB at 4k tokens for this shape, plus ~1.5 GB CUDA/framework.
    activations_gb = round(1.5 * seq_len / 4096, 2)
    overhead_gb = 1.5
    total_gb = round(
        weights_gb + adapter_gb + grads_gb + optimizer_gb + activations_gb + overhead_gb,
        2,
    )
    fits = total_gb < 24.0
    reasoning = (
        f"4-bit weights ~{weights_gb:.1f} GB + LoRA adapter/grads/8-bit AdamW "
        f"~{adapter_gb + grads_gb + optimizer_gb:.2f} GB (trainable params "
        f"~{trainable_params / 1e6:.0f}M, estimate assuming head_dim "
        f"{_ASSUMED_HEAD_DIM}) + activations ~{activations_gb:.2f} GB at "
        f"seq {seq_len} with gradient checkpointing + ~{overhead_gb:.1f} GB "
        f"framework overhead = ~{total_gb:.1f} GB estimated total vs 24 GB "
        f"on one L4. This is a planning estimate, not a measured value; "
        "confirm with a real run before full training."
    )
    return {
        "weights_gb": round(weights_gb, 2),
        "trainable_params_estimate": trainable_params,
        "adapter_gb": round(adapter_gb, 2),
        "gradients_gb": round(grads_gb, 2),
        "optimizer_gb": round(optimizer_gb, 2),
        "activations_gb": activations_gb,
        "estimated_total_gb": total_gb,
        "fits_single_l4_24gb": fits,
        "reasoning": reasoning,
    }
