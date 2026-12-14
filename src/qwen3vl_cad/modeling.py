"""Shared Qwen3-VL processor and language-tower LoRA configuration."""

from __future__ import annotations

import json
from pathlib import Path


LANGUAGE_LORA_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

# PEFT treats a string target_modules value as a full regular expression.
# Restricting the match to language_model avoids accidentally adapting future
# visual modules with a coincidentally identical suffix.
LANGUAGE_LORA_REGEX = (
    r".*language_model.*\."
    r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
)


def load_processor(model_path: str):
    """Load the checkpoint-local Qwen processor without network fallback."""
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    return processor


def language_lora_config(rank: int, alpha: int, dropout: float = 0.0):
    """Build LoRA for language attention and MLP projections only."""
    from peft import LoraConfig

    return LoraConfig(
        r=int(rank),
        lora_alpha=int(alpha),
        lora_dropout=float(dropout),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=LANGUAGE_LORA_REGEX,
    )


def configure_full_sft_trainability(model, freeze_vision_encoder: bool = True):
    """Configure non-LoRA SFT while retaining the prior LLaVA vision policy.

    The historical CAD-Coder full SFT trained the complete language model and
    multimodal projector but kept the pretrained CLIP tower frozen. Qwen3-VL
    integrates those pieces under ``model.visual``: ``merger`` and
    ``deepstack_merger_list`` are the multimodal bridges, while the remaining
    visual parameters form the vision encoder.
    """
    model.requires_grad_(True)
    if not freeze_vision_encoder:
        return

    visual = model.model.visual
    visual.requires_grad_(False)
    bridge_names = ("merger", "deepstack_merger_list")
    found = []
    for name in bridge_names:
        module = getattr(visual, name, None)
        if module is not None:
            module.requires_grad_(True)
            found.append(name)
    if set(found) != set(bridge_names):
        raise RuntimeError(
            f"Qwen3-VL visual bridge audit failed: expected={bridge_names}, found={found}"
        )


def full_sft_parameter_report(model) -> dict[str, float | int]:
    """Audit full SFT: language and visual bridges train, vision backbone freezes."""
    total = 0
    trainable = 0
    trainable_tensors = 0
    language_trainable = 0
    bridge_trainable = 0
    forbidden_visual = []
    for name, parameter in model.named_parameters():
        count = parameter.numel()
        total += count
        if not parameter.requires_grad:
            continue
        trainable += count
        trainable_tensors += 1
        if ".language_model." in name or name.startswith("lm_head."):
            language_trainable += count
        if ".visual.merger." in name or ".visual.deepstack_merger_list." in name:
            bridge_trainable += count
        elif ".visual." in name:
            forbidden_visual.append(name)
    if language_trainable == 0:
        raise RuntimeError("full SFT audit found no trainable language parameters")
    if bridge_trainable == 0:
        raise RuntimeError("full SFT audit found no trainable multimodal bridge parameters")
    if forbidden_visual:
        raise RuntimeError(
            "vision encoder parameters unexpectedly trainable: "
            + ", ".join(forbidden_visual[:10])
        )
    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "trainable_tensors": trainable_tensors,
        "trainable_fraction": trainable / total if total else 0.0,
        "language_trainable_parameters": language_trainable,
        "visual_bridge_trainable_parameters": bridge_trainable,
    }


def verify_lora_targets_in_index(model_path: str | Path) -> dict[str, int]:
    """Audit LoRA targets in either sharded or single-file safetensors."""
    model_path = Path(model_path)
    index_path = model_path / "model.safetensors.index.json"
    single_path = model_path / "model.safetensors"
    if index_path.is_file():
        weight_names = json.loads(index_path.read_text(encoding="utf-8"))[
            "weight_map"
        ].keys()
    elif single_path.is_file():
        from safetensors import safe_open

        with safe_open(single_path, framework="pt", device="cpu") as handle:
            weight_names = list(handle.keys())
    else:
        raise FileNotFoundError(
            f"No model.safetensors or model.safetensors.index.json in {model_path}"
        )
    expected = 0
    forbidden = 0
    for key in weight_names:
        if not key.endswith(".weight"):
            continue
        suffix = key.rsplit(".", 2)[-2]
        if suffix not in LANGUAGE_LORA_MODULES:
            continue
        if ".language_model." in key:
            expected += 1
        if ".visual." in key:
            forbidden += 1
    if expected == 0 or forbidden != 0:
        raise RuntimeError(
            f"LoRA index audit failed: language_targets={expected}, "
            f"visual_suffix_matches={forbidden}"
        )
    return {"language_target_weights": expected, "visual_suffix_matches": forbidden}


def trainable_parameter_report(model) -> dict[str, float | int]:
    """Require a non-empty, language-only LoRA trainable parameter set."""
    total = 0
    trainable = 0
    trainable_tensors = 0
    forbidden = []
    non_lora = []
    for name, parameter in model.named_parameters():
        total += parameter.numel()
        if parameter.requires_grad:
            trainable += parameter.numel()
            trainable_tensors += 1
            if "lora_" not in name:
                non_lora.append(name)
            if ".visual." in name or name.startswith("visual."):
                forbidden.append(name)
    if trainable == 0:
        raise RuntimeError("LoRA audit found no trainable parameters")
    if non_lora:
        raise RuntimeError(
            "non-LoRA parameters unexpectedly trainable: " + ", ".join(non_lora[:10])
        )
    if forbidden:
        raise RuntimeError(
            "visual parameters unexpectedly trainable: " + ", ".join(forbidden[:10])
        )
    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "trainable_tensors": trainable_tensors,
        "trainable_fraction": trainable / total if total else 0.0,
    }
