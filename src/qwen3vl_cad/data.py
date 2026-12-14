"""CAD-Coder dataset conversion and multimodal SFT collation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


DEFAULT_DATASET = Path("data/merged_train.json")
DEFAULT_IMAGE_ROOT = Path("data/merged_root")


def _conversation_value(row: dict[str, Any], role: str) -> str:
    """Extract one original LLaVA-format conversation turn."""
    matches = [
        str(item.get("value", ""))
        for item in row.get("conversations", [])
        if item.get("from") == role
    ]
    if len(matches) != 1:
        raise ValueError(
            f"sample {row.get('id')!r} must have exactly one {role!r} turn"
        )
    return matches[0]


def strip_llava_image_token(text: str) -> str:
    """Remove only the source schema's leading LLaVA image placeholder."""
    value = text.strip()
    if value.startswith("<image>"):
        value = value[len("<image>") :].lstrip()
    return value


def load_source_rows(path: str | Path) -> list[dict[str, Any]]:
    """Load and minimally validate the immutable cleaned training JSON."""
    source = Path(path)
    rows = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise TypeError(f"expected a JSON array in {source}")
    seen: set[str] = set()
    for index, row in enumerate(rows):
        sample_id = str(row.get("id", index))
        if sample_id in seen:
            raise ValueError(f"duplicate sample id {sample_id!r}")
        seen.add(sample_id)
        if not row.get("image"):
            raise ValueError(f"sample {sample_id!r} has no image")
        _conversation_value(row, "human")
        _conversation_value(row, "gpt")
    return rows


def _absolute_image_path(row: dict[str, Any], image_root: str | Path) -> str:
    """Resolve a dataset image without mutating its stored relative path."""
    path = Path(str(row["image"]))
    if not path.is_absolute():
        path = Path(image_root) / path
    if not path.is_file():
        raise FileNotFoundError(path)
    return str(path)


def build_sft_dataset(
    dataset_path: str | Path = DEFAULT_DATASET,
    image_root: str | Path = DEFAULT_IMAGE_ROOT,
):
    """Create a lazy-image Hugging Face dataset for assistant-only SFT."""
    from datasets import Dataset, Image

    rows = load_source_rows(dataset_path)
    payload = {
        "sample_id": [str(row["id"]) for row in rows],
        "image": [_absolute_image_path(row, image_root) for row in rows],
        "prompt_text": [
            strip_llava_image_token(_conversation_value(row, "human"))
            for row in rows
        ],
        "completion": [_conversation_value(row, "gpt") for row in rows],
    }
    return Dataset.from_dict(payload).cast_column("image", Image(decode=True))


def _as_rgb(image):
    """Normalize a decoded datasets.Image value to a detached RGB image."""
    if hasattr(image, "convert"):
        return image.convert("RGB")
    if isinstance(image, dict) and image.get("path"):
        from PIL import Image

        with Image.open(image["path"]) as handle:
            return handle.convert("RGB")
    raise TypeError(f"unsupported image value: {type(image)!r}")


class Qwen3VLSFTCollator:
    """Tokenize images and mask every token before the assistant CAD program."""

    def __init__(self, processor, max_model_length: int = 8192):
        self.processor = processor
        self.max_model_length = int(max_model_length)
        self.processor.tokenizer.padding_side = "right"
        if self.processor.tokenizer.pad_token_id is None:
            self.processor.tokenizer.pad_token = self.processor.tokenizer.eos_token

    @staticmethod
    def _prompt_messages(prompt: str) -> list[dict[str, Any]]:
        """Build Qwen's explicit one-image user message."""
        return [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

    @staticmethod
    def _align_full_text_to_generation_prompt(
        prompt_text: str,
        full_text: str,
        sample_id: str,
    ) -> str:
        """Make a Thinking SFT target share the inference prompt token boundary.

        Qwen3-VL-Thinking's full-conversation template inserts an empty reasoning
        block as ``<think>\n\n</think>`` when no ``reasoning_content`` is supplied,
        while its generation prompt already ends in ``<think>\n``.  The adjacent
        newlines merge into a different tokenizer token in the full sequence, so
        independently processed prompt IDs are not an exact prefix.  Removing the
        extra blank line gives ``<think>\n</think>``: the generation prompt remains
        an exact prefix and the supervised suffix teaches the model to close the
        empty reasoning block before emitting the CAD program.
        """
        if not full_text.startswith(prompt_text):
            raise RuntimeError(
                f"rendered prompt is not a text prefix for sample {sample_id}"
            )

        suffix = full_text[len(prompt_text) :]
        if prompt_text.endswith("<think>\n") and suffix.startswith("\n</think>\n"):
            return prompt_text + suffix[1:]
        return full_text

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        """Return model tensors with prompt, image and padding labels masked."""
        import torch

        images = [_as_rgb(feature["image"]) for feature in features]
        prompt_conversations = [
            self._prompt_messages(str(feature["prompt_text"])) for feature in features
        ]
        full_conversations = [
            prompt
            + [
                {
                    "role": "assistant",
                    "content": str(feature["completion"]),
                }
            ]
            for prompt, feature in zip(prompt_conversations, features)
        ]
        prompt_texts = [
            self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            for messages in prompt_conversations
        ]
        rendered_full_texts = [
            self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
            for messages in full_conversations
        ]
        full_texts = [
            self._align_full_text_to_generation_prompt(
                prompt_text,
                full_text,
                str(feature.get("sample_id", "?")),
            )
            for prompt_text, full_text, feature in zip(
                prompt_texts, rendered_full_texts, features
            )
        ]

        # Processing the prompt separately is intentional. Image placeholders
        # expand according to image_grid_thw, so tokenizer-only lengths are not
        # reliable label boundaries for a vision-language model.
        prompt_batch = self.processor(
            text=prompt_texts,
            images=[[image] for image in images],
            padding=True,
            padding_side="right",
            add_special_tokens=False,
            return_tensors="pt",
        )
        batch = self.processor(
            text=full_texts,
            images=[[image] for image in images],
            padding=True,
            padding_side="right",
            add_special_tokens=False,
            return_tensors="pt",
        )
        if batch["input_ids"].shape[1] > self.max_model_length:
            ids = [str(feature.get("sample_id", "?")) for feature in features]
            raise ValueError(
                f"batch {ids} has {batch['input_ids'].shape[1]} tokens, exceeding "
                f"max_model_length={self.max_model_length}; image tokens must not be truncated"
            )

        labels = batch["input_ids"].clone()
        labels[batch["attention_mask"] == 0] = -100
        prompt_lengths = prompt_batch["attention_mask"].sum(dim=1).tolist()
        for row_index, prompt_length in enumerate(prompt_lengths):
            prompt_length = int(prompt_length)
            labels[row_index, :prompt_length] = -100
            # Verify that the independently processed prompt is an exact prefix.
            if not torch.equal(
                prompt_batch["input_ids"][row_index, :prompt_length],
                batch["input_ids"][row_index, :prompt_length],
            ):
                raise RuntimeError(
                    f"prompt/full token mismatch for sample {features[row_index].get('sample_id')}"
                )
        batch["labels"] = labels
        return dict(batch)
