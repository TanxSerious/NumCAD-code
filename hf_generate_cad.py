#!/usr/bin/env python3
"""Greedy Qwen3-VL CAD generation to JSONL answer files."""
from __future__ import annotations

import argparse
import json
import time
import uuid
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor


def load_rows(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def done_ids(path):
    if not path.exists():
        return set()
    out = set()
    for l in path.open():
        try:
            out.add(str(json.loads(l)["question_id"]))
        except Exception:
            pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--processor", type=Path, default=None, help="processor/tokenizer dir (default: --model)")
    ap.add_argument("--question-file", type=Path, required=True)
    ap.add_argument("--image-folder", type=Path, required=True)
    ap.add_argument("--answers-file", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    rows = load_rows(a.question_file)
    done = done_ids(a.answers_file) if a.resume else set()
    pending = [r for r in rows if str(r["question_id"]) not in done]
    a.answers_file.parent.mkdir(parents=True, exist_ok=True)

    processor = AutoProcessor.from_pretrained(a.processor or a.model, local_files_only=True)
    processor.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        a.model, torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2", local_files_only=True
    ).cuda().eval()
    eos = [processor.tokenizer.eos_token_id, processor.tokenizer.convert_tokens_to_ids("<|im_end|>")]

    t0 = time.monotonic()
    with a.answers_file.open("a" if a.resume else "w", buffering=1) as out:
        for off in range(0, len(pending), a.batch_size):
            chunk = pending[off : off + a.batch_size]
            texts, images = [], []
            for r in chunk:
                p = a.image_folder / r["image"]
                images.append(Image.open(p).convert("RGB"))
                msgs = [{"role": "user", "content": [{"type": "image", "image": str(p)}, {"type": "text", "text": str(r["text"])}]}]
                texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            inputs = processor(text=texts, images=images, return_tensors="pt", padding=True).to("cuda")
            with torch.inference_mode():
                gen = model.generate(**inputs, do_sample=False, max_new_tokens=a.max_new_tokens, eos_token_id=eos,
                                     pad_token_id=processor.tokenizer.pad_token_id)
            new = gen[:, inputs["input_ids"].shape[1]:]
            for r, ids in zip(chunk, new):
                ids = ids.tolist()
                n = len(ids)
                for k, t in enumerate(ids):
                    if t in eos:
                        n = k
                        break
                text = processor.tokenizer.decode(ids[:n], skip_special_tokens=True).strip()
                out.write(json.dumps({
                    "question_id": str(r["question_id"]), "prompt": str(r["text"]), "text": text,
                    "answer_id": uuid.uuid4().hex[:24], "model_id": a.model.name,
                    "metadata": {"output_tokens": n, "hit_max_new_tokens": n >= a.max_new_tokens, "temperature": 0.0,
                                 "do_sample": False, "engine": "hf"},
                }, ensure_ascii=False) + "\n")
            for im in images:
                im.close()
            el = time.monotonic() - t0
            print(json.dumps({"done": len(done) + off + len(chunk), "total": len(rows),
                              "rate_per_second": round((off + len(chunk)) / el, 3)}), flush=True)


if __name__ == "__main__":
    main()
