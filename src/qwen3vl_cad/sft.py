"""TRL supervised fine-tuning entry for Qwen3-VL CADQuery generation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qwen3vl_cad.data import (
    DEFAULT_DATASET,
    DEFAULT_IMAGE_ROOT,
    Qwen3VLSFTCollator,
    build_sft_dataset,
)
from qwen3vl_cad.modeling import (
    configure_full_sft_trainability,
    full_sft_parameter_report,
    language_lora_config,
    load_processor,
    trainable_parameter_report,
    verify_lora_targets_in_index,
)
from qwen3vl_cad.digit_distance import (
    DIGIT_TOKENS,
    digit_distance,
    logit_gradient_norms,
    place_stats,
)


def digit_distance_trainer(base):
    """SFTTrainer whose loss is CE + lambda / scale * interval digit distance (per label token)."""
    import torch

    class DigitDistanceSFTTrainer(base):
        def __init__(self, *args, lambda_dist: float, dist_scale: float, dist_cap: float, plan_weight: float = 1.0, plan_weight_mode: str = "all", **kwargs):
            super().__init__(*args, **kwargs)
            self.plan_weight = float(plan_weight)
            self.plan_weight_mode = str(plan_weight_mode)
            self._tokstr = {}
            tokenizer = self.processing_class.tokenizer
            ids = tokenizer.convert_tokens_to_ids(list(DIGIT_TOKENS))
            self.dot_id = tokenizer.convert_tokens_to_ids(".")
            if len(set(ids)) != 10 or tokenizer.unk_token_id in ids or self.dot_id == tokenizer.unk_token_id:
                raise ValueError(f"digit/dot tokens are not single vocabulary entries: {ids}, {self.dot_id}")
            self.digit_ids = torch.tensor(ids)
            self.digit_lookup = torch.full((len(tokenizer),), -1, dtype=torch.long)
            self.digit_lookup[self.digit_ids] = torch.arange(10)
            self.dist_weight = lambda_dist / dist_scale
            self.dist_cap = dist_cap
            if self.model_accepts_loss_kwargs:
                # Qwen3-VL's CE is a per-micro-batch token mean (accepts_loss_kwargs=False); the
                # distance term below uses the same denominator and would be wrong otherwise.
                raise RuntimeError("digit distance assumes the model ignores num_items_in_batch")

        def _plan_positions(self, row):
            """Indices (into this label row) of the tokens of the answer's plan lines."""
            import re
            pos = (row >= 0).nonzero(as_tuple=True)[0]
            if pos.numel() == 0:
                return pos
            ids = row[pos].tolist()
            tok = self.processing_class.tokenizer
            strs = []
            for i in ids:
                if i not in self._tokstr:
                    self._tokstr[i] = tok.decode([i])
                strs.append(self._tokstr[i])
            text = "".join(strs)
            start = text.find("# plan:")
            if start < 0:
                return pos[:0]
            end, cur = start, start
            for line in text[start:].split("\n"):
                if re.match(r"# (plan:|s\d+ )", line):
                    cur += len(line) + 1
                    end = cur
                else:
                    break
            boxes = []
            if getattr(self, "plan_weight_mode", "all") == "structure":
                boxes = [(start + m.start(), start + m.end()) for m in re.finditer(r" box\([^)]*\)", text[start:end])]
            sel, off = [], 0
            for k, t in enumerate(strs):
                if start <= off < end and not any(off < b1 and off + len(t) > b0 for b0, b1 in boxes):
                    sel.append(k)
                off += len(t)
            return pos[sel]

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            loss, outputs = super().compute_loss(
                model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch
            )
            if self.model.training:
                labels = inputs["labels"]
                device = labels.device
                terms = digit_distance(
                    outputs.logits, labels, self.digit_ids.to(device), self.digit_lookup.to(device),
                    self.dot_id, self.dist_cap,
                )
                label_tokens = (labels[:, 1:] != -100).sum().clamp(min=1)
                dist_term = self.dist_weight * terms["total"] / label_tokens
                ce_sq, dist_sq = logit_gradient_norms(
                    outputs.logits, terms, self.digit_ids.to(device), self.dist_weight
                )
                digit_positions = terms["digits"].numel()
                stats = torch.stack([
                    loss.detach().float(),
                    dist_term.detach().float(),
                    terms["total"].detach().float(),
                    torch.tensor(float(digit_positions), device=device),
                    terms["literals"].float().to(device),
                    ce_sq.to(device),
                    dist_sq.to(device),
                    *place_stats(outputs.logits, terms, self.digit_ids.to(device)).to(device),
                ])
                stats = self.accelerator.gather_for_metrics(stats[None]).reshape(-1, stats.numel())
                metrics = self._metrics["train"]
                metrics["ce_loss"].append(stats[:, 0].mean().item())
                metrics["dist_loss"].append(stats[:, 1].mean().item())
                metrics["dist_per_digit"].append((stats[:, 2].sum() / stats[:, 3].sum().clamp(min=1)).item())
                metrics["literals_per_sample"].append(stats[:, 4].mean().item())
                metrics["dist_grad_ratio"].append((stats[:, 6].sum() / stats[:, 5].sum().clamp(min=1e-12)).sqrt().item())
                literals = stats[:, 4].sum().clamp(min=1)
                for place in range(5):  # k = 0 units .. 4 = 4th decimal, teacher-forced on this batch
                    metrics[f"dist_k{place}"].append((stats[:, 7 + place].sum() / literals).item())
                    metrics[f"acc_k{place}"].append((stats[:, 12 + place].sum() / literals).item())
                loss = loss + dist_term
                if self.plan_weight != 1.0:
                    mask = torch.zeros_like(labels, dtype=torch.bool)
                    for b in range(labels.shape[0]):
                        mask[b, self._plan_positions(labels[b])] = True
                    m = mask[:, 1:]
                    n_plan = int(m.sum().item())
                    if n_plan:
                        plan_ce = torch.nn.functional.cross_entropy(
                            outputs.logits[:, :-1][m].float(), labels[:, 1:][m], reduction="sum")
                        loss = loss + (self.plan_weight - 1.0) * plan_ce / label_tokens
                        metrics["plan_ce_per_token"].append(plan_ce.item() / n_plan)
                        metrics["plan_tokens"].append(float(n_plan))
            return (loss, outputs) if return_outputs else loss

    return DigitDistanceSFTTrainer


def parse_args() -> argparse.Namespace:
    """Parse explicit SFT inputs without hiding behavior in Trainer defaults."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name-or-path", required=True)
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--image-root", default=str(DEFAULT_IMAGE_ROOT))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--deepspeed", required=True)
    parser.add_argument("--resume-from-checkpoint")
    parser.add_argument("--num-train-epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--model-max-length", type=int, default=8192)
    parser.add_argument("--save-steps", type=int, default=400)
    parser.add_argument("--save-total-limit", type=int, default=3)
    parser.add_argument("--logging-steps", type=int, default=1)
    parser.add_argument("--dataloader-num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--attn-implementation", default="flash_attention_2")
    parser.add_argument("--tuning-mode", choices=("full", "lora"), default="full")
    parser.add_argument(
        "--train-vision-encoder",
        action="store_true",
        help="Also update the Qwen visual backbone; disabled for CAD SFT by default.",
    )
    parser.add_argument("--save-strategy", choices=("steps", "no"), default="steps")
    parser.add_argument(
        "--save-only-model",
        action="store_true",
        help="Checkpoints keep weights only (no ZeRO optimizer state); they cannot be resumed from.",
    )
    parser.add_argument(
        "--lambda-dist",
        type=float,
        default=0.0,
        help="Weight of the interval digit-distance loss; 0 keeps plain CE SFT.",
    )
    parser.add_argument("--dist-scale", type=float, default=0.2, help="Value-space scale s (cost / s).")
    parser.add_argument("--dist-cap", type=float, default=1.0, help="Cap on one digit's interval cost, value units.")
    parser.add_argument("--plan-weight", type=float, default=1.0, help="CE weight of the plan-line tokens (1 = plain).")
    parser.add_argument("--plan-weight-mode", choices=("all", "structure"), default="all", help="structure: leave the box(...) tokens at weight 1.")
    return parser.parse_args()


def main() -> None:
    """Load Qwen3-VL, attach language-only LoRA and run assistant-only SFT."""
    import torch
    from transformers import Qwen3VLForConditionalGeneration, set_seed
    from trl import SFTConfig, SFTTrainer

    args = parse_args()
    set_seed(args.seed)
    model_path = Path(args.model_name_or_path)
    dataset_path = Path(args.dataset)
    if not model_path.is_dir():
        raise FileNotFoundError(model_path)
    if not dataset_path.is_file():
        raise FileNotFoundError(dataset_path)
    audit = (
        verify_lora_targets_in_index(model_path)
        if args.tuning_mode == "lora"
        else {"full_parameter_sft": True}
    )

    processor = load_processor(str(model_path))
    dataset = build_sft_dataset(
        dataset_path=dataset_path,
        image_root=args.image_root,
    )
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(model_path),
        torch_dtype=torch.bfloat16,
        attn_implementation=args.attn_implementation,
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    if args.tuning_mode == "lora":
        if args.train_vision_encoder:
            raise ValueError("--train-vision-encoder is unsupported with language-only LoRA")
        peft_config = language_lora_config(
            args.lora_r, args.lora_alpha, args.lora_dropout
        )
    else:
        peft_config = None
        configure_full_sft_trainability(
            model, freeze_vision_encoder=not args.train_vision_encoder
        )
    collator = Qwen3VLSFTCollator(
        processor=processor,
        max_model_length=args.model_max_length,
    )
    training_args = SFTConfig(
        output_dir=args.output_dir,
        overwrite_output_dir=False,
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        lr_scheduler_type="cosine",
        bf16=True,
        tf32=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        deepspeed=args.deepspeed,
        logging_strategy="steps",
        logging_steps=args.logging_steps,
        logging_first_step=True,
        save_strategy=args.save_strategy,
        save_only_model=args.save_only_model,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=args.dataloader_num_workers,
        dataloader_pin_memory=True,
        dataset_kwargs={"skip_prepare_dataset": True},
        max_length=None,
        packing=False,
        seed=args.seed,
        data_seed=args.seed,
        ddp_find_unused_parameters=False,
    )
    trainer_kwargs = dict(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=processor,
        data_collator=collator,
        peft_config=peft_config,
    )
    if args.lambda_dist > 0:
        trainer = digit_distance_trainer(SFTTrainer)(
            **trainer_kwargs,
            lambda_dist=args.lambda_dist,
            dist_scale=args.dist_scale,
            dist_cap=args.dist_cap,
            plan_weight=args.plan_weight,
            plan_weight_mode=args.plan_weight_mode,
        )
    else:
        trainer = SFTTrainer(**trainer_kwargs)
    report = (
        trainable_parameter_report(trainer.model)
        if args.tuning_mode == "lora"
        else full_sft_parameter_report(trainer.model)
    )
    if trainer.accelerator.is_main_process:
        payload = {
            **audit,
            **report,
            "tuning_mode": args.tuning_mode,
            "vision_encoder_frozen": not args.train_vision_encoder,
            "lambda_dist": args.lambda_dist,
            "dist_scale": args.dist_scale,
            "dist_cap": args.dist_cap,
            "plan_weight": args.plan_weight,
            "plan_weight_mode": args.plan_weight_mode,
            "save_strategy": args.save_strategy,
            "save_steps": args.save_steps,
            "save_only_model": args.save_only_model,
            "model_accepts_loss_kwargs": trainer.model_accepts_loss_kwargs,
        }
        if args.tuning_mode == "lora":
            payload.update(lora_r=args.lora_r, lora_alpha=args.lora_alpha)
        print(
            "[qwen3vl_cad_sft_audit] " + json.dumps(payload, sort_keys=True),
            flush=True,
        )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    if trainer.accelerator.is_main_process:
        Path(args.output_dir, "log_history.json").write_text(
            json.dumps(trainer.state.log_history, indent=1) + "\n", encoding="utf-8"
        )
    trainer.save_model(args.output_dir)
    if trainer.accelerator.is_main_process:
        processor.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
