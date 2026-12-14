#!/usr/bin/env bash
# Full SFT launcher for norm15 + plan v3 + digit-distance ruler loss.
# Supply paths and training hyperparameters through environment variables.
set -Eeuo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${MODEL:?Set MODEL to the Qwen3-VL-8B-Instruct directory}"
: "${DATA:?Set DATA to merged_train.json}"
: "${IMG:?Set IMG to the merged image root}"
: "${OUT:?Set OUT to the checkpoint output directory}"
PYTHON=${PYTHON:-python3}
DS=${DS:-$HERE/configs/deepspeed_zero2.json}
: "${NGPU:?Set NGPU}"
: "${PER_DEV:?Set PER_DEV}"
: "${GLOBAL:?Set GLOBAL}"
: "${EPOCHS:?Set EPOCHS}"
: "${LEARNING_RATE:?Set LEARNING_RATE}"
: "${WARMUP_STEPS:?Set WARMUP_STEPS}"
: "${WEIGHT_DECAY:?Set WEIGHT_DECAY}"
: "${MAX_GRAD_NORM:?Set MAX_GRAD_NORM}"
: "${MODEL_MAX_LENGTH:?Set MODEL_MAX_LENGTH}"
: "${SAVE_TOTAL_LIMIT:?Set SAVE_TOTAL_LIMIT}"
: "${LOGGING_STEPS:?Set LOGGING_STEPS}"
: "${DATALOADER_WORKERS:?Set DATALOADER_WORKERS}"
: "${LAMBDA_DIST:?Set LAMBDA_DIST}"
: "${DIST_SCALE:?Set DIST_SCALE}"
: "${DIST_CAP:?Set DIST_CAP}"
: "${PLAN_WEIGHT:?Set PLAN_WEIGHT}"
: "${SEED:?Set SEED}"
if (( NGPU < 1 || PER_DEV < 1 || GLOBAL < 1 || EPOCHS < 1 || GLOBAL % (PER_DEV * NGPU) != 0 )); then
    echo "GLOBAL must be divisible by NGPU * PER_DEV; all counts must be positive" >&2
    exit 2
fi
ACC=$((GLOBAL / PER_DEV / NGPU))
mkdir -p "$OUT"
N=$("$PYTHON" -c 'import json,sys; print(len(json.load(open(sys.argv[1]))))' "$DATA")
if (( N < 1 )); then echo "Dataset is empty" >&2; exit 2; fi
SPE=$(( (N + GLOBAL - 1) / GLOBAL ))
MAX_STEPS=$(( SPE * EPOCHS ))
SAVE_STEPS=${SAVE_STEPS:-$(( (SPE + 1) / 2 ))}
WARM=$("$PYTHON" -c 'import sys; print(int(sys.argv[1])/int(sys.argv[2]))' "$WARMUP_STEPS" "$MAX_STEPS")
echo "Starting supervised training with the supplied dataset and configuration"

export PYTHONPATH="$HERE/src${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
resume_args=()
if [[ -n ${RESUME:-} ]]; then resume_args=(--resume-from-checkpoint "$RESUME"); fi
exec "$PYTHON" -m torch.distributed.run --nproc_per_node "$NGPU" --master_port "${MASTER_PORT:-29518}" -m qwen3vl_cad.sft \
    --tuning-mode full --model-name-or-path "$MODEL" --dataset "$DATA" --image-root "$IMG" --output-dir "$OUT" \
    --deepspeed "$DS" --num-train-epochs "$EPOCHS" --max-steps "$MAX_STEPS" --per-device-train-batch-size "$PER_DEV" \
    --gradient-accumulation-steps "$ACC" --learning-rate "$LEARNING_RATE" --warmup-ratio "$WARM" --weight-decay "$WEIGHT_DECAY" --max-grad-norm "$MAX_GRAD_NORM" \
    --model-max-length "$MODEL_MAX_LENGTH" --save-steps "$SAVE_STEPS" --save-total-limit "$SAVE_TOTAL_LIMIT" --logging-steps "$LOGGING_STEPS" --dataloader-num-workers "$DATALOADER_WORKERS" \
    --attn-implementation flash_attention_2 --save-strategy steps --lambda-dist "$LAMBDA_DIST" --dist-scale "$DIST_SCALE" --dist-cap "$DIST_CAP" --plan-weight "$PLAN_WEIGHT" --seed "$SEED" \
    "${resume_args[@]}"
