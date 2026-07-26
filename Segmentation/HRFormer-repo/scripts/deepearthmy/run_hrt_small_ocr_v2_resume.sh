#!/usr/bin/env bash
set -euo pipefail

SCRIPTPATH="$( cd "$(dirname "$0")" >/dev/null 2>&1 ; pwd -P )"
cd "${SCRIPTPATH}/../../"

export PYTHONPATH="$PWD:${PYTHONPATH:-}"

DATA_DIR="/mnt/d/kuangzhi/Segmentation/FYP2_Train_Test_Val_v2"
CONFIGS="configs/deepearthmy/H_48_D_4_v2.json"
MODEL_NAME="hrt_small_ocr_v2"
BACKBONE="hrt_small"
CHECKPOINTS_NAME="hrt_small_ocr_v2_deepearthmy_seg"

python -u main.py \
  --configs "${CONFIGS}" \
  --phase train \
  --gpu 0 \
  --seed 42 \
  --data_dir "${DATA_DIR}" \
  --backbone "${BACKBONE}" \
  --model_name "${MODEL_NAME}" \
  --checkpoints_name "${CHECKPOINTS_NAME}" \
  --pretrained pretrained/hrt_small.pth \
  --loss_type fs_auxohemce_loss \
  --optim_method adamw \
  --lr_policy warm_lambda_poly \
  --group_method decay \
  --workers 4 \
  --train_batch_size 6 \
  --val_batch_size 6 \
  --log_to_file n \
  --resume_continue y \
  --resume ./checkpoints/deepearthmy/${CHECKPOINTS_NAME}_latest.pth \