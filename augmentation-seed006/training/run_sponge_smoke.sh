#!/usr/bin/env bash
set -euo pipefail
cd /workspace/hero/training/Isaac-GR00T
export NO_ALBUMENTATIONS_UPDATE=1
export WANDB_DISABLED=true
exec .venv/bin/python /workspace/hero/training/launch_n17_local.py \
  --base-model-path /workspace/hero/training/models/GR00T-N1.7-3B-local \
  --dataset-path /workspace/hero/training/datasets/sponge_round1/train \
  --embodiment-tag new_embodiment \
  --modality-config-path /workspace/hero/augmentation/seed006_pilot/parallel_campaign/galbot_groot_config.py \
  --output-dir /workspace/hero/training/runs/sponge_smoke \
  --num-gpus 1 --global-batch-size 1 --gradient-accumulation-steps 2 \
  --max-steps 20 --save-steps 20 --save-total-limit 1 --save-only-model \
  --dataloader-num-workers 2 --episode-sampling-rate 1.0 \
  --shard-size 256 --num-shards-per-epoch 100 \
  --no-use-wandb
