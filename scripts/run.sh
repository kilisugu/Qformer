#!/bin/bash
# Quick run - single experiment with full loss
cd "$(dirname "$0")"

DATA_ROOT="${DATA_ROOT:-/home/bk201/data/NUDT-SIRST}"
IMAGE_HEIGHT="${IMAGE_HEIGHT:-256}"
IMAGE_WIDTH="${IMAGE_WIDTH:-256}"
POS_CROP_PROB="${POS_CROP_PROB:-0.5}"
TEST_PAD_STRIDE="${TEST_PAD_STRIDE:-32}"
if [ ! -d "$DATA_ROOT" ]; then
    echo "Error: Dataset not found at $DATA_ROOT"
    echo "Set DATA_ROOT: export DATA_ROOT=/path/to/your/dataset"
    echo "Dataset should have: images/, masks/, and either train.txt/test.txt, img_idx/train.txt + img_idx/test.txt, or img_idx/train_SIRST3.txt + img_idx/test_SIRST3.txt"
    exit 1
fi

python train.py \
    --data_root "$DATA_ROOT" \
    --output_dir checkpoints/ablation \
    --image_height "$IMAGE_HEIGHT" \
    --image_width "$IMAGE_WIDTH" \
    --pos_crop_prob "$POS_CROP_PROB" \
    --test_pad_stride "$TEST_PAD_STRIDE" \
    --config configs/full_loss.yaml \
    "$@"
