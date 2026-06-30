#!/bin/bash
# Run loss ablation experiments
# Uses configs in configs/ directory

set -e
cd "$(dirname "$0")"

DATA_ROOT="${DATA_ROOT:-/home/bk201/data/NUDT-SIRST}"
OUTPUT_DIR="${OUTPUT_DIR:-checkpoints/ablation}"
EPOCHS="${EPOCHS:-100}"
IMAGE_HEIGHT="${IMAGE_HEIGHT:-256}"
IMAGE_WIDTH="${IMAGE_WIDTH:-256}"
POS_CROP_PROB="${POS_CROP_PROB:-0.5}"
TEST_PAD_STRIDE="${TEST_PAD_STRIDE:-32}"

echo "=== Loss Ablation Studies ==="
echo "Data: $DATA_ROOT"
echo "Output: $OUTPUT_DIR"
echo "Epochs: $EPOCHS"
echo ""

# 1. Exp 1: Pixel-Level (Focal Only)
echo "[1/4] Experiment 1: Pixel-Level (Focal Only)..."
python train.py --config configs/exp1_pixel_level.yaml \
    --data_root "$DATA_ROOT" --output_dir "$OUTPUT_DIR" --epochs "$EPOCHS" \
    --image_height "$IMAGE_HEIGHT" --image_width "$IMAGE_WIDTH" \
    --pos_crop_prob "$POS_CROP_PROB" --test_pad_stride "$TEST_PAD_STRIDE" \
    --experiment_name "exp1_pixel_level"

# 2. Exp 2: Region-Level (Focal + SoftIoU + Dice)
echo "[2/4] Experiment 2: Region-Level (+ SoftIoU, Dice)..."
python train.py --config configs/exp2_region_level.yaml \
    --data_root "$DATA_ROOT" --output_dir "$OUTPUT_DIR" --epochs "$EPOCHS" \
    --image_height "$IMAGE_HEIGHT" --image_width "$IMAGE_WIDTH" \
    --pos_crop_prob "$POS_CROP_PROB" --test_pad_stride "$TEST_PAD_STRIDE" \
    --experiment_name "exp2_region_level"

# 3. Exp 3: Structure-Level (Focal + SoftIoU + Dice + Boundary)
echo "[3/4] Experiment 3: Structure-Level (+ Boundary)..."
python train.py --config configs/exp3_structure_level.yaml \
    --data_root "$DATA_ROOT" --output_dir "$OUTPUT_DIR" --epochs "$EPOCHS" \
    --image_height "$IMAGE_HEIGHT" --image_width "$IMAGE_WIDTH" \
    --pos_crop_prob "$POS_CROP_PROB" --test_pad_stride "$TEST_PAD_STRIDE" \
    --experiment_name "exp3_structure_level"

# 4. Exp 4: Full Model (All final_model_v1 losses + Deep Supervision)
echo "[4/4] Experiment 4: Full Model (+ Deep Supervision)..."
python train.py --config configs/exp4_full_model.yaml \
    --data_root "$DATA_ROOT" --output_dir "$OUTPUT_DIR" --epochs "$EPOCHS" \
    --image_height "$IMAGE_HEIGHT" --image_width "$IMAGE_WIDTH" \
    --pos_crop_prob "$POS_CROP_PROB" --test_pad_stride "$TEST_PAD_STRIDE" \
    --experiment_name "exp4_full_model"

echo ""
echo "=== All structured ablation experiments completed ==="
