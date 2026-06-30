# QFormer: A Prior-Informed Query Transformer for Infrared Small Target Detection

This repository provides the PyTorch implementation of **QFormer**, a prior-informed query framework for infrared small target detection (IRSTD). QFormer follows a preserve--verify--refine design: it preserves weak target cues with a detail-preserving backbone, verifies target hypotheses with heatmap-guided object queries, and refines uncertain boundaries to produce the final binary segmentation mask.

> Paper: **QFormer: A Prior-Informed Query Transformer for Object-Centric Infrared Small Target Detection**  
> Code: <https://github.com/kilisugu/Qformer>

## Highlights

- **Detail-Preserving DenseUNet Backbone** with High-Resolution Enhancement (HRE) for weak target preservation.
- **Scale-Adaptive Deformable Encoder** for efficient multi-scale context aggregation.
- **Heatmap-Guided Query Selection (HQS)** for prior-informed query initialization from image-specific proposal heatmaps.
- **Query-conditioned mask generation** for target-hypothesis verification under global context.
- **Uncertainty-Aware Boundary Refinement (UBR)** for improving mask completeness and spatial precision.

## Repository Structure

```text
QFormer-IRSTD/
├── configs/                    # Loss and ablation configurations
├── data/                       # Dataset loader and data augmentation
├── losses/                     # Dice, focal, boundary, and configurable losses
├── models/                     # QFormer model implementation
│   ├── components/             # Backbone, pixel decoder, transformer encoder
│   ├── heads/                  # Proposal, detection, mask, and refinement heads
│   └── ops/                    # Multi-scale deformable attention CUDA extension
├── scripts/                    # Example shell scripts
├── tools/                      # Inference, evaluation, and curve plotting tools
├── weights/                    # Released pretrained weights
├── train.py                    # Training entry point
└── requirements.txt
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/kilisugu/Qformer.git
cd Qformer
```

### 2. Create the environment

We recommend using Python 3.8+ and a CUDA-enabled PyTorch environment.

```bash
conda create -n qformer python=3.9 -y
conda activate qformer

pip install -r requirements.txt
pip install pillow scipy
```

The evaluation and curve-plotting tools use `Pillow` and `scipy`. If they are not included in your local `requirements.txt`, install them manually as above.

### 3. Set `PYTHONPATH`

```bash
export PYTHONPATH=$PWD:$PYTHONPATH
```

This makes sure that scripts under `tools/` can correctly import `data`, `models`, and `losses`.

### 4. Build the CUDA extension for deformable attention

The pretrained checkpoints are saved with the multi-scale deformable attention module. Therefore, building the CUDA extension is recommended before inference or evaluation with released weights.

```bash
cd models/ops
python setup.py build install
cd ../..
```

You can check whether the extension is available with:

```bash
python -c "from models.ops.modules import MSDeformAttn; print('MSDeformAttn is available.')"
```

If the extension is not built, the code falls back to standard attention for debugging/training from scratch, but the released pretrained checkpoints may not load because the attention-layer parameter names are different.

## Dataset Preparation

Each dataset should be organized as follows:

```text
/path/to/dataset/
├── images/
│   ├── image_0001.png
│   ├── image_0002.png
│   └── ...
├── masks/
│   ├── image_0001.png          # or image_0001_mask.png
│   ├── image_0002.png
│   └── ...
├── train.txt                   # optional
└── test.txt                    # optional
```

The dataloader also supports split files under `img_idx/`, for example:

```text
/path/to/dataset/img_idx/train.txt
/path/to/dataset/img_idx/test.txt
/path/to/dataset/img_idx/train_SIRST3.txt
/path/to/dataset/img_idx/test_SIRST3.txt
```

Each line in a split file can be an image filename, image stem, or relative image path. Mask files are matched by the same stem, the same filename, or the `_mask.png` suffix.

## Training

### Train on SIRST3-style 256 × 256 inputs

```bash
python train.py \
  --data_root /path/to/SIRST3 \
  --output_dir checkpoints \
  --experiment_name qformer_sirst3 \
  --config configs/exp4_full_model.yaml \
  --epochs 1000 \
  --batch_size 8 \
  --val_batch_size 1 \
  --lr 1e-4 \
  --image_height 256 \
  --image_width 256 \
  --d_model 64 \
  --pos_crop_prob 0.5 \
  --test_pad_stride 32 \
  --enable_noise
```

### Train on 512 × 512 inputs, such as RealScene-ISTD or SIRST-UAVB

```bash
python train.py \
  --data_root /path/to/RealScene-ISTD \
  --output_dir checkpoints \
  --experiment_name qformer_realscene \
  --config configs/exp4_full_model.yaml \
  --epochs 1000 \
  --batch_size 8 \
  --val_batch_size 1 \
  --lr 1e-4 \
  --image_height 512 \
  --image_width 512 \
  --d_model 64 \
  --pos_crop_prob 0.5 \
  --test_pad_stride 32 \
  --enable_noise
```

Training outputs are saved under:

```text
checkpoints/<experiment_name>/
├── best_model.pth
├── best_checkpoint.pth
├── latest_checkpoint.pth
├── config.json
├── history.json
└── training_curve.png
```

To resume training:

```bash
python train.py \
  --data_root /path/to/dataset \
  --output_dir checkpoints \
  --experiment_name qformer_sirst3 \
  --config configs/exp4_full_model.yaml \
  --resume checkpoints/qformer_sirst3/latest_checkpoint.pth
```

## Pretrained Weights

The repository includes the following pretrained checkpoints:

| Dataset | Checkpoint |
|---|---|
| SIRST3 | `weights/qformer_sirst3.pth` |
| RealScene-ISTD | `weights/qformer_realscene.pth` |

The checkpoints are saved as plain PyTorch `state_dict` files. Use `--d_model 64` when loading them.

## Inference

### Save binary masks on a test split

```bash
python tools/test_main_all.py \
  --data_root /path/to/SIRST3 \
  --checkpoint weights/qformer_sirst3.pth \
  --output_dir results/sirst3/QFormer \
  --threshold 0.5 \
  --d_model 64 \
  --batch_size 1 \
  --test_pad_stride 32
```

The binary predictions will be saved to:

```text
results/sirst3/QFormer/masks/
```

Optional visualization outputs:

```bash
python tools/test_main_all.py \
  --data_root /path/to/SIRST3 \
  --checkpoint weights/qformer_sirst3.pth \
  --output_dir results/sirst3/QFormer_vis \
  --threshold 0.5 \
  --d_model 64 \
  --save_prob \
  --save_overlay
```

## Evaluation

### Pixel-level and object-level evaluation

```bash
python tools/eva.py \
  --result_dir results/sirst3 \
  --gt_dir /path/to/SIRST3/masks \
  --out_csv results/sirst3_eval.csv \
  --pred_thr 128 \
  --gt_thr 128 \
  --dist_thr 3.0 \
  --connectivity 8
```

`tools/eva.py` reports pixel-level metrics such as IoU and F1, as well as object-level metrics such as Pd and object-level false alarm rate.

### Save probability maps for ROC and Pd-Fa curves

```bash
python tools/infer_save_prob_maps.py \
  --data_root /path/to/SIRST3 \
  --checkpoint weights/qformer_sirst3.pth \
  --output_dir results/sirst3/QFormer_prob \
  --d_model 64 \
  --batch_size 1 \
  --save_masks
```

This will save probability maps in both image and NumPy formats:

```text
results/sirst3/QFormer_prob/prob_maps/
results/sirst3/QFormer_prob/prob_maps_npy/
```

### Plot ROC curve

```bash
python tools/plot_roc_curve.py \
  --pred_dir results/sirst3/QFormer_prob/prob_maps_npy \
  --gt_dir /path/to/SIRST3/masks \
  --out_dir results/sirst3/roc_curve \
  --num_thresholds 1000 \
  --max_fpr 1e-3
```

### Plot Pd-Fa curve

```bash
python tools/plot_pd_fa_curve.py \
  --pred_dir results/sirst3/QFormer_prob/prob_maps \
  --gt_dir /path/to/SIRST3/masks \
  --out_dir results/sirst3/pd_fa_curve \
  --num_thresholds 100 \
  --dist_thr 3.0
```

## Ablation Experiments

Loss ablation configurations are provided in `configs/`. For example:

```bash
python train.py \
  --data_root /path/to/dataset \
  --output_dir checkpoints/ablation \
  --experiment_name ablation_no_boundary \
  --config configs/ablation_no_boundary.yaml \
  --epochs 1000 \
  --batch_size 8 \
  --image_height 256 \
  --image_width 256 \
  --d_model 64
```

## Troubleshooting

### `ModuleNotFoundError: No module named 'data'`

Run the scripts from the repository root and set:

```bash
export PYTHONPATH=$PWD:$PYTHONPATH
```

### `No module named 'MultiScaleDeformableAttention'`

Build the CUDA extension:

```bash
cd models/ops
python setup.py build install
cd ../..
```

If CUDA is unavailable, the model may fall back to standard attention, which is useful for debugging but is not recommended for reproducing the reported results or loading the released pretrained checkpoints.

### Checkpoint loading fails because of missing or unexpected attention keys

This usually means the CUDA deformable attention extension was not successfully built. Rebuild the extension and import `MSDeformAttn` before running inference.

## Citation

If this repository is useful for your research, please cite our paper. The BibTeX entry will be updated after the paper is formally published.

```bibtex
@article{yu2026qformer,
  title   = {QFormer: A Prior-Informed Query Transformer for Object-Centric Infrared Small Target Detection},
  author  = {Yu, Dianyu and Yan, Jingyu and Xie, Fengying and Liu, Chang and Pan, Linpeng and Shi, Zhenwei},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  year    = {2026}
}
```

## Acknowledgements

The multi-scale deformable attention CUDA operator is adapted from [Deformable DETR](https://github.com/fundamentalvision/Deformable-DETR). We thank the authors of the open-source IRSTD datasets and baseline methods used in this project.

