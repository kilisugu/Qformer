import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm


ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

from data.dataset import AugmentConfig, FinalDataset, collate_fn
from models.detector import SmallTargetDetectorFinal


def resolve_checkpoint(checkpoint: str) -> Path:
    checkpoint_path = Path(checkpoint)
    if checkpoint_path.is_dir():
        candidates = [
            checkpoint_path / "best_checkpoint.pth",
            checkpoint_path / "best_model.pth",
            checkpoint_path / "latest_checkpoint.pth",
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"No checkpoint found in directory: {checkpoint_path}")

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    return checkpoint_path


def load_checkpoint(checkpoint_path: Path, device: torch.device) -> Tuple[Dict[str, torch.Tensor], Dict]:
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)

    if isinstance(checkpoint, dict):
        for state_key in ("model_state_dict", "state_dict", "model"):
            if state_key in checkpoint and isinstance(checkpoint[state_key], dict):
                return checkpoint[state_key], checkpoint.get("args", {}) or {}

    if not isinstance(checkpoint, dict):
        raise TypeError(f"Unsupported checkpoint format: {checkpoint_path}")

    return checkpoint, {}


def strip_module_prefix(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {
        key[len("module."):] if key.startswith("module.") else key: value
        for key, value in state_dict.items()
    }


def infer_d_model_from_state_dict(state_dict: Dict[str, torch.Tensor]) -> Optional[int]:
    for key in (
        "cross_scale_encoder.proj_4.weight",
        "pixel_decoder.lat_16.weight",
        "proposal_head.conv.0.weight",
    ):
        weight = state_dict.get(key)
        if weight is not None and hasattr(weight, "shape") and len(weight.shape) > 0:
            return int(weight.shape[0])
    return None


def build_model(args, checkpoint_args: Dict, state_dict: Dict[str, torch.Tensor], device: torch.device):
    d_model = args.d_model
    if d_model is None:
        d_model = checkpoint_args.get("d_model")
    if d_model is None:
        d_model = infer_d_model_from_state_dict(state_dict)
    if d_model is None:
        d_model = 64

    model = SmallTargetDetectorFinal(
        d_model=int(d_model),
        use_enhanced_model=checkpoint_args.get("use_enhanced_model", True),
    ).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model, int(d_model)


def ensure_output_dirs(output_dir: Path, save_masks: bool, save_overlays: bool, save_npy: bool) -> None:
    (output_dir / "prob_maps").mkdir(parents=True, exist_ok=True)
    if save_npy:
        (output_dir / "prob_maps_npy").mkdir(parents=True, exist_ok=True)
    if save_masks:
        (output_dir / "masks").mkdir(parents=True, exist_ok=True)
    if save_overlays:
        (output_dir / "overlays").mkdir(parents=True, exist_ok=True)


def save_gray(path: Path, array: np.ndarray) -> None:
    if not cv2.imwrite(str(path), array):
        raise IOError(f"Failed to write image: {path}")


def save_outputs(prob_map: np.ndarray, output_name: str, meta: Dict, args) -> None:
    orig_h, orig_w = meta["orig_size"]
    if prob_map.shape[:2] != (orig_h, orig_w):
        prob_map = cv2.resize(prob_map, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    prob_map = np.clip(prob_map, 0.0, 1.0).astype(np.float32)

    if not args.no_save_npy:
        npy_name = f"{Path(output_name).stem}.npy"
        np.save(Path(args.output_dir) / "prob_maps_npy" / npy_name, prob_map)

    prob_uint8 = np.clip(prob_map * 255.0, 0, 255).astype(np.uint8)
    save_gray(Path(args.output_dir) / "prob_maps" / output_name, prob_uint8)

    if args.save_masks:
        binary = (prob_map >= args.threshold).astype(np.uint8) * 255
        save_gray(Path(args.output_dir) / "masks" / output_name, binary)

    if args.save_overlays:
        image_path = meta.get("image_path")
        image = cv2.imread(image_path, cv2.IMREAD_COLOR) if image_path else None
        if image is None:
            return
        if prob_map.shape[:2] != image.shape[:2]:
            prob_map = cv2.resize(prob_map, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
        heat = cv2.applyColorMap(np.clip(prob_map * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(image, 0.7, heat, 0.3, 0.0)
        save_gray(Path(args.output_dir) / "overlays" / output_name, overlay)


def build_pd_fa_command(args) -> str:
    gt_dir = Path(args.data_root) / "masks"
    return (
        "python plot_pd_fa_curve.py "
        f"--pred_dir \"{Path(args.output_dir) / 'prob_maps'}\" "
        f"--gt_dir \"{gt_dir}\" "
        f"--out_dir \"{Path(args.output_dir) / 'pd_fa_curve'}\""
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run inference and save probability maps for Pd-Fa curve plotting."
    )
    parser.add_argument("--data_root", type=str, required=True, help="Dataset root with images/, masks/ and test.txt.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint file or experiment directory.")
    parser.add_argument("--output_dir", type=str, default=None, help="Output directory. Defaults beside checkpoint.")
    parser.add_argument("--split", type=str, default="test", choices=["test", "train"], help="Dataset split to infer.")
    parser.add_argument("--test_pad_stride", type=int, default=32, help="Pad images to this stride and crop back to original size.")
    parser.add_argument("--batch_size", type=int, default=1, help="Use 1 for mixed-size datasets if memory is limited.")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--d_model", type=int, default=None, help="Override model width if checkpoint args are unavailable.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Threshold only used when --save_masks is enabled.")
    parser.add_argument("--save_masks", action="store_true", help="Also save binary masks under output_dir/masks.")
    parser.add_argument("--save_overlays", action="store_true", help="Also save heatmap overlays under output_dir/overlays.")
    parser.add_argument("--no_save_npy", action="store_true", help="Disable saving float32 .npy probability maps under output_dir/prob_maps_npy.")
    parser.add_argument("--device", type=str, default=None, help="Device override, e.g. cuda or cpu.")
    return parser.parse_args()


def main():
    args = parse_args()
    checkpoint_path = resolve_checkpoint(args.checkpoint)

    if args.output_dir is None:
        args.output_dir = str(checkpoint_path.parent / "prob_predictions")

    output_dir = Path(args.output_dir)
    save_npy = not args.no_save_npy
    ensure_output_dirs(output_dir, args.save_masks, args.save_overlays, save_npy)

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    state_dict, checkpoint_args = load_checkpoint(checkpoint_path, device)
    state_dict = strip_module_prefix(state_dict)
    model, d_model = build_model(args, checkpoint_args, state_dict, device)

    dataset = FinalDataset(
        data_root=args.data_root,
        split=args.split,
        augment=False,
        augment_config=AugmentConfig(),
        test_pad_stride=args.test_pad_stride,
    )
    dataset.split = "test"
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=device.type == "cuda",
    )

    print(f"Data Root: {args.data_root}")
    print(f"Split: {args.split}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Output Dir: {output_dir}")
    print(f"Device: {device}")
    print(f"Images: {len(dataset)}")
    print(f"Probability Maps: {output_dir / 'prob_maps'}")
    if save_npy:
        print(f"Probability NPY Maps: {output_dir / 'prob_maps_npy'}")

    saved = 0
    with torch.no_grad():
        for images, _, metas in tqdm(loader, desc="Save prob maps"):
            images = images.to(device, non_blocking=True)
            outputs = model(images)
            probs = outputs["pred_refined_masks"].sigmoid()

            for sample_idx, meta in enumerate(metas):
                orig_h, orig_w = meta["orig_size"]
                prob_crop = probs[sample_idx, 0, :orig_h, :orig_w]
                prob_np = prob_crop.detach().cpu().numpy().astype(np.float32)
                output_name = f"{Path(meta['filename']).stem}.png"
                save_outputs(prob_np, output_name, meta, args)
                saved += 1

    pd_fa_command = build_pd_fa_command(args)
    summary = {
        "data_root": args.data_root,
        "split": args.split,
        "checkpoint": str(checkpoint_path),
        "output_dir": str(output_dir),
        "prob_dir": str(output_dir / "prob_maps"),
        "prob_npy_dir": str(output_dir / "prob_maps_npy") if save_npy else None,
        "num_images": len(dataset),
        "num_saved": saved,
        "d_model": d_model,
        "test_pad_stride": args.test_pad_stride,
        "prob_map_format": "png_uint8_scaled_0_to_255_and_npy_float32_probability_0_to_1",
        "pd_fa_command": pd_fa_command,
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Saved {saved} probability maps to: {output_dir / 'prob_maps'}")
    if save_npy:
        print(f"Saved {saved} probability npy files to: {output_dir / 'prob_maps_npy'}")
    print("Plot Pd-Fa with:")
    print(pd_fa_command)


if __name__ == "__main__":
    main()
