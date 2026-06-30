import argparse
import json
import os
import sys
from typing import Dict

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm


ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)

from data.dataset import AugmentConfig, FinalDataset, collate_fn
from models.detector import SmallTargetDetectorFinal


class RunningMaskMetrics:
    def __init__(self):
        self.intersection = 0.0
        self.union = 0.0
        self.pred_sum = 0.0
        self.target_sum = 0.0

    def update(self, pred_prob: torch.Tensor, target: torch.Tensor, threshold: float):
        pred = (pred_prob > threshold).float()
        self.intersection += (pred * target).sum().item()
        self.union += (pred + target - pred * target).sum().item()
        self.pred_sum += pred.sum().item()
        self.target_sum += target.sum().item()

    def to_dict(self) -> Dict[str, float]:
        iou = (self.intersection + 1e-5) / (self.union + 1e-5)
        dice = (2 * self.intersection + 1e-5) / (self.pred_sum + self.target_sum + 1e-5)
        precision = (self.intersection + 1e-5) / (self.pred_sum + 1e-5)
        recall = (self.intersection + 1e-5) / (self.target_sum + 1e-5)
        f1 = (2 * precision * recall + 1e-5) / (precision + recall + 1e-5)
        return {
            "iou": iou,
            "dice": dice,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }


def resolve_checkpoint(checkpoint_path: str) -> str:
    if os.path.isdir(checkpoint_path):
        candidates = [
            os.path.join(checkpoint_path, "best_model.pth"),
            os.path.join(checkpoint_path, "best_checkpoint.pth"),
            os.path.join(checkpoint_path, "latest_checkpoint.pth"),
        ]
        for candidate in candidates:
            if os.path.exists(candidate):
                return candidate
        raise FileNotFoundError(f"No checkpoint found in directory: {checkpoint_path}")

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    return checkpoint_path


def load_checkpoint(checkpoint_path: str, device: torch.device):
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        return checkpoint["model_state_dict"], checkpoint.get("args", {})

    return checkpoint, {}


def strip_module_prefix(state_dict):
    if not state_dict:
        return state_dict

    if all(key.startswith("module.") for key in state_dict.keys()):
        return {key[len("module."):]: value for key, value in state_dict.items()}

    return state_dict


def save_prediction(prob_map: np.ndarray, output_name: str, meta: Dict, args):
    orig_h, orig_w = meta["orig_size"]
    if prob_map.shape[:2] != (orig_h, orig_w):
        prob_map = cv2.resize(prob_map, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

    binary = (prob_map > args.threshold).astype(np.uint8) * 255
    mask_path = os.path.join(args.output_dir, "masks", output_name)
    cv2.imwrite(mask_path, binary)

    if args.save_prob:
        prob_uint8 = np.clip(prob_map * 255.0, 0, 255).astype(np.uint8)
        prob_path = os.path.join(args.output_dir, "prob_maps", output_name)
        cv2.imwrite(prob_path, prob_uint8)


def save_overlay(prob_map: np.ndarray, meta: Dict, output_name: str, args):
    if not args.save_overlay:
        return

    image_path = meta.get("image_path")
    if not image_path or not os.path.exists(image_path):
        return

    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        return

    if prob_map.shape[:2] != image.shape[:2]:
        prob_map = cv2.resize(prob_map, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)

    binary = (prob_map > args.threshold).astype(np.uint8)
    color = np.zeros_like(image)
    color[:, :, 2] = binary * 255
    overlay = cv2.addWeighted(image, 0.75, color, 0.25, 0.0)
    overlay_path = os.path.join(args.output_dir, "overlays", output_name)
    cv2.imwrite(overlay_path, overlay)


def prepare_output_dirs(args):
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "masks"), exist_ok=True)
    if args.save_prob:
        os.makedirs(os.path.join(args.output_dir, "prob_maps"), exist_ok=True)
    if args.save_overlay:
        os.makedirs(os.path.join(args.output_dir, "overlays"), exist_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Run inference on the dataset test split without resizing images.")
    parser.add_argument("--data_root", type=str, required=True, help="Dataset root containing images/, masks/, and test split file.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint file or experiment directory.")
    parser.add_argument("--output_dir", type=str, default=None, help="Directory for saved predictions.")
    parser.add_argument("--image_size", type=int, default=256, help="Deprecated compatibility option. Ignored in no-resize test mode.")
    parser.add_argument("--image_height", type=int, default=None, help="Deprecated compatibility option. Ignored in no-resize test mode.")
    parser.add_argument("--image_width", type=int, default=None, help="Deprecated compatibility option. Ignored in no-resize test mode.")
    parser.add_argument("--test_pad_stride", type=int, default=32, help="Pad test images to a multiple of this stride, then crop predictions back to original size.")
    parser.add_argument("--batch_size", type=int, default=1, help="Inference batch size. Use 1 for mixed-size datasets if memory is tight.")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--d_model", type=int, default=None, help="Model width. Defaults to checkpoint args if available, otherwise 64.")
    parser.add_argument("--save_prob", action="store_true", help="Also save probability maps scaled to 0-255.")
    parser.add_argument("--save_overlay", action="store_true", help="Also save red overlays on original images.")
    parser.add_argument("--save_original_size", action="store_true", help="Deprecated compatibility option. Predictions are already saved at original size.")
    parser.add_argument("--device", type=str, default=None, help="Optional device, e.g. cuda or cpu.")
    args = parser.parse_args()

    checkpoint_path = resolve_checkpoint(args.checkpoint)
    if args.output_dir is None:
        args.output_dir = os.path.join(os.path.dirname(checkpoint_path), "test_predictions")

    prepare_output_dirs(args)

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    state_dict, checkpoint_args = load_checkpoint(checkpoint_path, device)
    state_dict = strip_module_prefix(state_dict)

    d_model = args.d_model
    if d_model is None:
        d_model = int(checkpoint_args.get("d_model", 64))

    model = SmallTargetDetectorFinal(
        d_model=d_model,
        use_enhanced_model=checkpoint_args.get("use_enhanced_model", True),
    ).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    dataset = FinalDataset(
        data_root=args.data_root,
        split="test",
        augment=False,
        augment_config=AugmentConfig(),
        test_pad_stride=args.test_pad_stride,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    metrics = RunningMaskMetrics()
    saved = 0

    print(f"Data Root: {args.data_root}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Output Dir: {args.output_dir}")
    print(f"Device: {device}")
    print(f"Test Images: {len(dataset)}")
    print(f"Eval Mode: no resize | Pad Stride: {args.test_pad_stride} | Threshold: {args.threshold}")

    with torch.no_grad():
        for images, masks, metas in tqdm(loader, desc="Infer"):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            outputs = model(images)
            probs = outputs["pred_refined_masks"].sigmoid()

            for sample_idx, meta in enumerate(metas):
                orig_h, orig_w = meta["orig_size"]
                prob_crop = probs[sample_idx:sample_idx + 1, :, :orig_h, :orig_w]
                mask_crop = masks[sample_idx:sample_idx + 1, :, :orig_h, :orig_w]

                metrics.update(prob_crop, mask_crop, args.threshold)

                prob_np = prob_crop.squeeze().detach().cpu().numpy()
                output_name = os.path.splitext(meta["filename"])[0] + ".png"
                save_prediction(prob_np, output_name, meta, args)
                save_overlay(prob_np, meta, output_name, args)
                saved += 1

    summary = {
        "data_root": args.data_root,
        "checkpoint": checkpoint_path,
        "output_dir": args.output_dir,
        "num_images": len(dataset),
        "num_saved": saved,
        "threshold": args.threshold,
        "eval_mode": "no_resize_pad_crop",
        "test_pad_stride": args.test_pad_stride,
        "saved_original_size": True,
        "d_model": d_model,
        "metrics": metrics.to_dict(),
    }
    with open(os.path.join(args.output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved {saved} masks to: {os.path.join(args.output_dir, 'masks')}")
    print("Metrics:", json.dumps(summary["metrics"], indent=2))


if __name__ == "__main__":
    main()
