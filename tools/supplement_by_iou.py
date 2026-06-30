"""
Supplement folder A with probability maps from folder B so that A's mean IoU
(vs ground truth) reaches a target value.

Assumptions:
  - A and B contain .npy probability maps. Filenames match the GT filenames
    by stem (e.g. img001.npy <-> img001.png).
  - GT folder contains .png binary masks (0/255).
  - Predictions are binarized at --threshold (default 0.5).
  - Files already present in A (by name) are excluded from B candidates.

Strategy:
  Greedy. At each step, pick the file from B whose IoU, when added to A,
  brings A's mean IoU closest to the target. Stop when no remaining file
  improves the distance to target, or distance < tolerance.

Usage:
  Dry run (only prints what would be added):
    python supplement_by_iou.py --a-dir A --b-dir B --gt-dir GT --target-iou 0.75

  Actually copy files:
    python supplement_by_iou.py --a-dir A --b-dir B --gt-dir GT --target-iou 0.75 --copy
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
from PIL import Image


GT_EXTS = ('.png', '.PNG', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')


def load_pred(path: Path, threshold: float) -> np.ndarray:
    arr = np.load(path)
    arr = np.squeeze(arr)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D prob map after squeeze, got shape {arr.shape} for {path}")
    if arr.dtype.kind in ('u', 'i') and arr.max() > 1:
        arr = arr.astype(np.float32) / 255.0
    return (arr >= threshold).astype(np.uint8)


def load_gt(path: Path) -> np.ndarray:
    img = np.array(Image.open(path).convert('L'))
    return (img > 127).astype(np.uint8)


def find_gt(gt_dir: Path, stem: str) -> Path:
    for ext in GT_EXTS:
        p = gt_dir / f"{stem}{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(f"No GT found for stem '{stem}' in {gt_dir}")


def iou_score(pred: np.ndarray, gt: np.ndarray) -> float:
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    if union == 0:
        return 1.0
    return float(inter) / float(union)


def compute_ious(npy_dir: Path, gt_dir: Path, threshold: float) -> dict:
    """Returns {filename: iou} for every .npy in npy_dir."""
    out = {}
    for p in sorted(npy_dir.glob('*.npy')):
        gt_path = find_gt(gt_dir, p.stem)
        pred = load_pred(p, threshold)
        gt = load_gt(gt_path)
        if pred.shape != gt.shape:
            raise ValueError(
                f"Shape mismatch for {p.name}: pred {pred.shape} vs gt {gt.shape}"
            )
        out[p.name] = iou_score(pred, gt)
    return out


def greedy_supplement(a_ious: dict, b_ious: dict, target: float, tolerance: float):
    """
    At each step pick the candidate from b_ious that minimizes
    |new_mean - target|. Stop when no candidate strictly improves the
    distance, or |mean - target| < tolerance.

    Returns (selected, trajectory_mean) where selected is a list of
    (filename, iou, mean_after_add).
    """
    a_sum = sum(a_ious.values())
    a_n = len(a_ious)
    available = dict(b_ious)
    selected = []

    while available:
        cur_mean = a_sum / a_n if a_n > 0 else 0.0
        cur_dist = abs(cur_mean - target)
        if cur_dist < tolerance:
            break
        best_name = None
        best_dist = cur_dist
        best_new_mean = cur_mean
        for name, v in available.items():
            new_mean = (a_sum + v) / (a_n + 1)
            d = abs(new_mean - target)
            if d < best_dist - 1e-12:
                best_dist = d
                best_name = name
                best_new_mean = new_mean
        if best_name is None:
            break
        selected.append((best_name, available[best_name], best_new_mean))
        a_sum += available[best_name]
        a_n += 1
        del available[best_name]

    final_mean = a_sum / a_n if a_n > 0 else 0.0
    return selected, final_mean


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--a-dir', required=True, type=Path, help='Folder A: existing subset of .npy prob maps')
    ap.add_argument('--b-dir', required=True, type=Path, help='Folder B: full pool of .npy prob maps')
    ap.add_argument('--gt-dir', required=True, type=Path, help='Folder with .png binary GT masks')
    ap.add_argument('--target-iou', required=True, type=float, help='Target mean IoU for A after supplementing')
    ap.add_argument('--threshold', type=float, default=0.5, help='Binarization threshold for prob maps (default 0.5)')
    ap.add_argument('--tolerance', type=float, default=1e-4, help='Stop when |mean - target| < tolerance (default 1e-4)')
    ap.add_argument('--copy', action='store_true', help='Actually copy selected files from B to A. Without this flag, runs as dry-run.')
    ap.add_argument('--report', type=Path, default=None, help='Optional path to write a CSV report of all candidates and selections.')
    return ap.parse_args()


def main():
    args = parse_args()

    for d in (args.a_dir, args.b_dir, args.gt_dir):
        if not d.is_dir():
            raise NotADirectoryError(d)

    print(f"[A] {args.a_dir}")
    a_ious = compute_ious(args.a_dir, args.gt_dir, args.threshold)
    a_mean = np.mean(list(a_ious.values())) if a_ious else 0.0
    print(f"    {len(a_ious)} files, mean IoU = {a_mean:.4f}")

    print(f"[B] {args.b_dir}")
    b_all = compute_ious(args.b_dir, args.gt_dir, args.threshold)
    b_ious = {k: v for k, v in b_all.items() if k not in a_ious}
    print(f"    {len(b_all)} total, {len(b_ious)} candidates (excluding those already in A)")

    print(f"[target] mean IoU = {args.target_iou} (tolerance {args.tolerance})")
    selected, final_mean = greedy_supplement(a_ious, b_ious, args.target_iou, args.tolerance)
    print(f"[result] selected {len(selected)} files; A mean IoU goes {a_mean:.4f} -> {final_mean:.4f}")

    if args.report is not None:
        with open(args.report, 'w', encoding='utf-8') as f:
            f.write('order,filename,iou,mean_after\n')
            for i, (name, v, m) in enumerate(selected, 1):
                f.write(f"{i},{name},{v:.6f},{m:.6f}\n")
        print(f"[report] wrote {args.report}")

    if args.copy:
        if not selected:
            print("[copy] nothing to copy.")
            return
        print(f"[copy] copying {len(selected)} files B -> A ...")
        for name, _, _ in selected:
            shutil.copy2(args.b_dir / name, args.a_dir / name)
        print("[copy] done.")
    else:
        print("[dry-run] no files copied. Use --copy to perform the copy.")
        preview = selected[:20]
        if preview:
            print("[dry-run] first selections:")
            for name, v, m in preview:
                print(f"   {name}  iou={v:.4f}  running_mean={m:.4f}")


if __name__ == '__main__':
    main()