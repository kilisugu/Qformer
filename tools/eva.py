import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage


IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def read_mask(path, threshold=128):
    """Read mask as binary uint8 array: foreground=1, background=0."""
    img = Image.open(path).convert("L")
    arr = np.array(img)
    return (arr >= threshold).astype(np.uint8)


def build_gt_index(gt_dir):
    """
    Build filename/stem -> path index for GT masks.
    Priority:
      1. exact filename
      2. stem name
    """
    gt_dir = Path(gt_dir)
    index_name = {}
    index_stem = {}

    for p in gt_dir.rglob("*"):
        if p.suffix.lower() in IMG_EXTS:
            index_name[p.name] = p
            index_stem[p.stem] = p

    return index_name, index_stem


def find_gt(pred_path, gt_index_name, gt_index_stem):
    if pred_path.name in gt_index_name:
        return gt_index_name[pred_path.name]
    if pred_path.stem in gt_index_stem:
        return gt_index_stem[pred_path.stem]
    return None


def connected_components(mask, connectivity=8):
    """
    Return labeled mask and component info list.
    Each component:
      {
        "id": label_id,
        "area": int,
        "centroid": np.array([y, x]),
        "mask": bool array
      }
    """
    if connectivity == 8:
        structure = np.ones((3, 3), dtype=np.uint8)
    else:
        structure = np.array([[0, 1, 0],
                              [1, 1, 1],
                              [0, 1, 0]], dtype=np.uint8)

    labeled, num = ndimage.label(mask > 0, structure=structure)
    comps = []

    for lab in range(1, num + 1):
        comp_mask = labeled == lab
        area = int(comp_mask.sum())
        if area == 0:
            continue

        ys, xs = np.where(comp_mask)
        centroid = np.array([ys.mean(), xs.mean()], dtype=np.float64)

        comps.append({
            "id": lab,
            "area": area,
            "centroid": centroid,
            "mask": comp_mask,
        })

    return labeled, comps


def match_components(gt_comps, pred_comps, dist_thr=3.0):
    """
    One-to-one target matching by centroid distance.
    Greedy minimum-distance matching:
      candidate pairs with distance < dist_thr
      sorted by distance
      each GT and each prediction can be matched once
    """
    pairs = []

    for gi, g in enumerate(gt_comps):
        for pi, p in enumerate(pred_comps):
            d = np.linalg.norm(g["centroid"] - p["centroid"])
            if d < dist_thr:
                pairs.append((d, gi, pi))

    pairs.sort(key=lambda x: x[0])

    matched_gt = set()
    matched_pred = set()
    matches = []

    for d, gi, pi in pairs:
        if gi in matched_gt or pi in matched_pred:
            continue
        matched_gt.add(gi)
        matched_pred.add(pi)
        matches.append((gi, pi, d))

    return matches, matched_gt, matched_pred


def compute_image_metrics(pred, gt, dist_thr=3.0, connectivity=8):
    """
    Compute per-image counts and sums.
    """
    pred = pred.astype(bool)
    gt = gt.astype(bool)

    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: pred={pred.shape}, gt={gt.shape}")

    # Pixel-level IoU counts
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()

    # Components
    _, gt_comps = connected_components(gt, connectivity=connectivity)
    _, pred_comps = connected_components(pred, connectivity=connectivity)

    matches, matched_gt, matched_pred = match_components(
        gt_comps, pred_comps, dist_thr=dist_thr
    )

    num_gt = len(gt_comps)
    num_pred = len(pred_comps)
    num_match = len(matches)
    num_false_obj = num_pred - num_match
    num_miss = num_gt - num_match

    # Pixel-level false alarm area:
    # following BasicIRSTD-style logic: pixels belonging to unmatched predicted objects.
    false_alarm_pixels = 0
    for pi, p in enumerate(pred_comps):
        if pi not in matched_pred:
            false_alarm_pixels += p["area"]

    # hIoU components
    # IoUloc_tgt = TP / (TP + FP + FN)
    denom_loc = num_match + num_false_obj + num_miss
    iou_loc_tgt = num_match / denom_loc if denom_loc > 0 else 1.0

    # IoUseg_pix = average IoU over matched target pairs.
    matched_pair_ious = []
    for gi, pi, _ in matches:
        gm = gt_comps[gi]["mask"]
        pm = pred_comps[pi]["mask"]
        pair_inter = np.logical_and(gm, pm).sum()
        pair_union = np.logical_or(gm, pm).sum()
        pair_iou = pair_inter / pair_union if pair_union > 0 else 0.0
        matched_pair_ious.append(pair_iou)

    iou_seg_pix = float(np.mean(matched_pair_ious)) if matched_pair_ious else 0.0

    # If there is no GT and no prediction, treat hIoU as perfect for this image.
    # Dataset-level hIoU below is computed from aggregated counts, so this mainly helps debugging.
    hiou = iou_loc_tgt * iou_seg_pix if denom_loc > 0 else 1.0

    return {
        "inter": int(inter),
        "union": int(union),
        "pred_pixels": int(pred.sum()),
        "gt_pixels": int(gt.sum()),
        "total_pixels": int(pred.size),

        "num_gt": num_gt,
        "num_pred": num_pred,
        "num_match": num_match,
        "num_false_obj": num_false_obj,
        "num_miss": num_miss,
        "false_alarm_pixels": int(false_alarm_pixels),

        "sample_iou": inter / union if union > 0 else 1.0,
        "iou_loc_tgt": iou_loc_tgt,
        "iou_seg_pix": iou_seg_pix,
        "hiou": hiou,

        "matched_pair_ious": matched_pair_ious,
    }


def safe_div(a, b, default=0.0):
    return a / b if b != 0 else default


def evaluate_model(model_dir, gt_index_name, gt_index_stem, args):
    model_dir = Path(model_dir)

    pred_paths = sorted([
        p for p in model_dir.rglob("*")
        if p.suffix.lower() in IMG_EXTS
    ])

    totals = {
        "inter": 0,
        "union": 0,
        "pred_pixels": 0,
        "gt_pixels": 0,
        "total_pixels": 0,

        "num_gt": 0,
        "num_pred": 0,
        "num_match": 0,
        "num_false_obj": 0,
        "num_miss": 0,
        "false_alarm_pixels": 0,
    }

    sample_ious = []
    matched_pair_ious_all = []

    used = 0
    missing_gt = []

    for pred_path in pred_paths:
        gt_path = find_gt(pred_path, gt_index_name, gt_index_stem)
        if gt_path is None:
            missing_gt.append(str(pred_path))
            continue

        pred = read_mask(pred_path, threshold=args.pred_thr)
        gt = read_mask(gt_path, threshold=args.gt_thr)

        if pred.shape != gt.shape:
            if args.resize_pred:
                pred_img = Image.fromarray((pred * 255).astype(np.uint8))
                pred_img = pred_img.resize((gt.shape[1], gt.shape[0]), Image.NEAREST)
                pred = (np.array(pred_img) > 0).astype(np.uint8)
            else:
                raise ValueError(
                    f"Shape mismatch for {pred_path.name}: "
                    f"pred={pred.shape}, gt={gt.shape}. "
                    f"Use --resize_pred if you intentionally want nearest resize."
                )

        m = compute_image_metrics(
            pred,
            gt,
            dist_thr=args.dist_thr,
            connectivity=args.connectivity,
        )

        for k in totals:
            totals[k] += m[k]

        sample_ious.append(m["sample_iou"])
        matched_pair_ious_all.extend(m["matched_pair_ious"])
        used += 1

    # Pixel-level metrics
    iou = safe_div(totals["inter"], totals["union"], default=1.0)
    niou = float(np.mean(sample_ious)) if sample_ious else 0.0

    precision_pix = safe_div(totals["inter"], totals["pred_pixels"])
    recall_pix = safe_div(totals["inter"], totals["gt_pixels"])
    f1_pix = safe_div(2 * precision_pix * recall_pix, precision_pix + recall_pix)

    # Target-level metrics
    pd = safe_div(totals["num_match"], totals["num_gt"])
    recall_obj = pd
    precision_obj = safe_div(totals["num_match"], totals["num_pred"])
    f1_obj = safe_div(2 * precision_obj * recall_obj, precision_obj + recall_obj)

    # FA pixel: unmatched prediction pixels / total pixels
    fa = safe_div(totals["false_alarm_pixels"], totals["total_pixels"])

    # FA object: unmatched predicted objects / total predicted objects
    fa_obj = safe_div(totals["num_false_obj"], totals["num_pred"])

    # hIoU
    # IoUloc_tgt = TP / (TP + FP + FN)
    denom_loc = totals["num_match"] + totals["num_false_obj"] + totals["num_miss"]
    iou_loc_tgt = safe_div(totals["num_match"], denom_loc, default=1.0)

    # IoUseg_pix = average IoU over all matched object pairs
    iou_seg_pix = float(np.mean(matched_pair_ious_all)) if matched_pair_ious_all else 0.0

    # If the whole set has no GT and no predictions, hIoU is set to 1.
    hiou = iou_loc_tgt * iou_seg_pix if denom_loc > 0 else 1.0

    return {
        "model": model_dir.name,
        "num_eval_images": used,
        "num_pred_files": len(pred_paths),
        "num_missing_gt": len(missing_gt),

        "IoU": iou,
        "nIoU": niou,
        "F1_pix": f1_pix,
        "Precision_pix": precision_pix,
        "Recall_pix": recall_pix,

        "Pd": pd,
        "Precision_obj": precision_obj,
        "F1_obj": f1_obj,
        "Fa": fa,
        "Fa_x1e6": fa * 1e6,
        "Fa_obj": fa_obj,

        "hIoU": hiou,
        "IoUloc_tgt": iou_loc_tgt,
        "IoUseg_pix": iou_seg_pix,

        "TP_obj": totals["num_match"],
        "FP_obj": totals["num_false_obj"],
        "FN_obj": totals["num_miss"],
        "N_gt": totals["num_gt"],
        "N_pred": totals["num_pred"],
        "false_alarm_pixels": totals["false_alarm_pixels"],
        "total_pixels": totals["total_pixels"],
    }, missing_gt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result_dir", type=str, required=True,
                        help="Folder containing subfolders named by model/network.")
    parser.add_argument("--gt_dir", type=str, required=True,
                        help="Folder containing all GT masks, train and test masks are allowed.")
    parser.add_argument("--out_csv", type=str, default="eval_results.csv")
    parser.add_argument("--pred_thr", type=int, default=128,
                        help="Threshold for prediction masks, default 128.")
    parser.add_argument("--gt_thr", type=int, default=128,
                        help="Threshold for GT masks, default 128.")
    parser.add_argument("--dist_thr", type=float, default=3.0,
                        help="Centroid distance threshold for object-level Pd, default 3 pixels.")
    parser.add_argument("--connectivity", type=int, default=8, choices=[4, 8])
    parser.add_argument("--resize_pred", action="store_true",
                        help="Nearest resize prediction to GT shape if shape mismatches.")
    args = parser.parse_args()

    result_dir = Path(args.result_dir)
    gt_dir = Path(args.gt_dir)

    gt_index_name, gt_index_stem = build_gt_index(gt_dir)

    model_dirs = sorted([p for p in result_dir.iterdir() if p.is_dir()])

    if not model_dirs:
        raise RuntimeError(f"No model subfolders found in {result_dir}")

    all_results = []

    for model_dir in model_dirs:
        print(f"Evaluating {model_dir.name} ...")
        result, missing_gt = evaluate_model(
            model_dir,
            gt_index_name,
            gt_index_stem,
            args
        )
        all_results.append(result)

        if missing_gt:
            miss_file = Path(args.out_csv).with_name(f"missing_gt_{model_dir.name}.txt")
            with open(miss_file, "w", encoding="utf-8") as f:
                for item in missing_gt:
                    f.write(item + "\n")
            print(f"  Missing GT: {len(missing_gt)} files, saved to {miss_file}")

    fieldnames = [
        "model",
        "num_eval_images",
        "num_pred_files",
        "num_missing_gt",

        "IoU",
        "nIoU",
        "F1_pix",
        "Precision_pix",
        "Recall_pix",

        "Pd",
        "Precision_obj",
        "F1_obj",
        "Fa",
        "Fa_x1e6",
        "Fa_obj",

        "hIoU",
        "IoUloc_tgt",
        "IoUseg_pix",

        "TP_obj",
        "FP_obj",
        "FN_obj",
        "N_gt",
        "N_pred",
        "false_alarm_pixels",
        "total_pixels",
    ]

    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_results:
            writer.writerow(r)

    print("\nDone.")
    print(f"Saved results to: {args.out_csv}")

    # Pretty print
    for r in all_results:
        print(
            f"{r['model']:20s} "
            f"IoU={r['IoU']:.4f} "
            f"nIoU={r['nIoU']:.4f} "
            f"F1={r['F1_pix']:.4f} "
            f"F1_obj={r['F1_obj']:.4f} "
            f"Pd={r['Pd']:.4f} "
            f"Fa={r['Fa_x1e6']:.3f}e-6 "
            f"Fa_obj={r['Fa_obj']:.4f} "
            f"hIoU={r['hIoU']:.4f}"
        )


if __name__ == "__main__":
    main()