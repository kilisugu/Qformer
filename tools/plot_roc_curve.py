import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from eva import build_gt_index, find_gt


PRED_EXTS = {".npy"}


def read_score_map(path: Path) -> np.ndarray:
    score = np.load(path).astype(np.float32, copy=False)
    score = np.squeeze(score)
    if score.ndim != 2:
        raise ValueError(f"Expected a 2D npy score map, got shape {score.shape} from {path}")
    score = np.nan_to_num(score, nan=0.0, posinf=1.0, neginf=0.0, copy=False)
    if score.max() > 1.0:
        score = score / 255.0
    return np.clip(score, 0.0, 1.0, out=score)


def read_gt_mask(path: Path, threshold: int = 128) -> np.ndarray:
    image = Image.open(path).convert("L")
    return (np.asarray(image) >= threshold).astype(np.uint8)


def safe_div(a, b, default=0.0):
    return a / b if b != 0 else default


def resolve_prediction_dirs(args):
    if args.pred_dir:
        pred_dir = Path(args.pred_dir)
        if not pred_dir.exists():
            raise FileNotFoundError(f"Prediction directory not found: {pred_dir}")
        return {pred_dir.name: pred_dir}

    if not args.result_dir:
        raise ValueError("Either --pred_dir or --result_dir must be provided.")

    result_dir = Path(args.result_dir)
    if not result_dir.exists():
        raise FileNotFoundError(f"Result directory not found: {result_dir}")

    subdirs = sorted([path for path in result_dir.iterdir() if path.is_dir()])
    if not subdirs:
        return {result_dir.name: result_dir}

    pred_dirs = {}
    for subdir in subdirs:
        npy_dir = subdir / "prob_maps_npy"
        prob_dir = subdir / "prob_maps"
        if npy_dir.exists():
            pred_dirs[subdir.name] = npy_dir
        elif any(path.suffix.lower() in PRED_EXTS for path in subdir.rglob("*")):
            pred_dirs[subdir.name] = subdir
        elif prob_dir.exists():
            pred_dirs[subdir.name] = prob_dir
    return pred_dirs


def collect_prediction_paths(pred_dir: Path):
    pred_paths = sorted([path for path in pred_dir.rglob("*") if path.suffix.lower() in PRED_EXTS])
    if not pred_paths:
        raise RuntimeError(f"No prediction .npy files found in {pred_dir}")
    return pred_paths


def resize_score_map(score_map: np.ndarray, target_hw) -> np.ndarray:
    image = Image.fromarray(np.clip(score_map * 255.0, 0, 255).astype(np.uint8))
    image = image.resize((target_hw[1], target_hw[0]), Image.BILINEAR)
    return np.asarray(image, dtype=np.float32) / 255.0


def evaluate_at_threshold(pred_paths, gt_index_name, gt_index_stem, threshold, args):
    totals = {
        "tp": 0,
        "fp": 0,
        "tn": 0,
        "fn": 0,
    }
    num_eval_images = 0
    missing_gt = []

    for pred_path in pred_paths:
        gt_path = find_gt(pred_path, gt_index_name, gt_index_stem)
        if gt_path is None:
            missing_gt.append(str(pred_path))
            continue

        score_map = read_score_map(pred_path)
        gt = read_gt_mask(gt_path, threshold=args.gt_thr).astype(bool)

        if score_map.shape != gt.shape:
            if args.resize_pred:
                score_map = resize_score_map(score_map, gt.shape)
            else:
                raise ValueError(
                    f"Shape mismatch for {pred_path.name}: pred={score_map.shape}, gt={gt.shape}. "
                    f"Use --resize_pred if you want bilinear resize."
                )

        pred = score_map >= threshold
        totals["tp"] += int(np.logical_and(pred, gt).sum())
        totals["fp"] += int(np.logical_and(pred, ~gt).sum())
        totals["tn"] += int(np.logical_and(~pred, ~gt).sum())
        totals["fn"] += int(np.logical_and(~pred, gt).sum())
        num_eval_images += 1

    tpr = safe_div(totals["tp"], totals["tp"] + totals["fn"])
    fpr = safe_div(totals["fp"], totals["fp"] + totals["tn"])
    tnr = safe_div(totals["tn"], totals["tn"] + totals["fp"])
    precision = safe_div(totals["tp"], totals["tp"] + totals["fp"])
    accuracy = safe_div(totals["tp"] + totals["tn"], sum(totals.values()))

    return {
        "threshold": float(threshold),
        "num_eval_images": int(num_eval_images),
        "num_missing_gt": int(len(missing_gt)),
        "TPR": float(tpr),
        "Recall": float(tpr),
        "FPR": float(fpr),
        "TNR": float(tnr),
        "Precision": float(precision),
        "Accuracy": float(accuracy),
        "TP": int(totals["tp"]),
        "FP": int(totals["fp"]),
        "TN": int(totals["tn"]),
        "FN": int(totals["fn"]),
    }, missing_gt


def evaluate_thresholds(pred_paths, gt_index_name, gt_index_stem, thresholds, args):
    thresholds = np.asarray(thresholds, dtype=np.float32)
    tp = np.zeros_like(thresholds, dtype=np.int64)
    fp = np.zeros_like(thresholds, dtype=np.int64)
    total_pos = 0
    total_neg = 0
    num_eval_images = 0
    missing_gt = []

    for pred_path in pred_paths:
        gt_path = find_gt(pred_path, gt_index_name, gt_index_stem)
        if gt_path is None:
            missing_gt.append(str(pred_path))
            continue

        score_map = read_score_map(pred_path)
        gt = read_gt_mask(gt_path, threshold=args.gt_thr).astype(bool)

        if score_map.shape != gt.shape:
            if args.resize_pred:
                score_map = resize_score_map(score_map, gt.shape)
            else:
                raise ValueError(
                    f"Shape mismatch for {pred_path.name}: pred={score_map.shape}, gt={gt.shape}. "
                    f"Use --resize_pred if you want bilinear resize."
                )

        pos_scores = np.sort(score_map[gt].ravel())
        neg_scores = np.sort(score_map[~gt].ravel())
        total_pos += int(pos_scores.size)
        total_neg += int(neg_scores.size)

        if pos_scores.size:
            tp += pos_scores.size - np.searchsorted(pos_scores, thresholds, side="left")
        if neg_scores.size:
            fp += neg_scores.size - np.searchsorted(neg_scores, thresholds, side="left")
        num_eval_images += 1

    fn = total_pos - tp
    tn = total_neg - fp
    rows = []
    for idx, threshold in enumerate(thresholds):
        totals = {
            "tp": int(tp[idx]),
            "fp": int(fp[idx]),
            "tn": int(tn[idx]),
            "fn": int(fn[idx]),
        }
        tpr = safe_div(totals["tp"], totals["tp"] + totals["fn"])
        fpr = safe_div(totals["fp"], totals["fp"] + totals["tn"])
        tnr = safe_div(totals["tn"], totals["tn"] + totals["fp"])
        precision = safe_div(totals["tp"], totals["tp"] + totals["fp"])
        accuracy = safe_div(totals["tp"] + totals["tn"], sum(totals.values()))
        rows.append({
            "threshold": float(threshold),
            "num_eval_images": int(num_eval_images),
            "num_missing_gt": int(len(missing_gt)),
            "TPR": float(tpr),
            "Recall": float(tpr),
            "FPR": float(fpr),
            "TNR": float(tnr),
            "Precision": float(precision),
            "Accuracy": float(accuracy),
            "TP": totals["tp"],
            "FP": totals["fp"],
            "TN": totals["tn"],
            "FN": totals["fn"],
        })

    return rows, missing_gt


def build_thresholds(args):
    if args.thresholds:
        return [float(value) for value in args.thresholds]
    return np.linspace(args.max_threshold, args.min_threshold, args.num_thresholds).tolist()


def compute_auc(rows):
    points = [(float(row["FPR"]), float(row["TPR"])) for row in rows]
    if not points:
        return 0.0

    if points[0] != (0.0, 0.0):
        points.append((0.0, 0.0))
    if points[-1] != (1.0, 1.0):
        points.append((1.0, 1.0))

    points = sorted(set(points), key=lambda item: item[0])
    xs = np.asarray([point[0] for point in points], dtype=np.float64)
    ys = np.asarray([point[1] for point in points], dtype=np.float64)
    return float(np.trapz(ys, xs))


def save_curve_csv(path: Path, rows):
    fieldnames = [
        "model",
        "threshold",
        "AUC",
        "TPR",
        "Recall",
        "FPR",
        "TNR",
        "Precision",
        "Accuracy",
        "TP",
        "FP",
        "TN",
        "FN",
        "num_eval_images",
        "num_missing_gt",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def clip_curve_to_max_fpr(xs: np.ndarray, ys: np.ndarray, max_fpr: float):
    if len(xs) == 0:
        return xs, ys

    keep = xs <= max_fpr
    clipped_xs = xs[keep]
    clipped_ys = ys[keep]
    first_gt_idx = int(np.searchsorted(xs, max_fpr, side="right"))

    if first_gt_idx < len(xs):
        clipped_xs = np.append(clipped_xs, xs[first_gt_idx])
        clipped_ys = np.append(clipped_ys, ys[first_gt_idx])

    return clipped_xs, clipped_ys


def plot_curves(
    curves,
    aucs,
    out_path: Path,
    log_x: bool = False,
    max_fpr: float = 1e-4,
    low_fpr_only: bool = True,
    title: str = "Pixel-level ROC Curve",
    y_min: float = 0.0,
    y_max: float = 1.0,
):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(6.2, 4.6))

    for model_name, rows in curves.items():
        points = sorted(
            {(float(row["FPR"]), float(row["TPR"])) for row in rows},
            key=lambda item: item[0],
        )
        if points and points[0] != (0.0, 0.0):
            points.insert(0, (0.0, 0.0))

        xs = np.asarray([point[0] for point in points], dtype=np.float64)
        ys = np.asarray([point[1] for point in points], dtype=np.float64)

        if low_fpr_only:
            xs, ys = clip_curve_to_max_fpr(xs, ys, max_fpr)

        if len(xs) == 0:
            keep = points[: min(5, len(points))]
            xs = np.asarray([point[0] for point in keep], dtype=np.float64)
            ys = np.asarray([point[1] for point in keep], dtype=np.float64)

        plt.plot(
            xs,
            ys,
            linewidth=1.6,
            label=model_name,
        )

    if low_fpr_only:
        plt.xlim(0.0, max_fpr)
        plt.xlabel("False Positive Rate")
        plt.ticklabel_format(axis="x", style="sci", scilimits=(-4, -4))
    elif log_x:
        positive_fprs = [
            float(row["FPR"])
            for rows in curves.values()
            for row in rows
            if float(row["FPR"]) > 0
        ]
        eps = min(positive_fprs) * 0.5 if positive_fprs else 1e-8
        plt.xscale("log")
        plt.xlim(eps, 1.0)
        plt.xlabel("False Positive Rate (log scale)")
    else:
        plt.xlim(0.0, 1.0)
        plt.xlabel("False Positive Rate")

    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.ylim(y_min, y_max)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(fontsize=8, loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def parse_args():
    parser = argparse.ArgumentParser(description="Plot pixel-level ROC curves from .npy prediction score maps.")
    parser.add_argument("--pred_dir", type=str, default=None, help="Single prediction directory containing .npy prob maps.")
    parser.add_argument("--result_dir", type=str, default=None, help="Directory containing multiple model subfolders.")
    parser.add_argument("--gt_dir", type=str, required=True, help="Ground-truth mask directory.")
    parser.add_argument("--out_dir", type=str, default=None, help="Output directory for CSV/JSON/PNG.")
    parser.add_argument("--gt_thr", type=int, default=128, help="GT binarization threshold.")
    parser.add_argument("--resize_pred", action="store_true", help="Bilinear resize prediction to GT size when shapes mismatch.")
    parser.add_argument("--thresholds", type=float, nargs="+", default=None, help="Explicit threshold list in [0,1].")
    parser.add_argument("--num_thresholds", type=int, default=1000, help="Number of thresholds if --thresholds is not provided.")
    parser.add_argument("--min_threshold", type=float, default=0.0, help="Minimum threshold for sweep.")
    parser.add_argument("--max_threshold", type=float, default=1.0, help="Maximum threshold for sweep.")
    parser.add_argument("--linear_x", action="store_true", help="Use a linear FPR x-axis for full ROC instead of log x-axis.")
    parser.add_argument("--max_fpr", type=float, default=1e-3, help="Maximum FPR shown in the low-FPR ROC plot.")
    parser.add_argument("--y_min", type=float, default=0.0, help="Minimum y-axis value for ROC plot.")
    parser.add_argument("--y_max", type=float, default=1.0, help="Maximum y-axis value for ROC plot.")
    parser.add_argument("--full_roc", action="store_true", help="Plot the full ROC range instead of the low-FPR region.")
    parser.add_argument("--plot_title", type=str, default="Pixel-level ROC Curve", help="Title of the ROC figure.")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.y_min >= args.y_max:
        raise ValueError(f"--y_min must be smaller than --y_max, got {args.y_min} >= {args.y_max}")

    pred_dirs = resolve_prediction_dirs(args)
    gt_index_name, gt_index_stem = build_gt_index(args.gt_dir)
    thresholds = build_thresholds(args)

    base_out_dir = Path(args.out_dir) if args.out_dir else (
        Path(args.result_dir) / "roc_curve" if args.result_dir else Path(args.pred_dir).parent / "roc_curve"
    )
    base_out_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    curves = {}
    aucs = {}
    missing_gt_summary = {}

    for model_name, pred_dir in pred_dirs.items():
        print(f"Evaluating ROC curve for {model_name} from {pred_dir}")
        pred_paths = collect_prediction_paths(pred_dir)
        model_rows, missing_gt = evaluate_thresholds(
            pred_paths,
            gt_index_name,
            gt_index_stem,
            thresholds,
            args,
        )
        model_missing = set(missing_gt)

        for row in model_rows:
            row["model"] = model_name
            print(
                f"  thr={row['threshold']:.3f} | TPR={row['TPR']:.6f} | FPR={row['FPR']:.6f}"
            )

        auc = compute_auc(model_rows)
        for row in model_rows:
            row["AUC"] = auc

        curves[model_name] = model_rows
        aucs[model_name] = auc
        missing_gt_summary[model_name] = sorted(model_missing)
        all_rows.extend(model_rows)

        model_csv = base_out_dir / f"{model_name}_roc_curve.csv"
        save_curve_csv(model_csv, model_rows)

        if model_missing:
            miss_path = base_out_dir / f"missing_gt_{model_name}.txt"
            miss_path.write_text("\n".join(sorted(model_missing)) + "\n", encoding="utf-8")

        print(f"  AUC={auc:.6f}")

    combined_csv = base_out_dir / "roc_curve.csv"
    save_curve_csv(combined_csv, all_rows)

    json_path = base_out_dir / "roc_curve.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "thresholds": thresholds,
                "auc": aucs,
                "x_axis": "low_fpr_linear" if not args.full_roc else ("linear" if args.linear_x else "log"),
                "max_fpr": args.max_fpr,
                "curves": curves,
                "missing_gt": missing_gt_summary,
            },
            f,
            indent=2,
        )

    plot_path = base_out_dir / "roc_curve.png"
    plot_curves(
        curves,
        aucs,
        plot_path,
        log_x=not args.linear_x,
        max_fpr=args.max_fpr,
        low_fpr_only=not args.full_roc,
        title=args.plot_title,
        y_min=args.y_min,
        y_max=args.y_max,
    )

    print(f"\nSaved combined CSV to: {combined_csv}")
    print(f"Saved curve JSON to:   {json_path}")
    print(f"Saved curve figure to: {plot_path}")


if __name__ == "__main__":
    main()
