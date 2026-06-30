import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from eva import IMG_EXTS, build_gt_index, compute_image_metrics, find_gt


def read_score_map(path: Path) -> np.ndarray:
    image = Image.open(path).convert("L")
    score = np.asarray(image, dtype=np.float32)
    if score.max() > 1.0:
        score = score / 255.0
    return np.clip(score, 0.0, 1.0)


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
        prob_dir = subdir / "prob_maps"
        mask_dir = subdir / "masks"
        if prob_dir.exists():
            pred_dirs[subdir.name] = prob_dir
        elif mask_dir.exists():
            pred_dirs[subdir.name] = mask_dir
        else:
            pred_dirs[subdir.name] = subdir
    return pred_dirs


def collect_prediction_paths(pred_dir: Path):
    pred_paths = sorted([path for path in pred_dir.rglob("*") if path.suffix.lower() in IMG_EXTS])
    if not pred_paths:
        raise RuntimeError(f"No prediction images found in {pred_dir}")
    return pred_paths


def resize_binary_mask(mask: np.ndarray, target_hw) -> np.ndarray:
    image = Image.fromarray((mask * 255).astype(np.uint8))
    image = image.resize((target_hw[1], target_hw[0]), Image.NEAREST)
    return (np.asarray(image) > 0).astype(np.uint8)


def evaluate_at_threshold(pred_paths, gt_index_name, gt_index_stem, threshold, args):
    totals = {
        "num_gt": 0,
        "num_pred": 0,
        "num_match": 0,
        "num_false_obj": 0,
        "num_miss": 0,
        "false_alarm_pixels": 0,
        "total_pixels": 0,
    }

    num_eval_images = 0
    missing_gt = []

    for pred_path in pred_paths:
        gt_path = find_gt(pred_path, gt_index_name, gt_index_stem)
        if gt_path is None:
            missing_gt.append(str(pred_path))
            continue

        score_map = read_score_map(pred_path)
        pred = (score_map >= threshold).astype(np.uint8)
        gt = read_gt_mask(gt_path, threshold=args.gt_thr)

        if pred.shape != gt.shape:
            if args.resize_pred:
                pred = resize_binary_mask(pred, gt.shape)
            else:
                raise ValueError(
                    f"Shape mismatch for {pred_path.name}: pred={pred.shape}, gt={gt.shape}. "
                    f"Use --resize_pred if you want nearest resize."
                )

        metrics = compute_image_metrics(
            pred,
            gt,
            dist_thr=args.dist_thr,
            connectivity=args.connectivity,
        )

        totals["num_gt"] += metrics["num_gt"]
        totals["num_pred"] += metrics["num_pred"]
        totals["num_match"] += metrics["num_match"]
        totals["num_false_obj"] += metrics["num_false_obj"]
        totals["num_miss"] += metrics["num_miss"]
        totals["false_alarm_pixels"] += metrics["false_alarm_pixels"]
        totals["total_pixels"] += metrics["total_pixels"]
        num_eval_images += 1

    pd = safe_div(totals["num_match"], totals["num_gt"])
    fa = safe_div(totals["false_alarm_pixels"], totals["total_pixels"])
    fa_x1e6 = fa * 1e6
    fa_obj = safe_div(totals["num_false_obj"], totals["num_pred"])

    return {
        "threshold": float(threshold),
        "num_eval_images": int(num_eval_images),
        "num_missing_gt": int(len(missing_gt)),
        "Pd": float(pd),
        "Pd_percent": float(pd * 100.0),
        "Fa": float(fa),
        "Fa_x1e6": float(fa_x1e6),
        "Fa_obj": float(fa_obj),
        "Fa_obj_x1e2": float(fa_obj * 100.0),
        "TP_obj": int(totals["num_match"]),
        "FP_obj": int(totals["num_false_obj"]),
        "FN_obj": int(totals["num_miss"]),
        "N_gt": int(totals["num_gt"]),
        "N_pred": int(totals["num_pred"]),
    }, missing_gt


def build_thresholds(args):
    if args.thresholds:
        return [float(value) for value in args.thresholds]

    return np.linspace(args.max_threshold, args.min_threshold, args.num_thresholds).tolist()


def save_curve_csv(csv_path: Path, rows):
    fieldnames = [
        "model",
        "threshold",
        "num_eval_images",
        "num_missing_gt",
        "Pd",
        "Pd_percent",
        "Fa",
        "Fa_x1e6",
        "Fa_obj",
        "Fa_obj_x1e2",
        "TP_obj",
        "FP_obj",
        "FN_obj",
        "N_gt",
        "N_pred",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def plot_curves(curves, out_path: Path, fa_axis: str = "Fa_x1e6", log_x: bool = False):
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("matplotlib is required for plotting. Please install it first.") from exc

    xlabel_map = {
        "Fa": "Fa",
        "Fa_x1e6": "Fa (x1e-6)",
        "Fa_obj": "Fa_obj",
        "Fa_obj_x1e2": "Fa_obj (x1e-2)",
    }

    plt.figure(figsize=(8, 6))
    for model_name, rows in curves.items():
        rows = sorted(rows, key=lambda item: item[fa_axis])
        xs = np.asarray([row[fa_axis] for row in rows], dtype=np.float64)
        ys = np.asarray([row["Pd_percent"] for row in rows], dtype=np.float64)

        if log_x:
            positive = xs[xs > 0]
            if positive.size > 0:
                eps = positive.min() * 0.5
                xs = np.where(xs > 0, xs, eps)

        plt.plot(xs, ys, marker="o", markersize=3, linewidth=1.5, label=model_name)

    if log_x:
        plt.xscale("log")

    plt.xlabel(xlabel_map.get(fa_axis, fa_axis))
    plt.ylabel("Pd (%)")
    plt.title("Pd-Fa Curve")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def parse_args():
    parser = argparse.ArgumentParser(description="Plot Pd-Fa curves from prediction score maps.")
    parser.add_argument("--pred_dir", type=str, default=None, help="Single prediction directory containing prob maps or masks.")
    parser.add_argument("--result_dir", type=str, default=None, help="Directory containing multiple model subfolders.")
    parser.add_argument("--gt_dir", type=str, required=True, help="Ground-truth mask directory.")
    parser.add_argument("--out_dir", type=str, default=None, help="Output directory for CSV/JSON/PNG.")
    parser.add_argument("--gt_thr", type=int, default=128, help="GT binarization threshold.")
    parser.add_argument("--dist_thr", type=float, default=3.0, help="Centroid distance threshold.")
    parser.add_argument("--connectivity", type=int, default=8, choices=[4, 8], help="Connected-component connectivity.")
    parser.add_argument("--resize_pred", action="store_true", help="Nearest resize prediction to GT size when shapes mismatch.")
    parser.add_argument("--thresholds", type=float, nargs="+", default=None, help="Explicit threshold list in [0,1].")
    parser.add_argument("--num_thresholds", type=int, default=10, help="Number of thresholds if --thresholds is not provided.")
    parser.add_argument("--min_threshold", type=float, default=0.0, help="Minimum threshold for sweep.")
    parser.add_argument("--max_threshold", type=float, default=1.0, help="Maximum threshold for sweep.")
    parser.add_argument("--fa_axis", type=str, default="Fa_x1e6", choices=["Fa", "Fa_x1e6", "Fa_obj", "Fa_obj_x1e2"], help="X-axis metric.")
    parser.add_argument("--log_x", action="store_true", help="Use log-scale x-axis.")
    return parser.parse_args()


def main():
    args = parse_args()

    pred_dirs = resolve_prediction_dirs(args)
    gt_index_name, gt_index_stem = build_gt_index(args.gt_dir)
    thresholds = build_thresholds(args)

    base_out_dir = Path(args.out_dir) if args.out_dir else (
        Path(args.result_dir) / "pd_fa_curve" if args.result_dir else Path(args.pred_dir).parent / "pd_fa_curve"
    )
    base_out_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    curves = {}
    missing_gt_summary = {}

    for model_name, pred_dir in pred_dirs.items():
        print(f"Evaluating Pd-Fa curve for {model_name} from {pred_dir}")
        pred_paths = collect_prediction_paths(pred_dir)
        model_rows = []
        model_missing = set()

        for threshold in thresholds:
            row, missing_gt = evaluate_at_threshold(
                pred_paths,
                gt_index_name,
                gt_index_stem,
                threshold,
                args,
            )
            row["model"] = model_name
            all_rows.append(row)
            model_rows.append(row)
            model_missing.update(missing_gt)
            print(
                f"  thr={threshold:.3f} | Pd={row['Pd_percent']:.2f}% | "
                f"{args.fa_axis}={row[args.fa_axis]:.6f}"
            )

        curves[model_name] = model_rows
        missing_gt_summary[model_name] = sorted(model_missing)

        model_csv = base_out_dir / f"{model_name}_pd_fa_curve.csv"
        save_curve_csv(model_csv, model_rows)

        if model_missing:
            miss_path = base_out_dir / f"missing_gt_{model_name}.txt"
            miss_path.write_text("\n".join(sorted(model_missing)) + "\n", encoding="utf-8")

    combined_csv = base_out_dir / "pd_fa_curve.csv"
    save_curve_csv(combined_csv, all_rows)

    json_path = base_out_dir / "pd_fa_curve.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "thresholds": thresholds,
                "fa_axis": args.fa_axis,
                "curves": curves,
                "missing_gt": missing_gt_summary,
            },
            f,
            indent=2,
        )

    plot_path = base_out_dir / "pd_fa_curve.png"
    plot_curves(curves, plot_path, fa_axis=args.fa_axis, log_x=args.log_x)

    print(f"\nSaved combined CSV to: {combined_csv}")
    print(f"Saved curve JSON to:   {json_path}")
    print(f"Saved curve figure to: {plot_path}")


if __name__ == "__main__":
    main()
