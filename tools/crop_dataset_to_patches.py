import argparse
import csv
import math
import os
import shutil
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from PIL import Image


IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def find_split_file(data_root: Path, split: str) -> Path:
    sirst3_name = f"{split}_SIRST3.txt"
    candidates = [
        data_root / f"{split}.txt",
        data_root / "img_idx" / f"{split}.txt",
        data_root / sirst3_name,
        data_root / "img_idx" / sirst3_name,
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"No split file found for '{split}'. Tried: "
        + ", ".join(str(path) for path in candidates)
    )


def build_image_index(image_dir: Path) -> Dict[str, Path]:
    image_index = {}
    for path in sorted(image_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in IMG_EXTS:
            image_index[path.name] = path
            image_index[path.stem] = path
    return image_index


def resolve_image_path(item: str, data_root: Path, image_dir: Path, image_index: Dict[str, Path]) -> Optional[Path]:
    item = item.strip().replace("\\", "/")
    if not item:
        return None

    direct_candidates = [
        data_root / item,
        image_dir / item,
    ]
    for path in direct_candidates:
        if path.exists():
            return path

    basename = Path(item).name
    stem = Path(item).stem if Path(item).suffix else item
    stem_basename = Path(basename).stem
    for key in (item, basename, stem, stem_basename):
        if key in image_index:
            return image_index[key]
        for ext in IMG_EXTS:
            candidate = image_dir / f"{key}{ext}"
            if candidate.exists():
                return candidate

    return None


def resolve_mask_path(image_path: Path, mask_dir: Path) -> Optional[Path]:
    candidates = [
        mask_dir / f"{image_path.stem}_mask.png",
        mask_dir / f"{image_path.stem}.png",
        mask_dir / image_path.name,
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def read_split_items(split_file: Path) -> List[str]:
    with open(split_file, "r", encoding="utf-8") as f:
        return [line.strip() for line in f.readlines() if line.strip()]


def make_positions(length: int, patch_size: int, stride: int, mode: str) -> List[int]:
    if length <= patch_size:
        return [0]

    if mode == "edge":
        positions = list(range(0, length - patch_size + 1, stride))
        last = length - patch_size
        if positions[-1] != last:
            positions.append(last)
        return positions

    padded_length = (math.ceil((length - patch_size) / stride) * stride) + patch_size
    return list(range(0, padded_length - patch_size + 1, stride))


def crop_with_padding(image: Image.Image, left: int, top: int, patch_size: int, fill=0) -> Image.Image:
    right = left + patch_size
    bottom = top + patch_size
    if left >= 0 and top >= 0 and right <= image.width and bottom <= image.height:
        return image.crop((left, top, right, bottom))

    patch = Image.new(image.mode, (patch_size, patch_size), color=fill)
    crop_left = max(left, 0)
    crop_top = max(top, 0)
    crop_right = min(right, image.width)
    crop_bottom = min(bottom, image.height)
    if crop_right > crop_left and crop_bottom > crop_top:
        crop = image.crop((crop_left, crop_top, crop_right, crop_bottom))
        patch.paste(crop, (crop_left - left, crop_top - top))
    return patch


def mask_has_target(mask: Image.Image, threshold: int) -> bool:
    gray = mask.convert("L")
    extrema = gray.getextrema()
    return extrema[1] > threshold


def prepare_output(output_root: Path, overwrite: bool) -> Tuple[Path, Path, Path]:
    if output_root.exists():
        if not overwrite:
            raise FileExistsError(f"Output root already exists: {output_root}. Use --overwrite to replace it.")
        shutil.rmtree(output_root)

    image_out = output_root / "images"
    mask_out = output_root / "masks"
    idx_out = output_root / "img_idx"
    image_out.mkdir(parents=True, exist_ok=True)
    mask_out.mkdir(parents=True, exist_ok=True)
    idx_out.mkdir(parents=True, exist_ok=True)
    return image_out, mask_out, idx_out


def write_config(output_root: Path, args, split_file: Path, num_images: int, num_patches: int) -> None:
    config_path = output_root / "crop_config.txt"
    with open(config_path, "w", encoding="utf-8") as f:
        f.write(f"source_root={args.data_root}\n")
        f.write(f"source_split_file={split_file}\n")
        f.write(f"split={args.split}\n")
        f.write(f"patch_size={args.patch_size}\n")
        f.write(f"stride={args.stride}\n")
        f.write(f"grid_mode={args.grid_mode}\n")
        f.write(f"drop_empty={args.drop_empty}\n")
        f.write(f"mask_threshold={args.mask_threshold}\n")
        f.write(f"num_source_images={num_images}\n")
        f.write(f"num_patches={num_patches}\n")


def iter_image_pairs(data_root: Path, split: str) -> Iterable[Tuple[int, Path, Path]]:
    image_dir = data_root / "images"
    mask_dir = data_root / "masks"
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")
    if not mask_dir.is_dir():
        raise FileNotFoundError(f"Mask directory not found: {mask_dir}")

    split_file = find_split_file(data_root, split)
    items = read_split_items(split_file)
    image_index = build_image_index(image_dir)

    missing_images = []
    missing_masks = []
    for idx, item in enumerate(items):
        image_path = resolve_image_path(item, data_root, image_dir, image_index)
        if image_path is None:
            missing_images.append(item)
            continue

        mask_path = resolve_mask_path(image_path, mask_dir)
        if mask_path is None:
            missing_masks.append(image_path.name)
            continue

        yield idx, image_path, mask_path

    if missing_images:
        print(f"Warning: {len(missing_images)} split entries did not match images. Examples: {missing_images[:5]}")
    if missing_masks:
        print(f"Warning: {len(missing_masks)} images did not match masks. Examples: {missing_masks[:5]}")


def main():
    parser = argparse.ArgumentParser(
        description="Crop an IRSTD-style dataset split into fixed-size image/mask patches."
    )
    parser.add_argument("--data_root", type=str, required=True, help="Source dataset root with images/, masks/, and split file.")
    parser.add_argument("--output_root", type=str, required=True, help="Output dataset root for cropped patches.")
    parser.add_argument("--split", type=str, default="test", choices=["train", "test"], help="Split to crop. Defaults to test.")
    parser.add_argument("--patch_size", type=int, default=256, help="Patch size. Defaults to 256.")
    parser.add_argument("--stride", type=int, default=256, help="Sliding-window stride. Defaults to 256.")
    parser.add_argument(
        "--grid_mode",
        type=str,
        default="edge",
        choices=["edge", "pad"],
        help=(
            "edge: last crop is shifted to end at the image boundary, avoiding extra padded area. "
            "pad: use a regular grid and pad right/bottom remainders."
        ),
    )
    parser.add_argument("--drop_empty", action="store_true", help="Drop patches whose mask has no target pixels.")
    parser.add_argument("--mask_threshold", type=int, default=127, help="Foreground threshold used by --drop_empty.")
    parser.add_argument("--overwrite", action="store_true", help="Replace output_root if it already exists.")
    args = parser.parse_args()

    if args.patch_size <= 0:
        raise ValueError("--patch_size must be positive.")
    if args.stride <= 0:
        raise ValueError("--stride must be positive.")

    data_root = Path(args.data_root)
    output_root = Path(args.output_root)
    split_file = find_split_file(data_root, args.split)
    image_out, mask_out, idx_out = prepare_output(output_root, args.overwrite)

    patch_names = []
    rows = []
    num_source_images = 0
    num_saved = 0
    num_dropped_empty = 0

    for source_idx, image_path, mask_path in iter_image_pairs(data_root, args.split):
        num_source_images += 1
        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")
        if mask.size != image.size:
            mask = mask.resize(image.size, Image.NEAREST)

        x_positions = make_positions(image.width, args.patch_size, args.stride, args.grid_mode)
        y_positions = make_positions(image.height, args.patch_size, args.stride, args.grid_mode)

        for top in y_positions:
            for left in x_positions:
                image_patch = crop_with_padding(image, left, top, args.patch_size, fill=(0, 0, 0))
                mask_patch = crop_with_padding(mask, left, top, args.patch_size, fill=0)

                if args.drop_empty and not mask_has_target(mask_patch, args.mask_threshold):
                    num_dropped_empty += 1
                    continue

                patch_stem = f"{source_idx:06d}_{image_path.stem}_r{top:04d}_c{left:04d}"
                patch_name = f"{patch_stem}.png"
                image_patch.save(image_out / patch_name)
                mask_patch.save(mask_out / patch_name)
                patch_names.append(patch_stem)
                rows.append({
                    "patch": patch_name,
                    "source_image": image_path.name,
                    "source_mask": mask_path.name,
                    "source_width": image.width,
                    "source_height": image.height,
                    "left": left,
                    "top": top,
                    "patch_size": args.patch_size,
                })
                num_saved += 1

    split_out = idx_out / f"{args.split}.txt"
    with open(split_out, "w", encoding="utf-8") as f:
        for name in patch_names:
            f.write(name + "\n")

    meta_path = output_root / "patch_meta.csv"
    with open(meta_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "patch",
            "source_image",
            "source_mask",
            "source_width",
            "source_height",
            "left",
            "top",
            "patch_size",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    write_config(output_root, args, split_file, num_source_images, num_saved)

    print(f"Source root: {data_root}")
    print(f"Source split: {split_file}")
    print(f"Output root: {output_root}")
    print(f"Source images processed: {num_source_images}")
    print(f"Patches saved: {num_saved}")
    if args.drop_empty:
        print(f"Empty patches dropped: {num_dropped_empty}")
    print(f"Split file: {split_out}")
    print(f"Metadata: {meta_path}")


if __name__ == "__main__":
    main()
