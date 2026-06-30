"""
Final Model V1 Dataset Module
Merges GSFAnet data augmentation strategies and Small Target strategies.
Supported Augmentations:
1. Geometric: Flip, Rotate, ShiftScale
2. Noise: Gaussian Noise (Switchable)
3. Small Target Specific: Copy-Paste (simulated), Mosaic (simulated)
4. GSFAnet inspired: Focus on frequency domain (Blur/Sharpen)
"""

import os
import cv2
import torch
import numpy as np
import glob
from torch.utils.data import Dataset
from dataclasses import dataclass
from typing import Optional, Tuple, List

import albumentations as A
from albumentations.pytorch import ToTensorV2


def normalize_target_size(target_size):
    if isinstance(target_size, int):
        return target_size, target_size

    if isinstance(target_size, (tuple, list)) and len(target_size) == 2:
        return int(target_size[0]), int(target_size[1])

    raise ValueError(f"target_size should be an int or a (height, width) pair, got: {target_size}")

@dataclass
class AugmentConfig:
    """
    Data Augmentation Configuration
    """
    # Switches
    enable_flip: bool = True
    enable_rotate: bool = True
    enable_shift_scale: bool = True
    enable_noise: bool = True  # User requested switch
    enable_brightness_contrast: bool = True
    enable_blur_sharpen: bool = True # GSFAnet inspired (Freq domain manipulation)
    enable_copy_paste: bool = True   # Small Target strategy
    
    # Probabilities
    flip_prob: float = 0.5
    rotate_prob: float = 0.5
    shift_scale_prob: float = 0.5
    noise_prob: float = 0.5
    brightness_contrast_prob: float = 0.5
    blur_sharpen_prob: float = 0.3
    copy_paste_prob: float = 0.5
    
    # Parameters
    shift_limit: float = 0.0625
    scale_limit: float = 0.1
    rotate_limit: int = 45
    noise_var: Tuple[float, float] = (10.0, 50.0)
    brightness_limit: float = 0.2
    contrast_limit: float = 0.2
    
    # Normalization
    normalize_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    normalize_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)


def small_target_copy_paste(image, mask, p=0.5):
    """
    Simulates copy-paste augmentation for small targets.
    Since we don't have a database of targets, we copy the target from the current image 
    and paste it to another location if a target exists.
    """
    if np.random.random() > p:
        return image, mask
        
    # Find contours to locate target
    kernel = np.ones((3,3), np.uint8)
    mask_dilated = cv2.dilate(mask, kernel, iterations=1)
    contours, _ = cv2.findContours(mask_dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return image, mask
        
    # Select a random target
    cnt = contours[np.random.randint(len(contours))]
    x, y, w, h = cv2.boundingRect(cnt)
    
    # Extract target patch
    target_img = image[y:y+h, x:x+w]
    target_mask = mask[y:y+h, x:x+w]
    
    if target_img.size == 0:
        return image, mask

    # Paste to random location
    H, W = image.shape[:2]
    
    # Try 5 times to find a background spot
    for _ in range(5):
        px = np.random.randint(0, max(1, W - w))
        py = np.random.randint(0, max(1, H - h))
        
        # Check if overlaps with existing target
        roi_mask = mask[py:py+h, px:px+w]
        if np.sum(roi_mask) == 0:
            # Paste
            image[py:py+h, px:px+w] = np.where(target_mask[...,None] > 0, target_img, image[py:py+h, px:px+w])
            mask[py:py+h, px:px+w] = np.maximum(mask[py:py+h, px:px+w], target_mask)
            break
            
    return image, mask


def build_train_augment_transforms(
    augment_config: Optional[AugmentConfig] = None
) -> Optional[A.Compose]:
    if augment_config is None:
        augment_config = AugmentConfig()

    transforms_list = []

    # Geometric transforms are applied before patch cropping. The following
    # crop step restores a fixed patch size even if a 90-degree rotation swaps
    # image height and width.
    if augment_config.enable_flip:
        transforms_list.append(A.HorizontalFlip(p=augment_config.flip_prob))
        transforms_list.append(A.VerticalFlip(p=augment_config.flip_prob))
        transforms_list.append(A.RandomRotate90(p=augment_config.flip_prob))

    if augment_config.enable_shift_scale or augment_config.enable_rotate:
        transforms_list.append(A.ShiftScaleRotate(
            shift_limit=augment_config.shift_limit if augment_config.enable_shift_scale else 0,
            scale_limit=augment_config.scale_limit if augment_config.enable_shift_scale else 0,
            rotate_limit=augment_config.rotate_limit if augment_config.enable_rotate else 0,
            p=augment_config.shift_scale_prob
        ))

    # Frequency / Texture (GSFAnet inspired)
    if augment_config.enable_blur_sharpen:
        transforms_list.append(A.OneOf([
            A.GaussianBlur(blur_limit=(3, 5), p=0.5),
            A.Sharpen(alpha=(0.2, 0.5), lightness=(0.5, 1.0), p=0.5),
        ], p=augment_config.blur_sharpen_prob))

    # Noise
    if augment_config.enable_noise:
        transforms_list.append(A.GaussNoise(
            var_limit=augment_config.noise_var,
            p=augment_config.noise_prob
        ))

    if augment_config.enable_brightness_contrast:
        transforms_list.append(A.RandomBrightnessContrast(
            brightness_limit=augment_config.brightness_limit,
            contrast_limit=augment_config.contrast_limit,
            p=augment_config.brightness_contrast_prob
        ))

    if not transforms_list:
        return None

    return A.Compose(transforms_list)


def build_tensor_transform(augment_config: Optional[AugmentConfig] = None) -> A.Compose:
    if augment_config is None:
        augment_config = AugmentConfig()

    return A.Compose([
        A.Normalize(
            mean=augment_config.normalize_mean,
            std=augment_config.normalize_std
        ),
        ToTensorV2(),
    ])


class FinalDataset(Dataset):
    def __init__(
        self, 
        data_root: str, 
        split: str = 'train', 
        mode: Optional[str] = None,
        target_size: int = 256,
        augment: bool = True,
        augment_config: Optional[AugmentConfig] = None,
        pos_crop_prob: float = 0.5,
        test_pad_stride: int = 32,
    ):
        self.data_root = data_root
        self.split = split
        self.target_size = normalize_target_size(target_size)
        self.augment = augment
        self.augment_config = augment_config or AugmentConfig()
        self.pos_crop_prob = pos_crop_prob
        self.test_pad_stride = test_pad_stride
        
        self.image_dir = os.path.join(data_root, 'images')
        self.mask_dir = os.path.join(data_root, 'masks')
        self.mode = mode
        
        self.augment_transform = (
            build_train_augment_transforms(self.augment_config)
            if split == 'train' and augment else None
        )
        self.tensor_transform = build_tensor_transform(self.augment_config)

        if not os.path.isdir(self.image_dir):
            raise FileNotFoundError(f"Image directory not found: {self.image_dir}")
        if not os.path.isdir(self.mask_dir):
            raise FileNotFoundError(f"Mask directory not found: {self.mask_dir}")
        
        # Load files
        all_files = sorted(glob.glob(os.path.join(self.image_dir, '*.*')))
        all_files = [f for f in all_files if f.lower().endswith(('.png', '.jpg', '.bmp'))]

        self.image_map = {}
        for path in all_files:
            filename = os.path.basename(path)
            stem = os.path.splitext(filename)[0]
            self.image_map[stem] = path
            self.image_map[filename] = path

        split_file = self._get_split_file(split)
        if split_file:
            self.image_files = self._load_from_split_file(split_file)
        elif mode in (None, 'NUDT-SIRST'):
            total = len(all_files)
            split_idx = int(0.8 * total)
            np.random.seed(42)
            indices = np.random.permutation(total)
            if split == 'train':
                self.image_files = [all_files[i] for i in indices[:split_idx]]
            else:
                self.image_files = [all_files[i] for i in indices[split_idx:]]
        else:
            self.image_files = all_files

    def _get_split_file(self, split: str) -> Optional[str]:
        txt_file = 'train.txt' if split == 'train' else 'test.txt'
        sirst3_file = 'train_SIRST3.txt' if split == 'train' else 'test_SIRST3.txt'
        candidates = [
            os.path.join(self.data_root, txt_file),
            os.path.join(self.data_root, 'img_idx', txt_file),
            os.path.join(self.data_root, sirst3_file),
            os.path.join(self.data_root, 'img_idx', sirst3_file),
        ]
        for path in candidates:
            if os.path.exists(path):
                return path
        return None

    def _resolve_image_path(self, item: str) -> Optional[str]:
        item = item.strip().replace('\\', '/')
        if not item:
            return None

        relative_path = os.path.normpath(os.path.join(self.data_root, item))
        if os.path.exists(relative_path):
            return relative_path

        direct_path = os.path.join(self.image_dir, item)
        if os.path.exists(direct_path):
            return direct_path

        if item in self.image_map:
            return self.image_map[item]

        basename = os.path.basename(item)
        if basename in self.image_map:
            return self.image_map[basename]

        stem = os.path.splitext(item)[0]
        if stem in self.image_map:
            return self.image_map[stem]

        stem_basename = os.path.splitext(basename)[0]
        if stem_basename in self.image_map:
            return self.image_map[stem_basename]

        for ext in ('.png', '.jpg', '.bmp'):
            candidate = os.path.join(self.image_dir, stem + ext)
            if os.path.exists(candidate):
                return candidate
            candidate = os.path.join(self.image_dir, stem_basename + ext)
            if os.path.exists(candidate):
                return candidate

        return None

    def _load_from_split_file(self, split_file: str) -> List[str]:
        with open(split_file, 'r') as f:
            names = [line.strip() for line in f.readlines() if line.strip()]

        image_files = []
        missing_items = []
        for item in names:
            image_path = self._resolve_image_path(item)
            if image_path is None:
                missing_items.append(item)
                continue
            image_files.append(image_path)

        if not image_files:
            raise RuntimeError(f"No images matched split file: {split_file}")

        if missing_items:
            preview = ', '.join(missing_items[:5])
            print(f"Warning: {len(missing_items)} entries in {split_file} were not found. Examples: {preview}")

        return image_files

    def _resolve_mask_path(self, filename: str) -> Optional[str]:
        stem = os.path.splitext(filename)[0]
        candidates = [
            os.path.join(self.mask_dir, f'{stem}_mask.png'),
            os.path.join(self.mask_dir, f'{stem}.png'),
            os.path.join(self.mask_dir, filename),
        ]
        for path in candidates:
            if os.path.exists(path):
                return path
        return None

    @staticmethod
    def _pad_to_size(image, mask, min_h: int, min_w: int):
        h, w = image.shape[:2]
        pad_h = max(0, min_h - h)
        pad_w = max(0, min_w - w)
        if pad_h == 0 and pad_w == 0:
            return image, mask

        image = cv2.copyMakeBorder(
            image, 0, pad_h, 0, pad_w,
            borderType=cv2.BORDER_CONSTANT,
            value=(0, 0, 0),
        )
        mask = cv2.copyMakeBorder(
            mask, 0, pad_h, 0, pad_w,
            borderType=cv2.BORDER_CONSTANT,
            value=0,
        )
        return image, mask

    @staticmethod
    def _pad_to_stride(image, mask, stride: int):
        if stride <= 1:
            return image, mask

        h, w = image.shape[:2]
        target_h = int(np.ceil(h / stride) * stride)
        target_w = int(np.ceil(w / stride) * stride)
        return FinalDataset._pad_to_size(image, mask, target_h, target_w)

    def _random_patch_crop(self, image, mask):
        patch_h, patch_w = self.target_size
        image, mask = self._pad_to_size(image, mask, patch_h, patch_w)
        h, w = image.shape[:2]

        use_positive = np.random.random() < self.pos_crop_prob and np.any(mask > 0)
        if use_positive:
            ys, xs = np.where(mask > 0)
            center_idx = np.random.randint(0, len(ys))
            cy, cx = int(ys[center_idx]), int(xs[center_idx])

            top_min = max(0, cy - patch_h + 1)
            top_max = min(cy, h - patch_h)
            left_min = max(0, cx - patch_w + 1)
            left_max = min(cx, w - patch_w)

            top = np.random.randint(top_min, top_max + 1) if top_max >= top_min else 0
            left = np.random.randint(left_min, left_max + 1) if left_max >= left_min else 0
        else:
            top = np.random.randint(0, h - patch_h + 1) if h > patch_h else 0
            left = np.random.randint(0, w - patch_w + 1) if w > patch_w else 0

        return (
            image[top:top + patch_h, left:left + patch_w],
            mask[top:top + patch_h, left:left + patch_w],
        )

    @staticmethod
    def _mask_to_tensor(mask_tensor):
        mask_tensor = mask_tensor.float() / 255.0
        mask_tensor = (mask_tensor > 0.5).float()
        return mask_tensor.unsqueeze(0)
        
    def __len__(self):
        return len(self.image_files)
        
    def __getitem__(self, idx):
        img_path = self.image_files[idx]
        filename = os.path.basename(img_path)
        
        # Read Image
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Read Mask
        mask_path = self._resolve_mask_path(filename)
             
        if mask_path is not None:
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        else:
            mask = np.zeros(img.shape[:2], dtype=np.uint8)
            
        # Resize mask to img if needed
        if mask.shape != img.shape[:2]:
            mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            
        if self.split == 'train':
            if self.augment and self.augment_config.enable_copy_paste:
                img, mask = small_target_copy_paste(img, mask, p=self.augment_config.copy_paste_prob)

            if self.augment_transform:
                augmented = self.augment_transform(image=img, mask=mask)
                img = augmented['image']
                mask = augmented['mask']

            img, mask = self._random_patch_crop(img, mask)
            augmented = self.tensor_transform(image=img, mask=mask)
            img_tensor = augmented['image']
            mask_tensor = self._mask_to_tensor(augmented['mask'])
            return img_tensor, mask_tensor

        orig_h, orig_w = img.shape[:2]
        img, mask = self._pad_to_stride(img, mask, self.test_pad_stride)
        augmented = self.tensor_transform(image=img, mask=mask)
        img_tensor = augmented['image']
        mask_tensor = self._mask_to_tensor(augmented['mask'])
        meta = {
            'filename': filename,
            'image_path': img_path,
            'orig_size': (orig_h, orig_w),
            'padded_size': img.shape[:2],
        }

        return img_tensor, mask_tensor, meta

def collate_fn(batch):
    has_meta = len(batch[0]) == 3
    images = [b[0] for b in batch]
    masks = [b[1] for b in batch]

    if has_meta:
        metas = [b[2] for b in batch]
        max_h = max(img.shape[-2] for img in images)
        max_w = max(img.shape[-1] for img in images)
        padded_images = []
        padded_masks = []
        for img, mask in zip(images, masks):
            pad_h = max_h - img.shape[-2]
            pad_w = max_w - img.shape[-1]
            padded_images.append(torch.nn.functional.pad(img, (0, pad_w, 0, pad_h), value=0.0))
            padded_masks.append(torch.nn.functional.pad(mask, (0, pad_w, 0, pad_h), value=0.0))

        return torch.stack(padded_images, dim=0), torch.stack(padded_masks, dim=0), metas

    return torch.stack(images, dim=0), torch.stack(masks, dim=0)
