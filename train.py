import os
import sys
import json
import argparse

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

# Ensure project root in path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.dataset import FinalDataset, AugmentConfig, collate_fn
from losses.configurable_loss import ConfigurableFinalModelLoss, LossAblationConfig
from models.detector import SmallTargetDetectorFinal


class PixelMetrics:
    def __init__(self):
        self.reset()

    def reset(self):
        self.intersection = 0.0
        self.union = 0.0
        self.pred_sum = 0.0
        self.target_sum = 0.0

    def update(self, pred, target, threshold=0.5):
        pred_bin = (pred > threshold).float()
        self.intersection += (pred_bin * target).sum().item()
        self.union += (pred_bin + target - pred_bin * target).sum().item()
        self.pred_sum += pred_bin.sum().item()
        self.target_sum += target.sum().item()

    def get_iou(self):
        return (self.intersection + 1e-5) / (self.union + 1e-5)

    def get_dice(self):
        return (2 * self.intersection + 1e-5) / (self.pred_sum + self.target_sum + 1e-5)

    def get_precision(self):
        return (self.intersection + 1e-5) / (self.pred_sum + 1e-5)

    def get_recall(self):
        return (self.intersection + 1e-5) / (self.target_sum + 1e-5)

    def get_f1(self):
        p = self.get_precision()
        r = self.get_recall()
        return (2 * p * r + 1e-5) / (p + r + 1e-5)


def plot_metrics(history, run_dir):
    if not history:
        return

    epochs = [item['epoch'] for item in history]
    fig, axes = plt.subplots(3, 3, figsize=(18, 14))
    axes = axes.flatten()

    axes[0].plot(epochs, [item['train_loss'] for item in history], label='Train Loss')
    axes[0].plot(epochs, [item['val_loss'] for item in history], label='Val Loss')
    axes[0].set_title('Total Loss')
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(epochs, [item['val_iou'] for item in history], label='Val IoU')
    axes[1].set_title('IoU')
    axes[1].legend()
    axes[1].grid(True)

    axes[2].plot(epochs, [item['val_dice'] for item in history], label='Val Dice')
    axes[2].set_title('Dice')
    axes[2].legend()
    axes[2].grid(True)

    axes[3].plot(epochs, [item['val_f1'] for item in history], label='Val F1')
    axes[3].set_title('F1')
    axes[3].legend()
    axes[3].grid(True)

    axes[4].plot(epochs, [item['val_precision'] for item in history], label='Precision')
    axes[4].plot(epochs, [item['val_recall'] for item in history], label='Recall')
    axes[4].set_title('Precision / Recall')
    axes[4].legend()
    axes[4].grid(True)

    axes[5].plot(epochs, [item['lr'] for item in history], label='LR')
    axes[5].set_title('Learning Rate')
    axes[5].legend()
    axes[5].grid(True)

    train_loss_keys = sorted(
        key for key in history[0].keys()
        if key.startswith('train_loss_')
    )
    if train_loss_keys:
        for key in train_loss_keys:
            axes[6].plot(epochs, [item.get(key, 0.0) for item in history], label=key.replace('train_', ''))
        axes[6].set_title('Train Loss Components')
        axes[6].legend()
        axes[6].grid(True)
    else:
        axes[6].axis('off')

    val_loss_keys = sorted(
        key for key in history[0].keys()
        if key.startswith('val_loss_')
    )
    if val_loss_keys:
        for key in val_loss_keys:
            axes[7].plot(epochs, [item.get(key, 0.0) for item in history], label=key.replace('val_', ''))
        axes[7].set_title('Val Loss Components')
        axes[7].legend()
        axes[7].grid(True)
    else:
        axes[7].axis('off')

    axes[8].plot(epochs, [item['best_iou_so_far'] for item in history], label='Best IoU')
    axes[8].set_title('Best IoU So Far')
    axes[8].legend()
    axes[8].grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, 'training_curve.png'))
    plt.close()


def evaluate(model, dataloader, criterion, device):
    model.eval()
    metrics = PixelMetrics()
    total_loss = 0.0
    total_batches = 0
    loss_sums = {}

    with torch.no_grad():
        pbar = tqdm(dataloader, desc='Val', leave=False)
        for batch in pbar:
            if len(batch) == 3:
                images, masks, metas = batch
            else:
                images, masks = batch
                metas = None

            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)
            loss_dict, loss = criterion(outputs, masks)
            pred = outputs['pred_refined_masks'].sigmoid()

            if metas is not None:
                for sample_idx, meta in enumerate(metas):
                    orig_h, orig_w = meta['orig_size']
                    metrics.update(
                        pred[sample_idx:sample_idx + 1, :, :orig_h, :orig_w],
                        masks[sample_idx:sample_idx + 1, :, :orig_h, :orig_w],
                    )
            else:
                metrics.update(pred, masks)
            total_loss += loss.item()
            total_batches += 1

            for key, value in loss_dict.items():
                loss_sums[key] = loss_sums.get(key, 0.0) + float(value.item())

            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'iou': f"{metrics.get_iou():.4f}",
            })

    result = {
        'val_loss': total_loss / max(total_batches, 1),
        'val_iou': metrics.get_iou(),
        'val_dice': metrics.get_dice(),
        'val_precision': metrics.get_precision(),
        'val_recall': metrics.get_recall(),
        'val_f1': metrics.get_f1(),
    }
    for key, value in loss_sums.items():
        result[f'val_{key}'] = value / max(total_batches, 1)
    return result


def load_config_from_yaml(path: str) -> dict:
    try:
        import yaml
        with open(path) as f:
            return yaml.safe_load(f)
    except ImportError:
        raise ImportError("PyYAML required for --config. Install: pip install pyyaml")
    except Exception as e:
        raise RuntimeError(f"Failed to load config from {path}: {e}")


def parse_loss_config(args) -> LossAblationConfig:
    if getattr(args, 'config', None):
        cfg = load_config_from_yaml(args.config)
        return LossAblationConfig(
            enable_iou=cfg.get('enable_iou', True),
            enable_focal=cfg.get('enable_focal', True),
            enable_dice=cfg.get('enable_dice', True),
            enable_boundary=cfg.get('enable_boundary', True),
            enable_deep_supervision=cfg.get('enable_deep_supervision', True),
            lambda_iou=cfg.get('lambda_iou', 1.0),
            lambda_focal=cfg.get('lambda_focal', 1.0),
            lambda_dice=cfg.get('lambda_dice', 1.0),
            lambda_boundary=cfg.get('lambda_boundary', 0.5),
            focal_alpha=cfg.get('focal_alpha', 0.25),
            focal_gamma=cfg.get('focal_gamma', 2.0),
        )

    return LossAblationConfig(
        enable_iou=args.enable_iou,
        enable_focal=args.enable_focal,
        enable_dice=args.enable_dice,
        enable_boundary=args.enable_boundary,
        enable_deep_supervision=args.enable_deep_supervision,
        lambda_iou=args.lambda_iou,
        lambda_focal=args.lambda_focal,
        lambda_dice=args.lambda_dice,
        lambda_boundary=args.lambda_boundary,
        focal_alpha=args.focal_alpha,
        focal_gamma=args.focal_gamma,
    )


def resolve_input_size(args):
    if args.image_height is not None or args.image_width is not None:
        if args.image_height is None or args.image_width is None:
            raise ValueError("Both --image_height and --image_width must be provided together.")
        return int(args.image_height), int(args.image_width)

    return int(args.image_size), int(args.image_size)


def resolve_resume_path(args, run_dir):
    if args.resume:
        resume_path = args.resume
        if os.path.isdir(resume_path):
            candidates = [
                os.path.join(resume_path, 'latest_checkpoint.pth'),
                os.path.join(resume_path, 'best_checkpoint.pth'),
                os.path.join(resume_path, 'best_model.pth'),
            ]
            for candidate in candidates:
                if os.path.exists(candidate):
                    return candidate
            raise FileNotFoundError(f"No checkpoint file found in directory: {resume_path}")

        if not os.path.exists(resume_path):
            raise FileNotFoundError(f"Checkpoint not found: {resume_path}")
        return resume_path

    if args.auto_resume:
        candidates = [
            os.path.join(run_dir, 'latest_checkpoint.pth'),
            os.path.join(run_dir, 'best_checkpoint.pth'),
        ]
        for candidate in candidates:
            if os.path.exists(candidate):
                return candidate
        print(f"Auto resume enabled, but no checkpoint found in {run_dir}. Starting from scratch.")

    return None


def load_resume_state(model, optimizer, scheduler, checkpoint_path, device):
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)

    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])

        if 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        history = checkpoint.get('history', [])
        if not isinstance(history, list):
            history = []

        return {
            'start_epoch': int(checkpoint.get('epoch', 0)) + 1,
            'best_iou': float(checkpoint.get('best_iou', 0.0)),
            'best_epoch': int(checkpoint.get('best_epoch', 0)),
            'history': history,
            'weights_only': False,
        }

    model.load_state_dict(checkpoint)
    return {
        'start_epoch': 1,
        'best_iou': 0.0,
        'best_epoch': 0,
        'history': [],
        'weights_only': True,
    }


def save_training_checkpoint(run_dir, epoch, model, optimizer, scheduler, best_iou, best_epoch, history, loss_config, args, filename):
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'best_iou': best_iou,
        'best_epoch': best_epoch,
        'history': history,
        'loss_ablation': loss_config.to_dict(),
        'args': vars(args),
    }
    torch.save(checkpoint, os.path.join(run_dir, filename))


def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    loss_config = parse_loss_config(args)
    input_size = resolve_input_size(args)
    experiment_name = args.experiment_name or (
        os.path.splitext(os.path.basename(args.config))[0] if args.config else 'manual_ablation'
    )
    run_dir = os.path.join(args.output_dir, experiment_name)
    os.makedirs(run_dir, exist_ok=True)

    print(f"Dataset Root: {args.data_root}")
    print(f"Output Dir: {run_dir}")
    print(f"Device: {device}")
    print(f"Train Patch Size (H x W): {input_size[0]} x {input_size[1]}")
    print(f"Train Batch Size: {args.batch_size}")
    print(f"Val Batch Size: {args.val_batch_size}")
    print(f"Test Padding Stride: {args.test_pad_stride}")
    print(f"Loss Ablation Config: {loss_config.to_dict()}")

    aug_config = AugmentConfig(
        enable_noise=args.enable_noise,
        enable_copy_paste=args.enable_copy_paste,
        enable_blur_sharpen=args.enable_blur_sharpen,
    )

    try:
        train_dataset = FinalDataset(
            data_root=args.data_root,
            split='train',
            target_size=input_size,
            augment=True,
            augment_config=aug_config,
            pos_crop_prob=args.pos_crop_prob,
            test_pad_stride=args.test_pad_stride,
        )

        val_dataset = FinalDataset(
            data_root=args.data_root,
            split='test',
            target_size=input_size,
            augment=False,
            pos_crop_prob=args.pos_crop_prob,
            test_pad_stride=args.test_pad_stride,
        )
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return

    print(f"Train Size: {len(train_dataset)}")
    print(f"Val Size: {len(val_dataset)}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.val_batch_size,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    model = SmallTargetDetectorFinal(
        d_model=args.d_model,
        use_enhanced_model=args.use_enhanced_model,
    ).to(device)

    criterion = ConfigurableFinalModelLoss(config=loss_config).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    resume_path = resolve_resume_path(args, run_dir)

    with open(os.path.join(run_dir, 'config.json'), 'w') as f:
        json.dump({
            'args': vars(args),
            'loss_ablation': loss_config.to_dict(),
            'experiment_name': experiment_name,
            'resume_path': resume_path,
        }, f, indent=4)

    best_iou = 0.0
    best_epoch = 0
    history = []
    start_epoch = 1

    if resume_path:
        resume_state = load_resume_state(model, optimizer, scheduler, resume_path, device)
        start_epoch = resume_state['start_epoch']
        best_iou = resume_state['best_iou']
        best_epoch = resume_state['best_epoch']
        history = resume_state['history']

        print(f"Resumed from: {resume_path}")
        if resume_state['weights_only']:
            print("Loaded weights-only checkpoint. Optimizer, scheduler, epoch, and history were not restored.")
        else:
            print(
                f"Resume State | Next Epoch: {start_epoch} | "
                f"Best IoU: {best_iou:.4f} | Best Epoch: {best_epoch}"
            )

    if start_epoch > args.epochs:
        print(
            f"Checkpoint already reached epoch {start_epoch - 1}, "
            f"which is >= requested epochs ({args.epochs}). Nothing to do."
        )
        return

    print(f"Start Training... (Focal Alpha={loss_config.focal_alpha}, Gamma={loss_config.focal_gamma})")
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_batches = 0
        train_loss_sums = {}

        train_pbar = tqdm(train_loader, desc=f"Train {epoch}/{args.epochs}", leave=False)
        for images, masks in train_pbar:
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)
            loss_dict, loss = criterion(outputs, masks)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            epoch_batches += 1
            for key, value in loss_dict.items():
                train_loss_sums[key] = train_loss_sums.get(key, 0.0) + float(value.item())

            train_pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'lr': f"{optimizer.param_groups[0]['lr']:.2e}",
            })

        avg_loss = epoch_loss / max(epoch_batches, 1)
        val_metrics = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']

        epoch_record = {
            'epoch': epoch,
            'lr': current_lr,
            'train_loss': avg_loss,
            'val_loss': val_metrics['val_loss'],
            'val_iou': val_metrics['val_iou'],
            'val_dice': val_metrics['val_dice'],
            'val_precision': val_metrics['val_precision'],
            'val_recall': val_metrics['val_recall'],
            'val_f1': val_metrics['val_f1'],
            'best_iou_so_far': best_iou,
        }
        for key, value in train_loss_sums.items():
            epoch_record[f'train_{key}'] = value / max(epoch_batches, 1)
        for key, value in val_metrics.items():
            if key.startswith('val_loss_'):
                epoch_record[key] = value
        history.append(epoch_record)

        with open(os.path.join(run_dir, 'history.json'), 'w') as f:
            json.dump(history, f, indent=2)

        save_training_checkpoint(
            run_dir=run_dir,
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            best_iou=best_iou,
            best_epoch=best_epoch,
            history=history,
            loss_config=loss_config,
            args=args,
            filename='latest_checkpoint.pth',
        )

        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"TrainLoss: {avg_loss:.4f} | ValLoss: {val_metrics['val_loss']:.4f} | "
            f"IoU: {val_metrics['val_iou']:.4f} | Dice: {val_metrics['val_dice']:.4f} | "
            f"F1: {val_metrics['val_f1']:.4f} | LR: {current_lr:.6f}"
        )

        if val_metrics['val_iou'] > best_iou:
            best_iou = val_metrics['val_iou']
            best_epoch = epoch
            history[-1]['best_iou_so_far'] = best_iou
            torch.save(model.state_dict(), os.path.join(run_dir, 'best_model.pth'))
            save_training_checkpoint(
                run_dir=run_dir,
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                best_iou=best_iou,
                best_epoch=best_epoch,
                history=history,
                loss_config=loss_config,
                args=args,
                filename='best_checkpoint.pth',
            )
            with open(os.path.join(run_dir, 'history.json'), 'w') as f:
                json.dump(history, f, indent=2)
            save_training_checkpoint(
                run_dir=run_dir,
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                best_iou=best_iou,
                best_epoch=best_epoch,
                history=history,
                loss_config=loss_config,
                args=args,
                filename='latest_checkpoint.pth',
            )
            print(f"Saved Best Model (IoU: {best_iou:.4f})")

        if epoch % 5 == 0:
            plot_metrics(history, run_dir)

    summary = {
        'experiment_name': experiment_name,
        'best_iou': best_iou,
        'best_epoch': best_epoch,
        'epochs': args.epochs,
        'loss_ablation': loss_config.to_dict(),
    }
    with open(os.path.join(run_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=4)
    plot_metrics(history, run_dir)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Loss Ablation Studies for Final Model V1')
    parser.add_argument('--data_root', type=str, default='/home/bk201/data/NUDT-SIRST', help='Path to dataset')
    parser.add_argument('--output_dir', type=str, default='checkpoints/ablation', help='Output directory')
    parser.add_argument('--epochs', type=int, default=1000)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--val_batch_size', type=int, default=1)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--image_size', type=int, default=256, help='Legacy square train patch size. Ignored when --image_height/--image_width are set.')
    parser.add_argument('--image_height', type=int, default=None, help='Train patch height, e.g. 256')
    parser.add_argument('--image_width', type=int, default=None, help='Train patch width, e.g. 256')
    parser.add_argument('--pos_crop_prob', type=float, default=0.5, help='Probability of sampling a train patch containing target pixels.')
    parser.add_argument('--test_pad_stride', type=int, default=32, help='Pad test images to a multiple of this stride, then crop metrics back to original size.')
    parser.add_argument('--d_model', type=int, default=64)

    parser.add_argument('--use_enhanced_model', action='store_true', default=True, help='Use Enhanced Model (MixPooling+CoordAttn)')
    parser.add_argument('--enable_noise', action='store_true', help='Enable Noise Augmentation')
    parser.add_argument('--enable_copy_paste', action='store_true', default=True, help='Enable Copy-Paste Augmentation')
    parser.add_argument('--enable_blur_sharpen', action='store_true', default=True, help='Enable Freq Domain Augmentation')

    parser.add_argument('--enable_iou', action='store_true', default=True, help='Enable IoU loss')
    parser.add_argument('--enable_focal', action='store_true', default=True, help='Enable Focal loss')
    parser.add_argument('--enable_dice', action='store_true', default=True, help='Enable Dice loss')
    parser.add_argument('--enable_boundary', action='store_true', default=True, help='Enable Boundary loss')
    parser.add_argument('--enable_deep_supervision', action='store_true', default=True, help='Enable Deep Supervision')

    parser.add_argument('--disable_iou', action='store_true', help='Ablation: disable IoU loss')
    parser.add_argument('--disable_focal', action='store_true', help='Ablation: disable Focal loss')
    parser.add_argument('--disable_dice', action='store_true', help='Ablation: disable Dice loss')
    parser.add_argument('--disable_boundary', action='store_true', help='Ablation: disable Boundary loss')
    parser.add_argument('--disable_deep_supervision', action='store_true', help='Ablation: disable Deep Supervision')

    parser.add_argument('--lambda_iou', type=float, default=1.0)
    parser.add_argument('--lambda_focal', type=float, default=1.0)
    parser.add_argument('--lambda_dice', type=float, default=1.0)
    parser.add_argument('--lambda_boundary', type=float, default=0.5)
    parser.add_argument('--focal_alpha', type=float, default=0.25)
    parser.add_argument('--focal_gamma', type=float, default=2.0)

    parser.add_argument('--config', type=str, default=None, help='Path to YAML config file (overrides CLI loss flags)')
    parser.add_argument('--experiment_name', type=str, default=None, help='Subdirectory name for this experiment run')
    parser.add_argument('--resume', type=str, default=None, help='Resume from a checkpoint file or experiment directory')
    parser.add_argument('--auto_resume', action='store_true', help='Automatically resume from the current run directory if a checkpoint exists')

    args = parser.parse_args()

    if args.disable_iou:
        args.enable_iou = False
    if args.disable_focal:
        args.enable_focal = False
    if args.disable_dice:
        args.enable_dice = False
    if args.disable_boundary:
        args.enable_boundary = False
    if args.disable_deep_supervision:
        args.enable_deep_supervision = False

    train(args)
