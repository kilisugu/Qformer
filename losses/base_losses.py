"""
Base loss classes (from final_model_v1).
Used by ConfigurableFinalModelLoss for ablation studies.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftIoULoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        pred = pred.sigmoid() if pred.requires_grad else pred
        pred = pred.view(pred.size(0), -1)
        target = target.view(target.size(0), -1)
        intersection = (pred * target).sum(dim=1)
        union = pred.sum(dim=1) + target.sum(dim=1) - intersection
        iou = (intersection + self.smooth) / (union + self.smooth)
        return (1 - iou).mean()


class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        pred = pred.sigmoid() if pred.requires_grad else pred
        pred = pred.view(pred.size(0), -1)
        target = target.view(target.size(0), -1)
        intersection = (pred * target).sum(dim=1)
        dice = (2. * intersection + self.smooth) / (pred.sum(dim=1) + target.sum(dim=1) + self.smooth)
        return (1 - dice).mean()


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred, target):
        bce = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        pt = torch.exp(-bce)
        focal = self.alpha * (1 - pt) ** self.gamma * bce
        return focal.mean()


class BoundaryLoss(nn.Module):
    def __init__(self):
        super().__init__()
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)

    def _get_boundary(self, mask):
        gx = F.conv2d(mask, self.sobel_x, padding=1)
        gy = F.conv2d(mask, self.sobel_y, padding=1)
        boundary = torch.sqrt(gx ** 2 + gy ** 2 + 1e-6)
        boundary = boundary / (boundary.max() + 1e-6)
        return boundary

    def forward(self, pred, target):
        pred_boundary = self._get_boundary(pred.sigmoid())
        target_boundary = self._get_boundary(target)
        return F.l1_loss(pred_boundary, target_boundary)


class NWDLoss(nn.Module):
    """
    Normalized Wasserstein Distance (NWD) Loss adapted for Segmentation.
    Computes a simplified Wasserstein-like distance between two spatial distributions
    (prediction and target masks) over the image plane.
    """
    def __init__(self, constant=12.8):
        # constant default to 12.8 as seen in standard NWD applications
        super().__init__()
        self.constant = constant
    
    def forward(self, pred, target):
        # pred: (B, 1, H, W) logits or prob, target: (B, 1, H, W)
        pred = pred.sigmoid() if pred.requires_grad else pred
        
        # Flatten spatial dims to treat them as probability distributions over pixels
        B, C, H, W = pred.shape
        pred_flat = pred.view(B, -1)
        target_flat = target.view(B, -1)

        # Normalize to make them proper probability distributions over the spatial map
        pred_sum = pred_flat.sum(dim=1, keepdim=True).clamp(min=1e-6)
        target_sum = target_flat.sum(dim=1, keepdim=True).clamp(min=1e-6)
        
        pred_pdf = pred_flat / pred_sum
        target_pdf = target_flat / target_sum
        
        # Compute L2 distance over probability distributions as a proxy for Wasserstein
        # For a full W2 metric, we'd need location tracking, but this distributional loss 
        # heavily penalizes spatial shifts. NWD formula: exp(-W_2(Na, Nb)/C)
        # Using L2 norm of PDF differences as W2 proxy
        w2_proxy = torch.norm(pred_pdf - target_pdf, p=2, dim=1)
        
        # Compute NWD: exp(-sqrt(w2) / constant)
        nwd = torch.exp(-w2_proxy / self.constant)
        
        # NWD is a similarity measure (0 to 1). We want a loss to minimize.
        loss = 1.0 - nwd
        
        return loss.mean()
