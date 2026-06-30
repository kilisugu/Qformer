import torch
import torch.nn as nn
import torch.nn.functional as F

class BoundaryRefinement(nn.Module):
    """
    Boundary Refinement Module (V3 from Model 7.3)
    """
    def __init__(self, d_model, fine_channels):
        super().__init__()
        self.fine_proj = nn.Sequential(
            nn.Conv2d(fine_channels, d_model, 3, padding=1),
            nn.BatchNorm2d(d_model),
            nn.ReLU(True)
        )
        self.boundary_conv = nn.Sequential(
            nn.Conv2d(1, d_model // 4, 3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(d_model // 4, d_model // 4, 3, padding=1),
            nn.ReLU(True),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(1 + d_model + d_model // 4, d_model, 3, padding=1),
            nn.BatchNorm2d(d_model),
            nn.ReLU(True),
            nn.Conv2d(d_model, d_model // 2, 3, padding=1),
            nn.BatchNorm2d(d_model // 2),
            nn.ReLU(True),
            nn.Conv2d(d_model // 2, 1, 1)
        )
        
    def forward(self, coarse_mask, fine_features):
        B, _, H, W = coarse_mask.shape
        if fine_features.shape[-2:] != (H, W):
            fine_features = F.interpolate(fine_features, size=(H, W), mode='bilinear', align_corners=False)
        
        fine = self.fine_proj(fine_features)
        boundary = self.boundary_conv(coarse_mask)
        
        feat = torch.cat([coarse_mask, fine, boundary], dim=1)
        residual = self.refine(feat)
        return coarse_mask + residual
