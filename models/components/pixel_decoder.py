import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import CoordinateAttention

class PixelDecoder(nn.Module):
    """
    Improved Pixel Decoder with Coordinate Attention
    """
    def __init__(self, d_model, backbone_dims):
        super().__init__()
        self.d_model = d_model
        
        # Lateral connections
        self.lat_16 = nn.Conv2d(backbone_dims[4], d_model, 1)
        self.lat_8 = nn.Conv2d(backbone_dims[3], d_model, 1)
        self.lat_4 = nn.Conv2d(backbone_dims[2], d_model, 1)
        self.lat_2 = nn.Conv2d(backbone_dims[1], d_model, 1)
        self.lat_1 = nn.Conv2d(backbone_dims[0], d_model, 1)
        
        # Smooth layers
        self.smooth = nn.Sequential(
            nn.Conv2d(d_model, d_model, 3, padding=1),
            nn.BatchNorm2d(d_model),
            nn.ReLU(True)
        )
        
        # Coordinate Attention for enhancement
        self.coord_attn = CoordinateAttention(d_model, d_model)
        
        # Final output
        self.final_conv = nn.Sequential(
            nn.Conv2d(d_model, d_model, 3, padding=1),
            nn.BatchNorm2d(d_model),
            nn.ReLU(True),
            nn.Conv2d(d_model, d_model, 3, padding=1),
            nn.BatchNorm2d(d_model),
            nn.ReLU(True)
        )

    def _upsample_to(self, x, target_tensor):
        target_size = target_tensor.shape[-2:]
        if x.shape[-2:] == target_size:
            return x
        return F.interpolate(x, size=target_size, mode='bilinear', align_corners=False)

    def forward(self, transformer_feat, backbone_feats, target_size):
        H, W = target_size
        
        # P5 (1/16)
        p5 = self.lat_16(backbone_feats[4]) + transformer_feat
        
        # P4 (1/8)
        p5_up = self._upsample_to(p5, backbone_feats[3])
        p4 = self.lat_8(backbone_feats[3]) + p5_up
        
        # P3 (1/4)
        p4_up = self._upsample_to(p4, backbone_feats[2])
        p3 = self.lat_4(backbone_feats[2]) + p4_up
        
        # P2 (1/2)
        p3_up = self._upsample_to(p3, backbone_feats[1])
        p2 = self.lat_2(backbone_feats[1]) + p3_up
        
        # P1 (1/1)
        p2_up = self._upsample_to(p2, backbone_feats[0])
        p1 = self.lat_1(backbone_feats[0]) + p2_up
        
        # Smooth
        p1 = self.smooth(p1)
        
        # Coordinate Attention
        p1 = self.coord_attn(p1)
        
        # Final
        out = self.final_conv(p1)
        
        if out.shape[-2:] != (H, W):
            out = F.interpolate(out, size=(H, W), mode='bilinear', align_corners=False)
            
        return out
