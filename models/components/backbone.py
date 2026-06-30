import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import CoordinateAttention

class ResBlock_CA(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        self.ca = CoordinateAttention(out_channels, out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = self.shortcut(x)
        out = self.conv_block(x)
        out = self.ca(out)
        out += residual
        out = self.relu(out)
        return out

class HighResolutionEnhancement(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.local_enhance = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.detail_enhance = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.fusion = nn.Conv2d(channels * 2, channels, 1)
        
    def forward(self, x):
        local = self.local_enhance(x)
        detail = self.detail_enhance(x)
        fused = self.fusion(torch.cat([local, detail], dim=1))
        return x + fused

class DenseUNetBackbone(nn.Module):
    def __init__(self, in_channels=3, base_channels=8):
        super().__init__()
        self.feature_dims = [
            base_channels,      # 1/1
            base_channels * 2,  # 1/2
            base_channels * 4,  # 1/4
            base_channels * 8,  # 1/8
            base_channels * 16  # 1/16
        ]
        
        self.layer1 = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True)
        )
        self.hr_enhance_1 = HighResolutionEnhancement(base_channels)
        self.layer2 = ResBlock_CA(base_channels, self.feature_dims[1], stride=2)
        self.hr_enhance_2 = HighResolutionEnhancement(self.feature_dims[1])
        self.proj3 = nn.Conv2d(self.feature_dims[1] + self.feature_dims[0], self.feature_dims[1], 1, bias=False)
        self.layer3 = ResBlock_CA(self.feature_dims[1], self.feature_dims[2], stride=2)
        self.proj4 = nn.Conv2d(self.feature_dims[2] + self.feature_dims[1] + self.feature_dims[0], self.feature_dims[2], 1, bias=False)
        self.layer4 = ResBlock_CA(self.feature_dims[2], self.feature_dims[3], stride=2)
        self.proj5 = nn.Conv2d(self.feature_dims[3] + self.feature_dims[2] + self.feature_dims[1] + self.feature_dims[0], self.feature_dims[3], 1, bias=False)
        self.layer5 = ResBlock_CA(self.feature_dims[3], self.feature_dims[4], stride=2)

    def _downsample_to(self, x, target_size):
        if x.shape[-2:] == target_size:
            return x
        return F.adaptive_max_pool2d(x, output_size=target_size)

    def forward(self, x):
        x1 = self.layer1(x)
        x1 = self.hr_enhance_1(x1)
        x2 = self.layer2(x1)
        x2 = self.hr_enhance_2(x2)
        
        x1_down2 = self._downsample_to(x1, x2.shape[-2:])
        x3_in = torch.cat([x2, x1_down2], dim=1)
        x3_in = self.proj3(x3_in)
        x3 = self.layer3(x3_in)
        
        x2_down2 = self._downsample_to(x2, x3.shape[-2:])
        x1_down4 = self._downsample_to(x1, x3.shape[-2:])
        x4_in = torch.cat([x3, x2_down2, x1_down4], dim=1)
        x4_in = self.proj4(x4_in)
        x4 = self.layer4(x4_in)
        
        x3_down2 = self._downsample_to(x3, x4.shape[-2:])
        x2_down4 = self._downsample_to(x2, x4.shape[-2:])
        x1_down8 = self._downsample_to(x1, x4.shape[-2:])
        x5_in = torch.cat([x4, x3_down2, x2_down4, x1_down8], dim=1)
        x5_in = self.proj5(x5_in)
        x5 = self.layer5(x5_in)
        
        return [x1, x2, x3, x4, x5]
