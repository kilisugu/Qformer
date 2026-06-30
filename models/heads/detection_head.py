import torch
import torch.nn as nn

class ProposalHead(nn.Module):
    def __init__(self, in_channels, hidden_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, 1, 1)
        )
    
    def forward(self, x):
        return self.net(x)

class DetectionHead(nn.Module):
    def __init__(self, d_model, num_classes=1):
        super().__init__()
        self.class_embed = nn.Linear(d_model, num_classes + 1)
        self.bbox_embed = nn.Sequential(
            nn.Linear(d_model, d_model), nn.ReLU(),
            nn.Linear(d_model, 4)
        )
    
    def forward(self, decoder_output):
        return self.class_embed(decoder_output), self.bbox_embed(decoder_output).sigmoid()
