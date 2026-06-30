import torch
import torch.nn as nn
import torch.nn.functional as F

class EnhancedEfficientMaskHeadV1(nn.Module):
    """
    Enhanced EfficientMaskHead V1
    Improvements:
    1. Mix Pooling (Mean + Max) for query
    2. CoordConv (Positional Encoding in Mask Features)
    """
    def __init__(self, d_model, num_conv_layers=3):
        super().__init__()
        self.d_model = d_model
        
        self.query_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, d_model)
        )
        
        # FiLM Generators
        self.film_generators = nn.ModuleList()
        # Input to film gen is d_model (from query)
        # We use channels list for intermediate convs
        channels = [d_model] + [d_model // 2] * num_conv_layers
        
        for i in range(num_conv_layers):
            out_ch = channels[i + 1]
            self.film_generators.append(
                nn.Linear(d_model, out_ch * 2)  # gamma + beta
            )
        
        # Convs
        self.convs = nn.ModuleList()
        for i in range(num_conv_layers):
            in_ch = channels[i]
            out_ch = channels[i + 1]
            self.convs.append(nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, padding=1),
                nn.GroupNorm(min(8, out_ch), out_ch),
            ))
            
        # Mask Projection (Input: d_model + 2 for CoordConv)
        self.mask_proj = nn.Conv2d(d_model + 2, d_model, 1)
        
        # Output Projection
        self.out_proj = nn.Conv2d(d_model // 2, d_model, 1)
        
    def forward(self, decoder_output, mask_features):
        B, Q, C = decoder_output.shape
        _, _, H, W = mask_features.shape
        
        # 1. Query Projection
        query_embed = self.query_proj(decoder_output)
        
        # 2. CoordConv: Add x, y coordinates to mask features
        y_coords = torch.linspace(-1, 1, H, device=mask_features.device).view(1, 1, H, 1).repeat(B, 1, 1, W)
        x_coords = torch.linspace(-1, 1, W, device=mask_features.device).view(1, 1, 1, W).repeat(B, 1, H, 1)
        mask_features_coord = torch.cat([mask_features, x_coords, y_coords], dim=1) # [B, C+2, H, W]
        
        # 3. Project Mask Features
        x = self.mask_proj(mask_features_coord)
        
        # 4. Mix Pooling (Mean + Max)
        query_mean = decoder_output.mean(dim=1)
        query_max = decoder_output.max(dim=1)[0]
        avg_query = (query_mean + query_max) / 2.0
        
        # 5. FiLM Modulation
        for conv, film_gen in zip(self.convs, self.film_generators):
            film_params = film_gen(avg_query)
            out_ch = film_params.shape[1] // 2
            gamma = film_params[:, :out_ch].view(B, out_ch, 1, 1)
            beta = film_params[:, out_ch:].view(B, out_ch, 1, 1)
            
            x = conv(x)
            x = x * (1 + gamma) + beta
            x = F.relu(x)
            
        # 6. Output Projection
        x = self.out_proj(x)
        
        # 7. Dot Product
        masks = torch.einsum("bqc,bchw->bqhw", query_embed, x)
        
        return masks
