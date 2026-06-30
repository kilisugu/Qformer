import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# Import Deformable Attention from local ops
try:
    from ..ops.modules import MSDeformAttn
    HAS_DEFORM_ATTN = True
except ImportError:
    HAS_DEFORM_ATTN = False
    print("Warning: MSDeformAttn not found in local models.ops, using standard Attention")

class PositionalEncoding2D(nn.Module):
    def __init__(self, d_model, max_h=512, max_w=512):
        super().__init__()
        pe = torch.zeros(d_model, max_h, max_w)
        d_model_half = d_model // 2
        div_term = torch.exp(torch.arange(0., d_model_half, 2) * -(math.log(10000.0) / d_model_half))
        pos_h = torch.arange(0., max_h).unsqueeze(1)
        pos_w = torch.arange(0., max_w).unsqueeze(1)
        pe_h = torch.zeros(d_model_half, max_h, max_w)
        pe_h[0::2, :, :] = torch.sin(pos_h * div_term).transpose(0, 1).unsqueeze(2).repeat(1, 1, max_w)
        pe_h[1::2, :, :] = torch.cos(pos_h * div_term).transpose(0, 1).unsqueeze(2).repeat(1, 1, max_w)
        pe_w = torch.zeros(d_model_half, max_h, max_w)
        pe_w[0::2, :, :] = torch.sin(pos_w * div_term).transpose(0, 1).unsqueeze(1).repeat(1, max_h, 1)
        pe_w[1::2, :, :] = torch.cos(pos_w * div_term).transpose(0, 1).unsqueeze(1).repeat(1, max_h, 1)
        pe[:d_model_half, :, :] = pe_h
        pe[d_model_half:, :, :] = pe_w
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        return x + self.pe[:, :x.size(2), :x.size(3)].unsqueeze(0)

class DeformableTransformerEncoderLayer(nn.Module):
    def __init__(self, d_model=256, d_ffn=1024, dropout=0.1, activation="relu",
                 n_levels=3, n_heads=8, n_points=4):
        super().__init__()
        if HAS_DEFORM_ATTN:
            self.self_attn = MSDeformAttn(d_model, n_levels, n_heads, n_points)
        else:
            self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, d_ffn)
        self.activation = F.relu
        self.dropout2 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.dropout3 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.has_deform = HAS_DEFORM_ATTN

    @staticmethod
    def with_pos_embed(tensor, pos):
        return tensor if pos is None else tensor + pos

    def forward(self, src, pos, reference_points, spatial_shapes, level_start_index, padding_mask=None):
        if self.has_deform:
            src2 = self.self_attn(self.with_pos_embed(src, pos), reference_points, src, spatial_shapes, level_start_index, padding_mask)
        else:
            q = k = self.with_pos_embed(src, pos)
            src2, _ = self.self_attn(q, k, src)
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src2 = self.linear2(self.dropout2(self.activation(self.linear1(src))))
        src = src + self.dropout3(src2)
        src = self.norm2(src)
        return src

def get_reference_points(spatial_shapes, device):
    reference_points_list = []
    for lvl, (H_, W_) in enumerate(spatial_shapes):
        ref_y, ref_x = torch.meshgrid(
            torch.linspace(0.5, H_ - 0.5, H_, dtype=torch.float32, device=device),
            torch.linspace(0.5, W_ - 0.5, W_, dtype=torch.float32, device=device)
        )
        ref_y = ref_y.reshape(-1)[None] / H_
        ref_x = ref_x.reshape(-1)[None] / W_
        ref = torch.stack((ref_x, ref_y), -1)
        reference_points_list.append(ref)
    reference_points = torch.cat(reference_points_list, 1)
    reference_points = reference_points[:, :, None]
    return reference_points

class DeformableTransformerEncoder(nn.Module):
    def __init__(self, d_model=32, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.1,
                 dim_4=32, dim_8=64, dim_16=128, num_feature_levels=3):
        super().__init__()
        self.proj_4 = nn.Conv2d(dim_4, d_model, 1)
        self.proj_8 = nn.Conv2d(dim_8, d_model, 1)
        self.proj_16 = nn.Conv2d(dim_16, d_model, 1)
        self.pos_encoding = PositionalEncoding2D(d_model)
        self.layers = nn.ModuleList([
            DeformableTransformerEncoderLayer(
                d_model=d_model, d_ffn=dim_feedforward, dropout=dropout,
                n_levels=num_feature_levels, n_heads=nhead, n_points=4
            ) for _ in range(num_layers)
        ])
        self.num_feature_levels = num_feature_levels
        self.level_embed = nn.Parameter(torch.Tensor(num_feature_levels, d_model))
        nn.init.normal_(self.level_embed)

    def forward(self, feat_4, feat_8, feat_16):
        srcs = [self.proj_4(feat_4), self.proj_8(feat_8), self.proj_16(feat_16)]
        src_flatten = []
        pos_flatten = []
        spatial_shapes = []
        
        for lvl, src in enumerate(srcs):
            bs, c, h, w = src.shape
            spatial_shapes.append((h, w))
            pos = self.pos_encoding(src)
            src = src.flatten(2).transpose(1, 2)
            pos = pos.flatten(2).transpose(1, 2)
            pos = pos + self.level_embed[lvl].view(1, 1, -1)
            src_flatten.append(src)
            pos_flatten.append(pos)
            
        src_flatten = torch.cat(src_flatten, 1)
        pos_flatten = torch.cat(pos_flatten, 1)
        
        spatial_shapes_tensor = torch.as_tensor(spatial_shapes, dtype=torch.long, device=src_flatten.device)
        level_start_index = torch.cat((spatial_shapes_tensor.new_zeros((1, )), spatial_shapes_tensor.prod(1).cumsum(0)[:-1]))
        
        if HAS_DEFORM_ATTN:
            reference_points = get_reference_points(spatial_shapes, device=src_flatten.device)
            reference_points = reference_points.repeat(src_flatten.shape[0], 1, 1, 1).repeat(1, 1, self.num_feature_levels, 1)
        else:
            reference_points = None
        
        output = src_flatten
        for layer in self.layers:
            output = layer(output, pos_flatten, reference_points, spatial_shapes_tensor, level_start_index)
            
        return output, spatial_shapes

class TransformerDecoder(nn.Module):
    def __init__(self, d_model=256, nhead=8, num_decoder_layers=6, dim_feedforward=1024, dropout=0.1):
        super().__init__()
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, activation='relu', batch_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)
        
    def forward(self, tgt, memory):
        return self.transformer_decoder(tgt, memory)
