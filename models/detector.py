import torch
import torch.nn as nn
import torch.nn.functional as F

from .components.backbone import DenseUNetBackbone
from .components.transformer import DeformableTransformerEncoder, TransformerDecoder
from .components.pixel_decoder import PixelDecoder

from .heads.mask_head import EnhancedEfficientMaskHeadV1
from .heads.detection_head import ProposalHead, DetectionHead
from .heads.refinement import BoundaryRefinement

class HeatmapGuidedQuerySelection(nn.Module):
    def __init__(self, d_model, num_queries, nms_kernel_size=5):
        super().__init__()
        self.num_queries = num_queries
        self.nms_kernel_size = nms_kernel_size
        self.bbox_embed = nn.Sequential(
            nn.Linear(d_model, d_model), nn.ReLU(),
            nn.Linear(d_model, d_model), nn.ReLU(),
            nn.Linear(d_model, 4)
        )
        
    def _spatial_nms(self, scores, spatial_shapes):
        B = scores.shape[0]
        nms_scores = torch.zeros_like(scores)
        start_idx = 0
        for lvl, (h, w) in enumerate(spatial_shapes):
            h, w = int(h), int(w)
            end_idx = start_idx + h * w
            level_scores = scores[:, start_idx:end_idx].view(B, 1, h, w)
            pooled = F.max_pool2d(
                level_scores, kernel_size=self.nms_kernel_size, stride=1, padding=self.nms_kernel_size // 2
            )
            is_local_max = (level_scores == pooled).float()
            nms_level_scores = level_scores * is_local_max
            nms_scores[:, start_idx:end_idx] = nms_level_scores.view(B, -1)
            start_idx = end_idx
        return nms_scores
        
    def forward(self, memory, proposal_heatmap, spatial_shapes=None):
        B, N, C = memory.shape
        scores = proposal_heatmap.view(B, -1)
        if spatial_shapes is not None:
             h, w = spatial_shapes[0]
             scores = self._spatial_nms(scores, [(h, w)])
        
        topk_scores, topk_indices = torch.topk(scores, self.num_queries, dim=1)
        topk_indices_expanded = topk_indices.unsqueeze(-1).expand(-1, -1, C)
        topk_features = torch.gather(memory, 1, topk_indices_expanded)
        init_boxes = self.bbox_embed(topk_features).sigmoid()
        return topk_features, init_boxes, topk_indices


class SmallTargetDetectorFinal(nn.Module):
    """
    Final Small Target Detector (Model 8)
    """
    def __init__(
        self, 
        in_channels=3, 
        base_channels=8, 
        d_model=32, 
        nhead=4,
        num_encoder_layers=2, 
        num_decoder_layers=2, 
        dim_feedforward=128,
        dropout=0.1, 
        num_classes=1, 
        num_queries=20,
        nms_kernel_size=5,
        use_enhanced_model=True
    ):
        super().__init__()
        
        self.use_enhanced_model = use_enhanced_model
        
        self.backbone = DenseUNetBackbone(in_channels=in_channels, base_channels=base_channels)
        self.d_model = d_model
        
        # Transformer Encoder
        self.cross_scale_encoder = DeformableTransformerEncoder(
            d_model=d_model, nhead=nhead, num_layers=num_encoder_layers,
            dim_feedforward=dim_feedforward, dropout=dropout,
            dim_4=self.backbone.feature_dims[2],
            dim_8=self.backbone.feature_dims[3],
            dim_16=self.backbone.feature_dims[4],
            num_feature_levels=3
        )
        
        # Proposal Head
        self.proposal_head = ProposalHead(
            in_channels=self.backbone.feature_dims[2], 
            hidden_dim=d_model
        )
        
        # Query Selection
        self.query_selection = HeatmapGuidedQuerySelection(
            d_model, num_queries, nms_kernel_size=nms_kernel_size
        )
        
        # Build independent decoder layers. Reusing the same module instance
        # would unintentionally tie weights across all decoder stages.
        self.decoder_layers = nn.ModuleList([
            nn.TransformerDecoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
                dropout=dropout, activation='relu', batch_first=True
            )
            for _ in range(num_decoder_layers)
        ])
        
        # Detection Head
        self.detection_head = DetectionHead(d_model=d_model, num_classes=num_classes)
        
        # Pixel Decoder
        self.pixel_decoder = PixelDecoder(
            d_model=d_model, 
            backbone_dims=self.backbone.feature_dims
        )
        
        # Mask Head
        if use_enhanced_model:
            self.mask_head = EnhancedEfficientMaskHeadV1(d_model)
        else:
            self.mask_head = EnhancedEfficientMaskHeadV1(d_model) # Placeholder
            
        # Boundary Refinement
        self.boundary_refine = BoundaryRefinement(
            d_model=d_model,
            fine_channels=self.backbone.feature_dims[0]
        )
        
    def forward(self, images):
        B, C, H, W = images.shape
        ms_feats = self.backbone(images)
        
        # Encoder
        encoded, spatial_shapes = self.cross_scale_encoder(ms_feats[2], ms_feats[3], ms_feats[4])
        
        # Proposal
        proposal_heatmap = self.proposal_head(ms_feats[2])
        
        # Query Selection
        query_features, init_boxes, topk_indices = self.query_selection(
            encoded, proposal_heatmap=proposal_heatmap, spatial_shapes=spatial_shapes
        )
        
        # Pixel Decoder
        f16 = ms_feats[4]
        len_4 = ms_feats[2].shape[2] * ms_feats[2].shape[3]
        len_8 = ms_feats[3].shape[2] * ms_feats[3].shape[3]
        start_16 = len_4 + len_8
        
        encoded_16 = encoded[:, start_16:, :]
        encoded_16_spatial = encoded_16.transpose(1, 2).view(B, self.d_model, f16.shape[2], f16.shape[3])
        
        mask_features = self.pixel_decoder(encoded_16_spatial, ms_feats, target_size=(H, W))
        
        # Decoder with Deep Supervision
        outputs_class = []
        outputs_masks = []
        
        hidden_states = query_features
        
        aux_outputs = []
        
        for layer in self.decoder_layers:
            hidden_states = layer(hidden_states, encoded)
            
            # Predict
            pred_logits, pred_boxes = self.detection_head(hidden_states)
            mask_logits = self.mask_head(hidden_states, mask_features)
            
            aux_outputs.append({
                'pred_logits': pred_logits,
                'pred_boxes': pred_boxes,
                'pred_masks': mask_logits
            })
            
        # Final Output is the last one
        final_out = aux_outputs[-1]
        
        # Refinement (On final mask)
        merged_mask, _ = final_out['pred_masks'].max(dim=1, keepdim=True)
        refined_mask = self.boundary_refine(merged_mask.sigmoid(), ms_feats[0])
        
        return {
            'pred_logits': final_out['pred_logits'],
            'pred_boxes': final_out['pred_boxes'],
            'pred_masks': final_out['pred_masks'],
            'pred_refined_masks': refined_mask,
            'pred_proposal_masks': proposal_heatmap,
            'aux_outputs': aux_outputs[:-1] # All except last one as aux
        }

    def predict(self, images, threshold=0.5):
        self.eval()
        with torch.no_grad():
            outputs = self.forward(images)
            masks = outputs['pred_refined_masks'].sigmoid()
            return (masks > threshold).float()
