from dataclasses import dataclass
from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base_losses import BoundaryLoss, DiceLoss, FocalLoss, SoftIoULoss


@dataclass
class LossAblationConfig:
    enable_iou: bool = True
    enable_focal: bool = True
    enable_dice: bool = True
    enable_boundary: bool = True
    enable_deep_supervision: bool = True

    lambda_iou: float = 1.0
    lambda_focal: float = 1.0
    lambda_dice: float = 1.0
    lambda_boundary: float = 0.5

    focal_alpha: float = 0.25
    focal_gamma: float = 2.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            'enable_iou': self.enable_iou,
            'enable_focal': self.enable_focal,
            'enable_dice': self.enable_dice,
            'enable_boundary': self.enable_boundary,
            'enable_deep_supervision': self.enable_deep_supervision,
            'lambda_iou': self.lambda_iou,
            'lambda_focal': self.lambda_focal,
            'lambda_dice': self.lambda_dice,
            'lambda_boundary': self.lambda_boundary,
            'focal_alpha': self.focal_alpha,
            'focal_gamma': self.focal_gamma,
        }


class ConfigurableFinalModelLoss(nn.Module):
    def __init__(self, config: LossAblationConfig):
        super().__init__()
        self.config = config

        self.iou_loss = SoftIoULoss()
        self.focal_loss = FocalLoss(alpha=config.focal_alpha, gamma=config.focal_gamma)
        self.dice_loss = DiceLoss()
        self.boundary_loss = BoundaryLoss()

    @staticmethod
    def _make_proposal_target(targets, proposal_logits):
        proposal_size = proposal_logits.shape[-2:]
        if targets.shape[-2:] == proposal_size:
            return targets

        # Max-style downsampling preserves tiny positive targets that nearest
        # interpolation can otherwise drop at the proposal heatmap scale.
        if proposal_size[0] <= targets.shape[-2] and proposal_size[1] <= targets.shape[-1]:
            return F.adaptive_max_pool2d(targets.float(), output_size=proposal_size)

        return F.interpolate(targets.float(), size=proposal_size, mode='nearest')

    def forward(self, outputs, targets):
        loss_dict = {}
        total_loss = torch.tensor(0.0, device=targets.device, dtype=targets.dtype)

        refined_mask = outputs['pred_refined_masks']
        proposal_mask = outputs.get('pred_proposal_masks')
        cfg = self.config

        loss_dict['loss_iou'] = self.iou_loss(refined_mask, targets)
        loss_dict['loss_focal_final'] = self.focal_loss(refined_mask, targets)
        if proposal_mask is not None:
            proposal_target = self._make_proposal_target(targets, proposal_mask)
            loss_dict['loss_focal_prop'] = self.focal_loss(proposal_mask, proposal_target)
            loss_dict['loss_focal'] = 0.5 * (
                loss_dict['loss_focal_prop'] + loss_dict['loss_focal_final']
            )
        else:
            loss_dict['loss_focal'] = loss_dict['loss_focal_final']
        loss_dict['loss_dice'] = self.dice_loss(refined_mask, targets)
        loss_dict['loss_boundary'] = self.boundary_loss(refined_mask, targets)

        if cfg.enable_iou:
            total_loss = total_loss + cfg.lambda_iou * loss_dict['loss_iou']
        if cfg.enable_focal:
            total_loss = total_loss + cfg.lambda_focal * loss_dict['loss_focal']
        if cfg.enable_dice:
            total_loss = total_loss + cfg.lambda_dice * loss_dict['loss_dice']
        if cfg.enable_boundary:
            total_loss = total_loss + cfg.lambda_boundary * loss_dict['loss_boundary']

        if cfg.enable_deep_supervision and 'aux_outputs' in outputs:
            for i, aux in enumerate(outputs['aux_outputs']):
                aux_mask = aux['pred_masks']
                aux_mask_merged = aux_mask.max(dim=1, keepdim=True)[0]

                l_iou = self.iou_loss(aux_mask_merged, targets)
                l_focal = self.focal_loss(aux_mask_merged, targets)
                l_dice = self.dice_loss(aux_mask_merged, targets)

                aux_total = torch.tensor(0.0, device=targets.device, dtype=targets.dtype)
                if cfg.enable_iou:
                    aux_total = aux_total + l_iou
                if cfg.enable_focal:
                    aux_total = aux_total + l_focal
                if cfg.enable_dice:
                    aux_total = aux_total + l_dice

                loss_dict[f'aux{i}_loss'] = aux_total
                total_loss = total_loss + loss_dict[f'aux{i}_loss']

        return loss_dict, total_loss


def build_configurable_loss(config: LossAblationConfig) -> ConfigurableFinalModelLoss:
    return ConfigurableFinalModelLoss(config=config)
