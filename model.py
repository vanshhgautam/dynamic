"""Model and custom asymmetric loss for safety-critical segmentation."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import MobileNet_V3_Large_Weights
from torchvision.models.segmentation import (
    LRASPP_MobileNet_V3_Large_Weights,
    lraspp_mobilenet_v3_large,
)


class LRASPPSegmenter(nn.Module):
    """Mobile and speed-oriented segmentation model based on LR-ASPP."""

    def __init__(
        self,
        num_classes: int,
        pretrained_backbone: bool = True,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()

        weights = None
        weights_backbone = None
        if pretrained_backbone:
            weights = LRASPP_MobileNet_V3_Large_Weights.DEFAULT
            weights_backbone = MobileNet_V3_Large_Weights.DEFAULT

        self.model = lraspp_mobilenet_v3_large(
            weights=weights,
            weights_backbone=weights_backbone,
        )

        # Replace classifier heads to match project classes.
        self.model.classifier.low_classifier = nn.Conv2d(40, num_classes, kernel_size=1)
        self.model.classifier.high_classifier = nn.Conv2d(128, num_classes, kernel_size=1)

        if freeze_backbone:
            self.freeze_backbone()

    def freeze_backbone(self) -> None:
        """Freeze backbone parameters for faster and stabler fine-tuning."""
        for parameter in self.model.backbone.parameters():
            parameter.requires_grad = False

    def unfreeze_backbone(self) -> None:
        """Unfreeze backbone parameters for full-network training."""
        for parameter in self.model.backbone.parameters():
            parameter.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return class logits for each pixel."""
        return self.model(x)["out"]


class AsymmetricObstacleLoss(nn.Module):
    """Cross-entropy plus strong false-negative penalties for critical obstacles.

    This loss makes missing safety-critical classes significantly more expensive
    than benign misclassifications.
    """

    def __init__(
        self,
        num_classes: int,
        critical_fn_penalties: Dict[int, float],
        ce_weight: float = 1.0,
        fn_weight: float = 1.0,
        ignore_index: int = 255,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.critical_fn_penalties = critical_fn_penalties
        self.ce_weight = ce_weight
        self.fn_weight = fn_weight
        self.ignore_index = ignore_index
        self.ce = nn.CrossEntropyLoss(ignore_index=ignore_index)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute asymmetric segmentation loss."""
        ce_term = self.ce(logits, target)

        with torch.no_grad():
            valid_mask = target != self.ignore_index

        safe_target = target.clone()
        safe_target[~valid_mask] = 0

        probs = F.softmax(logits, dim=1)
        target_one_hot = F.one_hot(safe_target, num_classes=self.num_classes)
        target_one_hot = target_one_hot.permute(0, 3, 1, 2).float()

        valid_mask_f = valid_mask.unsqueeze(1).float()
        fn_map = target_one_hot * (1.0 - probs) * valid_mask_f

        fn_penalty = logits.new_tensor(0.0)
        penalty_total = 0.0
        for class_idx, penalty in self.critical_fn_penalties.items():
            if class_idx >= self.num_classes:
                continue
            fn_class = fn_map[:, class_idx, :, :].sum() / (valid_mask_f.sum() + 1e-6)
            fn_penalty = fn_penalty + (penalty * fn_class)
            penalty_total += penalty

        if penalty_total > 0:
            fn_penalty = fn_penalty / penalty_total

        return (self.ce_weight * ce_term) + (self.fn_weight * fn_penalty)
