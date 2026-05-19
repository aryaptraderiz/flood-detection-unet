"""
Loss Functions untuk Segmentasi Biner
Kombinasi BCE + Dice Loss → stabil & akurat untuk kelas imbalance
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        pred   = pred.view(-1)
        target = target.view(-1)
        inter  = (pred * target).sum()
        dice   = (2. * inter + self.smooth) / (pred.sum() + target.sum() + self.smooth)
        return 1 - dice


class BCEDiceLoss(nn.Module):
    """BCE + Dice — terbaik untuk segmentasi biner"""
    def __init__(self, bce_weight=0.5):
        super().__init__()
        self.bce_weight = bce_weight
        self.bce  = nn.BCELoss()
        self.dice = DiceLoss()

    def forward(self, pred, target):
        return self.bce_weight * self.bce(pred, target) + \
               (1 - self.bce_weight) * self.dice(pred, target)


def iou_score(pred, target, threshold=0.5):
    """Intersection over Union (IoU) metric"""
    pred   = (pred > threshold).float()
    inter  = (pred * target).sum()
    union  = pred.sum() + target.sum() - inter
    return (inter + 1e-6) / (union + 1e-6)
