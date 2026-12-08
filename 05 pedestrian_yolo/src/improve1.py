# SPDX-License-Identifier: AGPL-3.0-only
"""Training-only loss for YOLO11s on Ultralytics 8.4.224."""

import torch
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.ops import xywh2xyxy
from ultralytics.utils.tal import make_anchors


def negative_ignore_mask(anchor_pixels, foreground, ignore_boxes, ignore_batch_idx, image_scale):
    """Select background anchors whose centers fall inside an ignore box for their image."""
    mask = torch.zeros_like(foreground)
    ignore_pixels = xywh2xyxy(ignore_boxes.float() * image_scale.float())
    points = anchor_pixels.float()
    for batch_index in range(foreground.shape[0]):
        boxes = ignore_pixels[ignore_batch_idx == batch_index]
        if boxes.numel():
            inside = ((points[:, None] >= boxes[:, :2]) & (points[:, None] <= boxes[:, 2:])).all(dim=-1)
            mask[batch_index] = inside.any(dim=1)
    return mask & ~foreground


@torch.no_grad()
def quality_targets(target_scores, foreground, pred_boxes, matched_boxes, weight):
    """Mix the original TAL score with aligned IoU for matched pedestrians."""
    quality = bbox_iou(pred_boxes[foreground].float(), matched_boxes[foreground].float(), xywh=False)
    result = target_scores.clone()
    result[foreground] = torch.lerp(target_scores[foreground].float(), quality.clamp(0, 1), weight).to(result.dtype)
    return result


class ImprovedDetectionLoss(v8DetectionLoss):
    def __init__(self, model, *, use_ignore=False, quality_weight=0.0):
        super().__init__(model)
        if self.nc != 1 or not 0 <= quality_weight <= 1:
            raise ValueError("Improve1 requires single-class detection and quality weight in [0, 1]")
        self.use_ignore = use_ignore
        self.quality_weight = quality_weight

    def get_assigned_targets_and_loss(self, preds, batch, **assign_kwargs):
        if not self.use_ignore and not self.quality_weight:
            return super().get_assigned_targets_and_loss(preds, batch, **assign_kwargs)

        # Assignment and regression follow Ultralytics v8.4.224 under AGPL-3.0.
        pred_distri = preds["boxes"].permute(0, 2, 1).contiguous()
        pred_scores = preds["scores"].permute(0, 2, 1).contiguous()
        anchor_points, strides = make_anchors(preds["feats"], self.stride, 0.5)
        imgsz = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=pred_scores.dtype) * self.stride[0]
        scale = imgsz[[1, 0, 1, 0]]
        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), dim=1)
        targets = self.preprocess(targets.to(self.device), pred_scores.shape[0], scale_tensor=scale)
        gt_labels, gt_boxes = targets.split((1, 4), dim=2)

        pred_boxes = self.bbox_decode(anchor_points, pred_distri)
        pred_pixels = (pred_boxes.detach() * strides).type(gt_boxes.dtype)
        _, matched_boxes, tal_scores, foreground, gt_idx = self.assigner(
            pred_scores.detach().sigmoid(), pred_pixels, anchor_points * strides,
            gt_labels, gt_boxes, gt_boxes.sum(2, keepdim=True).gt_(0.0), **assign_kwargs,
        )
        normalizer = tal_scores.sum().clamp_(min=1)
        cls_targets = tal_scores
        if self.quality_weight:
            cls_targets = quality_targets(tal_scores, foreground, pred_pixels, matched_boxes, self.quality_weight)
        bce = self.bce(pred_scores, cls_targets.to(pred_scores.dtype))
        if self.class_weights is not None:
            bce = bce * self.class_weights
        if self.use_ignore and batch["ignore_bboxes"].numel():
            ignored = negative_ignore_mask(
                anchor_points * strides, foreground, batch["ignore_bboxes"], batch["ignore_batch_idx"], scale,
            )
            bce = bce.masked_fill(ignored.unsqueeze(-1), 0)

        box_loss, dfl_loss = self.bbox_loss(
            pred_distri, pred_boxes, anchor_points, matched_boxes / strides, tal_scores,
            normalizer, foreground, imgsz, strides,
        )
        loss = torch.stack((box_loss * self.hyp.box, bce.sum() / normalizer * self.hyp.cls, dfl_loss * self.hyp.dfl))
        return (foreground, gt_idx, matched_boxes, anchor_points, strides), loss, dict(zip(self.loss_names, loss.detach()))
