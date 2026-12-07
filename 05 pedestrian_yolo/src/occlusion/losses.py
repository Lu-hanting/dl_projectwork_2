from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as functional
from torch import Tensor, nn
from torchvision.ops import box_iou
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.ops import xywh2xyxy


def smooth_log(overlap: Tensor, threshold: float = 0.5) -> Tensor:
    curved = -torch.log1p(-overlap.clamp(max=threshold))
    linear = (overlap - threshold) / (1.0 - threshold) + curved
    return torch.where(overlap <= threshold, curved, linear)


def repulsion_terms(
    predicted_boxes: Tensor, assigned_indices: Tensor, ground_truth: Tensor,
    use_repgt: bool, use_repbox: bool,
) -> tuple[Tensor, Tensor]:
    """Compute terms in float32 for one image and valid, non-ignore pedestrian GT."""
    zero = predicted_boxes.sum() * 0.0
    if len(ground_truth) < 2 or not len(predicted_boxes):
        return zero, zero

    repgt, repbox = zero, zero
    if use_repgt:
        other_overlap = box_iou(predicted_boxes.detach(), ground_truth)
        other_overlap.scatter_(1, assigned_indices[:, None], -1.0)
        neighboring_boxes = ground_truth[other_overlap.argmax(dim=1)]
        intersection_min = torch.maximum(predicted_boxes[:, :2], neighboring_boxes[:, :2])
        intersection_max = torch.minimum(predicted_boxes[:, 2:], neighboring_boxes[:, 2:])
        intersection = (intersection_max - intersection_min).clamp_min(0).prod(dim=1)
        neighbor_area = (neighboring_boxes[:, 2:] - neighboring_boxes[:, :2]).prod(dim=1).clamp_min(1e-7)
        repgt = smooth_log((intersection / neighbor_area).clamp(0.0, 1.0)).mean()

    if use_repbox:
        overlaps = box_iou(predicted_boxes, predicted_boxes)
        different_targets = assigned_indices[:, None] != assigned_indices[None, :]
        pair_is_valid = torch.triu(different_targets & (overlaps > 0), diagonal=1)
        repbox = (smooth_log(overlaps.clamp(0.0, 1.0)) * pair_is_valid).sum()
        repbox = repbox / pair_is_valid.sum().clamp_min(1)
    return repgt, repbox


class OcclusionDetectionModel(DetectionModel):
    """Standard YOLO11 inference with optional training-only visible-box regression."""

    def __init__(self, *args: Any, loss_weights: tuple[float, float, float], **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.occlusion_loss_weights = loss_weights
        self.visible_box_head = nn.ModuleList()
        if loss_weights[0]:
            for regression_branch in self.model[-1].cv2:
                input_channels = regression_branch[0].conv.in_channels
                auxiliary_head = nn.Conv2d(input_channels, 4, kernel_size=1)
                nn.init.zeros_(auxiliary_head.weight)
                nn.init.zeros_(auxiliary_head.bias)
                self.visible_box_head.append(auxiliary_head)

    def init_criterion(self) -> v8DetectionLoss:
        return OcclusionLoss(self) if any(self.occlusion_loss_weights) else super().init_criterion()


class OcclusionLoss(v8DetectionLoss):
    def __init__(self, model: OcclusionDetectionModel) -> None:
        super().__init__(model)
        self.visible_box_head = model.visible_box_head
        self.visible_weight, self.repgt_weight, self.repbox_weight = model.occlusion_loss_weights

    def loss(self, predictions: dict[str, Any], batch: dict[str, Tensor]) -> tuple[Tensor, dict[str, Tensor]]:
        assignments, base_loss, metrics = self.get_assigned_targets_and_loss(predictions, batch)
        foreground, assigned_indices, _, anchor_points, strides = assignments
        batch_size = predictions["boxes"].shape[0]
        distribution = predictions["boxes"].permute(0, 2, 1).contiguous().float()
        predicted_boxes = self.bbox_decode(anchor_points.float(), distribution) * strides.float()
        zero = predicted_boxes.sum() * 0.0
        visible_total, repgt_total, repbox_total = zero, zero, zero

        feature_height, feature_width = predictions["feats"][0].shape[-2:]
        image_stride = self.stride[0].float()
        image_shape = image_stride * predicted_boxes.new_tensor([feature_width, feature_height] * 2)
        all_ground_truth = xywh2xyxy(batch["bboxes"].float()) * image_shape
        image_indices = batch["batch_idx"].long()

        if self.visible_weight:
            auxiliary_parts = [head(features).flatten(2) for head, features in zip(self.visible_box_head, predictions["feats"], strict=True)]
            auxiliary_predictions = torch.cat(auxiliary_parts, dim=2).transpose(1, 2).float()
            all_corners = batch["keypoints"][..., :2].float().clamp(0.0, 1.0)
            visible_targets = torch.cat((all_corners.amin(dim=1), all_corners.amax(dim=1)), dim=-1) * image_shape

        for image_index in range(batch_size):
            image_foreground = foreground[image_index]
            image_targets = image_indices == image_index
            full_boxes = all_ground_truth[image_targets]
            selected_boxes = predicted_boxes[image_index, image_foreground]
            target_indices = assigned_indices[image_index, image_foreground].long()
            if self.visible_weight:
                selected_auxiliary = auxiliary_predictions[image_index, image_foreground]
                targets = visible_targets[image_targets][target_indices]
                visible_total = visible_total + visible_box_loss(selected_auxiliary, selected_boxes.detach(), targets)
            repgt, repbox = repulsion_terms(selected_boxes, target_indices, full_boxes, bool(self.repgt_weight), bool(self.repbox_weight))
            repgt_total = repgt_total + repgt
            repbox_total = repbox_total + repbox

        extra = zero
        for name, value, weight in (
            ("visible_box_loss", visible_total, self.visible_weight),
            ("repgt_loss", repgt_total, self.repgt_weight),
            ("repbox_loss", repbox_total, self.repbox_weight),
        ):
            if weight:
                metrics[name] = (value / batch_size).detach()
                extra = extra + value * weight
        return base_loss * batch_size + torch.stack((extra, zero, zero)), metrics


def visible_box_loss(raw_box: Tensor, reference_box: Tensor, visible_target: Tensor) -> Tensor:
    """Predict a center offset and width/height ratio relative to the full-box proposal."""
    reference_size = (reference_box[:, 2:] - reference_box[:, :2]).clamp_min(1.0)
    reference_center = (reference_box[:, :2] + reference_box[:, 2:]) * 0.5
    target_size = visible_target[:, 2:] - visible_target[:, :2]
    target_center = (visible_target[:, :2] + visible_target[:, 2:]) * 0.5
    valid = (target_size > 0).all(dim=1)
    regression_target = torch.cat(((target_center - reference_center) / reference_size, target_size / reference_size), dim=1)
    regression_prediction = torch.cat((raw_box[:, :2], 2.0 * raw_box[:, 2:].sigmoid()), dim=1)
    per_anchor = functional.smooth_l1_loss(regression_prediction, regression_target, reduction="none").mean(dim=1)
    return (per_anchor * valid).sum() / valid.sum().clamp_min(1)
