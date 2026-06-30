from __future__ import annotations

import math

import torch
import torch.nn.functional as F


BOUNDARY_IOU_RATIOS: tuple[float, ...] = (0.005, 0.01, 0.015, 0.02)
BOUNDARY_IOU_KEYS: tuple[str, ...] = (
    "BIoU-d0.005",
    "BIoU-d0.01",
    "BIoU-d0.015",
    "BIoU-d0.02",
)


def _ensure_nchw_mask(mask: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    if mask.ndim == 3:
        mask = mask.unsqueeze(1)
    if mask.ndim != 4 or mask.shape[1] != 1:
        raise ValueError(f"Expected mask shape [N, 1, H, W], got {tuple(mask.shape)}")
    if mask.dtype == torch.bool:
        return mask
    return mask > float(threshold)


def binary_erosion(mask: torch.Tensor, radius: int) -> torch.Tensor:
    """
    Pure PyTorch binary erosion.
    Input mask shape: [N, 1, H, W].
    The outside of image is treated as background.
    """
    mask_bool = _ensure_nchw_mask(mask)
    radius = int(radius)
    if radius <= 0:
        return mask_bool

    kernel_size = 2 * radius + 1
    padded = F.pad(mask_bool.to(dtype=torch.float32), (radius, radius, radius, radius), mode="constant", value=0.0)
    eroded = 1.0 - F.max_pool2d(1.0 - padded, kernel_size=kernel_size, stride=1, padding=0)
    return eroded > 0.5


def mask_to_inner_boundary(mask: torch.Tensor, radius: int) -> torch.Tensor:
    """
    Compute inner boundary band:
    boundary = mask - erosion(mask, radius)
    This corresponds to mask pixels within d pixels from the contour.
    """
    mask_bool = _ensure_nchw_mask(mask)
    eroded = binary_erosion(mask_bool, radius=radius)
    return mask_bool & (~eroded)


def boundary_iou(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
    dilation_ratio: float = 0.02,
    dilation_pixels: int | None = None,
    pred_is_logits: bool = False,
    reduction: str = "mean",
    eps: float = 1e-7,
) -> torch.Tensor:
    """
    Compute Boundary IoU for binary segmentation.

    pred shape: [N, 1, H, W] or [1, 1, H, W]
    target shape: [N, 1, H, W] or [1, 1, H, W]

    If pred_is_logits is True, apply sigmoid first.
    Otherwise, treat pred as probability map or binary mask and threshold directly.

    The boundary width is:
    radius = round(dilation_ratio * sqrt(H^2 + W^2))

    Empty mask handling:
    If both pred boundary and target boundary are empty, return 1.
    If only one is empty, return 0.
    """
    if pred_is_logits:
        pred_mask = _ensure_nchw_mask(pred.sigmoid(), threshold=threshold)
    else:
        pred_mask = _ensure_nchw_mask(pred, threshold=threshold)
    target_mask = _ensure_nchw_mask(target, threshold=threshold)

    if pred_mask.shape != target_mask.shape:
        raise ValueError(
            f"pred and target shape mismatch: {tuple(pred_mask.shape)} vs {tuple(target_mask.shape)}"
        )

    _, _, height, width = pred_mask.shape
    if dilation_pixels is None:
        diagonal = math.sqrt(float(height * height + width * width))
        radius = max(1, int(round(float(dilation_ratio) * diagonal)))
    else:
        radius = max(1, int(dilation_pixels))

    pred_boundary = mask_to_inner_boundary(pred_mask, radius=radius)
    target_boundary = mask_to_inner_boundary(target_mask, radius=radius)

    pred_sum = pred_boundary.flatten(1).sum(dim=1).to(dtype=torch.float32)
    target_sum = target_boundary.flatten(1).sum(dim=1).to(dtype=torch.float32)
    intersection = (pred_boundary & target_boundary).flatten(1).sum(dim=1).to(dtype=torch.float32)
    union = (pred_boundary | target_boundary).flatten(1).sum(dim=1).to(dtype=torch.float32)

    scores = torch.zeros_like(intersection, dtype=torch.float32)
    both_empty = (pred_sum == 0) & (target_sum == 0)
    one_empty = (pred_sum == 0) ^ (target_sum == 0)
    normal = ~(both_empty | one_empty)

    scores[both_empty] = 1.0
    scores[one_empty] = 0.0
    if normal.any():
        scores[normal] = intersection[normal] / union[normal].clamp_min(float(eps))

    if reduction == "none":
        return scores
    if reduction == "mean":
        return scores.mean()
    if reduction == "sum":
        return scores.sum()
    raise ValueError(f"Unsupported reduction: {reduction}")


def boundary_iou_multi_d(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
    dilation_ratios: tuple[float, ...] = BOUNDARY_IOU_RATIOS,
    pred_is_logits: bool = False,
    reduction: str = "mean",
    eps: float = 1e-7,
) -> dict[str, torch.Tensor]:
    """
    Return:
    {
        "BIoU-d0.005": tensor,
        "BIoU-d0.01": tensor,
        "BIoU-d0.015": tensor,
        "BIoU-d0.02": tensor,
    }
    """
    if tuple(dilation_ratios) == BOUNDARY_IOU_RATIOS:
        keys = BOUNDARY_IOU_KEYS
    else:
        keys = tuple(f"BIoU-d{ratio:g}" for ratio in dilation_ratios)

    out = {}
    for key, ratio in zip(keys, dilation_ratios):
        out[key] = boundary_iou(
            pred=pred,
            target=target,
            threshold=threshold,
            dilation_ratio=float(ratio),
            dilation_pixels=None,
            pred_is_logits=pred_is_logits,
            reduction=reduction,
            eps=eps,
        )
    return out


def run_boundary_iou_self_test(device: str | torch.device | None = None) -> None:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    target = torch.zeros((1, 1, 64, 64), dtype=torch.float32, device=device)
    target[:, :, 16:48, 16:48] = 1.0

    pred_same = target.clone()
    same_scores = boundary_iou_multi_d(pred_same, target, reduction="none")
    for key, value in same_scores.items():
        if not torch.allclose(value, torch.ones_like(value), atol=1e-6, rtol=0.0):
            raise AssertionError(f"{key} identical-mask self test failed: {value}")

    pred_shift = torch.zeros_like(target)
    pred_shift[:, :, 18:50, 19:51] = 1.0
    shift_scores = boundary_iou_multi_d(pred_shift, target, reduction="none")
    for key, value in shift_scores.items():
        if not torch.all(value < 1.0):
            raise AssertionError(f"{key} shifted-mask self test failed: {value}")

    empty_pred = torch.zeros_like(target)
    empty_target = torch.zeros_like(target)
    empty_scores = boundary_iou_multi_d(empty_pred, empty_target, reduction="none")
    for key, value in empty_scores.items():
        if not torch.allclose(value, torch.ones_like(value), atol=1e-6, rtol=0.0):
            raise AssertionError(f"{key} empty-empty self test failed: {value}")

    one_empty_scores = boundary_iou_multi_d(empty_pred, target, reduction="none")
    for key, value in one_empty_scores.items():
        if not torch.allclose(value, torch.zeros_like(value), atol=1e-6, rtol=0.0):
            raise AssertionError(f"{key} one-empty self test failed: {value}")

    batch_pred = torch.cat([pred_same, pred_shift], dim=0)
    batch_target = torch.cat([target, target], dim=0)
    batch_scores = boundary_iou_multi_d(batch_pred, batch_target, reduction="none")
    for key, value in batch_scores.items():
        if value.shape != (2,):
            raise AssertionError(f"{key} batched self test failed: shape={tuple(value.shape)}")

