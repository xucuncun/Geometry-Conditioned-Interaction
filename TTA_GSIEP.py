import os
import warnings

import cv2
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch.utils.data

import utils
from GCI.sam2.get_GCI import get_GCI

warnings.filterwarnings(
    "ignore",
    message="TypedStorage is deprecated.*",
    category=UserWarning,
)

TTA_MODEL_FAMILY = "GCI"
TTA_SAM_TYPE = "sam2.1_hiera_l"
TTA_MODEL_NAME = "GCI"
TTA_SAVE_NAME = "GCI"
TTA_SEED = 0
INTERACTIVE_STEPS = 5

FOCAL_LOSS_WEIGHT = 20.0
DICE_LOSS_WEIGHT = 1.0
FOCAL_ALPHA = 0.25
FOCAL_GAMMA = 2.0

torch.multiprocessing.set_sharing_strategy("file_system")

seed_base = TTA_SEED
g = torch.Generator()
g.manual_seed(seed_base)


def _unwrap_model(model):
    return model.module if hasattr(model, "module") else model


def _resolve_tta_model_family():
    return TTA_MODEL_FAMILY


def _resolve_tta_sam_type():
    return TTA_SAM_TYPE


def _resolve_tta_model_name():
    return TTA_MODEL_NAME


def _resolve_ar_cov_use(args):
    ar_cov_use = str(getattr(args, "ar_cov_use", "pred") or "pred").strip().lower()
    if ar_cov_use not in ("pred", "random", "target"):
        raise ValueError("--ar-cov-use only supports pred, random, or target.")
    return ar_cov_use


def _resolve_ar_cov_choice(args):
    ar_cov_choice = str(getattr(args, "ar_cov_choice", "all") or "all").strip().lower()
    if ar_cov_choice not in ("ar", "cov", "all"):
        raise ValueError("--ar-cov-choice only supports ar, cov, or all.")
    return ar_cov_choice


def _build_guessed_cov_ar(ar_cov_use, ar, cov, device):
    if ar_cov_use == "pred":
        return None, None
    if ar_cov_use == "random":
        guessed_cov = torch.rand((), dtype=torch.float32, device=device)
        guessed_ar = torch.rand((), dtype=torch.float32, device=device)
        return guessed_cov, guessed_ar
    if ar_cov_use == "target":
        guessed_cov = cov.to(device=device, dtype=torch.float32)
        guessed_ar = ar.to(device=device, dtype=torch.float32)
        return guessed_cov, guessed_ar
    raise ValueError(f"Unsupported ar_cov_use: {ar_cov_use}")


def _load_resume_if_needed(model, resume_path: str):
    resume_path = str(resume_path or "").strip()
    if len(resume_path) == 0:
        return

    checkpoint = torch.load(resume_path, map_location="cpu")
    state_dict = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
    cleaned_state_dict = {}
    for key, value in state_dict.items():
        cleaned_key = key[7:] if key.startswith("module.") else key
        cleaned_state_dict[cleaned_key] = value

    base_model = _unwrap_model(model)
    msg = base_model.load_state_dict(cleaned_state_dict, strict=False)
    if utils.is_main_process():
        print(f"loaded checkpoint from {resume_path}")
        print(f"missing_keys = {len(msg.missing_keys)}")
        print(f"unexpected_keys = {len(msg.unexpected_keys)}")


def _trainable_parameter_names(model):
    base_model = _unwrap_model(model)
    return [name for name, parameter in base_model.named_parameters() if parameter.requires_grad]


def _configure_prompt_encoder_frozen(model):
    return utils._configure_prompt_encoder(model, freeze=True, raise_if_missing=False)


def _build_tta_model(args):
    model_family = _resolve_tta_model_family()
    sam_type = _resolve_tta_sam_type()

    if utils.is_main_process():
        print("use GCI")

    model = get_GCI(
        sam_type=sam_type,
        unfreeze_sam_mask_decoder=False,
        unfreeze_image_encoder=False,
    ).cuda()

    _load_resume_if_needed(model, getattr(args, "resume", ""))
    matched_prompt_encoders = _configure_prompt_encoder_frozen(model)

    if utils.is_main_process() and matched_prompt_encoders:
        print("\n================ prompt encoder summary ================")
        print("PromptEncoder modules set to eval and frozen:")
        for name in matched_prompt_encoders:
            print(name)
        print("========================================================\n")

    model.eval()
    return model, model_family, sam_type, _trainable_parameter_names(model)


def _reset_model_to_reference(model, reference_state_dict):
    base_model = _unwrap_model(model)
    base_model.load_state_dict(reference_state_dict, strict=True)
    _configure_prompt_encoder_frozen(base_model)
    base_model.eval()
    return _trainable_parameter_names(base_model)


def _build_optimizer(model, lr: float, weight_decay: float):
    base_model = _unwrap_model(model)
    trainable_named_params = [
        (name, parameter)
        for name, parameter in base_model.named_parameters()
        if parameter.requires_grad
    ]
    if len(trainable_named_params) == 0:
        raise RuntimeError("GSIEP optimizer received zero trainable parameters.")

    base_lr = float(lr)
    low_lr = base_lr / 5.0
    normal_params = []
    low_lr_params = []
    low_lr_names = []
    for name, parameter in trainable_named_params:
        if any(part.startswith("IE_") for part in name.split(".")):
            low_lr_params.append(parameter)
            low_lr_names.append(name)
        else:
            normal_params.append(parameter)

    param_groups = []
    if normal_params:
        param_groups.append({"params": normal_params, "lr": base_lr, "weight_decay": float(weight_decay)})
    if low_lr_params:
        param_groups.append({"params": low_lr_params, "lr": low_lr, "weight_decay": float(weight_decay)})

    optimizer = torch.optim.AdamW(param_groups, lr=base_lr, weight_decay=float(weight_decay))
    return optimizer, low_lr_names


def _ensure_mask_target_shape(mask_target: torch.Tensor) -> torch.Tensor:
    if mask_target.ndim == 3:
        mask_target = mask_target.unsqueeze(1)
    return mask_target.float()


def _resize_logits_if_needed(logits: torch.Tensor, mask_target: torch.Tensor) -> torch.Tensor:
    if logits.shape[-2:] != mask_target.shape[-2:]:
        logits = F.interpolate(
            logits,
            size=mask_target.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
    return logits


def _focal_loss_with_logits(logits: torch.Tensor, mask_target: torch.Tensor) -> torch.Tensor:
    mask_target = _ensure_mask_target_shape(mask_target)
    logits = _resize_logits_if_needed(logits, mask_target)

    bce = F.binary_cross_entropy_with_logits(logits, mask_target, reduction="none")
    probs = torch.sigmoid(logits)
    p_t = probs * mask_target + (1.0 - probs) * (1.0 - mask_target)
    alpha_t = FOCAL_ALPHA * mask_target + (1.0 - FOCAL_ALPHA) * (1.0 - mask_target)
    return (alpha_t * ((1.0 - p_t).pow(FOCAL_GAMMA)) * bce).mean()


def _dice_loss_with_logits(logits: torch.Tensor, mask_target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    mask_target = _ensure_mask_target_shape(mask_target)
    logits = _resize_logits_if_needed(logits, mask_target)

    probs = torch.sigmoid(logits).flatten(1)
    mask_target = mask_target.flatten(1)
    intersection = (probs * mask_target).sum(dim=1)
    denominator = probs.sum(dim=1) + mask_target.sum(dim=1)
    dice = (2.0 * intersection + eps) / (denominator + eps)
    return 1.0 - dice.mean()


def _to_float_item(x) -> float:
    if torch.is_tensor(x):
        if x.numel() == 1:
            return float(x.detach().item())
        return float(x.detach().mean().item())
    return float(x)


def _compute_one_pre_loss(pre_out, gt):
    compute_one_target_loss = getattr(utils, "_compute_one_target_loss", None)
    if compute_one_target_loss is None:
        return pre_out["final"].sum() * 0.0, {}

    criterion = torch.nn.HuberLoss(reduction="none")
    return compute_one_target_loss(
        out_dict=pre_out,
        gt=gt,
        criterion=criterion,
        head_weight=0.2,
    )


def _compute_pre_loss(pre_cov_out, pre_ar_out, cov_gt, ar_gt, prompt_type: str, ar_cov_choice: str = "all"):
    ar_cov_choice = str(ar_cov_choice or "all").strip().lower()
    need_cov = ar_cov_choice in ("cov", "all")
    need_ar = ar_cov_choice in ("ar", "all")
    if (need_cov and pre_cov_out is None) or (need_ar and pre_ar_out is None):
        zero = cov_gt.sum() * 0.0 + ar_gt.sum() * 0.0
        info = {
            "loss_pre": zero.detach(),
            "loss_pre_cov": 0.0,
            "loss_pre_ar": 0.0,
            "prompt_type": str(prompt_type),
        }
        return zero, info

    if ar_cov_choice == "cov":
        loss_pre, cov_info = _compute_one_pre_loss(pre_cov_out, cov_gt)
        info = {
            "loss_pre_cov": loss_pre.detach(),
            "loss_pre_ar": 0.0,
            "prompt_type": str(prompt_type),
            "pre_cov_loss": loss_pre.detach(),
            "pre_ar_loss": 0.0,
            "pre_total_loss": loss_pre.detach(),
            "cov_loss_final_main": cov_info.get("loss_final_main", loss_pre.detach()),
            "cov_loss_final_heads": cov_info.get("loss_final_heads", loss_pre.detach() * 0.0),
            "cov_loss_total": cov_info.get("loss_total", loss_pre.detach()),
        }
        return loss_pre, info

    if ar_cov_choice == "ar":
        loss_pre, ar_info = _compute_one_pre_loss(pre_ar_out, ar_gt)
        info = {
            "loss_pre_cov": 0.0,
            "loss_pre_ar": loss_pre.detach(),
            "prompt_type": str(prompt_type),
            "pre_cov_loss": 0.0,
            "pre_ar_loss": loss_pre.detach(),
            "pre_total_loss": loss_pre.detach(),
            "ar_loss_final_main": ar_info.get("loss_final_main", loss_pre.detach()),
            "ar_loss_final_heads": ar_info.get("loss_final_heads", loss_pre.detach() * 0.0),
            "ar_loss_total": ar_info.get("loss_total", loss_pre.detach()),
        }
        return loss_pre, info

    compute_pre_cov_ar_loss = getattr(utils, "compute_pre_cov_ar_loss", None)
    if compute_pre_cov_ar_loss is None:
        zero = pre_cov_out["final"].sum() * 0.0 + pre_ar_out["final"].sum() * 0.0
        info = {
            "loss_pre": zero.detach(),
            "loss_pre_cov": zero.detach(),
            "loss_pre_ar": zero.detach(),
            "prompt_type": str(prompt_type),
        }
        return zero, info

    loss_pre, pre_loss_info = compute_pre_cov_ar_loss(
        pre_cov_out=pre_cov_out,
        pre_ar_out=pre_ar_out,
        cov_gt=cov_gt,
        ar_gt=ar_gt,
        head_weight=0.2,
        # base_weight=0.5,
        # guided_weight=0.5,
    )

    info = {
        "loss_pre_cov": pre_loss_info.get("pre_cov_loss", 0.0),
        "loss_pre_ar": pre_loss_info.get("pre_ar_loss", 0.0),
        "prompt_type": str(prompt_type),
        **pre_loss_info,
    }
    return loss_pre, info


def _compute_pre_abs_err(pre_cov_out, pre_ar_out, cov_gt, ar_gt, ar_cov_choice: str = "all"):
    ar_cov_choice = str(ar_cov_choice or "all").strip().lower()
    need_cov = ar_cov_choice in ("cov", "all")
    need_ar = ar_cov_choice in ("ar", "all")
    if (need_cov and pre_cov_out is None) or (need_ar and pre_ar_out is None):
        return {}

    if ar_cov_choice == "cov":
        cov_gt = cov_gt.reshape(-1, 1).to(pre_cov_out["final"].device, pre_cov_out["final"].dtype)
        cov_abs = torch.abs(pre_cov_out["final"] - cov_gt)
        return {
            "cov_abs_mean": cov_abs.mean().detach(),
            "cov_abs_each": cov_abs.detach(),
        }

    if ar_cov_choice == "ar":
        ar_gt = ar_gt.reshape(-1, 1).to(pre_ar_out["final"].device, pre_ar_out["final"].dtype)
        ar_abs = torch.abs(pre_ar_out["final"] - ar_gt)
        return {
            "ar_abs_mean": ar_abs.mean().detach(),
            "ar_abs_each": ar_abs.detach(),
        }

    compute_pre_cov_ar_abs_error = getattr(utils, "compute_pre_cov_ar_abs_error", None)
    if compute_pre_cov_ar_abs_error is None:
        return {}
    try:
        return compute_pre_cov_ar_abs_error(
            pre_cov_out=pre_cov_out,
            pre_ar_out=pre_ar_out,
            cov_gt=cov_gt,
            ar_gt=ar_gt,
        )
    except TypeError:
        try:
            return compute_pre_cov_ar_abs_error(pre_cov_out, pre_ar_out, cov_gt, ar_gt)
        except Exception:
            return {}


def aspect_ratio_obb(binary_mask_01: np.ndarray) -> float | None:
    """
    返回最小外接旋转矩形的 short / long
    """
    m = (binary_mask_01 > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    cnt = max(contours, key=cv2.contourArea)
    rect = cv2.minAreaRect(cnt)
    width, height = rect[1]

    if width <= 1e-6 or height <= 1e-6:
        return None

    return float(min(width, height) / max(width, height))


def coverage_theta(binary_mask_01: np.ndarray) -> float:
    """
    当前实例在整张图中的面积占比
    """
    height, width = binary_mask_01.shape[:2]
    total = height * width
    if total <= 0:
        return float("nan")
    return float((binary_mask_01 > 0).sum() / total)


def _binary_mask_to_numpy(binary_mask: torch.Tensor) -> np.ndarray:
    if torch.is_tensor(binary_mask):
        binary_mask = binary_mask.detach().cpu().numpy()
    binary_mask = np.asarray(binary_mask)
    if binary_mask.ndim == 3 and binary_mask.shape[0] == 1:
        binary_mask = binary_mask[0]
    return (binary_mask > 0).astype(np.uint8)


def _select_tta_train_mask(mask_output):
    if torch.is_tensor(mask_output) and mask_output.ndim >= 4 and mask_output.shape[1] > 1:
        return mask_output[:, 0:1]
    return mask_output


def _select_tta_metric_mask(mask_output):
    if torch.is_tensor(mask_output) and mask_output.ndim >= 4 and mask_output.shape[1] > 1:
        return mask_output[:, 0:1]
    return mask_output


def _build_final_interaction_scale_targets(pred_masks_list):
    final_pred_mask = _select_tta_train_mask(pred_masks_list[-1]).detach()
    final_pred_mask = _ensure_mask_target_shape(final_pred_mask)

    batch_size = final_pred_mask.shape[0]
    device = final_pred_mask.device
    cov_targets = []
    ar_targets = []
    valid_mask = []

    for batch_index in range(batch_size):
        binary_mask_np = _binary_mask_to_numpy(final_pred_mask[batch_index])
        cov_value = coverage_theta(binary_mask_np)
        ar_value = aspect_ratio_obb(binary_mask_np)

        cov_targets.append(0.0 if not np.isfinite(cov_value) else float(cov_value))
        ar_targets.append(0.0 if ar_value is None or not np.isfinite(ar_value) else float(ar_value))
        valid_mask.append(bool(ar_value is not None and np.isfinite(cov_value)))

    cov_gt = torch.tensor(cov_targets, dtype=torch.float32, device=device).unsqueeze(1)
    ar_gt = torch.tensor(ar_targets, dtype=torch.float32, device=device).unsqueeze(1)
    valid_mask = torch.tensor(valid_mask, dtype=torch.bool, device=device)
    return cov_gt, ar_gt, valid_mask


def _slice_pre_output_by_mask(pre_out, valid_mask):
    if pre_out is None:
        return None

    batch_size = int(valid_mask.numel())
    sliced = {}
    for key, value in pre_out.items():
        if not torch.is_tensor(value):
            sliced[key] = value
            continue

        if value.ndim == 0:
            sliced[key] = value
        elif value.shape[0] == batch_size:
            sliced[key] = value[valid_mask]
        elif value.ndim >= 2 and value.shape[1] == batch_size:
            sliced[key] = value[:, valid_mask]
        else:
            sliced[key] = value
    return sliced


def _compute_interaction_pre_pseudo_loss(
    pre_cov_out_list,
    pre_ar_out_list,
    pred_masks_list,
    prompt_type: str,
    ar_cov_choice: str = "all",
):
    ar_cov_choice = str(ar_cov_choice or "all").strip().lower()
    cov_gt, ar_gt, valid_mask = _build_final_interaction_scale_targets(pred_masks_list)
    valid_count = int(valid_mask.sum().item())

    zero = _select_tta_train_mask(pred_masks_list[-1]).float().sum() * 0.0
    if valid_count == 0:
        return zero, {
            "loss_pre_pseudo": 0.0,
            "loss_pre_pseudo_cov": 0.0,
            "loss_pre_pseudo_ar": 0.0,
            "pre_pseudo_interactions": 0,
            "pre_pseudo_valid_samples": 0,
        }

    total_losses = []
    cov_losses = []
    ar_losses = []

    need_cov = ar_cov_choice in ("cov", "all")
    need_ar = ar_cov_choice in ("ar", "all")
    if ar_cov_choice == "cov":
        pre_interactions = len(pre_cov_out_list)
    elif ar_cov_choice == "ar":
        pre_interactions = len(pre_ar_out_list)
    else:
        pre_interactions = min(len(pre_cov_out_list), len(pre_ar_out_list))

    for interaction_index in range(pre_interactions):
        if need_cov and pre_cov_out_list[interaction_index] is None:
            continue
        if need_ar and pre_ar_out_list[interaction_index] is None:
            continue

        pre_cov_out = (
            _slice_pre_output_by_mask(pre_cov_out_list[interaction_index], valid_mask)
            if need_cov
            else None
        )
        pre_ar_out = (
            _slice_pre_output_by_mask(pre_ar_out_list[interaction_index], valid_mask)
            if need_ar
            else None
        )
        loss_pre, loss_pre_info = _compute_pre_loss(
            pre_cov_out=pre_cov_out,
            pre_ar_out=pre_ar_out,
            cov_gt=cov_gt[valid_mask],
            ar_gt=ar_gt[valid_mask],
            prompt_type=prompt_type,
            ar_cov_choice=ar_cov_choice,
        )
        total_losses.append(loss_pre)
        cov_losses.append(loss_pre_info.get("loss_pre_cov", 0.0))
        ar_losses.append(loss_pre_info.get("loss_pre_ar", 0.0))

    if len(total_losses) == 0:
        return zero, {
            "loss_pre_pseudo": 0.0,
            "loss_pre_pseudo_cov": 0.0,
            "loss_pre_pseudo_ar": 0.0,
            "pre_pseudo_interactions": 0,
            "pre_pseudo_valid_samples": int(valid_count),
        }

    stacked_total = torch.stack(total_losses).mean()
    stacked_cov = float(np.mean([_to_float_item(x) for x in cov_losses])) if cov_losses else 0.0
    stacked_ar = float(np.mean([_to_float_item(x) for x in ar_losses])) if ar_losses else 0.0
    return stacked_total, {
        "loss_pre_pseudo": float(stacked_total.detach().item()),
        "loss_pre_pseudo_cov": stacked_cov,
        "loss_pre_pseudo_ar": stacked_ar,
        "pre_pseudo_interactions": int(len(total_losses)),
        "pre_pseudo_valid_samples": int(valid_count),
    }


def _compute_interaction_pseudo_loss(
    low_res_masks_list,
    pred_masks_list,
    masks_token_256_list,
    pre_cov_out_list,
    pre_ar_out_list,
    prompt_type: str,
    ar_cov_choice: str = "all",
):
    if len(low_res_masks_list) <= 1:
        zero = _select_tta_train_mask(low_res_masks_list[-1]).sum() * 0.0
        pre_loss, pre_info = _compute_interaction_pre_pseudo_loss(
            pre_cov_out_list=pre_cov_out_list,
            pre_ar_out_list=pre_ar_out_list,
            pred_masks_list=pred_masks_list,
            prompt_type=prompt_type,
            ar_cov_choice=ar_cov_choice,
        )
        total_loss = zero + pre_loss
        return total_loss, {
            "loss_focal": 0.0,
            "loss_dice": 0.0,
            "loss_total": float(total_loss.detach().item()),
            "pseudo_interactions": 0,
            **pre_info,
        }

    pseudo_target = _select_tta_train_mask(pred_masks_list[-1]).detach().float()
    focal_losses = []
    dice_losses = []
    total_losses = []

    for interaction_index in range(len(low_res_masks_list) - 1):
        logits = _select_tta_train_mask(low_res_masks_list[interaction_index])
        loss_focal = _focal_loss_with_logits(logits, pseudo_target)
        loss_dice = _dice_loss_with_logits(logits, pseudo_target)
        loss_total = FOCAL_LOSS_WEIGHT * loss_focal + DICE_LOSS_WEIGHT * loss_dice

        masks_token_256 = masks_token_256_list[interaction_index]
        if masks_token_256 is not None:
            masks_token_256_logits = _select_tta_train_mask(masks_token_256)
            loss_mask_token_256_focal = _focal_loss_with_logits(masks_token_256_logits, pseudo_target)
            loss_mask_token_256_dice = _dice_loss_with_logits(masks_token_256_logits, pseudo_target)
            loss_mask_token_256_total = (
                FOCAL_LOSS_WEIGHT * loss_mask_token_256_focal
                + DICE_LOSS_WEIGHT * loss_mask_token_256_dice
            )
            loss_total = loss_total + loss_mask_token_256_total * 0.1
            # loss_total = loss_total * 0.5 + loss_mask_token_256_total * 0.5

        focal_losses.append(loss_focal)
        dice_losses.append(loss_dice)
        total_losses.append(loss_total)

    stacked_focal = torch.stack(focal_losses).mean()
    stacked_dice = torch.stack(dice_losses).mean()
    stacked_total = torch.stack(total_losses).mean()

    pre_loss, pre_info = _compute_interaction_pre_pseudo_loss(
        pre_cov_out_list=pre_cov_out_list,
        pre_ar_out_list=pre_ar_out_list,
        pred_masks_list=pred_masks_list,
        prompt_type=prompt_type,
        ar_cov_choice=ar_cov_choice,
    )
    total_adapt_loss = stacked_total + pre_loss
    return total_adapt_loss, {
        "loss_focal": float(stacked_focal.detach().item()),
        "loss_dice": float(stacked_dice.detach().item()),
        "loss_total": float(total_adapt_loss.detach().item()),
        "loss_seg_pseudo": float(stacked_total.detach().item()),
        "pseudo_interactions": int(len(total_losses)),
        **pre_info,
    }


def _update_reg_pack_from_pre_output(reg_pack, pre_cov_out, pre_ar_out, cov_gt_t, ar_gt_t, ar_cov_choice: str = "all"):
    ar_cov_choice = str(ar_cov_choice or "all").strip().lower()
    need_cov = ar_cov_choice in ("cov", "all")
    need_ar = ar_cov_choice in ("ar", "all")
    if (need_cov and pre_cov_out is None) or (need_ar and pre_ar_out is None):
        return

    metric_dict = _compute_pre_abs_err(
        pre_cov_out=pre_cov_out,
        pre_ar_out=pre_ar_out,
        cov_gt=cov_gt_t,
        ar_gt=ar_gt_t,
        ar_cov_choice=ar_cov_choice,
    )
    if len(metric_dict) == 0:
        return

    ar_abs_each = metric_dict.get("ar_abs_each", None)
    cov_abs_each = metric_dict.get("cov_abs_each", None)
    if ar_cov_choice == "all" and (ar_abs_each is None or cov_abs_each is None):
        return
    if ar_cov_choice == "ar" and ar_abs_each is None:
        return
    if ar_cov_choice == "cov" and cov_abs_each is None:
        return

    if need_ar:
        reg_pack["ar_pred_all"].append(utils._to_1d_numpy(pre_ar_out["final"]))
        reg_pack["ar_gt_all"].append(utils._to_1d_numpy(ar_gt_t))
    if need_cov:
        reg_pack["cov_pred_all"].append(utils._to_1d_numpy(pre_cov_out["final"]))
        reg_pack["cov_gt_all"].append(utils._to_1d_numpy(cov_gt_t))


def _print_metric_report_with_regression(title, metric_pack, reg_pack, eval_seg_iou_list=None, ar_cov_choice: str = "all"):
    if eval_seg_iou_list is None:
        eval_seg_iou_list = utils._TTA_DEFAULT_EVAL_SEG_IOU_LIST
    ar_cov_choice = str(ar_cov_choice or "all").strip().lower()

    summary = utils._metric_pack_to_summary(metric_pack)
    reg_summary = utils._build_regression_summary(reg_pack)
    print(
        f"[{title}] "
        f"mIoU={100.0 * summary['mIoU']:.2f}, "
        f"oIoU={100.0 * summary['oIoU']:.2f}, "
        f"cum_I={summary['cum_I']}, "
        f"cum_U={summary['cum_U']}"
    )
    for idx, threshold in enumerate(eval_seg_iou_list):
        precision = 0.0
        if metric_pack["seg_total"] > 0:
            precision = 100.0 * float(metric_pack["seg_correct"][idx]) / float(metric_pack["seg_total"])
        print(f"    Pr@{threshold} = {precision:.2f}")
    if utils._metric_pack_has_biou(metric_pack):
        for key in utils.BIOU_KEYS:
            print(f"    mean {key} = {100.0 * summary[key]:.2f}")
    if ar_cov_choice in ("ar", "all"):
        print(
            f"    PredAR={reg_summary['ar_pred']:.6f}, GTAR={reg_summary['ar_gt']:.6f}, PredARAbs={reg_summary['ar_abs']:.6f}"
        )
    if ar_cov_choice in ("cov", "all"):
        print(
            f"    PredCOV={reg_summary['cov_pred']:.6f}, GTCOV={reg_summary['cov_gt']:.6f}, PredCOVAbs={reg_summary['cov_abs']:.6f}"
        )
    print()


def evaluate_TTA(
    model,
    loader_dict,
    header,
    model_name,
    lr: float,
    weight_decay: float,
    ar_cov_use: str = "pred",
    ar_cov_choice: str = "all",
    split: str = "Test",
    num_interactions: int = INTERACTIVE_STEPS,
):
    metric_logger = utils.MetricLogger(delimiter="  ")
    ar_cov_use = str(ar_cov_use or "pred").strip().lower()
    if ar_cov_use not in ("pred", "random", "target"):
        raise ValueError("evaluate_TTA ar_cov_use only supports pred, random, or target.")
    ar_cov_choice = str(ar_cov_choice or "all").strip().lower()
    if ar_cov_choice not in ("ar", "cov", "all"):
        raise ValueError("evaluate_TTA ar_cov_choice only supports ar, cov, or all.")

    num_interactions = max(int(num_interactions), 1)
    interaction_indices = list(range(num_interactions))
    has_pre_heads = True

    split = str(split)
    is_dist = dist.is_available() and dist.is_initialized()
    rank = utils.get_rank() if hasattr(utils, "get_rank") else (dist.get_rank() if is_dist else 0)
    world = utils.get_world_size() if hasattr(utils, "get_world_size") else (dist.get_world_size() if is_dist else 1)
    is_main = utils.is_main_process() if hasattr(utils, "is_main_process") else (rank == 0)

    dataset_order = tuple(utils._TTA_EVAL_DATASET_ORDER)
    missing_datasets = [name for name in dataset_order if name not in loader_dict]
    if len(missing_datasets) > 0:
        raise KeyError(
            f"evaluate_TTA requires loader_dict to contain {dataset_order}, "
            f"but missing {missing_datasets}"
        )

    reference_state_dict = utils._clone_model_state_dict(model, to_cpu=True)
    stats_device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    global_metric_pack_list = [utils._new_metric_pack() for _ in interaction_indices]
    global_reg_pack_list = [utils._new_reg_pack() for _ in interaction_indices]
    global_prompt_metric_pack_list = [utils._new_prompt_metric_pack() for _ in interaction_indices]
    global_prompt_reg_pack_list = [utils._new_prompt_reg_pack() for _ in interaction_indices]
    per_dataset_summary_list = [{} for _ in interaction_indices]

    for dataset_name in dataset_order:
        data_loader = loader_dict[dataset_name]
        dataset_name = str(dataset_name)

        if is_dist:
            dist.barrier()

        trainable_names = _reset_model_to_reference(model, reference_state_dict)
        optimizer, low_lr_names = _build_optimizer(model=model, lr=lr, weight_decay=weight_decay)

        if is_dist:
            dist.barrier()

        if is_main:
            print(f"\n=============== RESET MODEL FOR {dataset_name} ===============")
            print("model_family = GCI")
            print(f"ar_cov_choice = {ar_cov_choice}")
            print(f"trainable params = {len(trainable_names)}")
            print(f"optimizer = AdamW(trainable_params, lr={float(lr)}, weight_decay={float(weight_decay)})")
            print(f"IE_ low-lr params = {len(low_lr_names)} (lr={float(lr) / 5.0})")
            for name in low_lr_names:
                print(name)
            print("==============================================================\n")

        header_name = f"{split}/{dataset_name}:"
        if is_main:
            print(f"\n=============== IN {dataset_name} {header} ===============\n")
            iterator = metric_logger.log_every(data_loader, 50, header_name)
        else:
            iterator = data_loader

        dataset_metric_pack_list = [utils._new_metric_pack() for _ in interaction_indices]
        dataset_reg_pack_list = [utils._new_reg_pack() for _ in interaction_indices]
        prompt_metric_pack_list = [utils._new_prompt_metric_pack() for _ in interaction_indices]
        prompt_reg_pack_list = [utils._new_prompt_reg_pack() for _ in interaction_indices]

        dataset_total_steps = len(data_loader.dataset) if hasattr(data_loader, "dataset") else len(data_loader)
        half_point = dataset_total_steps // 2

        for step_idx, data in enumerate(iterator):
            image, target, pos_pts, box_prompt, identity, ar, cov = data

            global_sample_idx = (step_idx * world + rank) if is_dist else step_idx
            use_point = global_sample_idx < half_point
            mode = "point" if use_point else "box"
            prompt_type = "point_prompt" if use_point else "box_prompt"
            prompt_type_for_metrics = f"{dataset_name}_{mode}"

            image = image.cuda(non_blocking=True)
            target = target.cuda(non_blocking=True)
            pos_pts = pos_pts.cuda(non_blocking=True)
            box_prompt = box_prompt.cuda(non_blocking=True)
            guessed_cov, guessed_ar = _build_guessed_cov_ar(
                ar_cov_use=ar_cov_use,
                ar=ar,
                cov=cov,
                device=image.device,
            )

            optimizer.zero_grad(set_to_none=True)
            model.eval()

            forward_result = utils._interactive_forward_with_prompt(
                model=model,
                image=image,
                target=target,
                pos_pts=pos_pts,
                box_prompt=box_prompt,
                use_point=use_point,
                multimask_output=False,
                training_mode=False,
                num_interactions=num_interactions,
                model_family="GCI",
                use_after_masks_tokens=True,
                guessed_ar=guessed_ar,
                guessed_cov=guessed_cov,
            )

            adapt_loss, adapt_info = _compute_interaction_pseudo_loss(
                low_res_masks_list=forward_result["low_res_masks"],
                pred_masks_list=forward_result["pred_masks"],
                masks_token_256_list=forward_result["masks_token_256"],
                pre_cov_out_list=forward_result["pre_cov_out"],
                pre_ar_out_list=forward_result["pre_ar_out"],
                prompt_type=prompt_type,
                ar_cov_choice=ar_cov_choice,
            )
            adapt_loss.backward()

            with torch.no_grad():
                target = forward_result["target"]
                for interaction_index in interaction_indices:
                    interaction_prompt_type = utils._interaction_prompt_type(prompt_type_for_metrics, interaction_index)
                    pred_masks = forward_result["pred_masks"][interaction_index]
                    pre_cov_out = (
                        forward_result["pre_cov_out"][interaction_index]
                        if ar_cov_choice in ("cov", "all")
                        else None
                    )
                    pre_ar_out = (
                        forward_result["pre_ar_out"][interaction_index]
                        if ar_cov_choice in ("ar", "all")
                        else None
                    )

                    pred_for_metric = _select_tta_metric_mask(pred_masks)
                    I_list, U_list = utils.IU_per_sample_fast(pred_for_metric, target)
                    biou_dict = utils._compute_boundary_iou_dict(pred_for_metric, target)

                    cov_gt_t = cov.to(pred_for_metric.device, dtype=torch.float32)
                    ar_gt_t = ar.to(pred_for_metric.device, dtype=torch.float32)
                    _update_reg_pack_from_pre_output(
                        dataset_reg_pack_list[interaction_index],
                        pre_cov_out=pre_cov_out,
                        pre_ar_out=pre_ar_out,
                        cov_gt_t=cov_gt_t,
                        ar_gt_t=ar_gt_t,
                        ar_cov_choice=ar_cov_choice,
                    )
                    _update_reg_pack_from_pre_output(
                        prompt_reg_pack_list[interaction_index][mode],
                        pre_cov_out=pre_cov_out,
                        pre_ar_out=pre_ar_out,
                        cov_gt_t=cov_gt_t,
                        ar_gt_t=ar_gt_t,
                        ar_cov_choice=ar_cov_choice,
                    )
                    _update_reg_pack_from_pre_output(
                        global_reg_pack_list[interaction_index],
                        pre_cov_out=pre_cov_out,
                        pre_ar_out=pre_ar_out,
                        cov_gt_t=cov_gt_t,
                        ar_gt_t=ar_gt_t,
                        ar_cov_choice=ar_cov_choice,
                    )
                    _update_reg_pack_from_pre_output(
                        global_prompt_reg_pack_list[interaction_index][mode],
                        pre_cov_out=pre_cov_out,
                        pre_ar_out=pre_ar_out,
                        cov_gt_t=cov_gt_t,
                        ar_gt_t=ar_gt_t,
                        ar_cov_choice=ar_cov_choice,
                    )

                    for batch_index, (I_b, U_b) in enumerate(zip(I_list, U_list)):
                        I_scalar = utils._to_int_scalar(I_b)
                        U_scalar = utils._to_int_scalar(U_b)
                        iou_scalar = 0.0 if U_scalar == 0 else float(I_scalar) / float(U_scalar)
                        sample_biou_values = utils._biou_sample_values(biou_dict, batch_index)

                        utils._update_metric_pack(
                            dataset_metric_pack_list[interaction_index],
                            iou_scalar,
                            I_scalar,
                            U_scalar,
                            biou_value_dict=sample_biou_values,
                        )
                        utils._update_metric_pack(
                            prompt_metric_pack_list[interaction_index][mode],
                            iou_scalar,
                            I_scalar,
                            U_scalar,
                            biou_value_dict=sample_biou_values,
                        )
                        utils._update_metric_pack(
                            global_metric_pack_list[interaction_index],
                            iou_scalar,
                            I_scalar,
                            U_scalar,
                            biou_value_dict=sample_biou_values,
                        )
                        utils._update_metric_pack(
                            global_prompt_metric_pack_list[interaction_index][mode],
                            iou_scalar,
                            I_scalar,
                            U_scalar,
                            biou_value_dict=sample_biou_values,
                        )

            optimizer.step()

            if is_main and step_idx % 50 == 0:
                print(
                    f"[TTA-p3-fdc][{dataset_name}] step={step_idx} "
                    f"loss_total={adapt_info.get('loss_total', 0.0):.6f} "
                    f"loss_seg_pseudo={adapt_info.get('loss_seg_pseudo', 0.0):.6f} "
                    f"loss_pre_pseudo={adapt_info.get('loss_pre_pseudo', 0.0):.6f} "
                    f"loss_pre_pseudo_cov={adapt_info.get('loss_pre_pseudo_cov', 0.0):.6f} "
                    f"loss_pre_pseudo_ar={adapt_info.get('loss_pre_pseudo_ar', 0.0):.6f}"
                )

            del forward_result
            del adapt_loss

        reduce_device = stats_device
        for interaction_index in interaction_indices:
            dataset_metric_pack_list[interaction_index] = utils._reduce_metric_pack(
                dataset_metric_pack_list[interaction_index],
                reduce_device,
            )
            prompt_metric_pack_list[interaction_index]["point"] = utils._reduce_metric_pack(
                prompt_metric_pack_list[interaction_index]["point"],
                reduce_device,
            )
            prompt_metric_pack_list[interaction_index]["box"] = utils._reduce_metric_pack(
                prompt_metric_pack_list[interaction_index]["box"],
                reduce_device,
            )

            per_dataset_summary_list[interaction_index][dataset_name] = {
                "overall_summary": utils._build_metric_summary(
                    dataset_metric_pack_list[interaction_index],
                    dataset_reg_pack_list[interaction_index],
                ),
                "point": utils._build_metric_summary(
                    prompt_metric_pack_list[interaction_index]["point"],
                    prompt_reg_pack_list[interaction_index]["point"],
                ),
                "box": utils._build_metric_summary(
                    prompt_metric_pack_list[interaction_index]["box"],
                    prompt_reg_pack_list[interaction_index]["box"],
                ),
            }

        if is_main:
            for interaction_index in interaction_indices:
                interaction_tag = f"J{interaction_index}"
                _print_metric_report_with_regression(
                    f"{dataset_name}/all_{interaction_tag}",
                    dataset_metric_pack_list[interaction_index],
                    dataset_reg_pack_list[interaction_index],
                    ar_cov_choice=ar_cov_choice,
                )
                _print_metric_report_with_regression(
                    f"{dataset_name}/point_{interaction_tag}",
                    prompt_metric_pack_list[interaction_index]["point"],
                    prompt_reg_pack_list[interaction_index]["point"],
                    ar_cov_choice=ar_cov_choice,
                )
                _print_metric_report_with_regression(
                    f"{dataset_name}/box_{interaction_tag}",
                    prompt_metric_pack_list[interaction_index]["box"],
                    prompt_reg_pack_list[interaction_index]["box"],
                    ar_cov_choice=ar_cov_choice,
                )

        if is_dist:
            dist.barrier()

    reduce_device = stats_device
    overall_summary_list = []
    overall_by_prompt_list = []
    for interaction_index in interaction_indices:
        global_metric_pack_list[interaction_index] = utils._reduce_metric_pack(
            global_metric_pack_list[interaction_index],
            reduce_device,
        )
        global_prompt_metric_pack_list[interaction_index]["point"] = utils._reduce_metric_pack(
            global_prompt_metric_pack_list[interaction_index]["point"],
            reduce_device,
        )
        global_prompt_metric_pack_list[interaction_index]["box"] = utils._reduce_metric_pack(
            global_prompt_metric_pack_list[interaction_index]["box"],
            reduce_device,
        )

        overall_summary = utils._build_metric_summary(
            global_metric_pack_list[interaction_index],
            global_reg_pack_list[interaction_index],
        )
        overall_by_prompt = {
            "overall_summary": overall_summary,
            "point": utils._build_metric_summary(
                global_prompt_metric_pack_list[interaction_index]["point"],
                global_prompt_reg_pack_list[interaction_index]["point"],
            ),
            "box": utils._build_metric_summary(
                global_prompt_metric_pack_list[interaction_index]["box"],
                global_prompt_reg_pack_list[interaction_index]["box"],
            ),
        }
        overall_summary_list.append(overall_summary)
        overall_by_prompt_list.append(overall_by_prompt)

    if is_dist:
        dist.barrier()

    if is_main:
        for interaction_index in interaction_indices:
            interaction_tag = f"J{interaction_index}"
            _print_metric_report_with_regression(
                f"All{split}/all_{interaction_tag}",
                global_metric_pack_list[interaction_index],
                global_reg_pack_list[interaction_index],
                ar_cov_choice=ar_cov_choice,
            )
            _print_metric_report_with_regression(
                f"All{split}/point_{interaction_tag}",
                global_prompt_metric_pack_list[interaction_index]["point"],
                global_prompt_reg_pack_list[interaction_index]["point"],
                ar_cov_choice=ar_cov_choice,
            )
            _print_metric_report_with_regression(
                f"All{split}/box_{interaction_tag}",
                global_prompt_metric_pack_list[interaction_index]["box"],
                global_prompt_reg_pack_list[interaction_index]["box"],
                ar_cov_choice=ar_cov_choice,
            )

    if is_dist:
        dist.barrier()

    interactive_summary_list = []
    for interaction_index in interaction_indices:
        interactive_summary_list.append(
            {
                "interaction_index": int(interaction_index),
                "overall": overall_summary_list[interaction_index],
                "overall_by_prompt": overall_by_prompt_list[interaction_index],
                "per_dataset": per_dataset_summary_list[interaction_index],
            }
        )

    return {
        "split": split,
        "dataset_order": list(dataset_order),
        "overall": overall_summary_list[0],
        "overall_by_prompt": overall_by_prompt_list[0],
        "per_dataset": per_dataset_summary_list[0],
        "interactive": interactive_summary_list,
    }


def main(args):
    os.makedirs(args.output_dir, exist_ok=True)

    output_model_name = TTA_SAVE_NAME
    test_tta_dataset_specs = utils._build_tta_eval_dataset_specs(split="test")
    test_loader_dict_tta = utils._build_loader_dict_from_specs(
        args,
        test_tta_dataset_specs,
        shuffle=False,
        worker_init_fn=utils.seed_worker,
        generator=g,
    )

    model, model_family, sam_type, trainable_names = _build_tta_model(args)
    if utils.is_main_process():
        print(f"TTA model_family: {model_family}")
        print(f"TTA sam_type: {sam_type}")
        print(f"initial trainable params: {len(trainable_names)}")

    total_params = sum(parameter.numel() for parameter in model.parameters())
    trainable_params = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    if utils.is_main_process():
        print("\n================ trainable parameter keys ================")
        for name, parameter in _unwrap_model(model).named_parameters():
            if parameter.requires_grad:
                print(name)
        print("=========================================================\n")
    if utils.is_main_process():
        ratio = 0.0 if total_params == 0 else float(trainable_params) / float(total_params)
        print(f"trainable params: {trainable_params}/{total_params} = {100.0 * ratio:.2f}%")

    if getattr(args, "distributed", False):
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[args.local_rank],
            output_device=args.local_rank,
            find_unused_parameters=True,
        )

    if getattr(args, "distributed", False):
        dist.barrier()

    evaluate_TTA(
        model=model,
        loader_dict=test_loader_dict_tta,
        header="Test:",
        model_name=output_model_name,
        lr=args.lr,
        weight_decay=args.weight_decay,
        ar_cov_use=_resolve_ar_cov_use(args),
        ar_cov_choice=_resolve_ar_cov_choice(args),
        split="Test",
        num_interactions=INTERACTIVE_STEPS,
    )

    if getattr(args, "distributed", False):
        dist.barrier()


if __name__ == "__main__":
    from args import get_parser

    parser = get_parser()
    parser.add_argument(
        "--ar-cov-use",
        default="pred",
        choices=["pred", "random", "target"],
        help="Source for GCI guessed_ar/guessed_cov during ablation TTA.",
    )
    parser.add_argument(
        "--ar-cov-choice",
        default="all",
        choices=["ar", "cov", "all"],
        help="Choose which GCI ar/cov prediction head contributes pre loss and regression metrics.",
    )
    args = parser.parse_args()

    utils.init_distributed_or_single(args)
    utils.seed_everything(TTA_SEED)
    g.manual_seed(TTA_SEED)

    if utils.is_main_process():
        print(f"Image size: {args.img_size}")
        print(f"Batch size: {args.batch_size}")
        print(f"Learning rate: {args.lr}")
        print(f"Distributed: {getattr(args, 'distributed', False)}")
        print(f"TTA seed: {TTA_SEED}")
        print(f"TTA model family: {_resolve_tta_model_family()}")
        print(f"TTA sam type: {_resolve_tta_sam_type()}")
        print(f"TTA model name: {_resolve_tta_model_name()}")
        print(f"AR/COV use: {_resolve_ar_cov_use(args)}")
        print(f"AR/COV choice: {_resolve_ar_cov_choice(args)}")

    main(args)
