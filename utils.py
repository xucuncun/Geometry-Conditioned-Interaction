# utils代码如下：
from __future__ import print_function
from collections import defaultdict, deque


import datetime
import math
import time
import torch
import torch.distributed as dist
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
import cv2
import errno
import os
from PIL import Image
import sys
import random
import numpy as np
import torch.nn as nn

from boundary_iou import (
    BOUNDARY_IOU_KEYS,
    BOUNDARY_IOU_RATIOS,
    boundary_iou_multi_d,
)


class SmoothedValue(object):
    """Track a series of values and provide access to smoothed values over a
    window or the global series average.
    """

    def __init__(self, window_size=20, fmt=None):
        if fmt is None:
            fmt = "{median:.4f} ({global_avg:.4f})"
        self.deque = deque(maxlen=window_size)
        self.total = 0.0
        self.count = 0
        self.fmt = fmt

    def update(self, value, n=1):
        self.deque.append(value)
        self.count += n
        self.total += value * n

    def synchronize_between_processes(self):
        """
        Warning: does not synchronize the deque!
        """
        if not is_dist_avail_and_initialized():
            return
        t = torch.tensor([self.count, self.total], dtype=torch.float64, device='cuda')
        dist.barrier()
        dist.all_reduce(t)
        t = t.tolist()
        self.count = int(t[0])
        self.total = t[1]

    @property
    def median(self):
        d = torch.tensor(list(self.deque))
        return d.median().item()

    @property
    def avg(self):
        d = torch.tensor(list(self.deque), dtype=torch.float32)
        return d.mean().item()

    @property
    def global_avg(self):
        return self.total / self.count

    @property
    def max(self):
        return max(self.deque)

    @property
    def value(self):
        return self.deque[-1]

    def __str__(self):
        return self.fmt.format(
            median=self.median,
            avg=self.avg,
            global_avg=self.global_avg,
            max=self.max,
            value=self.value)


class MetricLogger(object):
    def __init__(self, delimiter="\t"):
        self.meters = defaultdict(SmoothedValue)
        self.delimiter = delimiter

    def update(self, **kwargs):
        for k, v in kwargs.items():
            if isinstance(v, torch.Tensor):
                v = v.item()
            assert isinstance(v, (float, int))
            self.meters[k].update(v)

    def __getattr__(self, attr):
        if attr in self.meters:
            return self.meters[attr]
        if attr in self.__dict__:
            return self.__dict__[attr]
        raise AttributeError("'{}' object has no attribute '{}'".format(
            type(self).__name__, attr))

    def __str__(self):
        loss_str = []
        for name, meter in self.meters.items():
            loss_str.append(
                "{}: {}".format(name, str(meter))
            )
        return self.delimiter.join(loss_str)

    def synchronize_between_processes(self):
        for meter in self.meters.values():
            meter.synchronize_between_processes()

    def add_meter(self, name, meter):
        self.meters[name] = meter

    def log_every(self, iterable, print_freq, header=None):
        i = 0
        if not header:
            header = ''
        start_time = time.time()
        end = time.time()
        iter_time = SmoothedValue(fmt='{avg:.4f}')
        data_time = SmoothedValue(fmt='{avg:.4f}')
        space_fmt = ':' + str(len(str(len(iterable)))) + 'd'
        log_msg = self.delimiter.join([
            header,
            '[{0' + space_fmt + '}/{1}]',
            'eta: {eta}',
            '{meters}',
            'time: {time}',
            'data: {data}',
            'max mem: {memory:.0f}'
        ])
        MB = 1024.0 * 1024.0
        for obj in iterable:
            data_time.update(time.time() - end)
            yield obj
            iter_time.update(time.time() - end)
            if i % print_freq == 0:
                eta_seconds = iter_time.global_avg * (len(iterable) - i)
                eta_string = str(datetime.timedelta(seconds=int(eta_seconds)))
                print(log_msg.format(
                    i, len(iterable), eta=eta_string,
                    meters=str(self),
                    time=str(iter_time), data=str(data_time),
                    memory=torch.cuda.max_memory_allocated() / MB))
                sys.stdout.flush()

            i += 1
            end = time.time()
        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print('{} Total time: {}'.format(header, total_time_str))


def mkdir(path):
    try:
        os.makedirs(path)
    except OSError as e:
        if e.errno != errno.EEXIST:
            raise


def setup_for_distributed(is_master):
    """
    This function disables printing when not in master process
    """
    import builtins as __builtin__
    builtin_print = __builtin__.print

    def print(*args, **kwargs):
        force = kwargs.pop('force', False)
        if is_master or force:
            builtin_print(*args, **kwargs)

    __builtin__.print = print


def is_dist_avail_and_initialized():
    if not dist.is_available():
        return False
    if not dist.is_initialized():
        return False
    return True


def get_world_size():
    if not is_dist_avail_and_initialized():
        return 1
    return dist.get_world_size()


def get_rank():
    if not is_dist_avail_and_initialized():
        return 0
    return dist.get_rank()


def is_main_process():
    return get_rank() == 0


def save_on_master(*args, **kwargs):
    if is_main_process():
        torch.save(*args, **kwargs)


def init_distributed_mode(args):
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ['WORLD_SIZE'])
        print(f"RANK and WORLD_SIZE in environment: {rank}/{world_size}")
    else:
        rank = -1
        world_size = -1

    torch.cuda.set_device(args.local_rank)
    torch.distributed.init_process_group(backend='nccl', init_method='env://', world_size=world_size, rank=rank)
    torch.distributed.barrier()
    setup_for_distributed(is_main_process())

    if args.output_dir:
        mkdir(args.output_dir)
    if args.model_id:
        mkdir(os.path.join('./models/', args.model_id))


# ===== Unified IoU metrics (binary foreground=1) =====
import numpy as np
import torch

EVAL_IOU_THRESHOLDS = [0.5, 0.6, 0.7, 0.8, 0.9]

@torch.no_grad()
def binary_iou_inter_union(pred_mask: torch.Tensor, gt_mask: torch.Tensor):
    """
    统一的 binary IoU：pred/gt 都按 >0 视为前景。
    支持常见形状：
      pred: [H,W] / [1,H,W] / [B,1,H,W] / [B,H,W]
      gt  : [H,W] / [1,H,W] / [B,1,H,W] / [B,H,W]
    评估脚本里通常 batch_size=1；如果 B>1，建议在外面逐样本调用。
    返回：iou(float), inter(int), union(int)
    """
    # squeeze channel dim if exists
    if pred_mask.dim() == 4:       # [B,1,H,W] or [B,C,H,W]
        if pred_mask.size(1) == 1:
            pred_mask = pred_mask[:, 0]
        else:
            # 如果是多类 logits，请在外部先 argmax 得到 [B,H,W]
            raise ValueError("binary_iou_inter_union expects binary mask; got pred with C>1.")
    if gt_mask.dim() == 4 and gt_mask.size(1) == 1:
        gt_mask = gt_mask[:, 0]

    # eval里通常 B=1；这里保持最少改动：若 B>1，外面循环更清晰
    if pred_mask.dim() == 3:
        if pred_mask.size(0) != 1:
            raise ValueError("Please call binary_iou_inter_union per-sample when batch_size>1.")
        pred_mask = pred_mask[0]
    if gt_mask.dim() == 3:
        if gt_mask.size(0) != 1:
            raise ValueError("Please call binary_iou_inter_union per-sample when batch_size>1.")
        gt_mask = gt_mask[0]

    pred = (pred_mask > 0).to(torch.bool)
    gt = (gt_mask > 0).to(torch.bool)

    inter = torch.logical_and(pred, gt).sum().item()
    union = torch.logical_or(pred, gt).sum().item()
    iou = 0.0 if union == 0 else float(inter) / float(union)
    return float(iou), int(inter), int(union)

def print_iou_report(miou: float, cum_I: int, cum_U: int,
                     seg_correct: np.ndarray, seg_total: int,
                     thresholds=EVAL_IOU_THRESHOLDS):
    """
    统一打印格式（全部用百分比显示），并返回 oIoU (0~1).
    """
    oiou = 0.0 if cum_U == 0 else float(cum_I) / float(cum_U)

    print("Final results:")
    print(f"Mean IoU (mIoU) = {miou * 100.0:.2f}")
    for thr, correct in zip(thresholds, seg_correct):
        prec = 0.0 if seg_total == 0 else float(correct) * 100.0 / float(seg_total)
        print(f"    precision@{thr} = {prec:.2f}")
    print(f"    overall IoU (oIoU) = {oiou * 100.0:.2f}\n")
    return oiou


def _prepare_mask_prompt(scribble, device, low_res_size=(256, 256),
                         pos_logit=32.0, neg_logit=-32.0, bias_scale=1.0):
    img_size = 1024
    m = scribble.to(device).float()
    if m.ndim == 3:
        m = m.unsqueeze(1)
    elif m.ndim == 2:
        m = m.unsqueeze(0).unsqueeze(0)

    m = (m > 0).float()

    # 给 box 用的高分辨率二值 mask
    m_hr = F.interpolate(m, size=(img_size, img_size), mode="nearest")

    # 给 SAM2 mask prompt 用的低分辨率 mask
    m_low = F.interpolate(m_hr, size=low_res_size, mode="area")

    # 关键：转成 logits 风格
    low_res_masks = torch.where(
        m_low > 0.5,
        torch.full_like(m_low, pos_logit * bias_scale),
        torch.full_like(m_low, neg_logit * bias_scale),
    )
    low_res_masks = torch.clamp(low_res_masks, -32.0, 32.0)

    return low_res_masks, m_hr

# 后面添加的
@torch.no_grad()
def mask_inputs_to_boxes_xyxy(
    mask_inputs: torch.Tensor,      # [B,1,h,w]
    img_h: int,
    img_w: int,
    thresh: float = 0.5,
    fallback: str = "full_image",   # "full_image" | "tiny" | "none"
    min_size: int = 2,
    mode: str = "outer",            # ✅ "outer": 白色区域外框；"inner": 白色圆环内部空洞框
):
    assert mask_inputs.ndim == 4 and mask_inputs.size(1) == 1
    assert mode in ("outer", "inner"), f"mode must be 'outer' or 'inner', got {mode}"
    B, _, h, w = mask_inputs.shape

    m = mask_inputs.detach()
    if m.dtype != torch.bool:
        m = m > thresh
    else:
        m = m.bool()

    scale_x = float(img_w) / float(w)
    scale_y = float(img_h) / float(h)

    boxes = torch.zeros((B, 4), dtype=torch.float32, device=m.device)
    any_valid = False

    def _bbox_from_bool(mask2d: torch.Tensor):
        ys, xs = torch.where(mask2d)
        if ys.numel() == 0:
            return None
        x0 = float(xs.min().item())
        x1 = float(xs.max().item()) + 1.0
        y0 = float(ys.min().item())
        y1 = float(ys.max().item()) + 1.0
        return x0, y0, x1, y1

    def _inner_hole_mask(fg2d: torch.Tensor):
        """
        fg2d: [h,w] bool, 白色区域
        返回: hole [h,w] bool, 圆环内部空洞（背景中不与边界连通的部分）
        """
        bg = ~fg2d

        # 边界背景作为种子（外部背景起点）
        ext = torch.zeros_like(bg)
        ext[0, :]  = bg[0, :]
        ext[-1, :] = bg[-1, :]
        ext[:, 0]  = bg[:, 0]
        ext[:, -1] = bg[:, -1]

        # flood fill: 在 bg 内从边界连通区域扩张
        # 迭代上限给一个保守值，避免极端情况下死循环
        iters = int(h + w)
        for _ in range(iters):
            prev = ext
            dil = F.max_pool2d(ext[None, None].float(), kernel_size=3, stride=1, padding=1)[0, 0] > 0
            ext = bg & dil
            if torch.equal(ext, prev):
                break

        hole = bg & (~ext)
        return hole

    for b in range(B):
        fg = m[b, 0]  # [h,w] bool

        # 选择用于取 bbox 的目标区域
        target = None
        if mode == "outer":
            target = fg
        else:  # mode == "inner"
            hole = _inner_hole_mask(fg)
            if hole.any():
                target = hole
            else:
                # ✅ 圆环不闭合或没有空洞：回退到外框（更稳）
                target = fg

        bb = _bbox_from_bool(target)
        if bb is None:
            # 与原逻辑一致：没有任何像素可用时走 fallback
            if fallback == "none":
                return None
            elif fallback == "tiny":
                cx, cy = img_w * 0.5, img_h * 0.5
                x0 = max(0.0, cx - min_size * 0.5)
                y0 = max(0.0, cy - min_size * 0.5)
                x1 = min(float(img_w), x0 + float(min_size))
                y1 = min(float(img_h), y0 + float(min_size))
                boxes[b] = torch.tensor([x0, y0, x1, y1], device=m.device)
            else:  # full_image
                boxes[b] = torch.tensor([0.0, 0.0, float(img_w), float(img_h)], device=m.device)
            continue

        any_valid = True
        x0, y0, x1, y1 = bb

        # 映射到图像坐标
        x0 *= scale_x; x1 *= scale_x
        y0 *= scale_y; y1 *= scale_y

        # clamp
        x0 = max(0.0, x0); y0 = max(0.0, y0)
        x1 = min(float(img_w), x1); y1 = min(float(img_h), y1)

        # 如果出现非法（理论上极少），修回最小合法框
        if x1 <= x0:
            cx = 0.5 * (x0 + x1)
            x0 = max(0.0, cx - min_size * 0.5)
            x1 = min(float(img_w), x0 + float(min_size))
        if y1 <= y0:
            cy = 0.5 * (y0 + y1)
            y0 = max(0.0, cy - min_size * 0.5)
            y1 = min(float(img_h), y0 + float(min_size))

        # 最小尺寸保护
        if (x1 - x0) < min_size:
            x1 = min(float(img_w), x0 + float(min_size))
        if (y1 - y0) < min_size:
            y1 = min(float(img_h), y0 + float(min_size))

        boxes[b] = torch.tensor([x0, y0, x1, y1], device=m.device)

    return boxes if any_valid else (None if fallback == "none" else boxes)

@torch.no_grad()
def _mask_to_1_1_1024(mask_img: torch.Tensor):
    """
    mask_img: pred (1,1,H,W) bool 或 gt (1,H,W)/(1,1,H,W)
    返回 (1,1,1024,1024) float {0,1}
    """
    if mask_img.ndim == 3:      # (1,H,W)
        m = mask_img.unsqueeze(1)
    elif mask_img.ndim == 4:    # (1,1,H,W)
        m = mask_img
    else:
        raise ValueError("mask_img must be (1,H,W) or (1,1,H,W)")
    m = (m > 0).float()
    m = F.interpolate(m, size=(1024, 1024), mode="nearest")
    return m  # (1,1,1024,1024)


@torch.no_grad()
def _masked_sum_mean(x_1chw, m_1_1_hw, eps=1e-12):
    # 统一 device + dtype，避免 cuda/cpu 混用
    m_1_1_hw = m_1_1_hw.to(device=x_1chw.device, dtype=x_1chw.dtype)

    masked = x_1chw * m_1_1_hw  # 广播到通道
    s = masked.sum()
    n = m_1_1_hw.sum()
    mean = s / (n + eps)
    return s, mean

@torch.no_grad()
def _mask_to_token_hw_bool(mask_img: torch.Tensor, Hf: int, Wf: int):
    """
    把原图 mask (H_img,W_img) 映射到 token 网格 (Hf,Wf)：
    token 为 True 当且仅当该 token 对应 patch 内 mask 覆盖比例 > 0（可改阈值）
    返回 cpu bool: (Hf,Wf)
    """
    if mask_img.ndim == 4:   # (1,1,H,W) or (B,1,H,W)
        m = mask_img[0, 0]
    elif mask_img.ndim == 3: # (1,H,W)
        m = mask_img[0]
    else:                    # (H,W)
        m = mask_img
    m = (m > 0).to(torch.uint8).detach().cpu()  # (H_img,W_img)

    H_img, W_img = m.shape
    ys = torch.linspace(0, H_img, steps=Hf + 1).round().to(torch.long)
    xs = torch.linspace(0, W_img, steps=Wf + 1).round().to(torch.long)

    token_bool = torch.zeros((Hf, Wf), dtype=torch.bool)
    for i in range(Hf):
        y0, y1 = int(ys[i].item()), int(ys[i + 1].item())
        if y1 <= y0:
            continue
        for j in range(Wf):
            x0, x1 = int(xs[j].item()), int(xs[j + 1].item())
            if x1 <= x0:
                continue
            patch = m[y0:y1, x0:x1]
            token_bool[i, j] = patch.any()  # 只要 patch 里有正像素，就认为该 token 属于该实例
    return token_bool


@torch.no_grad()
def token_purity_map_from_mask(
    mask_img: torch.Tensor,
    Hf: int,
    Wf: int,
    eps: float = 1e-12,
):
    """
    计算每个 token 的 purity:
      p_ij = |mask ∩ patch_ij| / |patch_ij|

    mask_img: pred 或 gt 的原图 mask (1,1,H,W) 或 (1,H,W) 或 (H,W)
    返回 cpu float32: (Hf,Wf) 取值 [0,1]
    """
    if mask_img.ndim == 4:
        m = mask_img[0, 0]
    elif mask_img.ndim == 3:
        m = mask_img[0]
    else:
        m = mask_img
    m = (m > 0).to(torch.float32).detach().cpu()  # (H_img,W_img)

    H_img, W_img = m.shape
    ys = torch.linspace(0, H_img, steps=Hf + 1).round().to(torch.long)
    xs = torch.linspace(0, W_img, steps=Wf + 1).round().to(torch.long)

    p = torch.zeros((Hf, Wf), dtype=torch.float32)
    for i in range(Hf):
        y0, y1 = int(ys[i].item()), int(ys[i + 1].item())
        if y1 <= y0:
            continue
        for j in range(Wf):
            x0, x1 = int(xs[j].item()), int(xs[j + 1].item())
            if x1 <= x0:
                continue
            patch = m[y0:y1, x0:x1]
            inter = patch.sum()
            area = float(patch.numel())
            p[i, j] = inter / (area + eps)
    return p


@torch.no_grad()
def token_purity_region_mean(
    purity_map_hw: torch.Tensor,     # (Hf,Wf) float
    region_token_hw_bool: torch.Tensor,  # (Hf,Wf) bool
    eps: float = 1e-12,
):
    """
    Purity(R) = E_{(i,j) in R}[ purity_ij ] = mean over region tokens
    """
    assert purity_map_hw.shape == region_token_hw_bool.shape
    region = region_token_hw_bool.bool()
    cnt = int(region.sum().item())
    if cnt == 0:
        return 0.0
    return float((purity_map_hw[region].mean() + 0.0).item())


# ✅ 关键：用“同名函数”覆盖 continuity_pred_gt_skeleton
# 这样 evaluate 里那两行不需要改，变量名 cont_pred_* / cont_gt_* 仍可复用，但含义变成 Purity
@torch.no_grad()
def continuity_pred_gt_skeleton(
    feat_bchw: torch.Tensor,        # (1,C,Hf,Wf) 这里不再用，但为了不改调用签名保留
    pred_mask_img: torch.Tensor,    # (1,1,H,W) bool
    gt_mask_img: torch.Tensor,      # (1,1,H,W) 或 (1,H,W)
    Hf: int,
    Wf: int,
    connectivity: int = 8,          # 不再用，但为了不改 evaluate 里的参数保留
):
    """
    返回：
      cont_pred = Purity(PredRegion)  —— token 在 Pred 区域内的 purity 均值
      cont_gt   = Purity(GTRegion)    —— token 在 GT 区域内的 purity 均值

    purity_ij 用“该 token patch 内 mask 覆盖比例”定义：
      p_ij = |mask ∩ patch_ij| / |patch_ij|
    """
    # 仍然严格保证 B=1（虽然 feat 不用，但防止你误传）
    assert feat_bchw.ndim == 4 and feat_bchw.shape[0] == 1, "feat_bchw must be (1,C,Hf,Wf)"

    # 1) 计算 pred/gt 的 token purity map
    pred_purity = token_purity_map_from_mask(pred_mask_img, Hf, Wf)  # (Hf,Wf)
    gt_purity   = token_purity_map_from_mask(gt_mask_img,   Hf, Wf)

    # 2) 定义 region R：token 是否属于 pred / gt 实例（patch 内只要有像素即可）
    pred_region = _mask_to_token_hw_bool(pred_mask_img, Hf, Wf)  # (Hf,Wf) bool
    gt_region   = _mask_to_token_hw_bool(gt_mask_img,   Hf, Wf)

    # 3) Purity(R) = mean_{(i,j) in R} purity_ij
    Purity_pred = token_purity_region_mean(pred_purity, pred_region)
    Purity_gt   = token_purity_region_mean(gt_purity,   gt_region)

    return Purity_pred, Purity_gt

@torch.no_grad()
def _mask_to_feat_hw(mask_img: torch.Tensor, Hf: int, Wf: int):
    """
    mask_img:
      - pred: (1,1,H,W) bool
      - gt  : (1,H,W) or (1,1,H,W) 0/1 or bool
    return: (Hf, Wf) bool  (cpu)
    """
    if mask_img.ndim == 3:   # (1,H,W)
        mask_img = mask_img.unsqueeze(1)
    mask_f = mask_img.float()
    mask_hw = F.interpolate(mask_f, size=(Hf, Wf), mode="nearest")  # (1,1,Hf,Wf)
    return (mask_hw[0, 0] > 0.5).detach().cpu()

@torch.no_grad()
def _infer_num_heads(attn_mod):
    # 尽量兼容不同实现
    if hasattr(attn_mod, "num_heads"):
        return int(attn_mod.num_heads)
    if hasattr(attn_mod, "heads"):
        return int(attn_mod.heads)
    # 兜底：当成单头
    return 1


@torch.no_grad()
def _proj_to_bhshd(x_bsd: torch.Tensor, attn_mod):
    """
    x_bsd: (1, S, D) -> (1, H, S, Hd)
    """
    assert x_bsd.ndim == 3 and x_bsd.shape[0] == 1
    B, S, D = x_bsd.shape
    H = _infer_num_heads(attn_mod)
    assert D % H == 0, f"D={D} 不能被 heads={H} 整除"
    Hd = D // H
    return x_bsd.view(B, S, H, Hd).permute(0, 2, 1, 3).contiguous()  # (1,H,S,Hd)

@torch.no_grad()
def compute_10_means_feature(energy_pack: dict, target: torch.Tensor) -> dict:
    ref = None
    for _, v in energy_pack.items():
        if torch.is_tensor(v):
            ref = v
            break
    if ref is None:
        raise RuntimeError("energy_pack 中没有 tensor，无法确定 device")
    device = ref.device

    Hf, Wf = int(energy_pack["feat_H"]), int(energy_pack["feat_W"])

    target = target.to(device)
    if target.ndim == 3:
        target = target.unsqueeze(1)
    target = target.float()

    mT = F.interpolate((target > 0.5).float(), size=(Hf, Wf), mode="nearest").flatten(2)  # (B,1,S)
    mF = 1.0 - mT

    eps = 1e-6
    denomT = mT.sum(dim=2).clamp_min(eps)  # (B,1)
    denomF = mF.sum(dim=2).clamp_min(eps)

    def mean_all(x_bhs: torch.Tensor) -> torch.Tensor:
        # x_bhs: (B,H,S)
        x_bhs = x_bhs.to(device)
        return x_bhs.mean(dim=2).mean(dim=1)  # -> (B,)

    def mean_mask(x_bhs: torch.Tensor, m_bs: torch.Tensor, denom_bs: torch.Tensor) -> torch.Tensor:
        # x_bhs: (B,H,S)
        # m_bs : (B,1,S)
        x_bhs = x_bhs.to(device)
        m_bs = m_bs.to(device)
        denom_bs = denom_bs.to(device)

        xm = x_bhs * m_bs.expand(-1, x_bhs.shape[1], -1)  # (B,H,S)
        msum = xm.sum(dim=2) / denom_bs.expand(-1, x_bhs.shape[1])  # (B,H)
        return msum.mean(dim=1)  # -> (B,)

    out = {}

    # ---- 按你指定的新顺序输出 keys（但 dict 不要求顺序；后面写 CSV 用 MEAN10_COLS 保证顺序） ----
    out["q1_norm"]   = mean_all(energy_pack["cross_attn1_q_norm"])
    out["k1_norm_T"] = mean_mask(energy_pack["cross_attn1_k_norm"], mT, denomT)
    out["k1_norm_F"] = mean_mask(energy_pack["cross_attn1_k_norm"], mF, denomF)
    out["cos_k1_T"]  = mean_mask(energy_pack["cross_attn1_cos_k"],  mT, denomT)
    out["cos_k1_F"]  = mean_mask(energy_pack["cross_attn1_cos_k"],  mF, denomF)

    # ✅ 新增：cos_q1（全局）
    out["cos_q1"]    = mean_all(energy_pack["cross_attn1_cos_q"])

    out["q2_norm_T"] = mean_mask(energy_pack["cross_attn2_q_norm"], mT, denomT)
    out["q2_norm_F"] = mean_mask(energy_pack["cross_attn2_q_norm"], mF, denomF)
    out["k2_norm"]   = mean_all(energy_pack["cross_attn2_k_norm"])
    out["cos_q2_T"]  = mean_mask(energy_pack["cross_attn2_cos_q"],  mT, denomT)
    out["cos_q2_F"]  = mean_mask(energy_pack["cross_attn2_cos_q"],  mF, denomF)

    # ✅ 新增：cos_k1（全局）
    out["cos_k1"]    = mean_all(energy_pack["cross_attn1_cos_k"])

    return out


BIOU_RATIOS = BOUNDARY_IOU_RATIOS
BIOU_KEYS = BOUNDARY_IOU_KEYS

def _ensure_col(x: torch.Tensor) -> torch.Tensor:
    """
    [B] -> [B,1]
    [B,1] -> [B,1]
    """
    if x.dim() == 1:
        x = x.unsqueeze(-1)
    return x


def _expand_target_for_heads(target: torch.Tensor, pred_heads: torch.Tensor) -> torch.Tensor:
    """
    target: [B,1]
    pred_heads: [H,B,1]
    return: [H,B,1]
    """
    return target.unsqueeze(0).expand_as(pred_heads)


def _masked_mean(loss_tensor: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    loss_tensor:
        [B,1] or [H,B,1]
    mask:
        [B,1]
    """
    mask = _ensure_col(mask).to(loss_tensor.device, loss_tensor.dtype)

    while mask.dim() < loss_tensor.dim():
        mask = mask.unsqueeze(0)

    mask = mask.expand_as(loss_tensor)
    denom = mask.sum().clamp_min(1.0)
    return (loss_tensor * mask).sum() / denom


def _compute_one_target_loss(
    out_dict,
    gt: torch.Tensor,
    criterion: nn.Module,
    head_weight: float = 0.2,
):
    """
    out_dict 对应 pre_cov_out 或 pre_ar_out

    需要包含:
        final
        final_heads
    """
    gt = _ensure_col(gt).to(out_dict["final"].device, out_dict["final"].dtype)

    # -------------------------
    # final branch
    # -------------------------
    loss_final_main = criterion(out_dict["final"], gt).mean()
    loss_final_heads = criterion(
        out_dict["final_heads"],
        _expand_target_for_heads(gt, out_dict["final_heads"])
    ).mean()
    loss_total = loss_final_main + head_weight * loss_final_heads

    loss_dict = {
        "loss_final_main": loss_final_main.detach(),
        "loss_final_heads": loss_final_heads.detach(),
        "loss_total": loss_total.detach(),
    }

    return loss_total, loss_dict


def compute_pre_cov_ar_loss(
    pre_cov_out,
    pre_ar_out,
    cov_gt: torch.Tensor,
    ar_gt: torch.Tensor,
    head_weight: float = 0.2,
):
    """
    计算 pre_cov_out / pre_ar_out 的总损失

    pre_cov_out:
        final       -> cov_gt
        final_heads -> cov_gt

    pre_ar_out:
        final       -> ar_gt
        final_heads -> ar_gt
    """
    criterion = nn.HuberLoss(reduction="none")

    cov_loss, cov_info = _compute_one_target_loss(
        out_dict=pre_cov_out,
        gt=cov_gt,
        criterion=criterion,
        head_weight=head_weight,
    )

    ar_loss, ar_info = _compute_one_target_loss(
        out_dict=pre_ar_out,
        gt=ar_gt,
        criterion=criterion,
        head_weight=head_weight,
    )

    total_loss = cov_loss + ar_loss

    loss_info = {
        "pre_cov_loss": cov_loss.detach(),
        "pre_ar_loss": ar_loss.detach(),
        "pre_total_loss": total_loss.detach(),

        "cov_loss_final_main": cov_info["loss_final_main"],
        "cov_loss_final_heads": cov_info["loss_final_heads"],
        "cov_loss_total": cov_info["loss_total"],

        "ar_loss_final_main": ar_info["loss_final_main"],
        "ar_loss_final_heads": ar_info["loss_final_heads"],
        "ar_loss_total": ar_info["loss_total"],
    }
    return total_loss, loss_info


def compute_pre_cov_ar_abs_error(
    pre_cov_out,
    pre_ar_out,
    cov_gt: torch.Tensor,
    ar_gt: torch.Tensor,
):
    """
    只计算最终输出 final 的绝对值误差

    返回:
        metric_dict
    """
    cov_gt = _ensure_col(cov_gt).to(pre_cov_out["final"].device, pre_cov_out["final"].dtype)
    ar_gt = _ensure_col(ar_gt).to(pre_ar_out["final"].device, pre_ar_out["final"].dtype)

    cov_abs = torch.abs(pre_cov_out["final"] - cov_gt)   # [B,1]
    ar_abs = torch.abs(pre_ar_out["final"] - ar_gt)      # [B,1]

    metric_dict = {
        "cov_abs_mean": cov_abs.mean().detach(),
        "ar_abs_mean": ar_abs.mean().detach(),
        "pre_abs_mean": torch.cat([cov_abs, ar_abs], dim=0).mean().detach(),

        # 若你想看每个样本，也保留
        "cov_abs_each": cov_abs.detach(),
        "ar_abs_each": ar_abs.detach(),
    }
    return metric_dict

def estimate_prompt_scale_from_batch(batch, prompt_type):

    def _to_numpy_mask(x):
        """
        支持:
            [H, W]
            [1, H, W]
            [B, 1, H, W] 的单样本
            torch.Tensor / np.ndarray

        返回:
            - 正常时: uint8 二值图, shape=[H, W], 值为 {0,1}
            - 若输入为空 / 标量 / 无法形成合法2D mask: 返回 None
        """
        if x is None:
            return None

        if torch.is_tensor(x):
            if x.numel() == 0:
                return None
            x = x.detach().float().cpu().numpy()

        x = np.asarray(x)

        # 标量 / 空数组，直接视为无效 mask
        if x.ndim == 0 or x.size == 0:
            return None

        if x.ndim == 4:
            assert x.shape[0] == 1, f"expect single-sample mask, got shape={x.shape}"
            if x.shape[1] == 0:
                return None
            x = x[0]

        if x.ndim == 3:
            if x.shape[0] == 0:
                return None
            if x.shape[0] == 1:
                x = x[0]
            elif x.shape[-1] == 1:
                x = x[..., 0]
            else:
                x = x[0]

        if x.ndim != 2:
            return None

        x = (x > 0.5).astype(np.uint8)
        return x

    def _safe_aspect_ratio_from_wh(width, height, eps=1e-6):
        """
        返回短边 / 长边，结果范围在 [0, 1]
        """
        long_side = max(float(width), float(height))
        short_side = min(float(width), float(height))
        if long_side < eps:
            return 0.0
        return short_side / long_side

    def _box_cov_ar_xyxy(box_xyxy, img_h, img_w, eps=1e-6):
        """
        box_xyxy: [x1, y1, x2, y2]
        cov = box面积 / 全图面积
        ar  = 短边 / 长边，结果 <= 1
        """
        x1, y1, x2, y2 = [float(v) for v in box_xyxy]

        x_min = max(0.0, min(x1, x2))
        y_min = max(0.0, min(y1, y2))
        x_max = min(float(img_w), max(x1, x2))
        y_max = min(float(img_h), max(y1, y2))

        bw = max(0.0, x_max - x_min)
        bh = max(0.0, y_max - y_min)

        box_area = bw * bh
        img_area = max(float(img_h * img_w), eps)

        cov = box_area / img_area
        ar = _safe_aspect_ratio_from_wh(bw, bh, eps=eps)
        return cov, ar

    def _rotated_rect_cov_ar_from_binary(mask_binary, use_mask_area=True, eps=1e-6):
        """
        对一个二值区域计算:
          cov: 区域面积 / 全图面积
          ar : 最小旋转外接矩形的短边/长边，结果 <= 1
        """
        mask_binary = (mask_binary > 0).astype(np.uint8)
        H, W = mask_binary.shape

        ys, xs = np.where(mask_binary > 0)
        if len(xs) == 0:
            return 0.0, 0.0

        if use_mask_area:
            area = float(mask_binary.sum())
        else:
            area = float(len(xs))

        cov = area / max(float(H * W), eps)

        pts = np.stack([xs, ys], axis=1).astype(np.float32)

        if pts.shape[0] == 1:
            return cov, 1.0

        rect = cv2.minAreaRect(pts)
        w, h = rect[1]

        ar = _safe_aspect_ratio_from_wh(w, h, eps=eps)
        return cov, ar

    def _extract_enclosed_black_region_from_circle_prompt(circle_prompt_mask):
        """
        circle_prompt:
            白色 = 圈
            黑色 = 背景 + 圈内部区域

        通过黑色连通域分析，取“不接触图像边界”的黑色连通域，
        作为白圈内部的黑色部分。
        """
        ring = _to_numpy_mask(circle_prompt_mask)  # 白圈为1
        if ring is None:
            return None

        # 整个 circle prompt 全 0，按你的需求直接视为“空 prompt”
        if ring.sum() == 0:
            return None

        black_region = (1 - ring).astype(np.uint8)  # 黑色区域为1

        num_labels, labels = cv2.connectedComponents(black_region, connectivity=8)

        H, W = black_region.shape
        enclosed = np.zeros((H, W), dtype=np.uint8)

        for lab in range(1, num_labels):
            comp = (labels == lab)
            ys, xs = np.where(comp)
            if len(xs) == 0:
                continue

            touches_border = (
                np.any(xs == 0) or np.any(xs == W - 1) or
                np.any(ys == 0) or np.any(ys == H - 1)
            )

            if not touches_border:
                enclosed[comp] = 1

        return enclosed

    def _estimate_point_prompt_cov_ar_from_points(pos_pts_1, image_1):
        """
        pos_pts_1: [1, P, 2] or [P, 2]
        image_1  : [1, C, H, W] or [C, H, W]

        规则:
          - 如果正点数 > 2，则对正点做轴对齐外接框，格式 [x1, y1, x2, y2]
          - 如果正点数 <= 2，则返回 None, None
        """
        if torch.is_tensor(image_1):
            if image_1.ndim == 4:
                H, W = image_1.shape[-2], image_1.shape[-1]
            elif image_1.ndim == 3:
                H, W = image_1.shape[-2], image_1.shape[-1]
            else:
                raise ValueError(f"unexpected image shape: {image_1.shape}")
        else:
            raise ValueError("image_1 must be torch.Tensor")

        if pos_pts_1.ndim == 3:
            assert pos_pts_1.shape[0] == 1, f"expect single-sample point tensor, got {pos_pts_1.shape}"
            pts = pos_pts_1[0]
        elif pos_pts_1.ndim == 2:
            pts = pos_pts_1
        else:
            raise ValueError(f"unexpected pos_pts shape: {pos_pts_1.shape}")

        pts = pts.detach().float().cpu()

        if pts.numel() == 0:
            return None, None

        num_pos = pts.shape[0]
        if num_pos <= 2:
            return None, None

        xs = pts[:, 0]
        ys = pts[:, 1]

        x1 = float(xs.min())
        y1 = float(ys.min())
        x2 = float(xs.max())
        y2 = float(ys.max())

        box_xyxy = [x1, y1, x2, y2]
        cov, ar = _box_cov_ar_xyxy(box_xyxy, img_h=H, img_w=W)
        return cov, ar

    if prompt_type == "point_prompt":
        image, target, pos_pts, _, identity, ar, cov = batch
        guessed_cov, guessed_ar = _estimate_point_prompt_cov_ar_from_points(pos_pts, image)
        return guessed_cov, guessed_ar


    elif prompt_type == "box_prompt":
        if len(batch) == 6:
            image, target, box_prompt, identity, ar, cov = batch
        elif len(batch) == 7:
            image, target, _, box_prompt, identity, ar, cov = batch
        else:
            raise ValueError(f"Unexpected batch size: {len(batch)}")

        # 空框: [1,0,4] 或 [0,4]
        if box_prompt is None:
            return None, None
        if torch.is_tensor(box_prompt) and box_prompt.numel() == 0:
            return None, None
        if box_prompt.ndim == 3 and box_prompt.shape[0] == 1:
            box_prompt = box_prompt[0]

        # 若变成 [0,4]，仍然是空框
        if torch.is_tensor(box_prompt) and box_prompt.numel() == 0:
            return None, None
        if box_prompt.ndim == 2 and box_prompt.shape[0] == 1:
            box_prompt = box_prompt[0]

        # 若最终不是 [4]，也直接视为无效框
        if not torch.is_tensor(box_prompt) or box_prompt.numel() != 4:
            return None, None
        if torch.is_tensor(image):
            H, W = image.shape[-2], image.shape[-1]
        else:
            raise ValueError("image must be torch.Tensor")

        box_xyxy = box_prompt.detach().float().cpu().tolist()
        guessed_cov, guessed_ar = _box_cov_ar_xyxy(box_xyxy, img_h=H, img_w=W)
        return guessed_cov, guessed_ar


    elif prompt_type == "circle_prompt":
        image, target, circle_prompt, identity, ar, cov = batch
        enclosed_black = _extract_enclosed_black_region_from_circle_prompt(circle_prompt)
        if enclosed_black is None:
            return None, None
        guessed_cov, guessed_ar = _rotated_rect_cov_ar_from_binary(enclosed_black, use_mask_area=True)
        return guessed_cov, guessed_ar



    elif prompt_type == "line_prompt":
        image, target, line_prompt, identity, ar, cov = batch
        white_mask = _to_numpy_mask(line_prompt)
        if white_mask is None:
            return None, None

        # 全 0 mask 视为空 prompt
        if white_mask.sum() == 0:
            return None, None
        guessed_cov, guessed_ar = _rotated_rect_cov_ar_from_binary(white_mask, use_mask_area=True)
        return guessed_cov, guessed_ar

    else:
        raise ValueError(f"unsupported prompt_type: {prompt_type}")

@torch.no_grad()
def qk_norm_cos(
    q_proj_out: torch.Tensor,   # (1,Sq,D)
    k_proj_out: torch.Tensor,   # (1,Sk,D)
    attn_mod,
    eps: float = 1e-8,
):
    """
    输出：
      q_norm: (1,H,Sq)   k_norm: (1,H,Sk)
      cos_q : (1,H,Sq)   每个 q 对所有 k 的 cos 平均
      cos_k : (1,H,Sk)   每个 k 对所有 q 的 cos 平均
    """
    q = _proj_to_bhshd(q_proj_out, attn_mod)  # (1,H,Sq,Hd)
    k = _proj_to_bhshd(k_proj_out, attn_mod)  # (1,H,Sk,Hd)

    q_norm = torch.norm(q, dim=-1)  # (1,H,Sq)
    k_norm = torch.norm(k, dim=-1)  # (1,H,Sk)

    dot = torch.matmul(q, k.transpose(-2, -1))  # (1,H,Sq,Sk)

    norm_product = torch.matmul(
        q_norm.unsqueeze(-1),                   # (1,H,Sq,1)
        k_norm.unsqueeze(-1).transpose(-2, -1)  # (1,H,1,Sk)
    )

    cos = dot / (norm_product + eps)   # (1,H,Sq,Sk)
    cos_q = cos.mean(dim=-1)           # (1,H,Sq)
    cos_k = cos.mean(dim=-2)           # (1,H,Sk)

    return q_norm.detach(), k_norm.detach(), cos_q.detach(), cos_k.detach()



@torch.no_grad()
def _seq_bhs_to_1chw_1024(x_bhs: torch.Tensor, Hf: int, Wf: int):
    """
    x_bhs: (1, C=heads, S)
    若 S==Hf*Wf -> reshape (1,C,Hf,Wf) 再插值到 (1,C,1024,1024)
    否则 -> reshape (1,C,S,1) 再插值到 (1,C,1024,1024)
    """
    assert x_bhs.ndim == 3 and x_bhs.shape[0] == 1
    B, C, S = x_bhs.shape
    x = x_bhs.float()

    if S == Hf * Wf:
        x = x.view(B, C, Hf, Wf)
    else:
        x = x.view(B, C, S, 1)

    x = F.interpolate(x, size=(1024, 1024), mode="bilinear", align_corners=False)
    return x  # (1,C,1024,1024)


@torch.no_grad()
def _att_qk_to_map2d(att_bsd: torch.Tensor, Hf: int, Wf: int):
    """
    att_bsd: (1, S, D) on cpu
    返回 2D map:
      - 若 S == Hf*Wf : reshape -> (Hf,Wf)
      - 否则         : 变成 (S,1) 方便保存成图（后续会被 resize 拉伸到 1024x1024）
    map 值使用能量/幅值：sum_d (x^2)
    """
    assert att_bsd.ndim == 3 and att_bsd.shape[0] == 1, "att must be (1,S,D)"
    e = (att_bsd[0].float() ** 2).sum(dim=-1)  # (S,)
    S = int(e.numel())
    if S == Hf * Wf:
        return e.view(Hf, Wf).contiguous()
    else:
        return e.view(S, 1).contiguous()

def _energy_map_to_uint8(e_map: torch.Tensor, mode: str = "minmax"):
    """
    e_map: (H, W) torch.Tensor on cpu
    返回: (H, W) uint8
    mode:
      - "minmax": (e - min) / (max-min) * 255
      - "log_minmax": log(1+e) 后再 minmax
    """
    assert e_map.ndim == 2, "e_map must be (H, W)"
    x = e_map.float()

    if mode == "log_minmax":
        x = torch.log1p(torch.clamp(x, min=0.0))

    x_min = float(x.min().item())
    x_max = float(x.max().item())
    if x_max <= x_min + 1e-12:
        # 全常数图：直接全 0
        out = torch.zeros_like(x)
    else:
        out = (x - x_min) / (x_max - x_min)

    out = (out * 255.0).clamp(0, 255).to(torch.uint8)
    return out.numpy()


# =========================
# 1) 能量计算：e_ij 与全局 E
# =========================

@torch.no_grad()
def energy_from_BCHW(feat_bchw: torch.Tensor):
    """
    feat_bchw: (1, C, H, W)
    返回:
      e_map: (H, W) float32
      E:     float32 标量 (sum over all patches)
    """
    assert feat_bchw.dim() == 4 and feat_bchw.shape[0] == 1
    feat_hw_c = feat_bchw[0].permute(1, 2, 0).contiguous()   # (H, W, C)
    e_map = (feat_hw_c ** 2).sum(dim=-1)                     # (H, W)
    E = e_map.sum()
    return e_map.cpu(), float(E.cpu().item())


@torch.no_grad()
def energy_from_BSD_as_map(feat_bsd: torch.Tensor, H: int, W: int):
    """
    feat_bsd: (1, S, D) 其中 S 应该等于 H*W
    返回:
      e_map: (H, W) float32
      E:     float32 标量
    """
    assert feat_bsd.dim() == 3 and feat_bsd.shape[0] == 1
    B, S, D = feat_bsd.shape
    assert S == H * W, f"seq_len={S} != H*W={H*W}，无法还原成特征图"
    feat_hw_d = feat_bsd[0].view(H, W, D).contiguous()       # (H, W, D)
    e_map = (feat_hw_d ** 2).sum(dim=-1)                     # (H, W)
    E = e_map.sum()
    return e_map.cpu(), float(E.cpu().item())


@torch.no_grad()
def energy_prob_ehat(e_map_hw: torch.Tensor, eps: float = 1e-12):
    """
    e_map_hw: (Hf,Wf) nonnegative (cpu or cuda)
    return: e_hat (Hf,Wf) 概率分布，sum=1
    """
    e = e_map_hw.float()
    s = e.sum()
    if float(s.item()) <= eps:
        # 极端情况：全 0 能量 -> 均匀分布
        Hf, Wf = e.shape
        return torch.full((Hf, Wf), 1.0 / (Hf * Wf), device=e.device, dtype=e.dtype)
    return e / (s + eps)


@torch.no_grad()
def energy_mass_EIT_EIP(
    e_map_hw: torch.Tensor,
    pred_mask_img: torch.Tensor,
    gt_mask_img: torch.Tensor,
    Hf: int,
    Wf: int,
    eps: float = 1e-12,
):
    """
    输入能量图 e_map_hw (Hf,Wf)，把它归一化为概率分布 e_hat，
    然后计算：
      EIP = sum_{(i,j) in pred} e_hat_ij
      EIT = sum_{(i,j) in gt}   e_hat_ij
    返回: (EIT, EIP) 两个 float
    """
    e_hat = energy_prob_ehat(e_map_hw, eps=eps)  # (Hf,Wf)
    pred_hw = _mask_to_feat_hw(pred_mask_img, Hf, Wf)  # (Hf,Wf) cpu bool
    gt_hw   = _mask_to_feat_hw(gt_mask_img,   Hf, Wf)

    # 统一到 cpu 做乘法也行；这里直接把 e_hat 也转 cpu，减少 device 分支
    e_hat_cpu = e_hat.detach().cpu()

    EIP = float(e_hat_cpu[pred_hw].sum().item()) if pred_hw.any() else 0.0
    EIT = float(e_hat_cpu[gt_hw].sum().item())   if gt_hw.any()   else 0.0
    return EIT, EIP

def _to_float_scalar(x):
    if torch.is_tensor(x):
        return float(x.detach().cpu().item())
    return float(x)


def _to_int_scalar(x):
    if torch.is_tensor(x):
        return int(x.detach().cpu().item())
    return int(x)


def _bucket_idx(val: float, edges):
    for i in range(len(edges) - 1):
        if edges[i] <= val < edges[i + 1]:
            return i
    return len(edges) - 2


def _update_bin_mat_ar(bin_mat: np.ndarray, v, iou, I, U, extra: dict = None):
    v = _to_float_scalar(v)
    if not np.isfinite(v):
        return
    v = max(0.0, v)
    b = _bucket_idx(v, AR_BIN_EDGES)

    bin_mat[b, 0] += 1.0
    bin_mat[b, 1] += float(iou)
    bin_mat[b, 2] += float(_to_int_scalar(I))
    bin_mat[b, 3] += float(_to_int_scalar(U))

    if extra is None:
        return

    # 依次累加 24 个 mean
    for j, k in enumerate(MEAN_COLS):
        bin_mat[b, 4 + j] += float(extra[k])


def _update_bin_mat_cov(bin_mat: np.ndarray, v, iou, I, U, extra: dict = None):
    v = _to_float_scalar(v)
    if not np.isfinite(v):
        return
    v = max(0.0, v)
    b = _bucket_idx(v, COV_BIN_EDGES)

    bin_mat[b, 0] += 1.0
    bin_mat[b, 1] += float(iou)
    bin_mat[b, 2] += float(_to_int_scalar(I))
    bin_mat[b, 3] += float(_to_int_scalar(U))

    if extra is None:
        return

    # 依次累加 24 个 mean
    for j, k in enumerate(MEAN_COLS):
        bin_mat[b, 4 + j] += float(extra[k])




def _print_bin_report(bin_mat: np.ndarray, name: str, labels):
    print(f"---- [Extra] mIoU / oIoU by {name} bins ----")
    for i, lab in enumerate(labels):
        cnt = int(bin_mat[i, 0])
        sum_iou = float(bin_mat[i, 1])
        sum_I = float(bin_mat[i, 2])
        sum_U = float(bin_mat[i, 3])

        bin_mIoU = (sum_iou / cnt) if cnt > 0 else 0.0
        bin_oIoU = (sum_I / sum_U) if sum_U > 0 else 0.0

        if bin_mat.shape[1] == 4:
            print(f"  {name} {lab:>6s} | n={cnt:<5d} mIoU={bin_mIoU:.4f} oIoU={bin_oIoU:.4f}")
            continue

        # 新增指标：按样本均值（除以 cnt）
        def avg(col):
            return (float(bin_mat[i, col]) / cnt) if cnt > 0 else 0.0

        print(
            f"  {name} {lab:>6s} | n={cnt:<5d} mIoU={bin_mIoU:.4f} oIoU={bin_oIoU:.4f} "
            f"EIT_fst={avg(4):.4f} EIP_fst={avg(5):.4f} "
            f"EIT_lst={avg(6):.4f} EIP_lst={avg(7):.4f}"
        )
        print(
            f"                cont_pred_fst={avg(8):.4f} cont_gt_fst={avg(9):.4f} "
            f"cont_pred_lst={avg(10):.4f} cont_gt_lst={avg(11):.4f}"
        )
    print()

@torch.no_grad()
def randomize_box_prompts_from_tgt(
    tgt: torch.Tensor,
    box_prompt: torch.Tensor,
    max_rel_jitter: float = 0.01,
    max_abs_jitter_px: float = 1.0,
    min_box_size: float = 1.0,
):
    """
    对 box prompt 做非常轻微的随机扰动。

    参数
    ----
    tgt:
        仅用于拿到图像高宽，shape 可为:
        - (B, 1, H, W)
        - (B, H, W)

    box_prompt:
        shape 必须是 (B, N, 4)，通常是 (B, 1, 4) 或 (B, 0, 4)
        格式为 xyxy，即 [x1, y1, x2, y2]

    max_rel_jitter:
        每条边相对 box 宽/高的最大扰动比例，默认 0.01

    max_abs_jitter_px:
        每条边绝对最大扰动像素，默认 1.0
        注意这里现在不是 clamp，而是“超出后改成在 [-max_abs_jitter_px, max_abs_jitter_px] 内随机采样”

    min_box_size:
        box 最小宽高，防止极端情况下退化

    返回
    ----
    randomized_box_prompt:
        shape 与输入 box_prompt 完全一致
    """
    if box_prompt is None:
        return None

    if box_prompt.ndim != 3 or box_prompt.shape[-1] != 4:
        raise ValueError(
            f"box_prompt must be (B, N, 4), but got {tuple(box_prompt.shape)}"
        )

    # erased 后的 (B, 0, 4) 直接返回
    if box_prompt.shape[1] == 0:
        return box_prompt

    if tgt.ndim == 4:
        H, W = tgt.shape[-2], tgt.shape[-1]
    elif tgt.ndim == 3:
        H, W = tgt.shape[-2], tgt.shape[-1]
    else:
        raise ValueError(
            f"tgt must be (B,1,H,W) or (B,H,W), but got {tuple(tgt.shape)}"
        )

    out = box_prompt.clone().to(torch.float32)
    B, N, _ = out.shape
    device = out.device

    def _sample_delta(base_len: float) -> float:
        """
        先按相对比例得到扰动范围；
        如果超过 max_abs_jitter_px，则改为在 [-max_abs_jitter_px, max_abs_jitter_px] 中随机采样；
        否则就在 [-base_len * max_rel_jitter, base_len * max_rel_jitter] 中随机采样。
        """
        rel_limit = float(base_len) * float(max_rel_jitter)
        limit = min(rel_limit, float(max_abs_jitter_px))
        if limit <= 0:
            return 0.0
        # 连续均匀采样，不会像 clamp 那样大量落到 ±max_abs_jitter_px
        return float(((torch.rand(1, device=device) * 2.0 - 1.0) * limit).item())

    for b in range(B):
        for n in range(N):
            x1, y1, x2, y2 = out[b, n]

            # 防御性处理，确保是合法 xyxy
            if x1 > x2:
                x1, x2 = x2, x1
            if y1 > y2:
                y1, y2 = y2, y1

            w = max(float(x2 - x1), float(min_box_size))
            h = max(float(y2 - y1), float(min_box_size))

            dx1 = _sample_delta(w)
            dy1 = _sample_delta(h)
            dx2 = _sample_delta(w)
            dy2 = _sample_delta(h)

            nx1 = float(x1) + dx1
            ny1 = float(y1) + dy1
            nx2 = float(x2) + dx2
            ny2 = float(y2) + dy2

            # clip 到图像范围
            nx1 = max(0.0, min(nx1, float(W - 1)))
            nx2 = max(0.0, min(nx2, float(W - 1)))
            ny1 = max(0.0, min(ny1, float(H - 1)))
            ny2 = max(0.0, min(ny2, float(H - 1)))

            # 再次确保顺序正确
            if nx1 > nx2:
                nx1, nx2 = nx2, nx1
            if ny1 > ny2:
                ny1, ny2 = ny2, ny1

            # 保证最小宽高
            if (nx2 - nx1) < min_box_size:
                cx = 0.5 * (nx1 + nx2)
                half = 0.5 * min_box_size
                nx1 = max(0.0, cx - half)
                nx2 = min(float(W - 1), cx + half)
                if (nx2 - nx1) < min_box_size:
                    nx1 = max(0.0, min(nx1, float(W - 1) - min_box_size))
                    nx2 = nx1 + min_box_size

            if (ny2 - ny1) < min_box_size:
                cy = 0.5 * (ny1 + ny2)
                half = 0.5 * min_box_size
                ny1 = max(0.0, cy - half)
                ny2 = min(float(H - 1), cy + half)
                if (ny2 - ny1) < min_box_size:
                    ny1 = max(0.0, min(ny1, float(H - 1) - min_box_size))
                    ny2 = ny1 + min_box_size

            out[b, n, 0] = nx1
            out[b, n, 1] = ny1
            out[b, n, 2] = nx2
            out[b, n, 3] = ny2

    return out.to(dtype=box_prompt.dtype)


def randomize_point_prompts_from_tgt(
    tgt,
    positive_point_prompt=None,
    negative_point_prompt=None,
    scale=10,
    max_retry=1,
):
    """
    输入:
        tgt:
            [B, 1, H, W] / [B, H, W] / [H, W]
            二值 mask，白=1，黑=0
        positive_point_prompt:
            [B, N, 2] / [B, 1, 2] / [N, 2] / [B, 2] / None
        negative_point_prompt:
            [B, N, 2] / [B, 1, 2] / [N, 2] / [B, 2] / None
        scale:
            下采样倍数
        max_retry:
            每个点最多随机尝试次数，失败则回退原坐标

    输出:
        情况1：negative_point_prompt 存在
            return new_positive_point_prompt, new_negative_point_prompt
        情况2：negative_point_prompt 不存在或为空
            只处理 positive_point_prompt，并 return new_positive_point_prompt
    """

    def _to_numpy(x):
        if x is None:
            return None, None
        if torch.is_tensor(x):
            return x.detach().cpu().numpy(), ("torch", x.dtype, x.device)
        return np.asarray(x), ("numpy", None, None)

    def _restore_type(x_np, meta, shape_mode):
        if x_np is None:
            return None

        if shape_mode == "BN2":
            out = x_np
        elif shape_mode == "B2":
            out = x_np[:, 0, :]
        elif shape_mode == "N2":
            out = x_np[0]
        else:
            raise ValueError(f"Unknown shape_mode: {shape_mode}")

        kind, dtype, device = meta
        if kind == "torch":
            return torch.as_tensor(out, dtype=dtype, device=device)
        return out

    def _normalize_tgt(tgt_np):
        # -> [B, H, W], uint8 in {0,1}
        if tgt_np.ndim == 4:
            if tgt_np.shape[1] != 1:
                raise ValueError(f"tgt shape expected [B,1,H,W], but got {tgt_np.shape}")
            tgt_np = tgt_np[:, 0]
        elif tgt_np.ndim == 3:
            pass
        elif tgt_np.ndim == 2:
            tgt_np = tgt_np[None]
        else:
            raise ValueError(f"Unsupported tgt shape: {tgt_np.shape}")

        return (tgt_np > 0.5).astype(np.uint8)

    def _normalize_points(points_np, B):
        """
        统一成 [B, N, 2]
        支持:
            [B, N, 2]
            [B, 1, 2]
            [B, 2]
            [N, 2]   (仅 B=1)
        """
        if points_np is None:
            return None, None

        if points_np.ndim == 3 and points_np.shape[-1] == 2:
            if points_np.shape[0] != B:
                raise ValueError(
                    f"points batch mismatch: points.shape={points_np.shape}, B={B}"
                )
            return points_np.astype(np.float32), "BN2"

        if points_np.ndim == 2 and points_np.shape[-1] == 2:
            if points_np.shape[0] == B and B > 1:
                return points_np[:, None, :].astype(np.float32), "B2"
            elif B == 1:
                return points_np[None].astype(np.float32), "N2"
            else:
                raise ValueError(
                    f"Ambiguous points shape {points_np.shape} for batch size B={B}"
                )

        raise ValueError(f"Unsupported points shape: {points_np.shape}")

    def _block_reduce_min(valid_mask, scale):
        """
        对有效区域做保守下采样。
        1=有效, 0=无效
        只要 block 内出现 0，缩小后就是 0
        """
        if scale <= 1:
            return valid_mask.astype(np.uint8)

        H, W = valid_mask.shape
        pad_h = (scale - H % scale) % scale
        pad_w = (scale - W % scale) % scale

        padded = np.pad(
            valid_mask,
            ((0, pad_h), (0, pad_w)),
            mode="constant",
            constant_values=0,
        )

        h_small = padded.shape[0] // scale
        w_small = padded.shape[1] // scale

        return padded.reshape(h_small, scale, w_small, scale).min(axis=(1, 3)).astype(np.uint8)

    def _sample_points_one_batch(points_b, valid_mask_full, scale, prompt_name):
        """
        points_b: [N, 2]
        valid_mask_full: [H, W], 1=允许区域, 0=不允许区域
        返回:
            new_points_b: [N, 2]
        """
        H, W = valid_mask_full.shape
        valid_mask_small = _block_reduce_min(valid_mask_full, scale)

        valid_mask_small_cv = (valid_mask_small * 255).astype(np.uint8)
        D_small = cv2.distanceTransform(valid_mask_small_cv, cv2.DIST_L2, 3)

        h_small, w_small = valid_mask_small.shape
        new_points = points_b.copy()
        fallback_count = 0

        for i in range(points_b.shape[0]):
            x0, y0 = points_b[i]

            x0i = int(np.clip(np.round(x0), 0, W - 1))
            y0i = int(np.clip(np.round(y0), 0, H - 1))

            xs = int(np.clip(x0i // scale, 0, w_small - 1))
            ys = int(np.clip(y0i // scale, 0, h_small - 1))

            r_small = float(D_small[ys, xs])
            r = r_small * scale

            success = False

            # 若原始点本来就在合法区域，则允许保留原点作为候选
            if valid_mask_full[y0i, x0i] == 1 and r <= 1e-6:
                new_points[i, 0] = x0
                new_points[i, 1] = y0
                success = True

            if not success:
                for _ in range(max_retry):
                    if r <= 1e-6:
                        cand_x, cand_y = float(x0), float(y0)
                    else:
                        theta = np.random.rand() * 2.0 * np.pi
                        radius = np.sqrt(np.random.rand()) * r
                        cand_x = float(x0 + radius * np.cos(theta))
                        cand_y = float(y0 + radius * np.sin(theta))

                    xi = int(np.clip(np.round(cand_x), 0, W - 1))
                    yi = int(np.clip(np.round(cand_y), 0, H - 1))

                    # 原始 mask 再验证一次
                    if valid_mask_full[yi, xi] == 1:
                        new_points[i, 0] = cand_x
                        new_points[i, 1] = cand_y
                        success = True
                        break

            if not success:
                new_points[i, 0] = x0
                new_points[i, 1] = y0
                fallback_count += 1

        # if fallback_count > 0:
        #     print(
        #         f"[Warning] {prompt_name}: {fallback_count} point(s) failed original-mask validation, "
        #         f"fallback to original coordinates."
        #     )

        return new_points

    tgt_np, _ = _to_numpy(tgt)
    tgt_bin = _normalize_tgt(tgt_np)  # [B, H, W]
    B = tgt_bin.shape[0]

    pos_np, pos_meta = _to_numpy(positive_point_prompt)
    neg_np, neg_meta = _to_numpy(negative_point_prompt)

    # 新增：判断 negative_point_prompt 是否“没有输入/为空”
    no_negative_input = (
        negative_point_prompt is None
        or neg_np is None
        or (hasattr(neg_np, "size") and neg_np.size == 0)
    )

    pos_norm, pos_mode = (
        _normalize_points(pos_np, B) if pos_np is not None and pos_np.size > 0 else (None, None)
    )
    neg_norm, neg_mode = (
        _normalize_points(neg_np, B) if neg_np is not None and neg_np.size > 0 else (None, None)
    )

    new_pos = None
    if pos_norm is not None:
        new_pos = pos_norm.copy()
        for b in range(B):
            valid_pos = tgt_bin[b]      # 白区有效
            new_pos[b] = _sample_points_one_batch(
                new_pos[b],
                valid_pos,
                scale=scale,
                prompt_name=f"positive batch {b}",
            )

    new_neg = None
    if neg_norm is not None:
        new_neg = neg_norm.copy()
        for b in range(B):
            valid_neg = 1 - tgt_bin[b]  # 黑区有效
            new_neg[b] = _sample_points_one_batch(
                new_neg[b],
                valid_neg,
                scale=scale,
                prompt_name=f"negative batch {b}",
            )

    new_pos = _restore_type(new_pos, pos_meta, pos_mode) if new_pos is not None else positive_point_prompt
    new_neg = _restore_type(new_neg, neg_meta, neg_mode) if new_neg is not None else negative_point_prompt

    # 新增：如果没有 negative 输入，则只返回 positive
    if no_negative_input:
        return new_pos

    return new_pos, new_neg

def jitter_box_xyxy(box_1, img_1, max_jitter=10):
    """
    box_1: torch.Tensor, shape [1, 4] or [1, 1, 4], format XYXY
    img_1: torch.Tensor, shape [1, C, H, W]
    return: torch.Tensor, shape [1, 4], format XYXY
    """
    if box_1.ndim == 3 and box_1.shape[1] == 1:
        box_1 = box_1.squeeze(1)   # [1,1,4] -> [1,4]

    assert box_1.ndim == 2 and box_1.shape[-1] == 4, f"expect [B,4], got {box_1.shape}"

    H, W = img_1.shape[-2], img_1.shape[-1]

    # 4个[-10, 10]整数随机扰动，分别对应 x1, y1, x2, y2
    delta = torch.randint(
        low=-max_jitter,
        high=max_jitter + 1,
        size=box_1.shape,
        device=box_1.device,
    ).to(box_1.dtype)

    box_new = box_1 + delta

    x1 = box_new[:, 0]
    y1 = box_new[:, 1]
    x2 = box_new[:, 2]
    y2 = box_new[:, 3]

    # 防止扰动后左右/上下颠倒
    x_min = torch.minimum(x1, x2)
    y_min = torch.minimum(y1, y2)
    x_max = torch.maximum(x1, x2)
    y_max = torch.maximum(y1, y2)

    # clamp到图像范围内，并保证 box 仍然有效
    x_min = x_min.clamp(0, W - 2)
    y_min = y_min.clamp(0, H - 2)
    x_max = x_max.clamp(1, W - 1)
    y_max = y_max.clamp(1, H - 1)

    x_max = torch.maximum(x_max, x_min + 1)
    y_max = torch.maximum(y_max, y_min + 1)

    box_out = torch.stack([x_min, y_min, x_max, y_max], dim=-1)
    return box_out

def random_sample_points(
    pos_pts: torch.Tensor,
    neg_pts: torch.Tensor,
    k_pos: int | None = None,
    k_neg: int | None = None,
    replace: bool = False,
):
    """
    Randomly sample positive and negative points from the provided point tensors.

    Args:
        pos_pts: Tensor of shape [B, P, 2]
        neg_pts: Tensor of shape [B, N, 2]
        k_pos: Number of positive points to sample.
            If None, randomly choose one integer from [1, P], and use the same
            sampled count for all samples in the batch.
        k_neg: Number of negative points to sample.
            If None, randomly choose one integer from [1, N], and use the same
            sampled count for all samples in the batch.
        replace: Whether to sample with replacement.

    Returns:
        pos_sel: [B, k_pos, 2]
        neg_sel: [B, k_neg, 2]
        pos_idx: [B, k_pos]
        neg_idx: [B, k_neg]
    """
    assert pos_pts.dim() == 3 and pos_pts.size(-1) == 2, "pos_pts must be (B, P, 2)"
    assert neg_pts.dim() == 3 and neg_pts.size(-1) == 2, "neg_pts must be (B, N, 2)"

    B, P, _ = pos_pts.shape
    B2, N, _ = neg_pts.shape
    assert B == B2, "pos_pts and neg_pts must have the same batch size"

    device = pos_pts.device

    # If k_pos / k_neg is None, randomly choose one shared count for the whole batch
    if k_pos is None:
        if P < 1:
            raise ValueError("pos_pts must contain at least 1 point when k_pos is None")
        k_pos = torch.randint(1, P + 1, (1,), device=device).item()

    if k_neg is None:
        if N < 1:
            raise ValueError("neg_pts must contain at least 1 point when k_neg is None")
        k_neg = torch.randint(1, N + 1, (1,), device=device).item()

    if not replace:
        if k_pos > P:
            raise ValueError(f"k_pos={k_pos} > num_pos={P} (replace=False)")
        if k_neg > N:
            raise ValueError(f"k_neg={k_neg} > num_neg={N} (replace=False)")

    if replace:
        pos_idx = torch.randint(0, P, (B, k_pos), device=device)
        neg_idx = torch.randint(0, N, (B, k_neg), device=device)
    else:
        pos_idx = torch.stack(
            [torch.randperm(P, device=device)[:k_pos] for _ in range(B)],
            dim=0
        )
        neg_idx = torch.stack(
            [torch.randperm(N, device=device)[:k_neg] for _ in range(B)],
            dim=0
        )

    pos_sel = pos_pts.gather(1, pos_idx.unsqueeze(-1).expand(-1, -1, 2))
    neg_sel = neg_pts.gather(1, neg_idx.unsqueeze(-1).expand(-1, -1, 2))

    return pos_sel, neg_sel, pos_idx, neg_idx

def maybe_erase_prompt_and_target(prompt_type, target, prompt1=None, prompt2=None, p: float = 0.2):
    """
    训练时的 prompt dropout：
    - 以概率 p 抹除 prompt（仍然“传入”，但内容为空/全黑）
    - 同时把 target 置为全黑
    返回: (new_target, new_prompt1, new_prompt2, erased_flag)
    约定:
      point_prompt: prompt1=pos_pts, prompt2=neg_pts -> 空 tensor [B,0,2]
      line/circle : prompt1=mask_prompt -> 全 0
      box_prompt  : prompt1=box_prompt  -> 空 tensor [B,0,4]

    新增兼容:
      - 当 prompt_type == "point_prompt" 且 prompt2 is None 时，
        仍按原流程对 prompt1 做清空处理，prompt2 保持为 None
    """
    if p <= 0:
        return target, prompt1, prompt2, False

    # 用同 device 的随机数，避免 CPU/GPU 混用
    dev = target.device if torch.is_tensor(target) else (prompt1.device if torch.is_tensor(prompt1) else "cpu")
    if torch.rand((), device=dev) >= p:
        return target, prompt1, prompt2, False

    # target 全黑
    target = torch.zeros_like(target)

    if prompt_type == "point_prompt":
        assert prompt1 is not None

        B = prompt1.shape[0]
        prompt1 = prompt1.new_empty((B, 0, 2))

        # 新增：兼容 prompt2 is None 的情况
        if prompt2 is not None:
            prompt2 = prompt2.new_empty((B, 0, 2))

        return target, prompt1, prompt2, True

    if prompt_type in ("line_prompt", "circle_prompt"):
        assert prompt1 is not None
        prompt1 = torch.zeros_like(prompt1)
        return target, prompt1, prompt2, True

    if prompt_type == "box_prompt":
        assert prompt1 is not None
        B = prompt1.shape[0] if prompt1.ndim >= 1 else target.shape[0]
        prompt1 = None
        return target, prompt1, prompt2, True

    return target, prompt1, prompt2, False

max_cov = 0.10
n_bins = 10
r = np.linspace(0.0, 1.0, n_bins)
bins_cov = (r ** 2) * max_cov
bins_cov = np.unique(bins_cov.astype(np.float64))
bins_cov = np.concatenate([bins_cov, [np.inf]])

COV_BIN_EDGES = [bins_cov[i] for i in range(10)] + [float("inf")]
COV_BIN_LABELS = [f"<{bins_cov[1]:.4f}"] + [f"{bins_cov[i]:.4f}-{bins_cov[i + 1]:.4f}" for i in range(1, 9)] + [
    f">={bins_cov[9]:.4f}"]

AR_BIN_EDGES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, float("inf")]
AR_BIN_LABELS = ["<0.1", "0.1-0.2", "0.2-0.3", "0.3-0.4", "0.4-0.5", "0.5-0.6", "0.6-0.7", "0.7-0.8", "0.8-0.9",
                 ">=0.9", ]

# 固定 12 个源 key -> 你要求的 Restore 名称
RESTORE_SOURCES = [
    ("Restore_cross_attn1_q_norm", "cross_attn1_q_norm"),
    ("Restore_cross_attn1_k_norm", "cross_attn1_k_norm"),
    ("Restore_cross_attn1_cos_q", "cross_attn1_cos_q"),
    ("Restore_cross_attn1_cos_k", "cross_attn1_cos_k"),

    ("Restore_cross_attn2_q_norm", "cross_attn2_q_norm"),
    ("Restore_cross_attn2_k_norm", "cross_attn2_k_norm"),
    ("Restore_cross_attn2_cos_q", "cross_attn2_cos_q"),
    ("Restore_cross_attn2_cos_k", "cross_attn2_cos_k"),
]

MEAN_COLS = []
for dst, _ in RESTORE_SOURCES:
    MEAN_COLS.append(f"{dst}_pred_mean")
    MEAN_COLS.append(f"{dst}_gt_mean")




# =================统计训练时候ar cov分布下的miou情况
def _axis_to_index(x):
    if isinstance(x, torch.Tensor):
        v = x.detach().float().reshape(-1)[0]
        v = torch.clamp(v, 0.0, 1.0)
        return int(torch.round(v * 100.0).item())
    v = max(0.0, min(1.0, float(x)))
    return int(round(v * 100.0))


def _extract_primary_iou(img_iou_ret):
    if isinstance(img_iou_ret, torch.Tensor):
        flat = img_iou_ret.detach().float().reshape(-1)
        return float(flat[0].item()) if flat.numel() > 0 else 0.0

    if isinstance(img_iou_ret, (list, tuple)):
        if len(img_iou_ret) == 0:
            return 0.0
        first = img_iou_ret[0]
        if isinstance(first, torch.Tensor):
            first = first.detach().float().reshape(-1)[0].item()
        return float(first)

    return float(img_iou_ret)


def _update_split_ar_cov_stats(split_ar_cov, split_ar_cov_iou, ar_gt_t, cov_gt_t, img_iou_ret):
    ar_index = _axis_to_index(ar_gt_t)
    cov_index = _axis_to_index(cov_gt_t)
    img_iou = _extract_primary_iou(img_iou_ret)

    split_ar_cov[ar_index, cov_index] += 1.0
    split_ar_cov_iou[ar_index, cov_index] += img_iou
    return ar_index, cov_index, img_iou


def _build_split_ar_cov_miou(split_ar_cov, split_ar_cov_iou):
    split_ar_cov_miou = torch.zeros_like(split_ar_cov_iou)

    valid_mask = split_ar_cov > 0
    split_ar_cov_miou[valid_mask] = split_ar_cov_iou[valid_mask] / split_ar_cov[valid_mask]

    smooth = torch.zeros_like(split_ar_cov_miou)

    for ar_i in range(101):
        for cov_i in range(101):
            if split_ar_cov[ar_i, cov_i] != 0:
                continue

            neighbor_vals = []
            for da in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if da == 0 and dc == 0:
                        continue

                    na = ar_i + da
                    nc = cov_i + dc

                    if not (0 <= na < 101 and 0 <= nc < 101):
                        continue

                    # 只使用非边界邻居
                    if na in (0, 100) or nc in (0, 100):
                        continue

                    if split_ar_cov[na, nc] > 0:
                        neighbor_vals.append(split_ar_cov_miou[na, nc])

            if len(neighbor_vals) > 0:
                smooth[ar_i, cov_i] = torch.stack(neighbor_vals).mean()

    split_ar_cov_miou = split_ar_cov_miou + smooth
    return split_ar_cov_miou


def _build_gated_lists_from_split_ar_cov_miou(split_ar_cov_miou):
    # dim=0 是 ar，dim=1 是 cov
    split_ar = split_ar_cov_miou.sum(dim=1)  # 每个 ar 分组的总性能
    split_cov = split_ar_cov_miou.sum(dim=0)  # 每个 cov 分组的总性能

    gated_list_ar = [int(x) for x in torch.argsort(split_ar, descending=False)[:50].tolist()]
    gated_list_cov = [int(x) for x in torch.argsort(split_cov, descending=False)[:50].tolist()]

    return split_ar, split_cov, gated_list_ar, gated_list_cov

def _sync_split_stats_if_needed(split_ar_cov, split_ar_cov_iou, distributed=False):
    if distributed and dist.is_available() and dist.is_initialized():
        dist.all_reduce(split_ar_cov, op=dist.ReduceOp.SUM)
        dist.all_reduce(split_ar_cov_iou, op=dist.ReduceOp.SUM)

import re
from collections import OrderedDict
import torch

def inspect_sam2_submodules(model: torch.nn.Module):
    """
    列出 SAM2 模型的一级子模块，并检查是否有遗漏的顶级参数。
    返回一个字典 {模块名: 模块对象}，以及未覆盖到的顶级参数集合。
    """
    # 一、收集一级子模块
    # child_modules = OrderedDict(model.named_children())
    SAM2_TOP_LEVEL_ITEMS = [
        "image_encoder",
        "mask_downsample",
        "memory_attention",
        "memory_encoder",
        "sam_prompt_encoder",
        "sam_mask_decoder",
        "obj_ptr_proj",
        "obj_ptr_tpos_proj",
        "maskmem_tpos_enc",
        "no_mem_embed",
        "no_mem_pos_enc",
        "no_obj_embed_spatial",
        "no_obj_ptr",
    ]
    child_modules = OrderedDict()
    for key in SAM2_TOP_LEVEL_ITEMS:
        if hasattr(model, key):
            child_modules[key] = getattr(model, key)

    # 二、收集所有参数名前缀的顶层键（即 name.split('.')[0]）
    top_param_keys = set()
    for name, _ in model.named_parameters():
        top_key = name.split('.')[0]
        top_param_keys.add(top_key)

    # 三、统计未包含在 named_children 中的顶级键
    missing_keys = top_param_keys - set(child_modules.keys())

    # 打印/返回模块信息
    print("一级子模块：")
    for key, module in child_modules.items():
        print(f"  {key:20s} -> {module.__class__.__name__}")
    if missing_keys:
        print("\n未作为子模块暴露的顶级参数：", sorted(missing_keys))
    else:
        print("\n所有顶级参数均已归属于上述子模块。")
    return child_modules, missing_keys


def freeze_all_then_unfreeze(model: torch.nn.Module, trainable_keys):
    """
    先将模型所有参数冻结，再解冻 trainable_keys 指定的一级子模块。

    参数：
    - model: SAM2Base 模型实例。
    - trainable_keys: 需要参与训练的一级子模块名称列表，例如
      ["sam_prompt_encoder", "sam_mask_decoder", "image_encoder"]。
    """
    # 先冻结全部参数
    for p in model.parameters():
        p.requires_grad = False

    # 遍历待解冻的模块名
    for key in trainable_keys:
        if not hasattr(model, key):
            raise ValueError(f"模型不存在名为 {key} 的子模块")
        submodule = getattr(model, key)
        # 将该子模块及其子参数解冻
        for p in submodule.parameters():
            p.requires_grad = True

    # 3. 统计
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable

    print(f"Trainable: {trainable:,} | Frozen: {frozen:,} | Total: {total:,}")
    return model


# ================= TTA: Distributed / Seed Helpers =================
def init_distributed_or_single(args):
    if getattr(args, "distributed", False):
        if torch.cuda.is_available():
            torch.cuda.set_device(args.local_rank)
        if not dist.is_available():
            raise RuntimeError("torch.distributed is not available")
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl", init_method="env://")
        dist.barrier()
        return

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    try:
        local_rank = int(os.environ.get("LOCAL_RANK", getattr(args, "local_rank", 0)))
    except (TypeError, ValueError):
        local_rank = 0

    if world_size > 1:
        args.distributed = True
        args.rank = rank
        args.local_rank = local_rank
        args.world_size = world_size
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl", init_method="env://")
        dist.barrier()
    else:
        args.distributed = False
        args.rank = 0
        args.local_rank = 0
        args.world_size = 1
        if torch.cuda.is_available():
            torch.cuda.set_device(0)


def seed_everything(seed, deterministic=True):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    else:
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        torch.use_deterministic_algorithms(False)


def seed_worker(worker_id):
    worker_seed = (torch.initial_seed() + worker_id) % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _resolve_tta_run_seed(args):
    return int(getattr(args, "seed", 0))


def _configure_tta_seed(args, generator=None):
    run_seed = _resolve_tta_run_seed(args)
    if generator is not None:
        generator.manual_seed(run_seed)
    seed_everything(run_seed)
    return run_seed


def _tta_output_name(model_name, seed):
    return f"{str(model_name)}_seed{int(seed)}"


def _tta_should_save_visualizations(seed):
    return int(seed) == 0


def _sanitize_header(text):
    return str(text).replace("/", "_").replace("\\", "_").replace(":", "").replace(" ", "")


def _append_suffix_before_extension(path, suffix):
    path = os.path.abspath(path)
    root, ext = os.path.splitext(path)
    return f"{root}{suffix}{ext}"


def _interaction_path(path, interaction_index):
    return _append_suffix_before_extension(path, f"_J{int(interaction_index)}")


def _interaction_prompt_type(prompt_type, interaction_index):
    return f"{str(prompt_type)}_J{int(interaction_index)}"


# ================= TTA: Dataset / Loader Helpers =================
_TTA_TRAIN_DATASET_CANDIDATES = ("iSAID", "RISBench", "RRSIS-D")


def _normalize_dataset_name(name):
    if name is None:
        return None
    name = str(name)
    table = {
        "iSAID": "iSAID",
        "isaid": "iSAID",
        "RISBench": "RISBench",
        "risbench": "RISBench",
        "RRSIS-D": "RRSIS-D",
        "RRSIS_D": "RRSIS-D",
        "rrsis-d": "RRSIS-D",
        "rrsis_d": "RRSIS-D",
    }
    return table.get(name, name)


def _build_eval_dataset_specs_by_train_data(train_data, dataset_candidates=None):
    if dataset_candidates is None:
        dataset_candidates = _TTA_TRAIN_DATASET_CANDIDATES

    train_data = _normalize_dataset_name(train_data)
    if train_data not in dataset_candidates:
        raise ValueError(f"args.train_data must be one of {tuple(dataset_candidates)}, but got {train_data}")

    val_specs = []
    test_specs = []
    for dataset_name in dataset_candidates:
        val_tag = "val_id" if dataset_name == train_data else "val_ood"
        test_tag = "test_id" if dataset_name == train_data else "test_ood"
        val_specs.append((dataset_name, "val", val_tag))
        test_specs.append((dataset_name, "test", test_tag))
    return tuple(val_specs), tuple(test_specs)


def _clone_args_for_dataset(args, dataset_name):
    import copy

    dataset_args = copy.deepcopy(args)
    dataset_args.train_data = _normalize_dataset_name(dataset_name)
    return dataset_args


def get_dataset(split, transform, args, dataset_name=None):
    from data.dataset_cross_domain import Cross_Domain_Dataset

    target_dataset = _normalize_dataset_name(dataset_name or args.train_data)
    dataset_args = _clone_args_for_dataset(args, target_dataset)
    dataset = Cross_Domain_Dataset(
        args=dataset_args,
        data_name=target_dataset,
        split=str(split),
        image_transforms=transform,
        target_transforms=None,
    )
    return dataset, 2


def get_transform(args, is_train=True):
    import transforms as T

    transforms = [
        T.Resize(args.img_size, args.img_size),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
    return T.Compose(transforms)


def _build_sampler(dataset, shuffle, args):
    if getattr(args, "distributed", False):
        return torch.utils.data.distributed.DistributedSampler(
            dataset,
            num_replicas=get_world_size(),
            rank=get_rank(),
            shuffle=shuffle,
            drop_last=False,
        )
    return torch.utils.data.RandomSampler(dataset) if shuffle else torch.utils.data.SequentialSampler(dataset)


def _set_epoch_for_loader(loader, epoch):
    sampler = getattr(loader, "sampler", None)
    if sampler is not None and hasattr(sampler, "set_epoch"):
        sampler.set_epoch(epoch)


def _build_loader_dict_from_specs(args, dataset_specs, shuffle=False, worker_init_fn=None, generator=None):
    loader_dict = {}
    for dataset_name, split_name, domain_name in dataset_specs:
        dataset, _ = get_dataset(
            split=split_name,
            transform=get_transform(args, False),
            args=args,
            dataset_name=dataset_name,
        )
        sampler = _build_sampler(dataset, shuffle=shuffle, args=args)
        loader_dict[dataset_name] = torch.utils.data.DataLoader(
            dataset,
            batch_size=1,
            sampler=sampler,
            num_workers=args.workers,
            pin_memory=args.pin_mem,
            drop_last=False,
            worker_init_fn=worker_init_fn,
            generator=generator,
        )
        if is_main_process():
            print(f"Loaded {domain_name}: {dataset_name} / split={split_name}")
    return loader_dict


# ================= TTA: Model / Metric / Summary Helpers =================
_TTA_DEFAULT_SAM2_BB_FEAT_SIZES = ((256, 256), (128, 128), (64, 64))
_TTA_DEFAULT_EVAL_SEG_IOU_LIST = (0.5, 0.6, 0.7, 0.8, 0.9)


def _configure_prompt_encoder(model, freeze=True, raise_if_missing=False):
    matched_module_names = []

    for module_name, module in model.named_modules():
        module_name_lower = module_name.lower()
        class_name_lower = module.__class__.__name__.lower()
        is_prompt_encoder = (
            "promptencoder" in class_name_lower
            or "prompt_encoder" in module_name_lower
            or "promptencoder" in module_name_lower
        )
        if not is_prompt_encoder:
            continue

        module.eval()
        if freeze:
            for parameter in module.parameters():
                parameter.requires_grad = False

        failed_submodules = []
        for sub_name, sub_module in module.named_modules():
            if sub_module.training:
                failed_submodules.append(sub_name or "<self>")

        if failed_submodules:
            raise RuntimeError(
                f"Failed to set PromptEncoder to eval mode: {module_name}. "
                f"Still in training mode: {failed_submodules}"
            )

        matched_module_names.append(module_name or "<root>")

    if not matched_module_names:
        msg = "No PromptEncoder module found by name/class-name matching."
        if raise_if_missing:
            raise ValueError(msg)
        print(f"[Warning] {msg}")

    return matched_module_names


def _unwrap_sam2_model(model):
    return model.module if hasattr(model, "module") else model


def _sam2_extract_image_feats(model, images, feat_sizes=None):
    if feat_sizes is None:
        feat_sizes = _TTA_DEFAULT_SAM2_BB_FEAT_SIZES

    backbone_out = model.forward_image(images)
    _, vision_feats, _, _ = model._prepare_backbone_features(backbone_out)

    if getattr(model, "directly_add_no_mem_embed", False):
        vision_feats[-1] = vision_feats[-1] + model.no_mem_embed

    batch_size = images.shape[0]
    feats = [
        feat.permute(1, 2, 0).view(batch_size, -1, *feat_size)
        for feat, feat_size in zip(vision_feats[::-1], feat_sizes[::-1])
    ][::-1]

    # 读取 lora_ar / lora_cov
    lora_ar = backbone_out.get("lora_ar_shortcut", None)
    lora_cov = backbone_out.get("lora_cov_shortcut", None)

    if lora_ar is not None and lora_cov is not None:
        return (feats[-1], lora_ar, lora_cov), feats[:-1]
    else:
        return feats[-1], feats[:-1]


def _safe_int_identity(x):
    if torch.is_tensor(x):
        return int(x.detach().cpu().item())
    if isinstance(x, np.generic):
        return int(x.item())
    if isinstance(x, str):
        try:
            return int(x)
        except Exception:
            digits = "".join(ch for ch in x if ch.isdigit())
            return int(digits) if digits else 0
    return int(x)


def _safe_float_value(x):
    if torch.is_tensor(x):
        return float(x.detach().cpu().item())
    if isinstance(x, np.generic):
        return float(x.item())
    return float(x)


def _float4(x):
    return round(_safe_float_value(x), 4)


def _identity_at(identity, batch_index, batch_size):
    if isinstance(identity, (list, tuple)):
        return _safe_int_identity(identity[batch_index])
    if torch.is_tensor(identity) and identity.numel() == batch_size:
        return _safe_int_identity(identity[batch_index])
    return _safe_int_identity(identity)


def _axis_at(value, batch_index, batch_size):
    if isinstance(value, (list, tuple)):
        return _safe_float_value(value[batch_index])
    if torch.is_tensor(value) and value.numel() == batch_size:
        return _safe_float_value(value[batch_index])
    return _safe_float_value(value)


def _select_primary_pred_mask(pred_masks):
    if torch.is_tensor(pred_masks) and pred_masks.ndim >= 4 and pred_masks.shape[1] > 1:
        return pred_masks[:, 0:1]
    return pred_masks


def _select_first_mask_output(mask_output):
    if torch.is_tensor(mask_output) and mask_output.ndim >= 4 and mask_output.shape[1] > 1:
        return mask_output[:, 0:1]
    return mask_output


def _to_1d_numpy(x):
    if torch.is_tensor(x):
        return x.detach().cpu().float().view(-1).numpy()
    return np.asarray(x, dtype=np.float32).reshape(-1)


def _summarize_regression(pred_list, gt_list):
    if len(pred_list) == 0:
        return 0.0, 0.0, 0.0
    pred_np = np.concatenate(pred_list, axis=0)
    gt_np = np.concatenate(gt_list, axis=0)
    return (
        float(np.mean(pred_np)),
        float(np.mean(gt_np)),
        float(np.mean(np.abs(pred_np - gt_np))),
    )


def _compute_boundary_iou_dict(
    pred,
    target,
    threshold: float = 0.5,
    pred_is_logits: bool = False,
):
    return boundary_iou_multi_d(
        pred=pred,
        target=target,
        threshold=threshold,
        dilation_ratios=BIOU_RATIOS,
        pred_is_logits=pred_is_logits,
        reduction="none",
    )


def _biou_sample_values(biou_dict, batch_index):
    if biou_dict is None:
        return None
    return {
        key: _to_float_scalar(biou_dict[key][batch_index])
        for key in BIOU_KEYS
    }


def _metric_pack_has_biou(metric_pack):
    mean_biou = metric_pack.get("mean_BIoU", {})
    for key in BIOU_KEYS:
        if len(mean_biou.get(key, [])) > 0:
            return True
    return False


def _new_metric_pack(eval_seg_iou_list=None):
    if eval_seg_iou_list is None:
        eval_seg_iou_list = _TTA_DEFAULT_EVAL_SEG_IOU_LIST

    return {
        "cum_I": 0,
        "cum_U": 0,
        "seg_total": 0,
        "ar_total": 0,
        "ar_correct": 0,
        "cov_total": 0,
        "cov_correct": 0,
        "seg_correct": np.zeros(len(eval_seg_iou_list), dtype=np.int64),
        "mean_IoU": [],
        "mean_BIoU": {key: [] for key in BIOU_KEYS},
    }


def _new_reg_pack():
    return {
        "ar_pred_all": [],
        "ar_gt_all": [],
        "cov_pred_all": [],
        "cov_gt_all": [],
    }


def _new_prompt_metric_pack(eval_seg_iou_list=None):
    return {
        "point": _new_metric_pack(eval_seg_iou_list=eval_seg_iou_list),
        "box": _new_metric_pack(eval_seg_iou_list=eval_seg_iou_list),
    }


def _new_prompt_reg_pack():
    return {"point": _new_reg_pack(), "box": _new_reg_pack()}


def _update_metric_pack(metric_pack, iou_scalar, I_scalar, U_scalar, biou_value_dict=None, eval_seg_iou_list=None):
    if eval_seg_iou_list is None:
        eval_seg_iou_list = _TTA_DEFAULT_EVAL_SEG_IOU_LIST

    metric_pack["cum_I"] += int(I_scalar)
    metric_pack["cum_U"] += int(U_scalar)
    metric_pack["seg_total"] += 1
    metric_pack["mean_IoU"].append(float(iou_scalar))
    if "mean_BIoU" not in metric_pack:
        metric_pack["mean_BIoU"] = {key: [] for key in BIOU_KEYS}
    if biou_value_dict is not None:
        for key in BIOU_KEYS:
            if key in biou_value_dict:
                metric_pack["mean_BIoU"][key].append(float(biou_value_dict[key]))
    for idx, threshold in enumerate(eval_seg_iou_list):
        metric_pack["seg_correct"][idx] += int(iou_scalar >= threshold)


def _update_reg_pack(reg_pack, ar_pred_np, ar_gt_np, cov_pred_np, cov_gt_np):
    reg_pack["ar_pred_all"].append(ar_pred_np)
    reg_pack["ar_gt_all"].append(ar_gt_np)
    reg_pack["cov_pred_all"].append(cov_pred_np)
    reg_pack["cov_gt_all"].append(cov_gt_np)


def _build_regression_summary(reg_pack):
    ar_pred_mean, ar_gt_mean, ar_abs_mean = _summarize_regression(
        reg_pack["ar_pred_all"],
        reg_pack["ar_gt_all"],
    )
    cov_pred_mean, cov_gt_mean, cov_abs_mean = _summarize_regression(
        reg_pack["cov_pred_all"],
        reg_pack["cov_gt_all"],
    )
    return {
        "ar_pred": ar_pred_mean,
        "ar_gt": ar_gt_mean,
        "ar_abs": ar_abs_mean,
        "cov_pred": cov_pred_mean,
        "cov_gt": cov_gt_mean,
        "cov_abs": cov_abs_mean,
    }


def _build_metric_summary(metric_pack, reg_pack):
    return {
        **_metric_pack_to_summary(metric_pack),
        **_build_regression_summary(reg_pack),
    }


# ================= TTA: Prompt Forward / Loss / Checkpoint Helpers =================
def _prepare_box_prompt(box_prompt):
    box_prompt = box_prompt.float()
    if box_prompt.ndim == 3 and box_prompt.shape[1] == 1:
        box_prompt = box_prompt.squeeze(1)
    return box_prompt


def _sample_positive_points_for_train(pos_pts):
    fixed_k = 1
    if torch.is_tensor(pos_pts) and pos_pts.ndim == 3:
        fixed_k = max(1, min(5, int(pos_pts.shape[1])))

    try:
        out = random_sample_points(pos_pts, None, replace=False)
        if isinstance(out, (tuple, list)) and len(out) >= 1 and out[0] is not None:
            return out[0]
    except TypeError:
        pass
    except Exception:
        pass

    try:
        out = random_sample_points(pos_pts, k_pos=fixed_k, replace=False)
        if isinstance(out, (tuple, list)) and len(out) >= 1 and out[0] is not None:
            return out[0]
    except TypeError:
        pass
    except Exception:
        pass

    pos_sel, _, _, _ = random_sample_pos_points_only(
        pos_pts,
        k_min=fixed_k,
        k_max=fixed_k,
        replace=False,
    )
    return pos_sel


# def _compute_pre_loss(pre_cov_out, pre_ar_out, cov_gt, ar_gt):
#     loss_pre, pre_loss_info = compute_pre_cov_ar_loss(
#         pre_cov_out=pre_cov_out,
#         pre_ar_out=pre_ar_out,
#         cov_gt=cov_gt,
#         ar_gt=ar_gt,
#         head_weight=0.2,
#         base_weight=0.5,
#         guided_weight=0.5,
#     )
#     return loss_pre, {
#         "loss_pre_cov": pre_loss_info.get("pre_cov_loss", 0.0),
#         "loss_pre_ar": pre_loss_info.get("pre_ar_loss", 0.0),
#         **pre_loss_info,
#     }


def _nan_pre_output(batch_size, device):
    return {"final": torch.full((batch_size, 1), float("nan"), dtype=torch.float32, device=device)}


def _call_sam2_mask_decoder(
    model,
    image_embed,
    high_res_feats,
    sparse_embeddings,
    dense_embeddings,
    multimask_output=False,
    guessed_cov=None,
    guessed_ar=None,
    prompt_type=None,
    model_family=None,
    after_masks_token_64=None,
    after_masks_token_256=None,
):
    common_kwargs = dict(
        image_embeddings=image_embed,
        image_pe=model.sam_prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse_embeddings,
        dense_prompt_embeddings=dense_embeddings,
        multimask_output=multimask_output,
        repeat_image=False,
        high_res_features=high_res_feats,
    )
    p3_kwargs = dict(
        guessed_ar=guessed_ar,
        guessed_cov=guessed_cov,
        prompt_type=prompt_type,
    )
    if after_masks_token_64 is not None:
        p3_kwargs["after_masks_token_64"] = after_masks_token_64
    if after_masks_token_256 is not None:
        p3_kwargs["after_masks_token_256"] = after_masks_token_256

    if model_family in ("GCI", "GCI_focsam"):
        try:
            return model.sam_mask_decoder(**common_kwargs, **p3_kwargs)
        except TypeError:
            return model.sam_mask_decoder(
                **common_kwargs,
                guessed_ar=guessed_ar,
                guessed_cov=guessed_cov,
                prompt_type=prompt_type,
            )
    if model_family == "sam2":
        return model.sam_mask_decoder(**common_kwargs)
    try:
        return model.sam_mask_decoder(**common_kwargs, **p3_kwargs)
    except TypeError:
        try:
            return model.sam_mask_decoder(
                **common_kwargs,
                guessed_ar=guessed_ar,
                guessed_cov=guessed_cov,
                prompt_type=prompt_type,
            )
        except TypeError:
            return model.sam_mask_decoder(**common_kwargs)


def _unpack_sam2_decoder_output(decoder_output, batch_size, device, include_mask_tokens=False):
    if not isinstance(decoder_output, (list, tuple)):
        raise RuntimeError("sam_mask_decoder return value is not tuple/list")
    if len(decoder_output) < 18:
        raise RuntimeError(f"sam_mask_decoder returned {len(decoder_output)} values, expected 18")

    low_res_masks, masks_token_64, masks_token_256 = decoder_output[0]
    pre_cov_out, pre_ar_out = decoder_output[16], decoder_output[17]
    unpacked = (low_res_masks, pre_cov_out, pre_ar_out)
    if include_mask_tokens:
        return unpacked + (masks_token_64, masks_token_256)
    return unpacked

def _unpack_sam2_decoder_output_explain(decoder_output, batch_size, device, include_mask_tokens=False):
    if not isinstance(decoder_output, (list, tuple)):
        raise RuntimeError("sam_mask_decoder return value is not tuple/list")
    if len(decoder_output) < 18:
        raise RuntimeError(f"sam_mask_decoder returned {len(decoder_output)} values, expected 18")

    low_res_masks, masks_token_64, masks_token_256 = decoder_output[0]
    pre_cov_out, pre_ar_out = decoder_output[16], decoder_output[17]
    unpacked = (low_res_masks, pre_cov_out, pre_ar_out)
    if include_mask_tokens:
        return unpacked + (masks_token_64, masks_token_256)
    return unpacked

def _infer_tta_model_family(model, model_family=None):
    if model_family is not None:
        model_family = str(model_family).strip().lower()
        if model_family in ("gci", "gci_focsam"):
            return "GCI"
        if model_family in ("sam2", "sam2_like"):
            return model_family
        raise ValueError(f"GSIEP only supports GCI model_family, got {model_family!r}")

    model_unwrapped = _unwrap_model(model) if "_unwrap_model" in globals() else (model.module if hasattr(model, "module") else model)
    if hasattr(model_unwrapped, "sam_prompt_encoder") and hasattr(model_unwrapped, "sam_mask_decoder"):
        return "GCI"
    raise AttributeError("Unable to infer model family for interactive forward")


def _sam2_predict_masks_with_energy_grad(
    ddp_model,
    images,
    point_coords=None,
    point_labels=None,
    boxes=None,
    mask_inputs=None,
    multimask_output=False,
    guessed_cov=None,
    guessed_ar=None,
    prompt_type=None,
    feat_sizes=None,
    model_family=None,
    after_masks_token_64=None,
    after_masks_token_256=None,
):
    model = _unwrap_sam2_model(ddp_model)
    device = images.device
    batch_size, _, height, width = images.shape

    image_embed, high_res_feats = _sam2_extract_image_feats(model, images, feat_sizes=feat_sizes)

    concat_points = None
    if point_coords is not None:
        concat_points = (point_coords.to(device).float(), point_labels.to(device).int())

    if boxes is not None:
        boxes = boxes.to(device).float()
        box_coords = boxes.reshape(-1, 2, 2)
        box_labels = torch.tensor([[2, 3]], dtype=torch.int, device=device).repeat(batch_size, 1)
        if concat_points is not None:
            concat_points = (
                torch.cat([box_coords, concat_points[0]], dim=1),
                torch.cat([box_labels, concat_points[1]], dim=1),
            )
        else:
            concat_points = (box_coords, box_labels)

    sparse_embeddings, dense_embeddings = model.sam_prompt_encoder(
        points=concat_points,
        boxes=None,
        masks=mask_inputs.to(device) if mask_inputs is not None else None,
    )
    decoder_output = _call_sam2_mask_decoder(
        model=model,
        image_embed=image_embed,
        high_res_feats=high_res_feats,
        sparse_embeddings=sparse_embeddings,
        dense_embeddings=dense_embeddings,
        multimask_output=multimask_output,
        guessed_cov=guessed_cov,
        guessed_ar=guessed_ar,
        prompt_type=prompt_type,
        model_family=model_family,
        after_masks_token_64=after_masks_token_64,
        after_masks_token_256=after_masks_token_256,
    )

    iou_pred = decoder_output[3] if len(decoder_output) > 3 else None

    (
        low_res_masks,
        pre_cov_out, pre_ar_out,
        masks_token_64, masks_token_256,
    ) = _unpack_sam2_decoder_output_explain(
        decoder_output,
        batch_size=batch_size,
        device=device,
        include_mask_tokens=True,
    )

    energy_pack = {
        "image_embed": image_embed,
        "input_shape": (int(height), int(width)),
        "original_shape": (int(height), int(width)),
        "iou_predictions": iou_pred,
        "pre_cov_out": pre_cov_out,
        "pre_ar_out": pre_ar_out,
        "masks_token_64": masks_token_64,
        "masks_token_256": masks_token_256,
    }

    low_res_masks = torch.clamp(low_res_masks, -32.0, 32.0)
    up_masks = F.interpolate(low_res_masks, size=(height, width), mode="bilinear", align_corners=False)
    binary_masks = up_masks > 0.0

    return low_res_masks, binary_masks, energy_pack, pre_cov_out, pre_ar_out


def _forward_with_prompt(
    model,
    image,
    target,
    pos_pts=None,
    box_prompt=None,
    use_point=True,
    multimask_output=False,
    training_mode=False,
    feat_sizes=None,
):
    prompt_type = "point_prompt" if use_point else "box_prompt"
    mode = "point" if use_point else "box"
    erased_flag = False

    if use_point:
        pos_pts = pos_pts.float()
        if pos_pts.ndim == 2:
            pos_pts = pos_pts.unsqueeze(0)
        if training_mode:
            pos_pts = _sample_positive_points_for_train(pos_pts)
            target, pos_pts, _, erased_flag = maybe_erase_prompt_and_target(
                prompt_type=prompt_type,
                target=target,
                prompt1=pos_pts,
                p=0.1,
            )
        point_labels = torch.ones((pos_pts.shape[0], pos_pts.shape[1]), dtype=torch.int64, device=image.device)
        low_res_masks, pred_masks, energy_pack, pre_cov_out, pre_ar_out = _sam2_predict_masks_with_energy_grad(
            model,
            image,
            point_coords=pos_pts,
            point_labels=point_labels,
            boxes=None,
            mask_inputs=None,
            multimask_output=multimask_output,
            guessed_cov=None,
            guessed_ar=None,
            prompt_type=prompt_type,
            feat_sizes=feat_sizes,
        )
        vis_point, vis_box = pos_pts, None
    else:
        box_prompt = _prepare_box_prompt(box_prompt)
        if training_mode:
            target, box_prompt, _, erased_flag = maybe_erase_prompt_and_target(
                prompt_type=prompt_type,
                target=target,
                prompt1=box_prompt,
                p=0.1,
            )
            if erased_flag:
                box_prompt = None
            else:
                box_prompt = jitter_box_xyxy(box_prompt, image, max_jitter=10)
        low_res_masks, pred_masks, energy_pack, pre_cov_out, pre_ar_out = _sam2_predict_masks_with_energy_grad(
            model,
            image,
            point_coords=None,
            point_labels=None,
            boxes=box_prompt,
            mask_inputs=None,
            multimask_output=multimask_output,
            guessed_cov=None,
            guessed_ar=None,
            prompt_type=prompt_type,
            feat_sizes=feat_sizes,
        )
        vis_point, vis_box = None, box_prompt

    return {
        "mode": mode,
        "prompt_type": prompt_type,
        "target": target,
        "low_res_masks": low_res_masks,
        "pred_masks": pred_masks,
        "energy_pack": energy_pack,
        "pre_cov_out": pre_cov_out,
        "pre_ar_out": pre_ar_out,
        "erased_flag": erased_flag,
        "vis_point": vis_point,
        "vis_box": vis_box,
    }


# ================= TTA: Interactive Prompt Helpers =================
# Normalize prompt tensors so iterative interactions can reuse the same code path.
def _match_interactive_batch(tensor, batch_size):
    if tensor is None:
        return None
    if tensor.shape[0] == batch_size:
        return tensor
    if tensor.shape[0] == 1 and batch_size > 1:
        expand_shape = [batch_size] + [-1] * (tensor.ndim - 1)
        return tensor.expand(*expand_shape)
    raise ValueError(f"Batch size mismatch: expected {batch_size}, got {tensor.shape[0]}")


def _ensure_batched_point_coords(point_coords):
    if point_coords is None:
        return None
    point_coords = point_coords.float()
    if point_coords.ndim == 2:
        point_coords = point_coords.unsqueeze(0)
    return point_coords


def _prepare_interactive_point_state(point_coords, point_labels, device, batch_size=None):
    point_coords = _ensure_batched_point_coords(point_coords)
    if point_coords is None:
        return None, None

    if batch_size is not None:
        point_coords = _match_interactive_batch(point_coords, batch_size)

    point_coords = point_coords.to(device=device, dtype=torch.float32)

    if point_labels is None:
        point_labels = torch.ones((point_coords.shape[0], point_coords.shape[1]), dtype=torch.int64, device=device)
    else:
        if point_labels.ndim == 1:
            point_labels = point_labels.unsqueeze(0)
        if batch_size is not None:
            point_labels = _match_interactive_batch(point_labels, point_coords.shape[0])
        point_labels = point_labels.to(device=device, dtype=torch.int64)

    return point_coords, point_labels


def _clone_optional_tensor(tensor):
    if tensor is None:
        return None
    return tensor.detach().clone()


def _first_batch_item(tensor):
    if tensor is None:
        return None
    return tensor[:1]


def _split_points_by_labels(point_coords, point_labels):
    point_coords = _ensure_batched_point_coords(point_coords)
    if point_coords is None or point_labels is None:
        return None, None

    if point_labels.ndim == 1:
        point_labels = point_labels.unsqueeze(0)

    batch_size = point_coords.shape[0]
    point_labels = _match_interactive_batch(point_labels, batch_size).to(device=point_coords.device, dtype=torch.int64)

    positive_points = []
    negative_points = []
    for batch_index in range(batch_size):
        coords_b = point_coords[batch_index]
        labels_b = point_labels[batch_index]
        positive_points.append(coords_b[labels_b == 1])
        negative_points.append(coords_b[labels_b == 0])

    max_pos = max((points.shape[0] for points in positive_points), default=0)
    max_neg = max((points.shape[0] for points in negative_points), default=0)

    if max_pos <= 0:
        positive_tensor = None
    else:
        positive_tensor = point_coords.new_empty((batch_size, max_pos, 2))
        for batch_index, points in enumerate(positive_points):
            if points.shape[0] == 0:
                positive_tensor[batch_index] = 0.0
            else:
                positive_tensor[batch_index, : points.shape[0]] = points
                if points.shape[0] < max_pos:
                    positive_tensor[batch_index, points.shape[0]:] = points[-1]

    if max_neg <= 0:
        negative_tensor = None
    else:
        negative_tensor = point_coords.new_empty((batch_size, max_neg, 2))
        for batch_index, points in enumerate(negative_points):
            if points.shape[0] == 0:
                negative_tensor[batch_index] = 0.0
            else:
                negative_tensor[batch_index, : points.shape[0]] = points
                if points.shape[0] < max_neg:
                    negative_tensor[batch_index, points.shape[0]:] = points[-1]

    return positive_tensor, negative_tensor


def _select_primary_low_res_mask(low_res_masks):
    if torch.is_tensor(low_res_masks) and low_res_masks.ndim == 4 and low_res_masks.shape[1] > 1:
        return low_res_masks[:, :1]
    return low_res_masks


def _mask_prompt_to_vis(mask_prompt, height, width):
    if mask_prompt is None:
        return None
    if mask_prompt.shape[-2:] == (height, width):
        return mask_prompt
    return F.interpolate(mask_prompt, size=(height, width), mode="bilinear", align_corners=False)


def _sample_random_points_from_binary_masks(mask_tensor, fallback_points=None, fallback_boxes=None):
    if mask_tensor.ndim == 4:
        mask_tensor = mask_tensor[:, 0]
    elif mask_tensor.ndim == 2:
        mask_tensor = mask_tensor.unsqueeze(0)

    mask_bool = mask_tensor.to(torch.bool)
    device = mask_bool.device
    batch_size, height, width = mask_bool.shape

    fallback_points = _ensure_batched_point_coords(fallback_points)
    if fallback_points is not None:
        fallback_points = _match_interactive_batch(fallback_points, batch_size).to(device=device, dtype=torch.float32)

    if fallback_boxes is not None:
        fallback_boxes = _prepare_box_prompt(fallback_boxes)
        fallback_boxes = _match_interactive_batch(fallback_boxes, batch_size).to(device=device, dtype=torch.float32)

    sampled_points = []
    for batch_index in range(batch_size):
        coords = torch.nonzero(mask_bool[batch_index], as_tuple=False)
        if coords.shape[0] > 0:
            coord_index = torch.randint(coords.shape[0], (1,), device=device)[0]
            yx = coords[coord_index]
            sampled_points.append(yx[[1, 0]].to(dtype=torch.float32).unsqueeze(0))
            continue

        if fallback_points is not None and fallback_points.shape[1] > 0:
            sampled_points.append(fallback_points[batch_index, 0].unsqueeze(0))
            continue

        if fallback_boxes is not None:
            box_b = fallback_boxes[batch_index].reshape(-1, 4)[0]
            cx = torch.clamp((box_b[0] + box_b[2]) * 0.5, 0.0, float(max(width - 1, 0)))
            cy = torch.clamp((box_b[1] + box_b[3]) * 0.5, 0.0, float(max(height - 1, 0)))
            sampled_points.append(torch.stack([cx, cy]).reshape(1, 2))
            continue

        center_x = float(max(width - 1, 0)) * 0.5
        center_y = float(max(height - 1, 0)) * 0.5
        sampled_points.append(torch.tensor([[center_x, center_y]], dtype=torch.float32, device=device))

    return torch.stack(sampled_points, dim=0)


def _append_interactive_points(point_coords, point_labels, new_points, new_labels):
    new_points = _ensure_batched_point_coords(new_points)
    if new_points is None:
        return point_coords, point_labels

    if new_labels.ndim == 1:
        new_labels = new_labels.unsqueeze(0)

    new_points = new_points.to(dtype=torch.float32)
    new_labels = new_labels.to(device=new_points.device, dtype=torch.int64)

    if point_coords is None:
        return new_points, new_labels

    point_coords = _ensure_batched_point_coords(point_coords).to(device=new_points.device, dtype=torch.float32)
    point_labels = point_labels.to(device=new_points.device, dtype=torch.int64)

    point_coords = _match_interactive_batch(point_coords, new_points.shape[0])
    point_labels = _match_interactive_batch(point_labels, new_labels.shape[0])

    return (
        torch.cat([point_coords, new_points], dim=1),
        torch.cat([point_labels, new_labels], dim=1),
    )


# Build the next interactive point from the current prediction/target confusion.
def _build_interactive_feedback_points(target, pred_masks, current_points=None, box_prompt=None):
    pred_primary = _select_primary_pred_mask(pred_masks)
    if pred_primary.ndim == 4:
        pred_primary = pred_primary[:, 0]
    elif pred_primary.ndim == 2:
        pred_primary = pred_primary.unsqueeze(0)

    if target.ndim == 4:
        target_bool = target[:, 0].to(dtype=torch.bool, device=pred_primary.device)
    elif target.ndim == 3:
        target_bool = target.to(dtype=torch.bool, device=pred_primary.device)
    else:
        target_bool = target.unsqueeze(0).to(dtype=torch.bool, device=pred_primary.device)

    pred_bool = pred_primary.to(dtype=torch.bool, device=target_bool.device)
    batch_size = target_bool.shape[0]

    current_points = _ensure_batched_point_coords(current_points)
    if current_points is not None:
        current_points = _match_interactive_batch(current_points, batch_size).to(
            device=target_bool.device,
            dtype=torch.float32,
        )

    if box_prompt is not None:
        box_prompt = _prepare_box_prompt(box_prompt)
        box_prompt = _match_interactive_batch(box_prompt, batch_size).to(device=target_bool.device, dtype=torch.float32)

    feedback_points = []
    feedback_labels = []
    for batch_index in range(batch_size):
        fp_mask = pred_bool[batch_index] & (~target_bool[batch_index])
        fn_mask = (~pred_bool[batch_index]) & target_bool[batch_index]
        fp_count = int(fp_mask.sum().item())
        fn_count = int(fn_mask.sum().item())

        fallback_points_b = current_points[batch_index: batch_index + 1] if current_points is not None else None
        fallback_box_b = box_prompt[batch_index: batch_index + 1] if box_prompt is not None else None

        if fp_count > fn_count and fp_count > 0:
            point_b = _sample_random_points_from_binary_masks(
                fp_mask.unsqueeze(0),
                fallback_points=fallback_points_b,
                fallback_boxes=fallback_box_b,
            )
            label_b = torch.zeros((1, 1), dtype=torch.int64, device=target_bool.device)
        elif fn_count > 0:
            point_b = _sample_random_points_from_binary_masks(
                fn_mask.unsqueeze(0),
                fallback_points=fallback_points_b,
                fallback_boxes=fallback_box_b,
            )
            label_b = torch.ones((1, 1), dtype=torch.int64, device=target_bool.device)
        elif fp_count > 0:
            point_b = _sample_random_points_from_binary_masks(
                fp_mask.unsqueeze(0),
                fallback_points=fallback_points_b,
                fallback_boxes=fallback_box_b,
            )
            label_b = torch.zeros((1, 1), dtype=torch.int64, device=target_bool.device)
        else:
            point_b = _sample_random_points_from_binary_masks(
                target_bool[batch_index: batch_index + 1],
                fallback_points=fallback_points_b,
                fallback_boxes=fallback_box_b,
            )
            label_b = torch.ones((1, 1), dtype=torch.int64, device=target_bool.device)

        feedback_points.append(point_b[0])
        feedback_labels.append(label_b[0])

    return torch.stack(feedback_points, dim=0), torch.stack(feedback_labels, dim=0)


def _build_tta_feedback_points(pred_masks, current_points=None, box_prompt=None):
    """Build the next prompt for TTA without using ground-truth targets.

    This helper is intentionally separate from `_build_interactive_feedback_points`
    so the TTA update path does not depend on GT labels.
    """
    pred_primary = _select_primary_pred_mask(pred_masks)
    if pred_primary.ndim == 4:
        pred_primary = pred_primary[:, 0]
    elif pred_primary.ndim == 2:
        pred_primary = pred_primary.unsqueeze(0)

    pred_bool = pred_primary.to(dtype=torch.bool)
    batch_size = pred_bool.shape[0]
    device = pred_bool.device

    current_points = _ensure_batched_point_coords(current_points)
    if current_points is not None:
        current_points = _match_interactive_batch(current_points, batch_size).to(device=device, dtype=torch.float32)

    if box_prompt is not None:
        box_prompt = _prepare_box_prompt(box_prompt)
        box_prompt = _match_interactive_batch(box_prompt, batch_size).to(device=device, dtype=torch.float32)

    feedback_points = []
    feedback_labels = []
    for batch_index in range(batch_size):
        fallback_points_b = current_points[batch_index: batch_index + 1] if current_points is not None else None
        fallback_box_b = box_prompt[batch_index: batch_index + 1] if box_prompt is not None else None
        point_b = _sample_random_points_from_binary_masks(
            pred_bool[batch_index: batch_index + 1],
            fallback_points=fallback_points_b,
            fallback_boxes=fallback_box_b,
        )
        label_b = torch.ones((1, 1), dtype=torch.int64, device=device)
        feedback_points.append(point_b[0])
        feedback_labels.append(label_b[0])

    return torch.stack(feedback_points, dim=0), torch.stack(feedback_labels, dim=0)


def _build_tta_initial_points(pos_pts, box_prompt, device, batch_size, height, width):
    point_coords = _ensure_batched_point_coords(pos_pts)
    if point_coords is not None:
        point_coords = _match_interactive_batch(point_coords, batch_size).to(device=device, dtype=torch.float32)
        return point_coords

    if box_prompt is not None:
        boxes = _prepare_box_prompt(box_prompt)
        boxes = _match_interactive_batch(boxes, batch_size).to(device=device, dtype=torch.float32)
        centers = []
        for batch_index in range(batch_size):
            box_b = boxes[batch_index].reshape(-1, 4)[0]
            cx = torch.clamp((box_b[0] + box_b[2]) * 0.5, 0.0, float(max(width - 1, 0)))
            cy = torch.clamp((box_b[1] + box_b[3]) * 0.5, 0.0, float(max(height - 1, 0)))
            centers.append(torch.stack([cx, cy]).reshape(1, 2))
        return torch.stack(centers, dim=0)

    center_x = float(max(width - 1, 0)) * 0.5
    center_y = float(max(height - 1, 0)) * 0.5
    default_point = torch.tensor([[center_x, center_y]], dtype=torch.float32, device=device)
    return default_point.unsqueeze(0).repeat(batch_size, 1, 1)


# Reuse cached image embeddings/high-res feats and only rerun prompt encoder + mask decoder.
def _interactive_sam2_predict_masks_with_energy_grad(
    model,
    image_embed,
    high_res_feats,
    device,
    batch_size,
    height,
    width,
    point_coords=None,
    point_labels=None,
    boxes=None,
    mask_inputs=None,
    multimask_output=False,
    guessed_cov=None,
    guessed_ar=None,
    prompt_type=None,
    model_family=None,
    after_masks_token_64=None,
    after_masks_token_256=None,
):
    concat_points = None
    if point_coords is not None:
        concat_points = (point_coords.to(device).float(), point_labels.to(device).int())

    if boxes is not None:
        boxes = boxes.to(device).float()
        box_coords = boxes.reshape(-1, 2, 2)
        box_labels = torch.tensor([[2, 3]], dtype=torch.int, device=device).repeat(batch_size, 1)
        if concat_points is not None:
            concat_points = (
                torch.cat([box_coords, concat_points[0]], dim=1),
                torch.cat([box_labels, concat_points[1]], dim=1),
            )
        else:
            concat_points = (box_coords, box_labels)

    sparse_embeddings, dense_embeddings = model.sam_prompt_encoder(
        points=concat_points,
        boxes=None,
        masks=mask_inputs.to(device) if mask_inputs is not None else None,
    )
    decoder_output = _call_sam2_mask_decoder(
        model=model,
        image_embed=image_embed,
        high_res_feats=high_res_feats,
        sparse_embeddings=sparse_embeddings,
        dense_embeddings=dense_embeddings,
        multimask_output=multimask_output,
        guessed_cov=guessed_cov,
        guessed_ar=guessed_ar,
        prompt_type=prompt_type,
        model_family=model_family,
        after_masks_token_64=after_masks_token_64,
        after_masks_token_256=after_masks_token_256,
    )

    iou_pred = decoder_output[3] if len(decoder_output) > 3 else None

    (
        low_res_masks,
        pre_cov_out, pre_ar_out,
        masks_token_64, masks_token_256,
    ) = _unpack_sam2_decoder_output_explain(
        decoder_output,
        batch_size=batch_size,
        device=device,
        include_mask_tokens=True,
    )

    energy_pack = {
        "image_embed": image_embed,
        "iou_predictions": iou_pred,
        "pre_cov_out": pre_cov_out,
        "pre_ar_out": pre_ar_out,
        "masks_token_64": masks_token_64,
        "masks_token_256": masks_token_256,
    }

    low_res_masks = torch.clamp(low_res_masks, -32.0, 32.0)
    up_masks = F.interpolate(low_res_masks, size=(height, width), mode="bilinear", align_corners=False)
    binary_masks = up_masks > 0.0

    return low_res_masks, binary_masks, energy_pack, pre_cov_out, pre_ar_out


# Run a fixed-length interactive prompt refinement loop and keep every step output.
def _interactive_forward_with_prompt(
    model,
    image,
    target,
    pos_pts=None,
    box_prompt=None,
    use_point=True,
    multimask_output=False,
    training_mode=False,
    feat_sizes=None,
    num_interactions=5,
    model_family=None,
    use_after_masks_tokens=False,
    guessed_cov=None,
    guessed_ar=None,
):
    prompt_type = "point_prompt" if use_point else "box_prompt"
    mode = "point" if use_point else "box"
    erased_flag = False

    family = _infer_tta_model_family(model, model_family=model_family)
    model_unwrapped = _unwrap_model(model) if "_unwrap_model" in globals() else (model.module if hasattr(model, "module") else model)
    device = image.device
    batch_size, _, height, width = image.shape
    image_embed = None
    high_res_feats = None
    if family in ("sam2", "GCI", "GCI_focsam", "sam2_like"):
        image_embed, high_res_feats = _sam2_extract_image_feats(model_unwrapped, image, feat_sizes=feat_sizes)

    current_box = None
    current_points = None
    current_labels = None
    current_mask_input = None
    current_masks_token_64 = None
    current_masks_token_256 = None

    if use_point:
        initial_points = _sample_random_points_from_binary_masks(
            target,
            fallback_points=pos_pts,
            fallback_boxes=box_prompt,
        )
        if training_mode:
            target, initial_points, _, erased_flag = maybe_erase_prompt_and_target(
                prompt_type=prompt_type,
                target=target,
                prompt1=initial_points,
                p=0.1,
            )
        current_points, current_labels = _prepare_interactive_point_state(
            initial_points,
            None,
            device=device,
            batch_size=batch_size,
        )
    else:
        current_box = _prepare_box_prompt(box_prompt)
        current_box = _match_interactive_batch(current_box, batch_size)
        if training_mode:
            target, current_box, _, erased_flag = maybe_erase_prompt_and_target(
                prompt_type=prompt_type,
                target=target,
                prompt1=current_box,
                p=0.1,
            )
            if erased_flag:
                current_box = None
            else:
                current_box = jitter_box_xyxy(current_box, image, max_jitter=10)

    low_res_masks_list = []
    pred_masks_list = []
    energy_pack_list = []
    pre_cov_out_list = []
    pre_ar_out_list = []
    masks_token_64_list = []
    masks_token_256_list = []
    vis_positive_point_history = []
    vis_negative_point_history = []
    vis_box_history = []
    vis_mask_prompt_history = []

    total_interactions = max(int(num_interactions), 1)
    for interaction_index in range(total_interactions):
        vis_positive_points, vis_negative_points = _split_points_by_labels(
            _first_batch_item(current_points),
            _first_batch_item(current_labels),
        )
        vis_positive_point_history.append(_clone_optional_tensor(vis_positive_points))
        vis_negative_point_history.append(_clone_optional_tensor(vis_negative_points))
        vis_box_history.append(_clone_optional_tensor(_first_batch_item(current_box)))
        vis_mask_prompt_history.append(
            _clone_optional_tensor(
                _mask_prompt_to_vis(_first_batch_item(current_mask_input), height, width)
            )
        )

        low_res_masks, pred_masks, energy_pack, pre_cov_out, pre_ar_out = _interactive_sam2_predict_masks_with_energy_grad(
            model=model_unwrapped,
            image_embed=image_embed,
            high_res_feats=high_res_feats,
            device=device,
            batch_size=batch_size,
            height=height,
            width=width,
            point_coords=current_points,
            point_labels=current_labels,
            boxes=current_box,
            mask_inputs=current_mask_input,
            multimask_output=multimask_output,
            guessed_cov=guessed_cov,
            guessed_ar=guessed_ar,
            prompt_type=prompt_type,
            model_family=family,
            after_masks_token_64=current_masks_token_64 if use_after_masks_tokens else None,
            after_masks_token_256=None,
        )

        low_res_masks_list.append(low_res_masks)
        pred_masks_list.append(pred_masks)
        energy_pack_list.append(energy_pack)
        pre_cov_out_list.append(pre_cov_out)
        pre_ar_out_list.append(pre_ar_out)
        masks_token_64 = energy_pack.get("masks_token_64", None) if isinstance(energy_pack, dict) else None
        masks_token_256 = energy_pack.get("masks_token_256", None) if isinstance(energy_pack, dict) else None
        masks_token_64_list.append(masks_token_64)
        masks_token_256_list.append(masks_token_256)

        if interaction_index == total_interactions - 1:
            continue

        if use_after_masks_tokens:
            current_masks_token_64 = masks_token_64

        current_mask_input = _select_first_mask_output(low_res_masks)
        feedback_pred_masks = _select_first_mask_output(pred_masks)
        new_points, new_labels = _build_interactive_feedback_points(
            target=target,
            pred_masks=feedback_pred_masks,
            current_points=current_points,
            box_prompt=current_box,
        )
        current_points, current_labels = _append_interactive_points(
            current_points,
            current_labels,
            new_points,
            new_labels,
        )

    final_positive_points, final_negative_points = _split_points_by_labels(
        _first_batch_item(current_points),
        _first_batch_item(current_labels),
    )
    iou_predictions_list = [
        energy_pack.get("iou_predictions", None)
        if isinstance(energy_pack, dict) else None
        for energy_pack in energy_pack_list
    ]

    ais_fg_pred = None
    ais_center_dist_pred = None
    ais_boundary_dist_pred = None
    forward_ais = getattr(model_unwrapped, "forward_ais", None)
    if callable(forward_ais) and len(energy_pack_list) > 0:
        final_energy_pack = energy_pack_list[-1]
        ais_outputs = forward_ais(
            final_energy_pack["image_embed"],
            output_size=(height, width),
            input_shape=final_energy_pack.get("input_shape", (height, width)),
            original_shape=final_energy_pack.get("original_shape", (height, width)),
        )
        ais_fg_pred = ais_outputs.get("ais_fg_pred")
        ais_center_dist_pred = ais_outputs.get("ais_center_dist_pred")
        ais_boundary_dist_pred = ais_outputs.get("ais_boundary_dist_pred")

    return {
        "mode": mode,
        "prompt_type": prompt_type,
        "target": target,
        "low_res_masks": low_res_masks_list,
        "pred_masks": pred_masks_list,
        "iou_predictions": iou_predictions_list,
        "energy_pack": energy_pack_list,
        "pre_cov_out": pre_cov_out_list,
        "pre_ar_out": pre_ar_out_list,
        "masks_token_64": masks_token_64_list,
        "masks_token_256": masks_token_256_list,
        "ais_fg_pred": ais_fg_pred,
        "ais_center_dist_pred": ais_center_dist_pred,
        "ais_boundary_dist_pred": ais_boundary_dist_pred,
        "erased_flag": erased_flag,
        "vis_point": final_positive_points,
        "vis_negative_point": final_negative_points,
        "vis_box": _first_batch_item(current_box),
        "vis_mask_prompt": _mask_prompt_to_vis(_first_batch_item(current_mask_input), height, width),
        "final_point_coords": _clone_optional_tensor(current_points),
        "final_point_labels": _clone_optional_tensor(current_labels),
        "final_box_prompt": _clone_optional_tensor(current_box),
        "final_mask_input": _clone_optional_tensor(current_mask_input),
        "vis_positive_point_history": vis_positive_point_history,
        "vis_negative_point_history": vis_negative_point_history,
        "vis_box_history": vis_box_history,
        "vis_mask_prompt_history": vis_mask_prompt_history,
    }


def _interactive_forward_with_prompt_tta(
    model,
    image,
    pos_pts=None,
    box_prompt=None,
    use_point=True,
    multimask_output=False,
    feat_sizes=None,
    num_interactions=5,
    model_family=None,
    use_after_masks_tokens=False,
    guessed_cov=None,
    guessed_ar=None,
):
    prompt_type = "point_prompt" if use_point else "box_prompt"
    mode = "point" if use_point else "box"

    family = _infer_tta_model_family(model, model_family=model_family)
    model_unwrapped = _unwrap_model(model) if "_unwrap_model" in globals() else (model.module if hasattr(model, "module") else model)
    device = image.device
    batch_size, _, height, width = image.shape
    image_embed = None
    high_res_feats = None
    if family in ("sam2", "GCI", "GCI_focsam", "sam2_like"):
        image_embed, high_res_feats = _sam2_extract_image_feats(model_unwrapped, image, feat_sizes=feat_sizes)

    current_box = None
    current_points = None
    current_labels = None
    current_mask_input = None
    current_masks_token_64 = None
    current_masks_token_256 = None

    if use_point:
        initial_points = _build_tta_initial_points(
            pos_pts=pos_pts,
            box_prompt=box_prompt,
            device=device,
            batch_size=batch_size,
            height=height,
            width=width,
        )
        current_points, current_labels = _prepare_interactive_point_state(
            initial_points,
            None,
            device=device,
            batch_size=batch_size,
        )
    else:
        if box_prompt is not None:
            current_box = _prepare_box_prompt(box_prompt)
            current_box = _match_interactive_batch(current_box, batch_size).to(device=device, dtype=torch.float32)
        else:
            current_box = None

    low_res_masks_list = []
    pred_masks_list = []
    energy_pack_list = []
    pre_cov_out_list = []
    pre_ar_out_list = []
    masks_token_64_list = []
    masks_token_256_list = []
    vis_positive_point_history = []
    vis_negative_point_history = []
    vis_box_history = []
    vis_mask_prompt_history = []

    total_interactions = max(int(num_interactions), 1)
    for interaction_index in range(total_interactions):
        vis_positive_points, vis_negative_points = _split_points_by_labels(
            _first_batch_item(current_points),
            _first_batch_item(current_labels),
        )
        vis_positive_point_history.append(_clone_optional_tensor(vis_positive_points))
        vis_negative_point_history.append(_clone_optional_tensor(vis_negative_points))
        vis_box_history.append(_clone_optional_tensor(_first_batch_item(current_box)))
        vis_mask_prompt_history.append(
            _clone_optional_tensor(
                _mask_prompt_to_vis(_first_batch_item(current_mask_input), height, width)
            )
        )

        low_res_masks, pred_masks, energy_pack, pre_cov_out, pre_ar_out = _interactive_sam2_predict_masks_with_energy_grad(
            model=model_unwrapped,
            image_embed=image_embed,
            high_res_feats=high_res_feats,
            device=device,
            batch_size=batch_size,
            height=height,
            width=width,
            point_coords=current_points,
            point_labels=current_labels,
            boxes=current_box,
            mask_inputs=current_mask_input,
            multimask_output=multimask_output,
            guessed_cov=guessed_cov,
            guessed_ar=guessed_ar,
            prompt_type=prompt_type,
            model_family=family,
            after_masks_token_64=current_masks_token_64 if use_after_masks_tokens else None,
            after_masks_token_256=None,
        )

        low_res_masks_list.append(low_res_masks)
        pred_masks_list.append(pred_masks)
        energy_pack_list.append(energy_pack)
        pre_cov_out_list.append(pre_cov_out)
        pre_ar_out_list.append(pre_ar_out)
        masks_token_64 = energy_pack.get("masks_token_64", None) if isinstance(energy_pack, dict) else None
        masks_token_256 = energy_pack.get("masks_token_256", None) if isinstance(energy_pack, dict) else None
        masks_token_64_list.append(masks_token_64)
        masks_token_256_list.append(masks_token_256)

        if interaction_index == total_interactions - 1:
            continue

        if use_after_masks_tokens:
            current_masks_token_64 = masks_token_64

        current_mask_input = _select_first_mask_output(low_res_masks)
        feedback_pred_masks = _select_first_mask_output(pred_masks)
        new_points, new_labels = _build_tta_feedback_points(
            pred_masks=feedback_pred_masks,
            current_points=current_points,
            box_prompt=current_box,
        )
        current_points, current_labels = _append_interactive_points(
            current_points,
            current_labels,
            new_points,
            new_labels,
        )

    final_positive_points, final_negative_points = _split_points_by_labels(
        _first_batch_item(current_points),
        _first_batch_item(current_labels),
    )
    iou_predictions_list = [
        energy_pack.get("iou_predictions", None)
        if isinstance(energy_pack, dict) else None
        for energy_pack in energy_pack_list
    ]

    ais_fg_pred = None
    ais_center_dist_pred = None
    ais_boundary_dist_pred = None
    forward_ais = getattr(model_unwrapped, "forward_ais", None)
    if callable(forward_ais) and len(energy_pack_list) > 0:
        final_energy_pack = energy_pack_list[-1]
        ais_outputs = forward_ais(
            final_energy_pack["image_embed"],
            output_size=(height, width),
            input_shape=final_energy_pack.get("input_shape", (height, width)),
            original_shape=final_energy_pack.get("original_shape", (height, width)),
        )
        ais_fg_pred = ais_outputs.get("ais_fg_pred")
        ais_center_dist_pred = ais_outputs.get("ais_center_dist_pred")
        ais_boundary_dist_pred = ais_outputs.get("ais_boundary_dist_pred")

    return {
        "mode": mode,
        "prompt_type": prompt_type,
        "target": None,
        "low_res_masks": low_res_masks_list,
        "pred_masks": pred_masks_list,
        "iou_predictions": iou_predictions_list,
        "energy_pack": energy_pack_list,
        "pre_cov_out": pre_cov_out_list,
        "pre_ar_out": pre_ar_out_list,
        "masks_token_64": masks_token_64_list,
        "masks_token_256": masks_token_256_list,
        "ais_fg_pred": ais_fg_pred,
        "ais_center_dist_pred": ais_center_dist_pred,
        "ais_boundary_dist_pred": ais_boundary_dist_pred,
        "erased_flag": False,
        "vis_point": final_positive_points,
        "vis_negative_point": final_negative_points,
        "vis_box": _first_batch_item(current_box),
        "vis_mask_prompt": _mask_prompt_to_vis(_first_batch_item(current_mask_input), height, width),
        "final_point_coords": _clone_optional_tensor(current_points),
        "final_point_labels": _clone_optional_tensor(current_labels),
        "final_box_prompt": _clone_optional_tensor(current_box),
        "final_mask_input": _clone_optional_tensor(current_mask_input),
        "vis_positive_point_history": vis_positive_point_history,
        "vis_negative_point_history": vis_negative_point_history,
        "vis_box_history": vis_box_history,
        "vis_mask_prompt_history": vis_mask_prompt_history,
    }


class SimilarityLoss(torch.nn.Module):
    def __init__(self, eps=1e-6, interpolate_mode="bilinear"):
        super().__init__()
        self.eps = eps
        self.interpolate_mode = interpolate_mode

    def forward(self, feat, gt):
        if gt.ndim == 3:
            gt = gt.unsqueeze(1)
        gt = gt.float()

        batch_size, _, feat_h, feat_w = feat.shape
        if self.interpolate_mode in ["bilinear", "bicubic", "trilinear"]:
            gt_resized = F.interpolate(gt, size=(feat_h, feat_w), mode=self.interpolate_mode, align_corners=False)
        else:
            gt_resized = F.interpolate(gt, size=(feat_h, feat_w), mode=self.interpolate_mode)

        total_loss = 0.0
        valid_batch = 0
        for batch_index in range(batch_size):
            feat_b = feat[batch_index]
            gt_b = gt_resized[batch_index, 0]

            mask0 = gt_b <= self.eps
            mask1 = gt_b >= 1.0 - self.eps
            if mask0.sum().item() == 0 or mask1.sum().item() == 0:
                continue

            fm0 = feat_b[:, mask0].transpose(0, 1).contiguous()
            fm1 = feat_b[:, mask1].transpose(0, 1).contiguous()
            fm0 = F.normalize(fm0, p=2, dim=1)
            fm1 = F.normalize(fm1, p=2, dim=1)

            sim_self = torch.matmul(fm1, fm1.t()).mean()
            sim_cross = torch.matmul(fm0, fm1.t()).mean()
            total_loss = total_loss + (1.0 - torch.sigmoid(sim_self) + torch.sigmoid(sim_cross))
            valid_batch += 1

        if valid_batch == 0:
            return feat.sum() * 0.0
        return total_loss / valid_batch


def _loss_function_sam_single(low_res_logits, masks, gt):
    if gt.ndim == 3:
        gt = gt.unsqueeze(1)
    gt = gt.float()

    if low_res_logits.shape[-2:] != gt.shape[-2:]:
        pred_logits = F.interpolate(low_res_logits, size=gt.shape[-2:], mode="bilinear", align_corners=False)
    else:
        pred_logits = low_res_logits

    loss = torch.nn.BCEWithLogitsLoss()(pred_logits, gt)

    with torch.no_grad():
        pred_bin = masks.long().squeeze(1)
        gt_bin = gt.long().squeeze(1)
        intersection = torch.sum(pred_bin * gt_bin)
        union = torch.sum(pred_bin + gt_bin) - intersection
        iou = 0.0 if union.item() == 0 else float(intersection.item()) / float(union.item())

    return loss, iou


def loss_function_sam(low_res_logits, masks, gt):
    if isinstance(low_res_logits, (tuple, list)):
        primary_logits = low_res_logits[0]
        if isinstance(masks, (tuple, list)):
            primary_masks = masks[0]
        else:
            primary_masks = masks
        loss_sam, iou_sam = _loss_function_sam_single(primary_logits, primary_masks, gt)
        return loss_sam, [iou_sam, iou_sam]

    loss_ori_mask, iou = _loss_function_sam_single(low_res_logits, masks, gt)
    return loss_ori_mask, [iou, iou]


def IU_per_sample_fast(pred_masks, target):
    gt = target.unsqueeze(1) if target.ndim == 3 else target
    gt = gt.long()
    pred = pred_masks.long()
    intersection = (pred * gt).flatten(1).sum(dim=1)
    union = (pred + gt).flatten(1).sum(dim=1) - intersection
    return [intersection[idx] for idx in range(intersection.shape[0])], [union[idx] for idx in range(union.shape[0])]


def _checkpoint_payload(model, optimizer, lr_scheduler, args, epoch, iteration, extra=None):
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "epoch": epoch,
        "iteration": iteration,
        "args": args,
        "lr_scheduler": lr_scheduler.state_dict() if lr_scheduler is not None else None,
    }
    if extra is not None:
        payload["extra"] = extra
    return payload


def _save_last_checkpoint(model, optimizer, lr_scheduler, args, model_name, epoch, iteration):
    payload = _checkpoint_payload(
        model=model,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        args=args,
        epoch=epoch,
        iteration=iteration,
    )
    ckpt_path = os.path.join(args.output_dir, f"{model_name}_last.pth")
    save_on_master(payload, ckpt_path)
    return ckpt_path


def _save_indexed_val_checkpoint(
    model,
    optimizer,
    lr_scheduler,
    args,
    model_name,
    train_dataset_name,
    val_index,
    epoch,
    iteration,
    in_domain_miou,
    save_checkpoint=True,
):
    payload = _checkpoint_payload(
        model=model,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        args=args,
        epoch=epoch,
        iteration=iteration,
        extra={
            "train_dataset_name": train_dataset_name,
            "val_index": int(val_index),
            "in_domain_miou": float(in_domain_miou),
        },
    )
    ckpt_path = os.path.join(args.output_dir, f"{train_dataset_name}_{model_name}_Best.pth")
    if save_checkpoint:
        save_on_master(payload, ckpt_path)
    return ckpt_path


def _reduce_metric_pack(local_pack, device):
    if not (dist.is_available() and dist.is_initialized()):
        if "mean_BIoU" not in local_pack:
            local_pack["mean_BIoU"] = {key: [] for key in BIOU_KEYS}
        return local_pack

    stat_tensor = torch.tensor(
        [
            local_pack["cum_I"],
            local_pack["cum_U"],
            local_pack["seg_total"],
            local_pack["ar_total"],
            local_pack["ar_correct"],
            local_pack["cov_total"],
            local_pack["cov_correct"],
        ] + local_pack["seg_correct"].tolist(),
        dtype=torch.long,
        device=device,
    )
    dist.all_reduce(stat_tensor, op=dist.ReduceOp.SUM)

    merged = {
        "cum_I": int(stat_tensor[0].item()),
        "cum_U": int(stat_tensor[1].item()),
        "seg_total": int(stat_tensor[2].item()),
        "ar_total": int(stat_tensor[3].item()),
        "ar_correct": int(stat_tensor[4].item()),
        "cov_total": int(stat_tensor[5].item()),
        "cov_correct": int(stat_tensor[6].item()),
        "seg_correct": stat_tensor[7:].cpu().numpy(),
        "mean_IoU": [],
        "mean_BIoU": {key: [] for key in BIOU_KEYS},
    }

    world_size = get_world_size() if dist.is_initialized() else 1
    gathered_mean_iou = [None for _ in range(world_size)]
    dist.all_gather_object(gathered_mean_iou, local_pack["mean_IoU"])

    for part in gathered_mean_iou:
        if part is not None:
            merged["mean_IoU"].extend(part)

    local_mean_biou = local_pack.get("mean_BIoU", {})
    for key in BIOU_KEYS:
        gathered_mean_biou = [None for _ in range(world_size)]
        dist.all_gather_object(gathered_mean_biou, local_mean_biou.get(key, []))
        for part in gathered_mean_biou:
            if part is not None:
                merged["mean_BIoU"][key].extend(part)
    return merged


def _metric_pack_to_summary(metric_pack):
    miou = float(np.mean(metric_pack["mean_IoU"])) if len(metric_pack["mean_IoU"]) > 0 else 0.0
    oiou = 0.0 if metric_pack["cum_U"] == 0 else float(metric_pack["cum_I"]) / float(metric_pack["cum_U"])
    summary = {
        "mIoU": miou,
        "oIoU": oiou,
        "cum_I": int(metric_pack["cum_I"]),
        "cum_U": int(metric_pack["cum_U"]),
        "seg_total": int(metric_pack["seg_total"]),
    }
    mean_biou = metric_pack.get("mean_BIoU", {})
    for key in BIOU_KEYS:
        values = mean_biou.get(key, [])
        summary[key] = float(np.mean(values)) if len(values) > 0 else 0.0
    return summary


def _print_metric_report(title, metric_pack, eval_seg_iou_list=None):
    if eval_seg_iou_list is None:
        eval_seg_iou_list = _TTA_DEFAULT_EVAL_SEG_IOU_LIST

    summary = _metric_pack_to_summary(metric_pack)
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
    if _metric_pack_has_biou(metric_pack):
        for key in BIOU_KEYS:
            print(f"    mean {key} = {100.0 * summary[key]:.2f}")
    print()


def _print_regression_summary(title, summary):
    print(
        f"[{title}] "
        f"ar_pred={summary['ar_pred']:.6f}, ar_gt={summary['ar_gt']:.6f}, ar_abs={summary['ar_abs']:.6f} | "
        f"cov_pred={summary['cov_pred']:.6f}, cov_gt={summary['cov_gt']:.6f}, cov_abs={summary['cov_abs']:.6f}"
    )


# TTA
# ========================= data 加载 =======================
def _normalize_dataset_name(name):
    if name is None:
        return None
    name = str(name)
    table = {
        "iSAID": "iSAID",
        "isaid": "iSAID",
        "RISBench": "RISBench",
        "risbench": "RISBench",
        "RRSIS-D": "RRSIS-D",
        "RRSIS_D": "RRSIS-D",
        "rrsis-d": "RRSIS-D",
        "rrsis_d": "RRSIS-D",
        "RefSegRS": "RefSegRS",
        "refsegrs": "RefSegRS",
    }
    return table.get(name, name)
# ============================================================

# ================== 新增 TTA 固定评测顺序 =================
_TTA_EVAL_DATASET_ORDER = ("RRSIS-D", "RISBench", "RefSegRS", "iSAID")
# _TTA_EVAL_DATASET_ORDER = ("RRSIS-D", "iSAID")
# _TTA_EVAL_DATASET_ORDER = ("iSAID", "RefSegRS")
# _TTA_EVAL_DATASET_ORDER = ("RefSegRS", "iSAID")

def _build_tta_eval_dataset_specs(split="test", dataset_order=None):
    if dataset_order is None:
        dataset_order = _TTA_EVAL_DATASET_ORDER

    split = str(split)
    specs = []
    for dataset_name in dataset_order:
        dataset_name = _normalize_dataset_name(dataset_name)
        specs.append((dataset_name, split, f"{split}_tta"))
    return tuple(specs)

def _unwrap_model(model):
    return model.module if hasattr(model, "module") else model


def _clone_model_state_dict(model, to_cpu=True):
    base_model = _unwrap_model(model)
    state_dict = base_model.state_dict()
    if to_cpu:
        return {k: v.detach().cpu().clone() for k, v in state_dict.items()}
    return {k: v.detach().clone() for k, v in state_dict.items()}


# ============================================================

# ============== 新增模型重置辅助函数 =======================
def _reload_GCI_weights_into_model(
    model,
    reference_state_dict,
    freeze_prompt_encoder=True,
    raise_if_missing=False,
):
    from GCI.sam2.get_GCI import get_GCI

    target_model = _unwrap_model(model)

    try:
        device = next(target_model.parameters()).device
    except StopIteration:
        device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")

    fresh_model = get_GCI(
        sam_type="sam2.1_hiera_l",
        unfreeze_sam_mask_decoder=False,
        unfreeze_image_encoder=True,
    ).to(device)

    # 用统一参考权重恢复 fresh model
    fresh_model.load_state_dict(reference_state_dict, strict=True)

    # 再把 fresh model 的权重回填给当前正在使用的 model
    target_model.load_state_dict(fresh_model.state_dict(), strict=True)

    matched_prompt_encoders = _configure_prompt_encoder(
        target_model,
        freeze=freeze_prompt_encoder,
        raise_if_missing=raise_if_missing,
    )
    target_model.eval()

    del fresh_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return matched_prompt_encoders
# ============================================================
