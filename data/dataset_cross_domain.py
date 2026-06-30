import os
import random
import numpy as np
import cv2
from PIL import Image

import torch
import torch.utils.data as data
from torchvision import transforms as T
import torchvision.transforms.functional as TF
from scipy.ndimage import distance_transform_edt

# ---------------------------
# Data root
# ---------------------------
data_root = os.getcwd()
# data_root = '/data/test02/Appear/ICLRS'


def _detect_ext_by_dir(dir_path: str, exts=("jpg", "png", "jpeg", "bmp", "tif", "tiff")) -> str:
    """
    Look at the first file in dir_path (sorted), return its extension without dot.
    Raise if cannot find any matching file.
    """
    if not os.path.isdir(dir_path):
        raise FileNotFoundError(f"Directory not found: {dir_path}")

    files = sorted(os.listdir(dir_path))
    for fn in files:
        fp = os.path.join(dir_path, fn)
        if not os.path.isfile(fp):
            continue
        ext = os.path.splitext(fn)[1].lower().lstrip(".")
        if ext in exts:
            return ext
    raise FileNotFoundError(f"No image files found in: {dir_path} (exts={exts})")

def build_ori_batches(data_name: str, split: str):
    if data_name == "iSAID":
        if split == "val":
            split = "val_2000"
        elif split == "test":
            split = "val"
    else:
        if split == "val":
            split = "test_2000"
    img_dir = f"{data_root}/data/cross_domian_data/{data_name}_ar_cov_{split}/JPEGImages/"
    mask_dir = f"{data_root}/data/cross_domian_data/{data_name}_ar_cov_{split}/mask/"
    tf_path = f"{data_root}/data/cross_domian_data/{data_name}_ar_cov_{split}/ar_cov.txt"

    img_ext = _detect_ext_by_dir(img_dir)  # e.g. "jpg" or "png"
    mask_ext = _detect_ext_by_dir(mask_dir)  # e.g. "jpg" or "png"

    all_imgs, all_masks, all_identity, all_ar, all_cov = [], [], [], [], []

    with open(tf_path, "r") as rf:
        for line in rf.readlines():
            lsplit = line.strip().split(" ")
            img_name = os.path.join(img_dir, lsplit[0] + ".{}".format(img_ext))
            mask_name = os.path.join(mask_dir, lsplit[0] + ".{}".format(mask_ext))

            all_imgs.append(img_name)
            all_masks.append(mask_name)
            all_identity.append(lsplit[0])
            all_ar.append(float(lsplit[-2]))
            all_cov.append(float(lsplit[-1]))

    return all_imgs, all_masks, all_identity, all_ar, all_cov


# ---------------------------
# Resize keep ratio + pad to square
# ---------------------------
def resize_and_pad_pil_rgb(img: Image.Image, side: int):
    """Return padded PIL RGB image."""
    assert img.mode == "RGB"
    w, h = img.size
    if w <= 0 or h <= 0:
        raise ValueError("Invalid image size")

    scale = float(side) / float(max(w, h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    img_rs = img.resize((new_w, new_h), resample=Image.BILINEAR)

    pad_w = side - new_w
    pad_h = side - new_h
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top

    img_pad = TF.pad(img_rs, [pad_left, pad_top, pad_right, pad_bottom], fill=0)
    return img_pad


def resize_and_pad_mask_np(mask01: np.ndarray, side: int):
    """mask01: HxW uint8 {0,1} -> side x side uint8 {0,1}"""
    if mask01.dtype != np.uint8:
        mask01 = mask01.astype(np.uint8)
    h, w = mask01.shape[:2]
    if w <= 0 or h <= 0:
        raise ValueError("Invalid mask size")

    scale = float(side) / float(max(w, h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    mask_rs = cv2.resize(mask01, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

    pad_w = side - new_w
    pad_h = side - new_h
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top

    mask_pad = np.pad(
        mask_rs,
        pad_width=((pad_top, pad_bottom), (pad_left, pad_right)),
        mode="constant",
        constant_values=0,
    )
    return mask_pad.astype(np.uint8)


# ---------------------------
# Prompts (SAM-style)
# ---------------------------
def random_positive_points_from_mask(mask01: np.ndarray, k: int = 5, rng: random.Random = None):
    """
    mask01: side x side uint8 {0,1}
    Return:
      point_prompt: torch.float32 [k,2] (x,y) in pixel coords
    """
    if rng is None:
        rng = random.Random()

    ys, xs = np.where(mask01 > 0)
    n = len(xs)

    if n == 0:
        # no foreground: fallback to center points
        h, w = mask01.shape
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
        return torch.tensor([[cx, cy]] * k, dtype=torch.float32)

    # sample without replacement if possible, otherwise with replacement
    if n >= k:
        idxs = rng.sample(range(n), k)
    else:
        idxs = list(range(n))
        idxs += [rng.randrange(n) for _ in range(k - n)]

    pts = [(float(xs[i]), float(ys[i])) for i in idxs]
    return torch.tensor(pts, dtype=torch.float32)  # [k,2]


def random_negative_points_near_mask(
    mask01: np.ndarray,
    k: int = 5,
    min_dist: float = 10.0,
    max_dist: float = 20.0,
    rng: random.Random = None,
):
    """
    mask01: H x W uint8/bool {0,1}
    Return:
      point_prompt_neg: torch.float32 [k,2] (x,y) in pixel coords

    Negative points are sampled from background pixels whose distance
    to the foreground mask is in [min_dist, max_dist].
    """
    if rng is None:
        rng = random.Random()

    mask01 = (mask01 > 0).astype(np.uint8)
    h, w = mask01.shape

    # 如果完全没有前景，退化为全图随机背景点
    if mask01.sum() == 0:
        candidates = [(x, y) for y in range(h) for x in range(w)]
    else:
        # 对前景mask做距离变换：
        # 对于 background pixel，distance_transform_edt(1 - mask) 给出它到最近 foreground 的距离
        dist_map = distance_transform_edt(1 - mask01)

        # 候选负点：背景区域，且距离前景边界在 [min_dist, max_dist]
        ys, xs = np.where(
            (mask01 == 0) &
            (dist_map >= min_dist) &
            (dist_map <= max_dist)
        )
        candidates = list(zip(xs.tolist(), ys.tolist()))

        # 如果这个环带区域点太少，则逐步放宽条件
        if len(candidates) == 0:
            ys, xs = np.where(
                (mask01 == 0) &
                (dist_map > 0) &
                (dist_map <= max_dist)
            )
            candidates = list(zip(xs.tolist(), ys.tolist()))

        # 还没有的话，就从所有背景点采样
        if len(candidates) == 0:
            ys, xs = np.where(mask01 == 0)
            candidates = list(zip(xs.tolist(), ys.tolist()))

    n = len(candidates)

    if n == 0:
        # 极端情况，整张图全是前景
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
        return torch.tensor([[cx, cy]] * k, dtype=torch.float32)

    if n >= k:
        idxs = rng.sample(range(n), k)
    else:
        idxs = list(range(n))
        idxs += [rng.randrange(n) for _ in range(k - n)]

    pts = [(float(candidates[i][0]), float(candidates[i][1])) for i in idxs]
    return torch.tensor(pts, dtype=torch.float32)  # [k,2]


def bbox_from_mask(mask01: np.ndarray):
    """
    mask01: side x side uint8 {0,1}
    Return:
      box_prompt: torch.float32 [4] (x0,y0,x1,y1)
    """
    ys, xs = np.where(mask01 > 0)
    if len(xs) == 0:
        h, w = mask01.shape
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
        return torch.tensor([cx, cy, cx, cy], dtype=torch.float32)

    x0 = float(xs.min())
    y0 = float(ys.min())
    x1 = float(xs.max())
    y1 = float(ys.max())
    return torch.tensor([x0, y0, x1, y1], dtype=torch.float32)


# ---------------------------
# Dataset
# ---------------------------
class Cross_Domain_Dataset(data.Dataset):
    """
    Return:
      image, target, point_prompt, box_prompt, identity, ar, cov

    - image:  [3, side, side] float (normalized)
    - target: [1, side, side] float {0,1}
    - point_prompt: [5, 2] float32 (x,y) pixel coords, only positive points
    - box_prompt:   [4] float32 (x0,y0,x1,y1) pixel coords
    """

    def __init__(self, args, image_transforms=None, target_transforms=None, split="train",
                 data_name="iSAID", side_length: int = None, pos_point_number: int = 3, neg_point_number: int = 0):
        self.split = split
        self.data_name = data_name
        self.pos_point_number = pos_point_number
        self.neg_point_number = neg_point_number

        # side length
        if side_length is None:
            if hasattr(args, "side_length"):
                side_length = int(args.side_length)
            elif hasattr(args, "input_size"):
                side_length = int(args.input_size)
            elif hasattr(args, "img_size"):
                side_length = int(args.img_size)
            else:
                side_length = 512
        self.side = int(side_length)

        # fixed transforms required by you
        self.img_tf = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
        ])

        # keep these for compatibility (not used unless you want)
        self.image_transforms = image_transforms
        self.target_transform = target_transforms

        self.classes = []

        all_imgs, all_masks, all_identity, all_ar, all_cov = build_ori_batches(data_name=self.data_name, split=self.split)
        self.imgs = all_imgs
        self.masks = all_masks
        self.all_identity = all_identity
        self.all_ar = all_ar
        self.all_cov = all_cov

        self._rng = random.Random()

    def get_classes(self):
        return self.classes

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, index: int):
        identity = str(self.all_identity[index])

        # image
        img_path = self.imgs[index]
        img = Image.open(img_path).convert("RGB")

        # mask
        mask_path = self.masks[index]
        mask_gray = cv2.imread(mask_path, 2)
        if mask_gray is None:
            raise FileNotFoundError(f"Mask not found or unreadable: {mask_path}")

        mask01 = (np.array(mask_gray) > 50).astype(np.uint8)

        # resize + pad
        img_pad = resize_and_pad_pil_rgb(img, self.side)
        mask_pad01 = resize_and_pad_mask_np(mask01, self.side)

        # transforms
        image = self.img_tf(img_pad)  # [3,side,side]
        target = torch.from_numpy(mask_pad01).unsqueeze(0).float()  # [1,side,side]

        # prompts
        point_prompt_pos = random_positive_points_from_mask(mask_pad01, k=self.pos_point_number, rng=self._rng)
        box_prompt = bbox_from_mask(mask_pad01)

        ar = float(self.all_ar[index])
        cov = float(self.all_cov[index])

        if self.neg_point_number > 0:
            point_prompt_neg = random_negative_points_near_mask(
                mask_pad01,
                k=self.neg_point_number,
                min_dist=10.0,
                max_dist=20.0,
                rng=self._rng,
            )
            return image, target, point_prompt_pos, point_prompt_neg, box_prompt, identity, ar, cov
        else:
            return image, target, point_prompt_pos, box_prompt, identity, ar, cov


# # ---------------------------
# # Test
# # ---------------------------
# if __name__ == "__main__":
#     class _Args:
#         # 你可以改成 512/640/1024 等
#         side_length = 1024
#
#     ds = Compare_Dataset(args=_Args(), data_name="Cityscapes", side_length=_Args.side_length)
#     print("Dataset length:", len(ds))
#
#     # random sample
#     idx = min(0, len(ds) - 1)
#     image, target, point_prompt_pos, point_prompt_neg, box_prompt, identity, ar, cov = ds[idx]
#
#     print("identity:", identity, "ar:", ar, "cov:", cov)
#     print("image shape:", tuple(image.shape), "dtype:", image.dtype)
#     print("target shape:", tuple(target.shape), "unique:", torch.unique(target))
#     print("point_prompt_pos shape:", tuple(point_prompt_pos.shape), "first point:", point_prompt_pos[0].tolist())
#     print("point_prompt_neg shape:", tuple(point_prompt_neg.shape))
#     print("box_prompt:", box_prompt.tolist())

"""
Cityscapes的结果示范：
Dataset length: 10137
identity: 1 ar: 0.42105263157894735 cov: 0.00019693374633789062
image shape: (3, 1024, 1024) dtype: torch.float32
target shape: (1, 1024, 1024) unique: tensor([0., 1.])
point_prompt shape: (5, 2) first point: [478.0, 478.0]
box_prompt: [475.0, 459.0, 482.0, 478.0]
"""