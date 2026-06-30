import sys
import os

# ======================== 修复导入路径 ========================
# 1. 移除错误的导入路径
for path in list(sys.path):
    if '/root/segment-anything-2' in str(path):
        sys.path.remove(path)

# 2. 添加正确的路径到sys.path开头
correct_sam_path = '/data/test02/Appear/ICLRS/SAM2'
if correct_sam_path not in sys.path:
    sys.path.insert(0, correct_sam_path)

# 3. 清除已导入的sam2模块（如果存在）
for module_name in list(sys.modules.keys()):
    if module_name.startswith('sam2'):
        del sys.modules[module_name]
# ============================================================

import torch
from GCI.sam2.build_sam import build_sam2

def get_network(sam_type: str = "sam2.1_hiera_l", checkpoint_path: str = None):
    """
    Build the SAM2 model for the given type and load the corresponding checkpoint.
    Defaults to SAM 2.1 hierarchical large model.
    """
    # Known SAM2 model configurations and their config file / checkpoint names
    model_configs = {
        "sam2_hiera_t":   ("configs/sam2/sam2_hiera_t.yaml",        "GCI/sam2_hiera_tiny.pt"),
        "sam2_hiera_s":   ("configs/sam2/sam2_hiera_s.yaml",        "SAM2sam2_hiera_small.pt"),
        "sam2_hiera_b+":  ("configs/sam2/sam2_hiera_b+.yaml",       "SAM2sam2_hiera_base_plus.pt"),
        "sam2_hiera_l":   ("configs/sam2/sam2_hiera_l.yaml",       "GCI/sam2_hiera_large.pt"),
        "sam2.1_hiera_t": ("configs/sam2.1/sam2.1_hiera_t.yaml",    "GCI/sam2.1_hiera_tiny.pt"),
        "sam2.1_hiera_s": ("configs/sam2.1/sam2.1_hiera_s.yaml",    "GCI/sam2.1_hiera_small.pt"),
        "sam2.1_hiera_b+":("configs/sam2.1/sam2.1_hiera_b+.yaml",   "GCI/sam2.1_hiera_base_plus.pt"),
        "sam2.1_hiera_l": ("configs/sam2.1/sam2.1_hiera_l.yaml",    "GCI/sam2.1_hiera_large.pt"),
    }
    if sam_type not in model_configs:
        raise ValueError(f"Unsupported SAM2 model type: {sam_type}")
    config_file, default_ckpt = model_configs[sam_type]
    ckpt_path = checkpoint_path if checkpoint_path is not None else default_ckpt

    # Build the SAM2 model and load weights
    # mode="train" ensures the model is in train mode (not eval) so we can fine-tune
    model = build_sam2(config_file=config_file, ckpt_path=ckpt_path, device="cuda", mode="train", apply_postprocessing=False)
    return model