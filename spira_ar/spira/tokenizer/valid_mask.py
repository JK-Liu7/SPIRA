from __future__ import annotations

from collections.abc import Sequence

from .grid_patch_with_coords import COMPRESSION_HWD, as_3tuple


def build_image_valid_mask_hwd(
    original_shape_hwd: Sequence[int], padded_shape_hwd: Sequence[int]
):
    import torch

    h, w, d = as_3tuple(original_shape_hwd, "original_shape_hwd")
    hp, wp, dp = as_3tuple(padded_shape_hwd, "padded_shape_hwd")
    mask = torch.zeros((1, hp, wp, dp), dtype=torch.float32)
    mask[:, :h, :w, :d] = 1.0
    return mask


def downsample_valid_mask_to_latent(
    mask_hwd,
    comp_hwd: Sequence[int] = COMPRESSION_HWD,
    threshold: float = 0.5,
):
    import torch.nn.functional as F

    comp = as_3tuple(comp_hwd, "comp_hwd")
    if mask_hwd.ndim != 4:
        raise ValueError(f"Expected [1,H,W,D] mask, got {tuple(mask_hwd.shape)}")
    x = mask_hwd.permute(0, 3, 1, 2).unsqueeze(0).float()
    pooled = F.avg_pool3d(
        x,
        kernel_size=(comp[2], comp[0], comp[1]),
        stride=(comp[2], comp[0], comp[1]),
    )[0, 0]
    return pooled >= threshold, pooled


def pad_latent_to_min_shape(
    x, min_shape_dhw: Sequence[int], value: float | int | bool = 0
):
    import torch.nn.functional as F

    min_d, min_h, min_w = as_3tuple(min_shape_dhw, "min_shape_dhw")
    shape = tuple(int(dim) for dim in x.shape[-3:])
    d, h, w = shape
    if d >= min_d and h >= min_h and w >= min_w:
        return x
    pad = (0, max(0, min_w - w), 0, max(0, min_h - h), 0, max(0, min_d - d))
    return F.pad(x, pad, mode="constant", value=value)
