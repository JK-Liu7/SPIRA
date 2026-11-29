from __future__ import annotations
from contextlib import nullcontext
from typing import Any
import torch
from .fsq_codec import (
    canonicalize_vidtok_scalars_to_dhw,
    get_fsq_levels,
    unpack_fsq_indices_to_scalars,
    validate_scalar_ranges,
)


def autocast_context(device: torch.device, precision: str):
    precision = precision.lower()
    if device.type != "cuda" or precision == "fp32":
        return nullcontext()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def crop_chwd_to_vidtok_rgb(crop_chwd: torch.Tensor) -> torch.Tensor:
    if crop_chwd.ndim != 4 or crop_chwd.shape[0] != 1:
        raise ValueError(f"Expected crop [1,H,W,D], got {tuple(crop_chwd.shape)}")
    x = crop_chwd.unsqueeze(0).permute(0, 1, 4, 2, 3).contiguous()
    return x.repeat(1, 3, 1, 1, 1)


def crops_bchwd_to_vidtok_rgb(crops_bchwd: torch.Tensor) -> torch.Tensor:
    if crops_bchwd.ndim != 5 or crops_bchwd.shape[1] != 1:
        raise ValueError(f"Expected crops [B,1,H,W,D], got {tuple(crops_bchwd.shape)}")
    x = crops_bchwd.permute(0, 1, 4, 2, 3).contiguous()
    return x.repeat(1, 3, 1, 1, 1)


def _canonicalize_batch_scalars(
    scalars: torch.Tensor, levels: list[int]
) -> torch.Tensor:
    d = len(levels)
    if scalars.ndim == 4:
        return canonicalize_vidtok_scalars_to_dhw(scalars, levels).unsqueeze(0)
    if scalars.ndim != 5:
        raise ValueError(f"Expected batched scalar tensor, got {tuple(scalars.shape)}")
    if scalars.shape[1] == d:
        return scalars.contiguous()
    if scalars.shape[-1] == d:
        return scalars.permute(0, 4, 1, 2, 3).contiguous()
    raise ValueError(
        f"Could not infer batched scalar dimension for shape {tuple(scalars.shape)}"
    )


@torch.no_grad()
def encode_crops_to_fsq_scalars(
    wrapper_or_model: Any,
    crops_bchwd: torch.Tensor,
    levels: list[int] | None = None,
    precision: str = "bf16",
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode [B,1,H,W,D] crops into FSQ scalars [B,d,D_l,H_l,W_l]."""
    model = getattr(wrapper_or_model, "model", wrapper_or_model)
    if levels is None:
        levels = get_fsq_levels(model.regularization)
    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")
    x_rgb = crops_bchwd_to_vidtok_rgb(crops_bchwd).to(
        device=device, dtype=torch.float32
    )
    with autocast_context(device, precision):
        _, reg_log = model.encode(x_rgb, return_reg_log=True)
    if not isinstance(reg_log, dict):
        raise RuntimeError(
            f"VidTok encode returned unsupported reg_log type: {type(reg_log)!r}"
        )
    scalar_indices = reg_log.get("scalar_indices")
    if scalar_indices is None:
        scalar_indices = reg_log.get("scalar_ids")
    if scalar_indices is not None:
        scalars = _canonicalize_batch_scalars(
            scalar_indices.detach().cpu().long(), levels
        )
        packed = reg_log.get("indices")
        if packed is None:
            from .fsq_codec import pack_fsq_scalars_to_indices

            packed_bdhw = torch.stack(
                [
                    pack_fsq_scalars_to_indices(sample, levels, scalar_dim=0)
                    for sample in scalars
                ],
                dim=0,
            )
        else:
            packed_bdhw = packed.detach().cpu()
            if packed_bdhw.ndim == 3:
                packed_bdhw = packed_bdhw.unsqueeze(0)
    else:
        packed = reg_log.get("indices")
        if packed is None:
            raise RuntimeError("VidTok regularizer did not return packed FSQ indices.")
        packed_bdhw = packed.detach().cpu()
        if packed_bdhw.ndim == 3:
            packed_bdhw = packed_bdhw.unsqueeze(0)
        scalars = unpack_fsq_indices_to_scalars(packed_bdhw, levels, scalar_dim=1)
        scalars = _canonicalize_batch_scalars(scalars, levels)
    scalars = scalars.to(torch.int16).contiguous()
    packed_bdhw = packed_bdhw.to(torch.int32).contiguous()
    for sample in scalars:
        validate_scalar_ranges(sample, levels)
    if tuple(scalars.shape[2:]) != tuple(packed_bdhw.shape[1:]):
        raise ValueError(
            f"Scalar and packed latent shapes disagree: {tuple(scalars.shape)} vs {tuple(packed_bdhw.shape)}"
        )
    return (scalars, packed_bdhw)


@torch.no_grad()
def encode_crop_to_fsq_scalars(
    wrapper_or_model: Any,
    crop_chwd: torch.Tensor,
    levels: list[int] | None = None,
    precision: str = "bf16",
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode one [1,H,W,D] crop into FSQ scalars [d,D_l,H_l,W_l]."""
    scalars, packed = encode_crops_to_fsq_scalars(
        wrapper_or_model,
        crop_chwd.unsqueeze(0),
        levels=levels,
        precision=precision,
        device=device,
    )
    return (scalars[0], packed[0])


def load_medical_vidtok_wrapper(cfg, ckpt_path=None, lightweight_loss=True):
    from .model import load_medical_wrapper

    return load_medical_wrapper(
        cfg, ckpt_override=ckpt_path, lightweight_loss=lightweight_loss
    )
