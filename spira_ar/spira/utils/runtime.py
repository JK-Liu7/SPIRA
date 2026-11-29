from __future__ import annotations
import json
import math
import random
from contextlib import nullcontext
from pathlib import Path
from typing import Any
import torch
from spira_ar.spira.data.latent_pair_dataset import build_persistent_latent_pair_dataset
from spira_ar.spira.data.latent_window_sampler import patchify_valid_mask


def seed_all(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def autocast_context(device: torch.device, precision: str):
    precision = str(precision).lower()
    if device.type != "cuda" or precision in {"fp32", "float32", "none"}:
        return nullcontext()
    if precision in {"bf16", "bfloat16"}:
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    if precision in {"fp16", "float16"}:
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    raise ValueError(f"Unsupported precision: {precision}")


def move_batch_to_device(
    batch: dict[str, Any],
    device: torch.device,
    *,
    non_blocking: bool = False,
    exclude_keys: tuple[str, ...] = (),
) -> dict[str, Any]:
    out = {}
    excluded = set(exclude_keys)
    for key, value in batch.items():
        out[key] = (
            value.to(device, non_blocking=bool(non_blocking))
            if isinstance(value, torch.Tensor) and key not in excluded
            else value
        )
    return out


def valid_token_mask_from_batch(
    batch: dict[str, Any], block_size_dhw=(4, 4, 4)
) -> torch.Tensor | None:
    mask = batch.get("valid_mask_latent")
    if mask is None:
        return None
    if mask.ndim == 3:
        mask = mask.unsqueeze(0)
    blocks = [
        patchify_valid_mask(item.bool(), block_size_dhw=block_size_dhw).reshape(
            -1, math.prod(block_size_dhw)
        )
        for item in mask
    ]
    return torch.stack(blocks, dim=0).bool()


def read_levels_from_config(cfg: dict[str, Any]) -> list[int] | None:
    data_levels = cfg.get("data", {}).get("fsq_levels")
    if data_levels:
        return [int(v) for v in data_levels]
    levels_json = cfg.get("vidtok", {}).get("levels_json")
    if levels_json:
        path = Path(levels_json)
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = data.get("levels", data.get("fsq_levels"))
        if data:
            return [int(v) for v in data]
    return None


def levels_from_sample(sample: dict[str, Any]) -> list[int]:
    levels = sample["fsq_levels"]
    if isinstance(levels, torch.Tensor):
        return [int(v) for v in levels.cpu().tolist()]
    return [int(v) for v in levels]


def dataset_slug(dataset: str | None) -> str:
    text = str(dataset or "dataset").strip()
    key = text.lower().replace("-", "").replace("_", "")
    aliases = {
        "brats": "brats24",
        "brats24": "brats24",
        "synthrad": "synthrad",
        "synthrad2025": "synthrad",
        "autopet": "autopet",
        "autopetiii": "autopet",
    }
    return aliases.get(
        key, text.lower().replace("\\", "_").replace("/", "_").replace(" ", "_")
    )


def manifest_dataset_slug(dataset: str | None) -> str:
    slug = dataset_slug(dataset)
    aliases = {"brats24": "brats"}
    return aliases.get(slug, slug)


def resolve_dataset_path(
    path: str | Path,
    dataset: str | None,
    *,
    source_modality: str | None = None,
    target_modality: str | None = None,
) -> Path:
    text = str(path)
    slug = dataset_slug(dataset)
    manifest_slug = manifest_dataset_slug(dataset)
    source_name = str(source_modality or "").strip()
    target_name = str(target_modality or "").strip()
    if "{source_modality" in text and (not source_name):
        raise ValueError(f"Path template requires data.source_modality, got {text!r}.")
    if "{target_modality" in text and (not target_name):
        raise ValueError(f"Path template requires data.target_modality, got {text!r}.")
    try:
        text = text.format(
            dataset=slug,
            dataset_slug=slug,
            dataset_raw=str(dataset or ""),
            manifest_dataset=manifest_slug,
            dataset_manifest=manifest_slug,
            source_modality=source_name,
            target_modality=target_name,
        )
    except KeyError as exc:
        raise KeyError(
            f"Unsupported path template key {exc} in {text!r}. Use {{dataset}}, {{dataset_slug}}, {{dataset_raw}}, {{manifest_dataset}}, {{dataset_manifest}}, {{source_modality}}, or {{target_modality}}."
        ) from exc
    return Path(text)


def build_dataset_from_config(cfg: dict[str, Any], *, split: str, training: bool):
    data_cfg = cfg.get("data", {})
    aug_cfg = cfg.get("augmentation", {})
    manifest_key = "train_manifest" if split == "train" else "val_manifest"
    dataset_name = data_cfg.get("dataset", "dataset")
    manifest = data_cfg.get(manifest_key)
    manifest = (
        resolve_dataset_path(manifest, dataset_name) if manifest is not None else None
    )
    latent_root = data_cfg.get("latent_root")
    latent_root = (
        resolve_dataset_path(latent_root, dataset_name)
        if latent_root is not None
        else None
    )
    if manifest is None and latent_root is None:
        raise ValueError(f"Config data.{manifest_key} or data.latent_root is required.")
    persistent_root = resolve_dataset_path(
        data_cfg.get(
            "persistent_cache_dir", data_cfg.get("cache_dir", ".monai_latent_cache")
        ),
        dataset_name,
    )
    cache_name = f"{split}_{dataset_slug(dataset_name)}_{data_cfg.get('source_modality', 'src')}_to_{data_cfg.get('target_modality', 'tgt')}"
    persistent_cache_dir = persistent_root / cache_name
    return build_persistent_latent_pair_dataset(
        cache_index=manifest,
        latent_root=latent_root,
        persistent_cache_dir=persistent_cache_dir,
        dataset=data_cfg.get("dataset"),
        source_modality=data_cfg.get("source_modality"),
        target_modality=data_cfg.get("target_modality"),
        window_dhw=tuple(
            data_cfg.get("latent_crop_size", data_cfg.get("latent_shape", (24, 24, 24)))
        ),
        min_valid_ratio=float(data_cfg.get("min_valid_ratio", 0.85)),
        max_tries=int(data_cfg.get("max_crop_tries", 100)),
        seed=int(cfg.get("experiment", {}).get("seed", 42)),
        training=training,
        augmentation=aug_cfg if training else {"enabled": False},
    )


def configure_optimizer(
    model: torch.nn.Module, cfg: dict[str, Any]
) -> torch.optim.Optimizer:
    train_cfg = cfg.get("train", {})
    grouping_cfg = train_cfg.get("optimizer_param_groups", {})
    strategy = str(grouping_cfg.get("strategy", "ndim")).lower()
    if strategy not in {"ndim", "name_module"}:
        raise ValueError(f"Unsupported optimizer_param_groups.strategy: {strategy!r}")
    no_decay_patterns = tuple(
        (str(item).lower() for item in grouping_cfg.get("no_decay_name_patterns", ()))
    )
    modules = dict(model.named_modules())
    main_lr = float(train_cfg.get("lr", 0.0001))
    main_weight_decay = float(train_cfg.get("weight_decay", 0.05))
    spira_enabled = bool(cfg.get("spira", {}).get("enabled", False))
    gate_optimizer_cfg = train_cfg.get("gate_optimizer", {})
    if not isinstance(gate_optimizer_cfg, dict):
        raise TypeError("train.gate_optimizer must be a mapping")
    gate_lr_multiplier = float(gate_optimizer_cfg.get("lr_multiplier", 3.0))
    gate_min_lr_multiplier = float(
        gate_optimizer_cfg.get("min_lr_multiplier", gate_lr_multiplier)
    )
    gate_weight_decay = float(gate_optimizer_cfg.get("weight_decay", 0.0))
    if gate_lr_multiplier <= 0.0 or gate_min_lr_multiplier <= 0.0:
        raise ValueError("Gate LR multipliers must be positive")
    if gate_min_lr_multiplier != gate_lr_multiplier:
        raise ValueError(
            "The shared scheduler requires Gate min_lr_multiplier == lr_multiplier"
        )
    if gate_weight_decay < 0.0:
        raise ValueError("Gate weight_decay must be nonnegative")
    gate_module = getattr(model, "spira_gate_head", None)
    if spira_enabled and (not isinstance(gate_module, torch.nn.Module)):
        raise RuntimeError("SPIRA optimizer requires model.spira_gate_head")
    gate_ids = (
        {
            id(parameter)
            for parameter in gate_module.parameters()
            if parameter.requires_grad
        }
        if spira_enabled
        else set()
    )
    parameter_buckets: dict[str, dict[str, list[Any]]] = {
        "decay": {"params": [], "names": []},
        "no_decay": {"params": [], "names": []},
    }
    if gate_ids:
        parameter_buckets["spira_gate"] = {"params": [], "names": []}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if id(param) in gate_ids:
            parameter_buckets["spira_gate"]["params"].append(param)
            parameter_buckets["spira_gate"]["names"].append(name)
            continue
        if strategy == "ndim":
            no_decay = param.ndim < 2
        else:
            parent_name = name.rsplit(".", 1)[0] if "." in name else ""
            parent_module = modules.get(parent_name)
            module_name = (
                ""
                if parent_module is None
                else parent_module.__class__.__name__.lower()
            )
            is_norm_module = isinstance(
                parent_module,
                (
                    torch.nn.LayerNorm,
                    torch.nn.GroupNorm,
                    torch.nn.BatchNorm1d,
                    torch.nn.BatchNorm2d,
                    torch.nn.BatchNorm3d,
                    torch.nn.InstanceNorm1d,
                    torch.nn.InstanceNorm2d,
                    torch.nn.InstanceNorm3d,
                    torch.nn.SyncBatchNorm,
                ),
            ) or module_name.endswith("norm")
            no_decay = False
            if bool(grouping_cfg.get("no_decay_bias", True)) and (
                name == "bias" or name.endswith(".bias")
            ):
                no_decay = True
            if bool(grouping_cfg.get("no_decay_norm", True)) and is_norm_module:
                no_decay = True
            if bool(grouping_cfg.get("no_decay_embedding", True)) and isinstance(
                parent_module, torch.nn.Embedding
            ):
                no_decay = True
            if any((pattern in name.lower() for pattern in no_decay_patterns)):
                no_decay = True
            if param.ndim < 2:
                no_decay = True
        bucket_name = "no_decay" if no_decay else "decay"
        parameter_buckets[bucket_name]["params"].append(param)
        parameter_buckets[bucket_name]["names"].append(name)
    decay_params = parameter_buckets["decay"]["params"]
    nodecay_params = parameter_buckets["no_decay"]["params"]
    decay_names = parameter_buckets["decay"]["names"]
    nodecay_names = parameter_buckets["no_decay"]["names"]
    decay_ids = {id(param) for param in decay_params}
    nodecay_ids = {id(param) for param in nodecay_params}
    grouped_gate_ids = {
        id(param) for param in parameter_buckets.get("spira_gate", {}).get("params", ())
    }
    trainable_ids = {id(param) for param in model.parameters() if param.requires_grad}
    if (
        decay_ids & nodecay_ids
        or decay_ids & grouped_gate_ids
        or nodecay_ids & grouped_gate_ids
    ):
        raise RuntimeError("Optimizer parameter groups overlap")
    if decay_ids | nodecay_ids | grouped_gate_ids != trainable_ids:
        raise RuntimeError(
            "Optimizer parameter groups do not cover every trainable parameter exactly once"
        )
    if grouped_gate_ids != gate_ids:
        raise RuntimeError("SPIRA Gate optimizer group is incomplete")
    optimizer_groups: list[dict[str, Any]] = []
    group_hyperparameters = {
        "decay": (main_lr, main_weight_decay, 1.0),
        "no_decay": (main_lr, 0.0, 1.0),
    }
    if gate_ids:
        group_hyperparameters["spira_gate"] = (
            main_lr * gate_lr_multiplier,
            gate_weight_decay,
            gate_lr_multiplier,
        )
    for group_name, (
        group_lr,
        group_weight_decay,
        group_lr_scale,
    ) in group_hyperparameters.items():
        params = parameter_buckets[group_name]["params"]
        if not params:
            continue
        optimizer_groups.append(
            {
                "params": params,
                "lr": group_lr,
                "weight_decay": group_weight_decay,
                "_spira_group_name": group_name,
                "_spira_lr_scale": group_lr_scale,
            }
        )
    optimizer = torch.optim.AdamW(
        optimizer_groups,
        lr=main_lr,
        betas=tuple(train_cfg.get("betas", (0.9, 0.95))),
        eps=float(train_cfg.get("eps", 1e-08)),
    )
    optimizer._spira_param_group_stats = {
        "strategy": strategy,
        "decay_parameter_tensors": len(decay_params),
        "no_decay_parameter_tensors": len(nodecay_params),
        "decay_parameters": sum((param.numel() for param in decay_params)),
        "no_decay_parameters": sum((param.numel() for param in nodecay_params)),
        "decay_names": decay_names,
        "no_decay_names": nodecay_names,
        "main_lr": main_lr,
        "main_weight_decay": main_weight_decay,
        "gate_lr_multiplier": gate_lr_multiplier if gate_ids else None,
        "gate_min_lr_multiplier": gate_min_lr_multiplier if gate_ids else None,
        "gate_weight_decay": gate_weight_decay if gate_ids else None,
        "groups": {
            name: {
                "parameter_tensors": len(bucket["params"]),
                "parameters": sum(
                    (parameter.numel() for parameter in bucket["params"])
                ),
                "names": list(bucket["names"]),
            }
            for name, bucket in parameter_buckets.items()
        },
    }
    return optimizer


def lr_at_step(step: int, cfg: dict[str, Any]) -> float:
    train_cfg = cfg.get("train", {})
    lr = float(train_cfg.get("lr", 0.0001))
    min_lr = float(train_cfg.get("min_lr", 1e-06))
    warmup = int(train_cfg.get("warmup_steps", 0))
    max_steps = max(int(train_cfg.get("max_steps", 1)), 1)
    if warmup > 0 and step < warmup:
        return lr * float(step + 1) / float(warmup)
    progress = min(max((step - warmup) / max(max_steps - warmup, 1), 0.0), 1.0)
    return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def set_optimizer_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr * float(group.get("_spira_lr_scale", 1.0))


MODEL_STATE_KEYS = ("model", "module", "state_dict")
