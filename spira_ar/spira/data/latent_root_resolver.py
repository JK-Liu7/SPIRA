from __future__ import annotations

from pathlib import Path


def resolve_manifest_cache_path(
    record: dict, latent_root: str | Path, *, must_exist: bool = False
) -> Path:
    """Resolve a cache entry beneath the configured portable latent root."""
    if latent_root is None:
        raise ValueError("latent_root is required; set data.latent_root in the config.")

    root = Path(latent_root).expanduser()
    raw = record.get("cache_relpath") or record.get("cache_path") or record.get("path")
    if raw is None:
        raise KeyError(
            f"Manifest record has no cache path field: keys={list(record.keys())}"
        )

    raw_path = Path(str(raw))
    modality = str(record.get("modality") or raw_path.parent.name).strip()
    dataset = str(record.get("dataset", "")).strip()

    candidates: list[Path] = []

    if not raw_path.is_absolute():
        candidates.append(root / raw_path)

    if modality and root.name.lower() == modality.lower():
        candidates.append(root / raw_path.name)
    elif modality:
        candidates.append(root / modality / raw_path.name)

    if dataset and modality:
        candidates.append(root / dataset / modality / raw_path.name)
        candidates.append(root / dataset.lower() / modality / raw_path.name)

    candidates.append(root / raw_path.name)

    unique_candidates: list[Path] = []
    seen: set[str] = set()
    for p in candidates:
        key = str(p)
        if key not in seen:
            seen.add(key)
            unique_candidates.append(p)

    for p in unique_candidates:
        if p.exists():
            return p

    if must_exist:
        msg = "\n".join(str(p) for p in unique_candidates[:8])
        raise FileNotFoundError(
            "Could not find latent .pt under config.data.latent_root. Tried:\n" + msg
        )
    return unique_candidates[0]


def rebase_manifest_record(
    record: dict, latent_root: str | Path, *, must_exist: bool = False
) -> dict:
    """Return a copy of one manifest record with cache_path rebased to latent_root."""
    out = dict(record)
    old_path = out.get("cache_path")
    new_path = resolve_manifest_cache_path(out, latent_root, must_exist=must_exist)
    out["manifest_cache_path"] = old_path
    out["cache_path"] = str(new_path)
    try:
        out["cache_relpath"] = str(new_path.relative_to(Path(latent_root).expanduser()))
    except Exception:
        pass
    return out
