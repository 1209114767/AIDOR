"""Stable artifact names for image annotation outputs."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path


def normalize_image_rel(rel: str) -> str:
    return (rel or "").strip().strip("/\\").replace("\\", "/")


def artifact_stem_for_rel(rel: str) -> str:
    """Build a filesystem-safe, path-aware key for annotation artifacts.

    The visible part keeps the original filename stem for readability; the hash
    prevents collisions across batches with identical frame names.
    """
    norm = normalize_image_rel(rel)
    stem = Path(norm).stem or "image"
    safe = re.sub(r"[^\w\u4e00-\u9fff.-]", "_", stem).strip("._") or "image"
    digest = hashlib.md5(norm.encode("utf-8")).hexdigest()[:10]
    return f"{safe}_{digest}"


def artifact_stem_candidates(rel: str) -> list[str]:
    """New key first, legacy stem second for backwards compatibility."""
    norm = normalize_image_rel(rel)
    new_stem = artifact_stem_for_rel(norm)
    legacy = Path(norm).stem
    return [new_stem] if legacy == new_stem else [new_stem, legacy]


def artifact_image_name(rel: str, suffix: str | None = None) -> str:
    norm = normalize_image_rel(rel)
    ext = suffix if suffix is not None else Path(norm).suffix
    return f"{artifact_stem_for_rel(norm)}{ext}"
