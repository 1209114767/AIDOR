"""Path validation helpers used by file-facing API code."""
from __future__ import annotations

from pathlib import Path


def ensure_under(root: Path, target: Path) -> Path:
    root_resolved = root.resolve()
    target_resolved = target.resolve()
    if target_resolved != root_resolved:
        try:
            target_resolved.relative_to(root_resolved)
        except ValueError as exc:
            raise ValueError(f"非法路径: {target}") from exc
    return target_resolved


def safe_child(root: Path, rel: str, *, allow_root: bool = False) -> Path:
    clean = (rel or "").strip().strip("/\\")
    if not clean and not allow_root:
        raise ValueError("路径不能为空")
    return ensure_under(root, root.resolve() / clean)
