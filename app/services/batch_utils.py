"""批次路径匹配与 YOLO 数据集命名工具。"""
from __future__ import annotations

import re


def normalize_batch_prefix(prefix: str) -> str:
    return (prefix or "").strip().strip("/\\").replace("\\", "/")


def image_matches_batch_prefix(rel_path: str, prefix: str) -> bool:
    """精确匹配批次前缀，避免短前缀误匹配邻批（如 a 匹配 ab/）。"""
    p = normalize_batch_prefix(prefix)
    r = (rel_path or "").strip().replace("\\", "/")
    if not p:
        return True
    if r == p:
        return True
    return r.startswith(p + "/")


def yolo_dataset_for_batch(prefix: str, default: str = "example") -> str:
    """按批次前缀生成独立 YOLO 数据集名，避免多任务输出串目录。"""
    p = normalize_batch_prefix(prefix)
    if not p:
        return default
    tail = p.split("/")[-1] if "/" in p else p
    safe = re.sub(r"[^\w\u4e00-\u9fff-]", "_", tail).strip("_")[:48]
    if not safe:
        return default
    base = re.sub(r"[^\w-]", "_", (default or "example").strip())[:32] or "example"
    return f"{base}_{safe}"
