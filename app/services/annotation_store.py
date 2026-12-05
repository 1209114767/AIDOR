"""加载/保存手动标注结果。"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import cv2

from app.config import DATA_DIR, OUTPUT_DIR, load_app_config
from app.services.exporter import save_detection_outputs
from app.services.path_utils import safe_child

logger = logging.getLogger("aidor.annotate")


def _dataset_name() -> str:
    cfg = load_app_config()
    return str(cfg.get("yolo_dataset_name", "example") or "example").replace("\\", "_").replace("/", "_")


def _load_classes(yolo_root: Path, categories: list[str]) -> list[str]:
    classes_path = yolo_root / "classes.txt"
    if classes_path.is_file():
        names = [ln.strip() for ln in classes_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if names:
            return names
    return [c.strip() for c in categories if c.strip()] or ["object"]


def _load_from_yolo(
    image_path: Path,
    output_dir: Path,
    img_w: int,
    img_h: int,
    categories: list[str],
    image_rel: str,
    yolo_dataset_name: str | None = None,
) -> list[dict[str, Any]]:
    """从 YOLO label 反解像素坐标 bbox（JSON 不存在时的回退）。"""
    label_path: Path | None = None
    yolo_root: Path | None = None
    from app.services.artifact_keys import artifact_stem_candidates
    from app.services.image_queue import _candidate_datasets

    for dataset in _candidate_datasets(image_rel, yolo_dataset_name or _dataset_name()):
        candidate_root = output_dir / dataset
        for stem in artifact_stem_candidates(image_rel):
            for split in ("train", "val"):
                candidate = candidate_root / "labels" / split / f"{stem}.txt"
                if candidate.is_file() and candidate.read_text(encoding="utf-8").strip():
                    label_path = candidate
                    yolo_root = candidate_root
                    break
            if label_path:
                break
        if label_path:
            break
    if not label_path:
        return []

    assert yolo_root is not None
    names = _load_classes(yolo_root, categories)
    objects: list[dict[str, Any]] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            cls_id = int(float(parts[0]))
            xc, yc, bw, bh = map(float, parts[1:5])
        except (TypeError, ValueError):
            continue
        x1 = (xc - bw / 2.0) * img_w
        y1 = (yc - bh / 2.0) * img_h
        x2 = (xc + bw / 2.0) * img_w
        y2 = (yc + bh / 2.0) * img_h
        if x2 <= x1 or y2 <= y1:
            continue
        label = names[cls_id] if 0 <= cls_id < len(names) else "object"
        objects.append(
            {
                "label": label,
                "confidence": 1.0,
                "bbox": [x1, y1, x2, y2],
                "valid": True,
            }
        )
    return objects


def _image_path(rel: str, input_dir: str | Path | None = None) -> Path:
    cfg = load_app_config()
    root = Path(input_dir or cfg.get("input_dir", str(DATA_DIR)))
    return safe_child(root, rel)


def load_annotation_result(
    image_rel: str,
    *,
    input_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    yolo_dataset_name: str | None = None,
) -> dict[str, Any]:
    """读取已有 JSON 标注；若无则返回空 objects 与图像尺寸。"""
    image_path = _image_path(image_rel, input_dir)
    if not image_path.is_file():
        raise FileNotFoundError(f"图像不存在: {image_rel}")

    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"无法读取图像: {image_rel}")
    h, w = img.shape[:2]

    cfg = load_app_config()
    output_dir = Path(output_dir or cfg.get("output_dir", str(OUTPUT_DIR)))
    categories = cfg.get("categories", ["object"]) or ["object"]
    from app.services.artifact_keys import artifact_stem_candidates

    json_paths = [output_dir / f"{stem}_result.json" for stem in artifact_stem_candidates(image_rel)]

    objects: list[dict[str, Any]] = []
    source = "empty"
    for json_path in json_paths:
        if not json_path.is_file():
            continue
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
            for obj in data.get("objects", []) or []:
                bbox = obj.get("bbox", [])
                if len(bbox) == 4:
                    objects.append(
                        {
                            "label": obj.get("label", "object"),
                            "confidence": float(obj.get("confidence", 1.0)),
                            "bbox": [float(v) for v in bbox],
                            "valid": True,
                        }
                    )
            if objects:
                source = "json"
            elif data.get("manual") is True:
                source = "json"
            break
        except Exception as e:
            logger.warning("读取已有标注失败: %s", e)

    if not objects:
        objects = _load_from_yolo(image_path, output_dir, w, h, categories, image_rel, yolo_dataset_name)
        if objects:
            source = "yolo"

    return {
        "image": image_rel,
        "width": w,
        "height": h,
        "objects": objects,
        "valid_object_count": len(objects),
        "source": source,
    }


def save_manual_annotation(
    image_rel: str,
    objects: list[dict[str, Any]],
    categories: list[str],
    output_formats: list[str],
    yolo_dataset_name: str,
    yolo_val_ratio: float,
    input_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    image_path = _image_path(image_rel, input_dir)
    cfg = load_app_config()
    output_dir = Path(output_dir or cfg.get("output_dir", str(OUTPUT_DIR)))

    valid_objects = []
    for obj in objects:
        bbox = obj.get("bbox", [])
        if len(bbox) != 4:
            continue
        try:
            x1, y1, x2, y2 = map(float, bbox)
        except (TypeError, ValueError):
            continue
        if x2 <= x1 or y2 <= y1:
            continue
        label = str(obj.get("label") or (categories[0] if categories else "object")).strip()
        valid_objects.append(
            {
                "label": label,
                "confidence": float(obj.get("confidence", 1.0)),
                "bbox": [x1, y1, x2, y2],
                "valid": True,
            }
        )

    detection = {
        "objects": valid_objects,
        "valid_object_count": len(valid_objects),
        "manual": True,
    }

    paths = save_detection_outputs(
        image_path,
        detection,
        output_dir,
        categories,
        output_formats,
        yolo_dataset_name,
        yolo_val_ratio,
        artifact_rel=image_rel,
    )
    return {"detection": detection, "paths": paths}
