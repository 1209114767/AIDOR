"""标注绘制与多格式导出。"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import shutil
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2

from app.services.artifact_keys import artifact_image_name, artifact_stem_for_rel

logger = logging.getLogger("aidor.exporter")

CATEGORY_COLORS = {
    "object": (0, 255, 0),
    "扫把": (255, 0, 0),
    "安全帽": (0, 0, 255),
    "默认": (255, 255, 0),
}


def draw_annotations(image_path: Path, detection_result: dict[str, Any]) -> Any | None:
    image = cv2.imread(str(image_path))
    if image is None:
        return None

    for obj in detection_result.get("objects", []):
        if not obj.get("valid", False):
            continue
        label = obj.get("label", "unknown")
        confidence = obj.get("confidence", 0.0)
        x1, y1, x2, y2 = obj.get("bbox", [])
        color = CATEGORY_COLORS.get(label, CATEGORY_COLORS["默认"])
        x1i, y1i, x2i, y2i = map(lambda v: int(round(v)), (x1, y1, x2, y2))
        cv2.rectangle(image, (x1i, y1i), (x2i, y2i), color, 2)
        text = f"{label}: {confidence:.2f}"
        cv2.putText(
            image, text, (x1i, max(0, y1i - 5)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
        )
    return image


def save_annotated_image(
    original_path: Path, annotated_image, output_dir: Path, artifact_stem: str | None = None
) -> Path | None:
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = artifact_stem or original_path.stem
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = output_dir / f"{stem}_annotated_{ts}.jpg"
    if cv2.imwrite(str(out_path), annotated_image, [int(cv2.IMWRITE_JPEG_QUALITY), 98]):
        return out_path
    return None


def _yolo_split(stem: str, ratio: float) -> str:
    r = max(0.0, min(float(ratio), 0.9))
    h = hashlib.md5(stem.encode("utf-8")).hexdigest()
    v = int(h[:8], 16) / float(0xFFFFFFFF)
    return "val" if v < r else "train"


def _ensure_yolo_splits_nonempty(yolo_root: Path) -> None:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

    def list_imgs(split: str) -> list[str]:
        d = yolo_root / "images" / split
        if not d.is_dir():
            return []
        return sorted(
            f.name for f in d.iterdir()
            if f.is_file() and f.suffix.lower() in exts
        )

    train, val = list_imgs("train"), list_imgs("val")
    if train and not val:
        src, dst = "train", "val"
    elif val and not train:
        src, dst = "val", "train"
    else:
        return

    fn = list_imgs(src)[0]
    stem = Path(fn).stem
    for kind, ext in (("images", Path(fn).suffix), ("labels", ".txt")):
        s = yolo_root / kind / src / (fn if kind == "images" else stem + ext)
        d = yolo_root / kind / dst / (fn if kind == "images" else stem + ext)
        d.parent.mkdir(parents=True, exist_ok=True)
        if s.is_file() and not d.is_file():
            shutil.copy2(s, d)
        elif kind == "labels" and not d.is_file():
            d.write_text("", encoding="utf-8")


def _write_yolo_meta(yolo_root: Path, output_dir: Path, names: list[str]) -> None:
    ds_name = yolo_root.name
    (yolo_root / "classes.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    yaml_path = output_dir / f"{ds_name}.yaml"
    lines = [
        f"path: {output_dir}",
        f"train: {ds_name}/images/train",
        f"val: {ds_name}/images/val",
        f"nc: {len(names)}",
        "names:",
    ]
    for i, n in enumerate(names):
        safe = str(n).replace("'", "''")
        lines.append(f"  {i}: '{safe}'")
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_yolo_sample(
    image_path: Path,
    detection_result: dict[str, Any],
    output_dir: Path,
    categories: list[str],
    dataset_name: str,
    val_ratio: float,
    artifact_stem: str | None = None,
    artifact_rel: str | None = None,
) -> None:
    yolo_root = output_dir / dataset_name.replace("\\", "_").replace("/", "_").replace(" ", "_")
    split = _yolo_split(image_path.stem, val_ratio)
    images_dir = yolo_root / "images" / split
    labels_dir = yolo_root / "labels" / split
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    classes_path = yolo_root / "classes.txt"
    if classes_path.is_file():
        names = [ln.strip() for ln in classes_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    else:
        names = [c.strip() for c in categories if c.strip()] or ["object"]

    img = cv2.imread(str(image_path))
    if img is None:
        return
    img_h, img_w = img.shape[:2]

    dst_name = artifact_image_name(artifact_rel, image_path.suffix) if artifact_rel else image_path.name
    label_stem = artifact_stem or (artifact_stem_for_rel(artifact_rel) if artifact_rel else image_path.stem)
    dst_img = images_dir / dst_name
    if not dst_img.is_file():
        shutil.copy2(image_path, dst_img)

    lines = []
    seen_new = False
    for obj in detection_result.get("objects", []) or []:
        if not obj.get("valid", False):
            continue
        label = str(obj.get("label", "object")).strip()
        if label not in names:
            names.append(label)
            seen_new = True
        cls_id = names.index(label)
        x1, y1, x2, y2 = map(float, obj.get("bbox", [0, 0, 0, 0]))
        x1 = max(0.0, min(x1, float(img_w)))
        y1 = max(0.0, min(y1, float(img_h)))
        x2 = max(0.0, min(x2, float(img_w)))
        y2 = max(0.0, min(y2, float(img_h)))
        if x2 <= x1 or y2 <= y1:
            continue
        xc = (x1 + x2) / 2.0 / float(img_w)
        yc = (y1 + y2) / 2.0 / float(img_h)
        bw = (x2 - x1) / float(img_w)
        bh = (y2 - y1) / float(img_h)
        lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

    label_path = labels_dir / f"{label_stem}.txt"
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    if seen_new or not (output_dir / f"{yolo_root.name}.yaml").is_file():
        _write_yolo_meta(yolo_root, output_dir, names)
    _ensure_yolo_splits_nonempty(yolo_root)


def export_voc_sample(
    image_path: Path, detection_result: dict[str, Any], output_dir: Path, artifact_stem: str | None = None
) -> None:
    voc_root = output_dir / "VOCdevkit" / "VOC2007"
    ann_dir = voc_root / "Annotations"
    img_dir = voc_root / "JPEGImages"
    ann_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)

    image = cv2.imread(str(image_path))
    if image is None:
        return
    height, width = image.shape[:2]
    depth = image.shape[2] if len(image.shape) > 2 else 1

    stem = artifact_stem or image_path.stem
    dest_image = img_dir / f"{stem}{image_path.suffix}"
    if not dest_image.is_file():
        shutil.copy2(image_path, dest_image)

    root = ET.Element("annotation")
    ET.SubElement(root, "folder").text = "JPEGImages"
    ET.SubElement(root, "filename").text = dest_image.name
    ET.SubElement(root, "path").text = str(dest_image)
    source = ET.SubElement(root, "source")
    ET.SubElement(source, "database").text = "AIDOR"
    size = ET.SubElement(root, "size")
    ET.SubElement(size, "width").text = str(width)
    ET.SubElement(size, "height").text = str(height)
    ET.SubElement(size, "depth").text = str(depth)
    ET.SubElement(root, "segmented").text = "0"

    for obj in detection_result.get("objects", []):
        if not obj.get("valid", False):
            continue
        label = obj.get("label", "unknown")
        x1, y1, x2, y2 = obj.get("bbox", [])
        xmin = max(0, int(round(x1)))
        ymin = max(0, int(round(y1)))
        xmax = min(width, int(round(x2)))
        ymax = min(height, int(round(y2)))
        if xmin >= xmax or ymin >= ymax:
            continue
        obj_el = ET.SubElement(root, "object")
        ET.SubElement(obj_el, "name").text = label
        bnd = ET.SubElement(obj_el, "bndbox")
        ET.SubElement(bnd, "xmin").text = str(xmin)
        ET.SubElement(bnd, "ymin").text = str(ymin)
        ET.SubElement(bnd, "xmax").text = str(xmax)
        ET.SubElement(bnd, "ymax").text = str(ymax)

    xml_path = ann_dir / f"{stem}.xml"
    ET.ElementTree(root).write(xml_path, encoding="utf-8", xml_declaration=True)


def export_json_sample(
    image_path: Path, detection_result: dict[str, Any], output_dir: Path, meta: dict, artifact_stem: str | None = None
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / f"{artifact_stem or image_path.stem}_result.json"
    payload = copy.deepcopy(detection_result)
    payload["debug_info"] = meta
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(out)
    return out


def save_detection_outputs(
    image_path: Path,
    detection_result: dict[str, Any],
    output_dir: Path,
    categories: list[str],
    output_formats: list[str],
    yolo_dataset_name: str,
    yolo_val_ratio: float,
    artifact_rel: str | None = None,
) -> dict[str, Any]:
    """保存所有选定格式的输出，返回路径信息。"""
    result: dict[str, Any] = {"annotated_path": None, "json_path": None}
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_stem = artifact_stem_for_rel(artifact_rel) if artifact_rel else image_path.stem

    if "annotated" in output_formats:
        annotated = draw_annotations(image_path, detection_result)
        if annotated is not None:
            result["annotated_path"] = save_annotated_image(
                image_path, annotated, output_dir, artifact_stem
            )

    if "voc" in output_formats:
        export_voc_sample(image_path, detection_result, output_dir, artifact_stem)
        result["voc"] = True

    if "yolo" in output_formats:
        export_yolo_sample(
            image_path,
            detection_result,
            output_dir,
            categories,
            yolo_dataset_name,
            yolo_val_ratio,
            artifact_stem,
            artifact_rel,
        )
        result["yolo"] = True

    # 始终写入 JSON，供 Web 编辑器加载审查（与 output_formats 无关）
    meta = {
        "original_image_path": str(image_path),
        "original_image_rel": artifact_rel or image_path.name,
        "artifact_stem": artifact_stem,
        "target_categories": categories,
        "detection_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    result["json_path"] = export_json_sample(
        image_path, detection_result, output_dir, meta, artifact_stem
    )

    return result
