"""YOLO 模型推理测试（通过 wl-train-api /infer/detect）。"""
from __future__ import annotations

import logging
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import cv2

from app.services.exporter import draw_annotations, save_annotated_image
from app.services.train_client import TrainClient
from app.services.video_splitter import VIDEO_EXTENSIONS

logger = logging.getLogger("aidor.infer")


def _label_for_detection(det: dict[str, Any], categories: list[str]) -> str:
    if det.get("class_name"):
        return str(det["class_name"])
    if det.get("label"):
        return str(det["label"])
    cid = det.get("class_id")
    if cid is not None and categories:
        idx = int(cid)
        if 0 <= idx < len(categories):
            return categories[idx]
    if cid is not None:
        return str(cid)
    return "object"


def _norm_box_to_pixels(box: list[float], img_w: int, img_h: int) -> list[float]:
    if len(box) < 4:
        return [0.0, 0.0, float(img_w), float(img_h)]
    a, b, c, d = [float(v) for v in box[:4]]
    if max(a, b, c, d) <= 1.5:
        # xywh or xyxy normalized
        if c <= 1.0 and d <= 1.0 and (a + c <= 1.01 or b + d <= 1.01):
            if c < a or d < b:
                # cx, cy, w, h
                cx, cy, w, h = a, b, c, d
                x1 = (cx - w / 2) * img_w
                y1 = (cy - h / 2) * img_h
                x2 = (cx + w / 2) * img_w
                y2 = (cy + h / 2) * img_h
            else:
                x1, y1, x2, y2 = a * img_w, b * img_h, c * img_w, d * img_h
        else:
            x1, y1, x2, y2 = a * img_w, b * img_h, c * img_w, d * img_h
    else:
        x1, y1, x2, y2 = a, b, c, d
    x1 = max(0.0, min(x1, float(img_w)))
    y1 = max(0.0, min(y1, float(img_h)))
    x2 = max(0.0, min(x2, float(img_w)))
    y2 = max(0.0, min(y2, float(img_h)))
    if x2 <= x1:
        x2 = min(float(img_w), x1 + 1)
    if y2 <= y1:
        y2 = min(float(img_h), y1 + 1)
    return [x1, y1, x2, y2]


def parse_infer_response(
    raw: dict[str, Any],
    img_w: int,
    img_h: int,
    categories: list[str] | None = None,
) -> dict[str, Any]:
    cats = categories or []
    detections = raw.get("detections")
    if detections is None and isinstance(raw.get("results"), list):
        detections = raw["results"]
    if detections is None:
        detections = []

    objects: list[dict[str, Any]] = []
    for det in detections:
        if not isinstance(det, dict):
            continue
        label = _label_for_detection(det, cats)
        conf = float(det.get("confidence", det.get("conf", 0)) or 0)
        box = det.get("bbox") or det.get("box") or det.get("xyxy") or det.get("xywh")
        if not box:
            continue
        bbox = _norm_box_to_pixels(list(box), img_w, img_h)
        objects.append(
            {
                "label": label,
                "confidence": conf,
                "bbox": bbox,
                "valid": True,
            }
        )
    return {
        "objects": objects,
        "valid_object_count": len(objects),
        "raw": raw,
    }


def infer_image_file(
    client: TrainClient,
    image_path: Path,
    *,
    model: str,
    imgsz: int = 640,
    conf: float = 0.25,
    device: str = "",
    timeout_sec: int = 180,
    categories: list[str] | None = None,
    output_dir: Path | None = None,
    save_name: str | None = None,
) -> dict[str, Any]:
    if not image_path.is_file():
        raise FileNotFoundError(f"图像不存在: {image_path}")

    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"无法读取图像: {image_path.name}")
    h, w = img.shape[:2]

    raw = client.infer_detect(
        model=model,
        file_path=image_path,
        imgsz=imgsz,
        conf=conf,
        device=device,
        timeout_sec=timeout_sec,
    )
    detection = parse_infer_response(raw, w, h, categories)

    preview_rel = ""
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        annotated = draw_annotations(image_path, detection)
        if annotated is not None:
            name = save_name or f"{image_path.stem}_infer.jpg"
            out_path = output_dir / name
            cv2.imwrite(str(out_path), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            preview_rel = name

    return {
        "ok": True,
        "width": w,
        "height": h,
        "detection_count": detection["valid_object_count"],
        "objects": detection["objects"],
        "preview": preview_rel,
        "raw": raw,
    }


def infer_video_file(
    client: TrainClient,
    video_path: Path,
    *,
    model: str,
    output_root: Path,
    interval: int = 30,
    max_frames: int = 30,
    imgsz: int = 640,
    conf: float = 0.25,
    device: str = "",
    timeout_sec: int = 180,
    categories: list[str] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    if not video_path.is_file():
        raise FileNotFoundError(f"视频不存在: {video_path}")
    if video_path.suffix.lower() not in VIDEO_EXTENSIONS:
        raise ValueError(f"不支持的视频格式: {video_path.suffix}")

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    run_dir = output_root / run_id
    frames_dir = run_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"无法打开视频: {video_path.name}")

    step = max(1, int(interval))
    max_frames = max(1, min(int(max_frames), 120))
    frames_out: list[dict[str, Any]] = []
    total_detections = 0
    total = 0

    try:
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frame_idx = 0
        sampled = 0

        while sampled < max_frames:
            if should_stop and should_stop():
                break
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % step != 0:
                frame_idx += 1
                continue

            frame_name = f"frame_{frame_idx:06d}.jpg"
            frame_path = frames_dir / frame_name
            cv2.imwrite(str(frame_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

            try:
                if should_stop and should_stop():
                    break
                one = infer_image_file(
                    client,
                    frame_path,
                    model=model,
                    imgsz=imgsz,
                    conf=conf,
                    device=device,
                    timeout_sec=timeout_sec,
                    categories=categories,
                    output_dir=frames_dir,
                    save_name=f"annot_{frame_idx:06d}.jpg",
                )
            except Exception as e:
                logger.warning("帧 %s 推理失败: %s", frame_idx, e)
                one = {"ok": False, "detection_count": 0, "objects": [], "error": str(e), "preview": ""}

            count = int(one.get("detection_count") or 0)
            total_detections += count
            time_sec = round(frame_idx / src_fps, 2) if src_fps else 0
            preview = one.get("preview") or frame_name
            frames_out.append(
                {
                    "frame_index": frame_idx,
                    "time_sec": time_sec,
                    "detection_count": count,
                    "preview": preview,
                    "objects": one.get("objects") or [],
                    "error": one.get("error"),
                }
            )
            sampled += 1
            frame_idx += 1
    finally:
        cap.release()

    return {
        "ok": True,
        "run_id": run_id,
        "video_name": video_path.name,
        "sampled_frames": len(frames_out),
        "video_total_frames": total,
        "interval": step,
        "total_detections": total_detections,
        "frames": frames_out,
    }
