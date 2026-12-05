"""Ollama 视觉检测服务。"""
from __future__ import annotations

import base64
import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import requests

from app.config import TEMP_DIR, load_api_config
from app.services.prompt import generate_api_prompt

logger = logging.getLogger("aidor.detector")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass
class DetectParams:
    categories: list[str] = field(default_factory=lambda: ["object"])
    custom_prompt: str = ""
    x_offset: int = 0
    y_offset: int = 0
    box_scale_x: float = 1.0
    box_scale_y: float = 1.0


def list_image_files(input_dir: str | Path) -> list[Path]:
    root = Path(input_dir)
    files: list[Path] = []
    if not root.is_dir():
        return files
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            files.append(p)
    return files


def check_ollama_connection(retries: int = 3) -> tuple[bool, str]:
    cfg = load_api_config()
    endpoint = cfg.get("api_endpoint", "")
    health = endpoint.replace("/api/chat", "/api/tags")
    last_err = ""
    for attempt in range(retries):
        try:
            r = requests.get(health, timeout=20)
            r.raise_for_status()
            return True, f"Ollama 连接成功: {health}"
        except Exception as e:
            last_err = str(e)
            logger.warning("Ollama 连接尝试 %s/%s 失败: %s", attempt + 1, retries, e)
            if attempt < retries - 1:
                time.sleep(3)
    return False, last_err or "连接失败"


def _parse_json_response(content: str) -> dict[str, Any] | None:
    text = content.strip()
    if text.startswith("```json"):
        text = text[7:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()
    elif text.startswith("```"):
        text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()

    try:
        data = json.loads(text)
        if isinstance(data, dict) and "objects" in data:
            return data
    except json.JSONDecodeError:
        pass

    # 尝试从文本中提取 JSON 对象
    match = re.search(r"\{[\s\S]*\"objects\"[\s\S]*\}", text)
    if match:
        try:
            data = json.loads(match.group(0))
            if isinstance(data, dict) and "objects" in data:
                return data
        except json.JSONDecodeError:
            pass
    return None


def _scale_box_xywh(ax1, ay1, ax2, ay2, scale_x, scale_y):
    if scale_x == 1.0 and scale_y == 1.0:
        return ax1, ay1, ax2, ay2
    cx = (ax1 + ax2) / 2.0
    cy = (ay1 + ay2) / 2.0
    w = max(ax2 - ax1, 1.0) * scale_x
    h = max(ay2 - ay1, 1.0) * scale_y
    return cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0


def _postprocess_objects(
    detection_result: dict[str, Any],
    params: DetectParams,
    original_width: int,
    original_height: int,
    scaled_width: int,
    scaled_height: int,
    actual_scale: float,
) -> dict[str, Any]:
    objects = detection_result.get("objects", [])
    valid_objects = []
    target_categories_lower = {c.strip().lower() for c in params.categories}
    sx = (original_width / float(scaled_width)) if scaled_width else 1.0
    sy = (original_height / float(scaled_height)) if scaled_height else 1.0

    for obj in objects:
        bbox = obj.get("bbox", [])
        label = (obj.get("label") or "unknown").strip().lower()
        confidence = obj.get("confidence", 0.0)

        if label not in target_categories_lower:
            continue
        if len(bbox) != 4:
            continue

        try:
            x1s, y1s, x2s, y2s = map(float, bbox)
        except (TypeError, ValueError):
            continue

        likely_original_pixels = False
        if actual_scale > 1.0005:
            if (
                max(x1s, x2s) <= original_width + 2
                and max(y1s, y2s) <= original_height + 2
                and (
                    max(x1s, x2s) > scaled_width + 5
                    or max(y1s, y2s) > scaled_height + 5
                )
            ):
                likely_original_pixels = True

        if likely_original_pixels:
            x1s, y1s, x2s, y2s = _scale_box_xywh(
                x1s, y1s, x2s, y2s, params.box_scale_x, params.box_scale_y
            )
            x1 = int(round(x1s)) + params.x_offset
            y1 = int(round(y1s)) + params.y_offset
            x2 = int(round(x2s)) + params.x_offset
            y2 = int(round(y2s)) + params.y_offset
        else:
            x1s, y1s, x2s, y2s = _scale_box_xywh(
                x1s, y1s, x2s, y2s, params.box_scale_x, params.box_scale_y
            )
            x1s = max(0, min(x1s, float(scaled_width)))
            y1s = max(0, min(y1s, float(scaled_height)))
            x2s = max(x1s + 5, min(x2s, float(scaled_width)))
            y2s = max(y1s + 5, min(y2s, float(scaled_height)))
            x1 = int(round(x1s * sx)) + params.x_offset
            y1 = int(round(y1s * sy)) + params.y_offset
            x2 = int(round(x2s * sx)) + params.x_offset
            y2 = int(round(y2s * sy)) + params.y_offset

        x1 = max(0, min(x1, original_width))
        y1 = max(0, min(y1, original_height))
        x2 = max(x1 + 5, min(x2, original_width))
        y2 = max(y1 + 5, min(y2, original_height))

        if (x2 - x1) < 10 or (y2 - y1) < 10:
            continue

        original_label = next(
            (cat for cat in params.categories if cat.strip().lower() == label), label
        )
        valid_objects.append(
            {
                "label": original_label,
                "confidence": confidence,
                "bbox": [x1, y1, x2, y2],
                "valid": True,
            }
        )

    return {"objects": valid_objects, "valid_object_count": len(valid_objects)}


def detect_image(
    image_path: str | Path,
    params: DetectParams,
    should_stop: Callable[[], bool] | None = None,
) -> dict[str, Any] | None:
    """调用 Ollama 检测单张图像。JSON 解析失败时返回空结果（不再使用启发式假框）。"""
    image_path = Path(image_path)
    cfg = load_api_config()
    api_endpoint = cfg.get("api_endpoint")
    model_name = cfg.get("model")

    original_img = cv2.imread(str(image_path))
    if original_img is None:
        logger.error("无法读取图像: %s", image_path)
        return None

    original_height, original_width = original_img.shape[:2]
    max_dim = 2048
    if max(original_height, original_width) > max_dim:
        scale = max_dim / max(original_height, original_width)
        new_width = int(round(original_width * scale))
        new_height = int(round(original_height * scale))
        img = cv2.resize(original_img, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
        scaled_width, scaled_height = new_width, new_height
        actual_scale = original_width / new_width
    else:
        img = original_img.copy()
        scaled_width, scaled_height = original_width, original_height
        actual_scale = 1.0

    _, buffer = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 98])
    base64_image = base64.b64encode(buffer).decode("utf-8")

    prompt_text = generate_api_prompt(
        params.categories, scaled_width, scaled_height, params.custom_prompt
    )
    payload = {
        "model": model_name,
        "messages": [
            {"role": "user", "content": prompt_text, "images": [base64_image]}
        ],
        "temperature": 0.0,
        "stream": False,
    }
    headers = {"Content-Type": "application/json"}
    bearer = cfg.get("bearer_token", "")
    if bearer:
        headers["Authorization"] = f"Bearer {bearer}"

    max_retries = 3
    retry_delays = [60, 90, 120]
    response_content = ""

    for retry_count in range(max_retries):
        if should_stop and should_stop():
            logger.info("收到停止指令，中断检测")
            return {"objects": [], "valid_object_count": 0}
        try:
            timeout = 300 if retry_count == 0 else 420
            response = requests.post(
                api_endpoint, headers=headers, json=payload, timeout=timeout
            )
            response.raise_for_status()
            result = response.json()
            response_content = (result.get("message", {}).get("content") or "").strip()
            break
        except requests.exceptions.Timeout:
            if should_stop and should_stop():
                return {"objects": [], "valid_object_count": 0}
            if retry_count < max_retries - 1:
                time.sleep(retry_delays[retry_count])
            else:
                logger.error("API 请求超时")
                return {"objects": [], "valid_object_count": 0}
        except Exception as e:
            logger.error("API 请求失败: %s", e)
            return {"objects": [], "valid_object_count": 0}

    if not response_content:
        return {"objects": [], "valid_object_count": 0}

    detection_result = _parse_json_response(response_content)
    if not detection_result:
        logger.warning("模型未返回有效 JSON，跳过该图像（不使用启发式框）")
        return {"objects": [], "valid_object_count": 0}

    return _postprocess_objects(
        detection_result,
        params,
        original_width,
        original_height,
        scaled_width,
        scaled_height,
        actual_scale,
    )
