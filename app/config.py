"""项目路径与配置（Linux 友好，无硬编码 Windows 路径）。"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = Path(os.environ.get("AIDOR_CONFIG_DIR", PROJECT_ROOT / "config")).resolve()
WEB_DIR = PROJECT_ROOT / "web"
VAR_DIR = Path(os.environ.get("AIDOR_VAR_DIR", PROJECT_ROOT / "var")).resolve()
DATA_DIR = VAR_DIR / "data"
OUTPUT_DIR = VAR_DIR / "output"
TEMP_DIR = VAR_DIR / "temp"
LOGS_DIR = VAR_DIR / "logs"

for d in (CONFIG_DIR, WEB_DIR, DATA_DIR, OUTPUT_DIR, TEMP_DIR, LOGS_DIR):
    d.mkdir(parents=True, exist_ok=True)

API_CONFIG_PATH = CONFIG_DIR / "api_config.json"
APP_CONFIG_PATH = CONFIG_DIR / "app_config.json"
TASKS_HISTORY_PATH = CONFIG_DIR / "tasks_history.json"

DEFAULT_API_CONFIG = {
    "api_endpoint": "http://127.0.0.1:11434/api/chat",
    "model": "your-vision-model",
    "bearer_token": "",
}

DEFAULT_APP_CONFIG = {
    "input_dir": str(DATA_DIR),
    "output_dir": str(OUTPUT_DIR),
    "categories": ["object"],
    "custom_prompt": "边界框紧贴目标（包含上下左右）边缘，不要包含背景，忽略轻微遮挡部分",
    "x_offset": 0,
    "y_offset": 0,
    "box_scale_x": 1.0,
    "box_scale_y": 1.0,
    "output_formats": ["yolo", "annotated"],
    "yolo_val_ratio": 0.2,
    "yolo_dataset_name": "example",
    "image_delay_seconds": 2,
    "produce": {
        "subdir": "",
        "video_mode": "interval",
        "video_interval": 30,
        "video_seconds": 1.0,
        "video_max_frames": 0,
        "video_prefix": "frame",
        "video_source_mode": "file",
        "video_server_dir": "",
        "video_server_recursive": True,
    },
    "train": {
        "server": "http://127.0.0.1:8000",
        "token": "",
        "task": "detect",
        "model": "model.pt",
        "epochs": 5,
        "imgsz": 640,
        "batch": 8,
        "device": "",
        "lr0": 0.0001,
        "weight_decay": 0.0005,
        "workers": 8,
        "project": "aidor-train",
        "name": "exp",
        "wl_job_model": "/path/to/model.pt",
        "wl_job_out": "/path/to/output",
    },
}


def _load_json(path: Path, default: dict) -> dict:
    if not path.is_file():
        path.write_text(json.dumps(default, ensure_ascii=False, indent=2), encoding="utf-8")
        return default.copy()
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    merged = default.copy()
    merged.update(data)
    return merged


def load_api_config() -> dict[str, Any]:
    cfg = _load_json(API_CONFIG_PATH, DEFAULT_API_CONFIG)
    if os.environ.get("API_ENDPOINT"):
        cfg["api_endpoint"] = os.environ["API_ENDPOINT"]
    if os.environ.get("MODEL_NAME"):
        cfg["model"] = os.environ["MODEL_NAME"]
    if os.environ.get("BEARER_TOKEN"):
        cfg["bearer_token"] = os.environ["BEARER_TOKEN"]
    return cfg


def save_api_config(cfg: dict[str, Any]) -> None:
    with open(API_CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)


def load_app_config() -> dict[str, Any]:
    return _load_json(APP_CONFIG_PATH, DEFAULT_APP_CONFIG)


def save_app_config(cfg: dict[str, Any]) -> None:
    with open(APP_CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
