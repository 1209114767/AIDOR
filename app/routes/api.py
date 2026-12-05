"""FastAPI 路由。"""
from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
import uuid
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.config import (
    DATA_DIR,
    OUTPUT_DIR,
    TEMP_DIR,
    load_api_config,
    load_app_config,
    save_api_config,
    save_app_config,
)
from app.services.detector import DetectParams, check_ollama_connection, detect_image, list_image_files
from app.services.path_utils import ensure_under, safe_child
from app.services.image_queue import classify_images, clear_completed_annotations, clear_pending_images
from app.services.export_bundle import build_completed_export_zip
from app.services.annotation_store import load_annotation_result, save_manual_annotation
from app.services.exporter import save_detection_outputs
from app.services.job_manager import PendingQueueBusyError, job_manager
from app.services.train_client import TrainClient, build_yolo_zip
from app.services.automation_runner import run_automation_pipeline, stop_automation
from app.services.task_registry import (
    TaskAlreadyRunningError,
    ensure_unique_display_title,
    resolve_task_run_title,
    task_display_title,
    task_registry,
)
from app.services.batch_utils import image_matches_batch_prefix, yolo_dataset_for_batch
from app.services.model_infer import infer_image_file, infer_video_file
from app.services.produce_store import (
    build_batch_export_zip,
    clear_batches,
    delete_batch,
    import_image_files,
    import_zip_images,
    list_batch_images,
    list_batches,
    list_source_videos,
)
from queue import Queue

from app.services.video_splitter import (
    ExtractCancelled,
    default_batch_output_subdir,
    default_output_subdir,
    extract_frames,
    extract_single_video_streaming,
    extract_videos_batch,
    list_videos_in_dir,
    safe_stem,
)

logger = logging.getLogger("aidor.api")
router = APIRouter(prefix="/api")

IMAGE_UPLOAD_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_UPLOAD_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
ZIP_UPLOAD_EXTENSIONS = {".zip"}
MAX_IMAGE_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_ZIP_UPLOAD_BYTES = 1024 * 1024 * 1024
MAX_VIDEO_UPLOAD_BYTES = 4 * 1024 * 1024 * 1024
MAX_INFER_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024
UPLOAD_CHUNK_BYTES = 1024 * 1024


def _safe_child_path(root: Path, rel: str, *, must_exist: bool = False) -> Path:
    try:
        target = safe_child(root, rel)
    except ValueError as e:
        raise HTTPException(400, "非法路径")
    if must_exist and not target.exists():
        raise HTTPException(404, f"路径不存在: {rel}")
    return target


def _output_download_url(path: Path, output_dir: Path) -> str | None:
    try:
        rel = path.resolve().relative_to(output_dir.resolve())
    except ValueError:
        return None
    url = f"/files/output/{quote(rel.as_posix())}"
    if output_dir.resolve() != OUTPUT_DIR.resolve():
        url += f"?output_dir={quote(str(output_dir.resolve()))}"
    return url


def _require_upload_ext(file: UploadFile, allowed: set[str], label: str) -> str:
    suffix = Path(file.filename or "").suffix.lower()
    if not file.filename or suffix not in allowed:
        allowed_text = ", ".join(sorted(allowed))
        raise HTTPException(400, f"请上传{label}文件（支持: {allowed_text}）")
    return suffix


async def _read_upload_bytes(file: UploadFile, *, max_bytes: int, label: str) -> bytes:
    data = await file.read()
    if len(data) > max_bytes:
        raise HTTPException(413, f"{label}过大，最大允许 {max_bytes // 1024 // 1024} MB")
    return data


async def _save_upload_limited(file: UploadFile, dest: Path, *, max_bytes: int, label: str) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with open(dest, "wb") as out:
        while True:
            chunk = await file.read(UPLOAD_CHUNK_BYTES)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                out.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(413, f"{label}过大，最大允许 {max_bytes // 1024 // 1024} MB")
            out.write(chunk)
    return total


def _task_ids_for_train_job(job_id: str) -> list[str]:
    ids: list[str] = []
    for task in task_registry.list_tasks():
        if task.get("kind") != "train":
            continue
        meta = task.get("meta") or {}
        if meta.get("job_id") == job_id or task.get("id") == f"train_{job_id}":
            ids.append(str(task.get("id")))
    return ids


class ApiConfigUpdate(BaseModel):
    api_endpoint: str | None = None
    model: str | None = None
    bearer_token: str | None = None


class AppConfigUpdate(BaseModel):
    input_dir: str | None = None
    output_dir: str | None = None
    categories: list[str] | None = None
    custom_prompt: str | None = None
    x_offset: int | None = None
    y_offset: int | None = None
    box_scale_x: float | None = None
    box_scale_y: float | None = None
    output_formats: list[str] | None = None
    yolo_val_ratio: float | None = None
    yolo_dataset_name: str | None = None
    image_delay_seconds: float | None = None
    produce: dict[str, Any] | None = None
    train: dict[str, Any] | None = None
    automation: dict[str, Any] | None = None


class AnnotateControlRequest(BaseModel):
    job_id: str | None = None


class AnnotateStatusRequest(BaseModel):
    job_id: str | None = None


class TaskStopRequest(BaseModel):
    kinds: list[str] | None = None


class TaskCreateRequest(BaseModel):
    kind: str
    title: str
    status: str = "draft"
    meta: dict[str, Any] = Field(default_factory=dict)


class TaskUpdateRequest(BaseModel):
    title: str | None = None
    meta: dict[str, Any] | None = None


def _stop_task_side_effects(task_id: str) -> None:
    rec = task_registry.get(task_id)
    if not rec:
        return
    meta = rec.meta or {}
    kind = rec.kind

    job_id = meta.get("job_id")
    if kind == "annotate" and not job_id and task_id.startswith("annot_"):
        job_id = task_id.replace("annot_", "", 1)
    if job_id:
        job_manager.stop(job_id)

    run_id = meta.get("run_id")
    if kind == "automation":
        if not run_id and task_id.startswith("auto_"):
            run_id = task_id.replace("auto_", "", 1)
        if run_id:
            stop_automation(run_id, annotate_job_id=meta.get("annotate_job_id"))
        return

    train_job_id = meta.get("train_job_id") or meta.get("job_id")
    if kind == "train" and not train_job_id and task_id.startswith("train_"):
        train_job_id = task_id.replace("train_", "", 1)
    if kind == "train" and train_job_id:
        cfg = load_app_config()
        train_cfg = cfg.get("train") or {}
        server = train_cfg.get("server") or ""
        token = train_cfg.get("token") or ""
        if server and train_job_id:
            try:
                TrainClient(server, token).stop_job(train_job_id)
            except Exception as e:
                logger.warning("任务停止副作用失败 train_job=%s: %s", train_job_id, e)


class AnnotateStartRequest(BaseModel):
    input_dir: str | None = None
    output_dir: str | None = None
    categories: list[str] | None = None
    custom_prompt: str | None = None
    x_offset: int = 0
    y_offset: int = 0
    box_scale_x: float = 1.0
    box_scale_y: float = 1.0
    output_formats: list[str] | None = None
    yolo_val_ratio: float = 0.2
    yolo_dataset_name: str = "example"
    image_delay_seconds: float = 2.0
    pending_only: bool = True
    images: list[str] | None = None
    client_task_id: str | None = None


class SaveAnnotationRequest(BaseModel):
    image: str
    input_dir: str | None = None
    output_dir: str | None = None
    objects: list[dict[str, Any]] = Field(default_factory=list)
    categories: list[str] | None = None
    output_formats: list[str] | None = None
    yolo_val_ratio: float = 0.2
    yolo_dataset_name: str = "example"


class DetectOneRequest(BaseModel):
    image: str
    input_dir: str | None = None
    output_dir: str | None = None
    categories: list[str] | None = None
    custom_prompt: str = ""
    x_offset: int = 0
    y_offset: int = 0
    box_scale_x: float = 1.0
    box_scale_y: float = 1.0
    output_formats: list[str] | None = None
    yolo_val_ratio: float = 0.2
    yolo_dataset_name: str = "example"


class ClearQueueRequest(BaseModel):
    input_dir: str | None = None
    images: list[str] | None = None


class ExportCompletedRequest(BaseModel):
    input_dir: str | None = None
    images: list[str] | None = None
    format: str = "yolo"


class ProduceExportRequest(BaseModel):
    subdir: str
    input_dir: str | None = None


class ProduceClearRequest(BaseModel):
    input_dir: str | None = None
    subdir: str | None = None
    subdirs: list[str] | None = None


class TrainProxyRequest(BaseModel):
    server: str | None = None
    token: str | None = None


class CreateDatasetRequest(TrainProxyRequest):
    name: str
    task: str = "detect"
    names: list[str] = Field(default_factory=list)


class ImportYoloRequest(TrainProxyRequest):
    dataset_id: str
    dataset_name: str = "example"


class CreateJobRequest(TrainProxyRequest):
    dataset_id: str
    model: str
    output_dir: str
    task: str = "detect"
    epochs: int = 5
    imgsz: int = 640
    batch: int = 8
    device: str | int = ""
    lr0: float = 0.0001
    weight_decay: float = 0.0005
    workers: int = 0
    priority: int = 0
    yolo: dict[str, Any] = Field(default_factory=dict)
    extra_args: dict[str, Any] = Field(default_factory=dict)


class JobIdRequest(TrainProxyRequest):
    job_id: str
    client_task_id: str | None = None


def _train_client(req: TrainProxyRequest) -> TrainClient:
    cfg = load_app_config()
    train = cfg.get("train", {})
    server = req.server or train.get("server", "")
    token = req.token if req.token is not None else train.get("token", "")
    if not server:
        raise HTTPException(400, "未配置训练服务器地址")
    return TrainClient(server, token)


def _detect_params_from_cfg(cfg: dict, overrides: dict | None = None) -> DetectParams:
    o = overrides or {}
    cats = o.get("categories") or cfg.get("categories", ["object"])
    return DetectParams(
        categories=cats or ["object"],
        custom_prompt=str(o.get("custom_prompt") if o.get("custom_prompt") is not None else cfg.get("custom_prompt") or ""),
        x_offset=int(o.get("x_offset", cfg.get("x_offset", 0))),
        y_offset=int(o.get("y_offset", cfg.get("y_offset", 0))),
        box_scale_x=float(o.get("box_scale_x", cfg.get("box_scale_x", 1.0))),
        box_scale_y=float(o.get("box_scale_y", cfg.get("box_scale_y", 1.0))),
    )


@router.get("/health")
def health():
    ok, msg = check_ollama_connection(retries=1)
    return {"status": "ok", "ollama": ok, "message": msg}


@router.get("/config")
def get_config():
    return {"api": load_api_config(), "app": load_app_config()}


@router.put("/config/api")
def update_api_config(body: ApiConfigUpdate):
    cfg = load_api_config()
    for k, v in body.model_dump(exclude_none=True).items():
        cfg[k] = v
    save_api_config(cfg)
    return cfg


@router.put("/config/app")
def update_app_config(body: AppConfigUpdate):
    cfg = load_app_config()
    for k, v in body.model_dump(exclude_none=True).items():
        if k in ("train", "produce", "automation") and isinstance(v, dict):
            cfg.setdefault(k, {}).update(v)
        else:
            cfg[k] = v
    save_app_config(cfg)
    return cfg


@router.get("/images")
def get_images(input_dir: str | None = None):
    cfg = load_app_config()
    root = Path(input_dir or cfg.get("input_dir", str(DATA_DIR)))
    files = list_image_files(root)
    return {
        "input_dir": str(root),
        "count": len(files),
        "files": [str(f.relative_to(root)) if f.is_relative_to(root) else str(f) for f in files],
    }


@router.get("/images/queues")
def get_image_queues(input_dir: str | None = None):
    """返回待标注 / 已标注 双队列。"""
    return classify_images(input_dir)


@router.get("/tasks")
def list_tasks(active_only: bool = False):
    return {
        "tasks": task_registry.list_tasks(active_only=active_only),
        "running_count": task_registry.running_count(),
    }


@router.get("/tasks/stream")
async def tasks_stream():
    async def gen():
        while True:
            payload = {
                "tasks": task_registry.list_tasks(),
                "running_count": task_registry.running_count(),
            }
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
            if task_registry.running_count() == 0:
                await asyncio.sleep(2)
            else:
                await asyncio.sleep(1)

    return StreamingResponse(gen(), media_type="text/event-stream")


@router.post("/tasks/{task_id}/stop")
def stop_task(task_id: str):
    ok = task_registry.stop(task_id)
    _stop_task_side_effects(task_id)
    return {"stopped": ok}


@router.post("/tasks/create")
def create_task(body: TaskCreateRequest):
    kind = (body.kind or "").strip()
    if kind not in ("produce", "annotate", "train", "infer", "automation"):
        raise HTTPException(400, "无效的任务类型")
    title = (body.title or "").strip()
    if not title:
        raise HTTPException(400, "请填写任务名称")
    status = (body.status or "draft").strip()
    if status not in ("draft", "pending", "running"):
        status = "draft"
    if status == "running":
        raise HTTPException(400, "不能直接创建「运行中」任务，请使用草稿状态")
    if status == "pending":
        status = "draft"
    meta = dict(body.meta or {})
    unique_title = ensure_unique_display_title(task_registry, kind, meta.get("display_title") or title)
    meta["display_title"] = unique_title
    rec = task_registry.create(kind, unique_title, meta=meta)
    task_registry.update(rec.id, status=status, message="已创建" if status == "draft" else "等待中")
    rec = task_registry.get(rec.id)
    if not rec:
        raise HTTPException(500, "创建任务失败")
    return rec.snapshot()


@router.patch("/tasks/{task_id}")
def update_task(task_id: str, body: TaskUpdateRequest):
    rec = task_registry.get(task_id)
    if not rec:
        raise HTTPException(404, "任务不存在")
    if rec.status not in ("draft", "stopped", "completed", "failed"):
        raise HTTPException(400, "仅草稿或已结束任务可编辑配置")
    title = (body.title or "").strip() if body.title is not None else None
    if title == "":
        raise HTTPException(400, "任务名称不能为空")
    meta = dict(body.meta) if body.meta is not None else None
    if title is not None or (meta is not None and "display_title" in meta):
        candidate = (meta or {}).get("display_title") or title or task_display_title(rec)
        unique_title = ensure_unique_display_title(task_registry, rec.kind, candidate, exclude_id=task_id)
        if title is not None:
            title = unique_title
        if meta is None:
            meta = {}
        meta["display_title"] = unique_title
    task_registry.update(task_id, title=title, meta=meta)
    rec = task_registry.get(task_id)
    if not rec:
        raise HTTPException(404, "任务不存在")
    return rec.snapshot()


@router.delete("/tasks/{task_id}")
def delete_task(task_id: str):
    rec = task_registry.get(task_id)
    if not rec:
        raise HTTPException(404, "任务不存在")
    if rec.status in ("running", "pending"):
        task_registry.stop(task_id)
        _stop_task_side_effects(task_id)
    ok = task_registry.delete(task_id)
    return {"deleted": ok}


@router.post("/tasks/stop-all")
def stop_all_tasks(body: TaskStopRequest | None = None):
    kinds = body.kinds if body else None
    n = task_registry.stop_all(kinds)
    if not kinds or "annotate" in kinds:
        job_manager.stop_all()
    if not kinds or "automation" in kinds:
        stop_automation()
    return {"stopped_count": n}


def _watch_train_job(server: str, token: str, job_id: str, task_id: str) -> None:
    terminal = {"completed", "succeeded", "failed", "cancelled", "stopped", "deleted"}
    client = TrainClient(server, token or "")
    try:
        while True:
            st = client.get_job(job_id)
            status = (st.get("status") or "unknown").lower()
            progress = st.get("progress")
            msg = f"状态：{st.get('status', 'unknown')}"
            if progress is not None:
                msg += f" · {progress}%"
            task_registry.update(
                task_id,
                message=msg,
                progress=float(progress) if progress is not None else None,
            )
            if status in terminal:
                if status in {"completed", "succeeded", "success", "done"}:
                    task_registry.complete(task_id, msg, meta={"job_id": job_id, "status": status})
                else:
                    task_registry.fail(task_id, msg, meta={"job_id": job_id, "status": status})
                return
            time.sleep(5)
    except Exception as e:
        task_registry.fail(task_id, str(e))


@router.post("/images/clear-pending")
def clear_pending_queue(body: ClearQueueRequest):
    cfg = load_app_config()
    input_dir = body.input_dir or cfg.get("input_dir", str(DATA_DIR))
    info = classify_images(input_dir)
    count = len(body.images) if body.images is not None else info["counts"]["pending"]
    if count == 0:
        return {"deleted": [], "count": 0, "errors": []}
    return clear_pending_images(input_dir, body.images)


@router.post("/images/clear-completed")
def clear_completed_queue(body: ClearQueueRequest):
    cfg = load_app_config()
    input_dir = body.input_dir or cfg.get("input_dir", str(DATA_DIR))
    info = classify_images(input_dir)
    count = len(body.images) if body.images is not None else info["counts"]["completed"]
    if count == 0:
        return {"cleared": [], "count": 0, "errors": []}
    return clear_completed_annotations(input_dir, body.images)


@router.post("/images/export-completed")
def export_completed_queue(body: ExportCompletedRequest):
    """打包导出已标注结果（YOLO / JSON / 标注图 / VOC / 全部）。"""
    cfg = load_app_config()
    input_dir = body.input_dir or cfg.get("input_dir", str(DATA_DIR))
    output_dir = Path(cfg.get("output_dir", str(OUTPUT_DIR)))

    try:
        zip_path, count = build_completed_export_zip(
            input_dir,
            body.images,
            body.format,
        )
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e

    download_url = _output_download_url(zip_path, output_dir)

    return {
        "ok": True,
        "count": count,
        "format": body.format,
        "filename": zip_path.name,
        "path": str(zip_path),
        "download_url": download_url,
    }


@router.post("/annotate/start")
def start_annotation(body: AnnotateStartRequest):
    cfg = load_app_config()
    input_dir = body.input_dir or cfg.get("input_dir", str(DATA_DIR))
    output_dir = body.output_dir or cfg.get("output_dir", str(OUTPUT_DIR))
    output_formats = body.output_formats or cfg.get("output_formats", ["yolo", "annotated"])
    params = _detect_params_from_cfg(cfg, body.model_dump())

    try:
        started = job_manager.start(
            input_dir=input_dir,
            output_dir=output_dir,
            params=params,
            output_formats=output_formats,
            yolo_dataset_name=body.yolo_dataset_name or cfg.get("yolo_dataset_name", "example"),
            yolo_val_ratio=body.yolo_val_ratio,
            image_delay_seconds=body.image_delay_seconds,
            pending_only=body.pending_only,
            images=body.images,
            client_task_id=body.client_task_id,
        )
    except TaskAlreadyRunningError as e:
        raise HTTPException(409, str(e)) from e
    except PendingQueueBusyError as e:
        raise HTTPException(409, str(e)) from e
    if not started:
        raise HTTPException(500, "无法启动任务")
    job_id = started["job_id"]
    task_id = started["task_id"]
    snap = job_manager.status(job_id)
    return {
        "started": True,
        "job_id": job_id,
        "task_id": task_id,
        "pending_only": body.pending_only,
        "queue_total": snap.get("total", 0),
    }


@router.post("/annotate/stop")
def stop_annotation(body: AnnotateControlRequest | None = None):
    job_id = body.job_id if body else None
    if not job_id:
        raise HTTPException(400, "请指定要停止的标注任务（job_id）")
    snap = job_manager.status(job_id)
    if snap.get("note") == "任务不存在":
        raise HTTPException(404, "标注任务不存在或已结束")
    job_manager.stop(job_id)
    return {"stopped": True, "job_id": job_id}


@router.post("/annotate/pause")
def pause_annotation(body: AnnotateControlRequest | None = None):
    job_id = body.job_id if body else None
    if not job_id:
        raise HTTPException(400, "请指定要暂停的标注任务（job_id）")
    snap = job_manager.status(job_id)
    if not snap.get("running"):
        raise HTTPException(404, "标注任务不存在或未运行")
    job_manager.pause(job_id)
    return {"paused": True, "job_id": job_id}


@router.post("/annotate/resume")
def resume_annotation(body: AnnotateControlRequest | None = None):
    job_id = body.job_id if body else None
    if not job_id:
        raise HTTPException(400, "请指定要恢复的标注任务（job_id）")
    snap = job_manager.status(job_id)
    if not snap.get("running"):
        raise HTTPException(404, "标注任务不存在或未运行")
    job_manager.resume(job_id)
    return {"paused": False, "resumed": True, "job_id": job_id}


@router.get("/annotate/status")
def annotate_status(job_id: str | None = None):
    return job_manager.status(job_id)


@router.get("/annotate/stream")
async def annotate_stream(job_id: str | None = None):
    async def gen():
        while True:
            snap = job_manager.status(job_id)
            yield f"data: {json.dumps(snap, ensure_ascii=False)}\n\n"
            running = snap.get("running")
            if job_id:
                if not running:
                    break
            await asyncio.sleep(1)

    return StreamingResponse(gen(), media_type="text/event-stream")


@router.get("/annotate/result")
def get_annotation_result(
    image: str,
    input_dir: str | None = None,
    output_dir: str | None = None,
    yolo_dataset_name: str | None = None,
):
    try:
        return load_annotation_result(
            image,
            input_dir=input_dir,
            output_dir=output_dir,
            yolo_dataset_name=yolo_dataset_name,
        )
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.post("/annotate/save")
def save_annotation(body: SaveAnnotationRequest):
    cfg = load_app_config()
    categories = body.categories or cfg.get("categories", ["object"])
    formats = body.output_formats or cfg.get("output_formats", ["yolo", "annotated"])
    output_dir = Path(body.output_dir or cfg.get("output_dir", str(OUTPUT_DIR)))
    try:
        result = save_manual_annotation(
            body.image,
            body.objects,
            categories,
            formats,
            body.yolo_dataset_name or cfg.get("yolo_dataset_name", "example"),
            body.yolo_val_ratio,
            input_dir=body.input_dir,
            output_dir=output_dir,
        )
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    except ValueError as e:
        raise HTTPException(400, str(e)) from e

    paths = result["paths"]

    def _web_url(path) -> str | None:
        if not path:
            return None
        return _output_download_url(Path(path), output_dir)

    return {
        "ok": True,
        "detection": result["detection"],
        "paths": {k: str(v) if v else None for k, v in paths.items()},
        "web_urls": {
            "annotated": _web_url(paths.get("annotated_path")),
            "json": _web_url(paths.get("json_path")),
        },
    }


@router.post("/detect/one")
def detect_one(body: DetectOneRequest):
    cfg = load_app_config()
    input_dir = Path(body.input_dir or cfg.get("input_dir", str(DATA_DIR))).resolve()
    image_path = _safe_child_path(input_dir, body.image, must_exist=True)
    if not image_path.is_file():
        raise HTTPException(404, f"图像不存在: {body.image}")

    params = _detect_params_from_cfg(cfg, body.model_dump())
    detection = detect_image(image_path, params)
    output_dir = Path(body.output_dir or cfg.get("output_dir", str(OUTPUT_DIR)))
    formats = body.output_formats or cfg.get("output_formats", ["yolo", "annotated"])

    if not detection or detection.get("valid_object_count", 0) == 0:
        return {"ok": True, "skipped": True, "detection": detection or {"objects": [], "valid_object_count": 0}}

    paths = save_detection_outputs(
        image_path,
        detection,
        output_dir,
        params.categories,
        formats,
        body.yolo_dataset_name,
        body.yolo_val_ratio,
        artifact_rel=body.image,
    )
    def _web_url(path: Path | None) -> str | None:
        if not path:
            return None
        return _output_download_url(path, Path(output_dir))

    return {
        "ok": True,
        "skipped": False,
        "detection": detection,
        "paths": {k: str(v) if v else None for k, v in paths.items()},
        "web_urls": {
            "annotated": _web_url(paths.get("annotated_path")),
            "json": _web_url(paths.get("json_path")),
        },
    }


@router.post("/upload")
async def upload_images(files: list[UploadFile] = File(...), subdir: str = ""):
    cfg = load_app_config()
    root = Path(cfg.get("input_dir", str(DATA_DIR))).resolve()
    target = root
    if subdir:
        target = _safe_child_path(root, subdir)
    target.mkdir(parents=True, exist_ok=True)
    saved = []
    overwritten = []
    for f in files:
        if not f.filename:
            continue
        _require_upload_ext(f, IMAGE_UPLOAD_EXTENSIONS, "图片")
        dest = target / Path(f.filename).name
        if dest.exists():
            overwritten.append(str(dest.relative_to(root)))
        content = await _read_upload_bytes(f, max_bytes=MAX_IMAGE_UPLOAD_BYTES, label="图片")
        dest.write_bytes(content)
        saved.append(str(dest.relative_to(root)))
    return {"saved": saved, "count": len(saved), "overwritten": overwritten}


@router.post("/video/extract")
async def video_extract_frames(
    file: UploadFile = File(...),
    subdir: str = Form(""),
    mode: str = Form("interval"),
    interval: int = Form(30),
    seconds: float = Form(1.0),
    max_frames: int = Form(0),
    prefix: str = Form("frame"),
    input_dir: str = Form(""),
):
    """上传视频并按帧/时间间隔切分为图片，保存到输入目录。"""
    if not file.filename:
        raise HTTPException(400, "未选择视频文件")
    suffix = _require_upload_ext(file, VIDEO_UPLOAD_EXTENSIONS, "视频")

    cfg = load_app_config()
    root = Path(input_dir or cfg.get("input_dir", str(DATA_DIR))).resolve()
    stem = Path(file.filename).stem
    rel_subdir = (subdir or default_output_subdir(stem)).strip("/\\")
    try:
        target = safe_child(root, rel_subdir)
    except ValueError as e:
        raise HTTPException(400, "非法输出子目录")

    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    temp_video = TEMP_DIR / f"upload_{uuid.uuid4().hex[:12]}_{safe_stem(stem)}{suffix}"
    await _save_upload_limited(file, temp_video, max_bytes=MAX_VIDEO_UPLOAD_BYTES, label="视频")

    try:
        result = await asyncio.to_thread(
            extract_frames,
            temp_video,
            target,
            mode=mode,
            interval=interval,
            seconds=seconds,
            max_frames=max_frames,
            prefix=prefix or "frame",
        )
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    finally:
        if temp_video.is_file():
            temp_video.unlink(missing_ok=True)

    rel_files = [f"{rel_subdir}/{name}".replace("\\", "/") for name in result["files"]]
    return {
        "ok": True,
        "count": result["count"],
        "subdir": rel_subdir,
        "output_dir": str(target),
        "files": rel_files[:20],
        "files_truncated": len(rel_files) > 20,
        "total_files": len(rel_files),
        "video": result["video"],
        "source_fps": result["source_fps"],
        "total_frames": result["total_frames"],
        "frame_size": result["frame_size"],
        "step_frames": result["step_frames"],
    }


def _resolve_input_root(input_dir: str) -> Path:
    cfg = load_app_config()
    return Path(input_dir or cfg.get("input_dir", str(DATA_DIR))).resolve()


def _resolve_output_subdir(root: Path, subdir: str, default_rel: str) -> tuple[Path, str]:
    rel_subdir = (subdir or default_rel).strip("/\\")
    try:
        target = safe_child(root, rel_subdir)
    except ValueError as e:
        raise HTTPException(400, "非法输出子目录")
    return target, rel_subdir


def _resolve_scan_dir(root: Path, folder_path: str) -> Path:
    raw = (folder_path or "").strip()
    if not raw:
        raise HTTPException(400, "请填写文件夹路径")
    fp = Path(raw)
    if not fp.is_absolute():
        fp = (root / fp).resolve()
    else:
        fp = fp.resolve()
    try:
        fp = ensure_under(root, fp)
    except ValueError as e:
        raise HTTPException(400, "文件夹路径必须在输入目录下")
    if not fp.is_dir():
        raise HTTPException(404, f"目录不存在: {fp}")
    return fp


def _video_extract_form_defaults(
    mode: str,
    interval: int,
    seconds: float,
    max_frames: int,
    prefix: str,
) -> dict:
    return {
        "mode": mode,
        "interval": interval,
        "seconds": seconds,
        "max_frames": max_frames,
        "prefix": prefix or "frame",
    }


@router.post("/video/extract-batch")
async def video_extract_batch(
    files: list[UploadFile] = File(...),
    subdir: str = Form(""),
    folder_name: str = Form(""),
    mode: str = Form("interval"),
    interval: int = Form(30),
    seconds: float = Form(1.0),
    max_frames: int = Form(0),
    prefix: str = Form("frame"),
    input_dir: str = Form(""),
):
    """上传多个视频文件并批量切帧（常用于浏览器选择文件夹）。"""
    uploads = [f for f in files if f.filename]
    if not uploads:
        raise HTTPException(400, "未选择任何视频文件")

    root = _resolve_input_root(input_dir)
    batch_label = safe_stem(folder_name) or safe_stem(Path(uploads[0].filename).stem) or "batch"
    default_rel = default_batch_output_subdir(batch_label)
    batch_root, rel_subdir = _resolve_output_subdir(root, subdir, default_rel)
    opts = _video_extract_form_defaults(mode, interval, seconds, max_frames, prefix)

    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    temp_paths: list[Path] = []
    try:
        for idx, upload in enumerate(uploads):
            suffix = _require_upload_ext(upload, VIDEO_UPLOAD_EXTENSIONS, "视频")
            temp_video = TEMP_DIR / f"batch_{uuid.uuid4().hex[:12]}_{idx}_{safe_stem(upload.filename)}{suffix}"
            await _save_upload_limited(upload, temp_video, max_bytes=MAX_VIDEO_UPLOAD_BYTES, label="视频")
            temp_paths.append(temp_video)

        result = await asyncio.to_thread(
            extract_videos_batch,
            temp_paths,
            batch_root,
            root,
            **opts,
        )
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    finally:
        for p in temp_paths:
            if p.is_file():
                p.unlink(missing_ok=True)

    return {
        "ok": True,
        "subdir": result["batch_subdir"],
        "batch_subdir": result["batch_subdir"],
        "video_count": result["video_count"],
        "total_frames": result["total_frames"],
        "videos": [
            {
                "video": v["video"],
                "count": v["count"],
                "subdir": v["subdir"],
            }
            for v in result["videos"]
        ],
        "errors": result["errors"],
    }


@router.post("/video/extract-folder")
async def video_extract_folder(
    folder_path: str = Form(...),
    subdir: str = Form(""),
    recursive: bool = Form(True),
    mode: str = Form("interval"),
    interval: int = Form(30),
    seconds: float = Form(1.0),
    max_frames: int = Form(0),
    prefix: str = Form("frame"),
    input_dir: str = Form(""),
):
    """扫描服务器上输入目录内的文件夹，自动遍历其中所有视频并切帧。"""
    root = _resolve_input_root(input_dir)
    scan_dir = _resolve_scan_dir(root, folder_path)
    videos = list_videos_in_dir(scan_dir, recursive=recursive)
    if not videos:
        raise HTTPException(404, "该文件夹下未找到支持的视频文件")

    batch_label = safe_stem(scan_dir.name) or "folder"
    default_rel = default_batch_output_subdir(batch_label)
    batch_root, rel_subdir = _resolve_output_subdir(root, subdir, default_rel)
    opts = _video_extract_form_defaults(mode, interval, seconds, max_frames, prefix)

    try:
        result = await asyncio.to_thread(
            extract_videos_batch,
            videos,
            batch_root,
            root,
            **opts,
        )
    except ValueError as e:
        raise HTTPException(400, str(e)) from e

    return {
        "ok": True,
        "subdir": result["batch_subdir"],
        "batch_subdir": result["batch_subdir"],
        "folder_path": str(scan_dir),
        "found_videos": len(videos),
        "video_count": result["video_count"],
        "total_frames": result["total_frames"],
        "videos": [
            {
                "video": v["video"],
                "count": v["count"],
                "subdir": v["subdir"],
            }
            for v in result["videos"]
        ],
        "errors": result["errors"],
    }


@router.post("/video/extract-stream")
async def video_extract_stream(
    source_mode: str = Form("file"),
    file: UploadFile | None = File(None),
    files: list[UploadFile] = File(default=[]),
    folder_path: str = Form(""),
    folder_name: str = Form(""),
    subdir: str = Form(""),
    recursive: bool = Form(True),
    mode: str = Form("interval"),
    interval: int = Form(30),
    seconds: float = Form(1.0),
    max_frames: int = Form(0),
    prefix: str = Form("frame"),
    video_rel: str = Form(""),
    input_dir: str = Form(""),
    client_task_id: str = Form(""),
):
    """流式切帧：每保存一帧即推送 SSE，供前端实时预览。"""
    root = _resolve_input_root(input_dir)
    opts = _video_extract_form_defaults(mode, interval, seconds, max_frames, prefix)
    mode_key = (source_mode or "file").lower()
    temp_paths: list[Path] = []
    TEMP_DIR.mkdir(parents=True, exist_ok=True)

    if mode_key == "file":
        if not file or not file.filename:
            raise HTTPException(400, "未选择视频文件")
        suffix = _require_upload_ext(file, VIDEO_UPLOAD_EXTENSIONS, "视频")
        stem = Path(file.filename).stem
        default_rel = default_output_subdir(stem)
        batch_root, _rel_subdir = _resolve_output_subdir(root, subdir, default_rel)
        temp_video = TEMP_DIR / f"stream_{uuid.uuid4().hex[:12]}_{safe_stem(file.filename)}{suffix}"
        await _save_upload_limited(file, temp_video, max_bytes=MAX_VIDEO_UPLOAD_BYTES, label="视频")
        temp_paths.append(temp_video)

        def run_extract(on_event, should_cancel=None):
            return extract_single_video_streaming(
                temp_video,
                batch_root,
                root,
                on_event=on_event,
                should_cancel=should_cancel,
                **opts,
            )

    elif mode_key == "batch":
        uploads = [f for f in files if f.filename]
        if not uploads:
            raise HTTPException(400, "未选择任何视频文件")
        batch_label = safe_stem(folder_name) or safe_stem(Path(uploads[0].filename).stem) or "batch"
        default_rel = default_batch_output_subdir(batch_label)
        batch_root, _rel_subdir = _resolve_output_subdir(root, subdir, default_rel)
        for idx, upload in enumerate(uploads):
            suffix = _require_upload_ext(upload, VIDEO_UPLOAD_EXTENSIONS, "视频")
            temp_video = TEMP_DIR / f"stream_batch_{uuid.uuid4().hex[:12]}_{idx}_{safe_stem(upload.filename)}{suffix}"
            await _save_upload_limited(upload, temp_video, max_bytes=MAX_VIDEO_UPLOAD_BYTES, label="视频")
            temp_paths.append(temp_video)

        def run_extract(on_event, should_cancel=None):
            return extract_videos_batch(
                temp_paths,
                batch_root,
                root,
                on_event=on_event,
                should_cancel=should_cancel,
                **opts,
            )

    elif mode_key == "server":
        scan_dir = _resolve_scan_dir(root, folder_path)
        if video_rel.strip():
            try:
                target = safe_child(root, video_rel)
            except ValueError:
                raise HTTPException(400, "无效的视频路径")
            if not target.is_file():
                raise HTTPException(400, "无效的视频路径")
            server_videos = [target]
            batch_label = safe_stem(target.stem) or "video"
        else:
            server_videos = list_videos_in_dir(scan_dir, recursive=recursive)
            if not server_videos:
                raise HTTPException(404, "该文件夹下未找到支持的视频文件")
            batch_label = safe_stem(scan_dir.name) or "folder"
        default_rel = default_batch_output_subdir(batch_label)
        batch_root, _rel_subdir = _resolve_output_subdir(root, subdir, default_rel)

        def run_extract(on_event, should_cancel=None):
            return extract_videos_batch(
                server_videos,
                batch_root,
                root,
                on_event=on_event,
                should_cancel=should_cancel,
                **opts,
            )

    else:
        raise HTTPException(400, f"未知 source_mode: {source_mode}")

    event_queue: Queue = Queue()
    batch_label = _rel_subdir.replace("\\", "/")
    extract_meta = {"subdir": batch_label, "source_mode": mode_key}
    extract_title, title_meta = resolve_task_run_title(
        "produce",
        f"视频切帧 · {batch_label}",
        client_task_id,
        task_registry,
    )
    extract_meta.update(title_meta)
    extract_task_id = ""
    cancel_event = threading.Event()

    def _extract_stopper() -> None:
        cancel_event.set()

    def _should_cancel() -> bool:
        return cancel_event.is_set()

    try:
        extract_task_id = task_registry.begin_run(
            "produce",
            extract_title,
            client_task_id=client_task_id,
            default_task_id=f"produce_{uuid.uuid4().hex[:10]}",
            meta=extract_meta,
            stopper=_extract_stopper,
            message="切帧中…",
        )
    except TaskAlreadyRunningError as e:
        raise HTTPException(409, str(e)) from e

    def worker() -> None:
        try:
            def on_event(event: dict) -> None:
                if event.get("type") == "frame":
                    total = event.get("total") or event.get("index") or 0
                    idx = event.get("index") or event.get("count") or 0
                    pct = round((idx / max(total, 1)) * 100, 1) if total else None
                    task_registry.update(
                        extract_task_id,
                        message=f"已切 {idx} 帧 · {event.get('name') or ''}".strip(),
                        progress=pct,
                        meta={
                            "subdir": event.get("batch_subdir") or event.get("subdir") or batch_label,
                            "frame_count": idx,
                            "latest_frame": event.get("rel") or "",
                            "latest_frame_url": event.get("url") or "",
                        },
                    )
                event_queue.put(event)

            result = run_extract(on_event, _should_cancel)
            if cancel_event.is_set() or (isinstance(result, dict) and result.get("cancelled")):
                task_registry.update(
                    extract_task_id,
                    status="stopped",
                    message="已停止",
                    meta={"partial": True, "subdir": batch_label},
                )
                event_queue.put({"type": "error", "message": "切帧已取消"})
                return
            rec = task_registry.get(extract_task_id)
            if rec and rec.status == "stopped":
                event_queue.put({"type": "error", "message": "切帧已取消"})
                return
            count = 0
            subdir_final = batch_label
            if isinstance(result, dict):
                count = result.get("total_frames") or result.get("count") or 0
                subdir_final = result.get("batch_subdir") or result.get("subdir") or batch_label
            task_registry.complete(
                extract_task_id,
                f"切帧完成：{count} 张",
                meta={"count": count, "subdir": subdir_final},
            )
        except ExtractCancelled:
            task_registry.update(extract_task_id, status="stopped", message="已停止")
            event_queue.put({"type": "error", "message": "切帧已取消"})
        except Exception as e:
            logger.exception("流式切帧失败")
            event_queue.put({"type": "error", "message": str(e)})
            if cancel_event.is_set():
                task_registry.update(extract_task_id, status="stopped", message="已停止")
            else:
                task_registry.fail(extract_task_id, str(e))
        finally:
            for p in temp_paths:
                if p.is_file():
                    p.unlink(missing_ok=True)
            event_queue.put(None)

    asyncio.create_task(asyncio.to_thread(worker))

    async def gen():
        yield f"data: {json.dumps({'type': 'started', 'task_id': extract_task_id, 'subdir': batch_label}, ensure_ascii=False)}\n\n"
        while True:
            event = await asyncio.to_thread(event_queue.get)
            if event is None:
                break
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            if event.get("type") in ("done", "error"):
                break

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/produce/sources")
def produce_list_sources(
    folder_path: str = "",
    recursive: bool = True,
    input_dir: str | None = None,
):
    """列出待处理的原始视频数据源。"""
    cfg = load_app_config()
    root = Path(input_dir or cfg.get("input_dir", str(DATA_DIR))).resolve()
    try:
        sources = list_source_videos(root, folder_path=folder_path, recursive=recursive)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return {"input_dir": str(root), "count": len(sources), "sources": sources}


@router.get("/produce/batches")
def produce_list_batches(input_dir: str | None = None):
    cfg = load_app_config()
    root = Path(input_dir or cfg.get("input_dir", str(DATA_DIR))).resolve()
    batches = list_batches(root)
    return {"input_dir": str(root), "batches": batches}


@router.get("/produce/preview")
def produce_preview(
    subdir: str,
    input_dir: str | None = None,
    limit: int = 60,
    offset: int = 0,
):
    cfg = load_app_config()
    root = Path(input_dir or cfg.get("input_dir", str(DATA_DIR))).resolve()
    try:
        info = list_batch_images(root, subdir, limit=limit, offset=offset)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    except ValueError as e:
        raise HTTPException(400, str(e)) from e

    for img in info["images"]:
        img["url"] = f"/files/input/{quote(img['rel'])}?input_dir={quote(str(root))}"
    return info


@router.post("/produce/import-images")
async def produce_import_images(
    files: list[UploadFile] = File(...),
    subdir: str = Form(...),
    input_dir: str = Form(""),
):
    cfg = load_app_config()
    root = Path(input_dir or cfg.get("input_dir", str(DATA_DIR))).resolve()
    payload: list[tuple[str, bytes]] = []
    for f in files:
        if not f.filename:
            continue
        _require_upload_ext(f, IMAGE_UPLOAD_EXTENSIONS, "图片")
        payload.append((f.filename, await _read_upload_bytes(f, max_bytes=MAX_IMAGE_UPLOAD_BYTES, label="图片")))
    try:
        result = import_image_files(root, subdir, payload)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return {"ok": True, **result}


@router.post("/produce/import-zip")
async def produce_import_zip(
    file: UploadFile = File(...),
    subdir: str = Form(...),
    input_dir: str = Form(""),
):
    _require_upload_ext(file, ZIP_UPLOAD_EXTENSIONS, "Zip")
    cfg = load_app_config()
    root = Path(input_dir or cfg.get("input_dir", str(DATA_DIR))).resolve()
    try:
        result = import_zip_images(root, subdir, await _read_upload_bytes(file, max_bytes=MAX_ZIP_UPLOAD_BYTES, label="Zip"))
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    except zipfile.BadZipFile as e:
        raise HTTPException(400, "无效的 Zip 文件") from e
    return {"ok": True, **result}


@router.post("/produce/export")
def produce_export_batch(body: ProduceExportRequest):
    cfg = load_app_config()
    root = Path(body.input_dir or cfg.get("input_dir", str(DATA_DIR))).resolve()
    output_dir = Path(cfg.get("output_dir", str(OUTPUT_DIR)))
    exports_dir = output_dir / "exports"
    try:
        zip_path, count = build_batch_export_zip(root, body.subdir, exports_dir)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    except ValueError as e:
        raise HTTPException(400, str(e)) from e

    download_url = _output_download_url(zip_path, output_dir)

    return {
        "ok": True,
        "count": count,
        "subdir": body.subdir,
        "filename": zip_path.name,
        "download_url": download_url,
    }


@router.post("/produce/clear-batches")
def produce_clear_batches(body: ProduceClearRequest):
    """删除数据制作批次（永久删除目录内图片）。"""
    cfg = load_app_config()
    root = Path(body.input_dir or cfg.get("input_dir", str(DATA_DIR))).resolve()
    try:
        if body.subdir:
            info = delete_batch(root, body.subdir)
            return {
                "ok": True,
                "deleted": [body.subdir],
                "count": 1,
                "image_count": info.get("count", 0),
                "errors": [],
            }
        result = clear_batches(root, body.subdirs)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return {"ok": True, **result}


# --- wl-train-api 代理 ---

@router.post("/train/ping")
def train_ping(body: TrainProxyRequest):
    try:
        return _train_client(body).ping()
    except Exception as e:
        raise HTTPException(502, str(e)) from e


@router.post("/train/verify")
def train_verify(body: TrainProxyRequest):
    try:
        return _train_client(body).verify_key()
    except Exception as e:
        raise HTTPException(502, str(e)) from e


@router.post("/train/datasets")
def train_list_datasets(body: TrainProxyRequest):
    try:
        return _train_client(body).list_datasets()
    except Exception as e:
        raise HTTPException(502, str(e)) from e


@router.post("/train/datasets/create")
def train_create_dataset(body: CreateDatasetRequest):
    try:
        names = body.names or load_app_config().get("categories", ["object"])
        return _train_client(body).create_dataset(body.name, body.task, names)
    except Exception as e:
        raise HTTPException(502, str(e)) from e


@router.post("/train/datasets/import-yolo")
def train_import_yolo(body: ImportYoloRequest):
    cfg = load_app_config()
    output_dir = Path(cfg.get("output_dir", str(OUTPUT_DIR)))
    try:
        zip_path = build_yolo_zip(output_dir, body.dataset_name)
        return _train_client(body).import_yolo_zip(body.dataset_id, zip_path)
    except Exception as e:
        raise HTTPException(502, str(e)) from e


@router.post("/train/datasets/import-yolo-upload")
async def train_import_yolo_upload(
    file: UploadFile = File(...),
    dataset_id: str = Form(...),
    server: str = Form(""),
    token: str = Form(""),
):
    """从用户上传的 YOLO Zip 导入到远端 Dataset。"""
    _require_upload_ext(file, ZIP_UPLOAD_EXTENSIONS, "Zip")
    cfg = load_app_config()
    train = cfg.get("train", {})
    srv = server or train.get("server", "")
    tok = token if token else train.get("token", "")
    if not srv:
        raise HTTPException(400, "未配置训练服务器地址")
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = TEMP_DIR / f"yolo_upload_{uuid.uuid4().hex[:12]}.zip"
    try:
        await _save_upload_limited(file, zip_path, max_bytes=MAX_ZIP_UPLOAD_BYTES, label="Zip")
        return TrainClient(srv, tok).import_yolo_zip(dataset_id, zip_path)
    except Exception as e:
        raise HTTPException(502, str(e)) from e
    finally:
        zip_path.unlink(missing_ok=True)


@router.post("/train/jobs/create")
def train_create_job(body: CreateJobRequest):
    try:
        payload = {
            "dataset_id": body.dataset_id,
            "model": body.model,
            "task": body.task,
            "epochs": body.epochs,
            "imgsz": body.imgsz,
            "batch": body.batch,
            "device": body.device if body.device != "" else 0,
            "output_dir": body.output_dir,
            "priority": body.priority,
            "yolo": body.yolo,
            "extra_args": body.extra_args,
        }
        return _train_client(body).create_job(payload)
    except Exception as e:
        raise HTTPException(502, str(e)) from e


@router.post("/train/jobs/start")
def train_start_job(body: JobIdRequest):
    cfg = load_app_config()
    train_cfg = cfg.get("train") or {}
    server = body.server or train_cfg.get("server") or ""
    token = body.token if body.token is not None else train_cfg.get("token", "")
    task_id = f"train_{body.job_id}"

    def _train_stopper() -> None:
        try:
            _train_client(body).stop_job(body.job_id)
        except Exception as e:
            logger.warning("停止训练 Job 失败 job=%s: %s", body.job_id, e)

    train_title, train_meta = resolve_task_run_title(
        "train",
        f"训练 Job {body.job_id[:8]}…",
        body.client_task_id,
        task_registry,
    )
    try:
        task_id = task_registry.begin_run(
            "train",
            train_title,
            client_task_id=body.client_task_id,
            default_task_id=task_id,
            meta={"job_id": body.job_id, **train_meta},
            stopper=_train_stopper,
            message="启动中…",
        )
    except TaskAlreadyRunningError as e:
        raise HTTPException(409, str(e)) from e
    try:
        result = _train_client(body).start_job(body.job_id)
        threading.Thread(
            target=_watch_train_job,
            args=(server, token or "", body.job_id, task_id),
            daemon=True,
        ).start()
        return {**(result if isinstance(result, dict) else {"ok": True}), "task_id": task_id}
    except HTTPException:
        task_registry.fail(task_id, "训练启动失败")
        raise
    except Exception as e:
        task_registry.fail(task_id, str(e))
        raise HTTPException(502, str(e)) from e


@router.post("/train/jobs/stop")
def train_stop_job(body: JobIdRequest):
    try:
        result = _train_client(body).stop_job(body.job_id)
        for tid in _task_ids_for_train_job(body.job_id):
            task_registry.update(tid, status="stopped", message="已请求停止训练", meta={"job_id": body.job_id})
        return result
    except Exception as e:
        raise HTTPException(502, str(e)) from e


@router.post("/train/jobs/delete")
def train_delete_job(body: JobIdRequest):
    try:
        _train_client(body).delete_job(body.job_id)
        for tid in _task_ids_for_train_job(body.job_id):
            task_registry.update(tid, status="stopped", message="训练 Job 已删除", meta={"job_id": body.job_id})
        return {"deleted": True}
    except Exception as e:
        raise HTTPException(502, str(e)) from e


@router.post("/train/jobs/status")
def train_job_status(body: JobIdRequest):
    try:
        return _train_client(body).get_job(body.job_id)
    except Exception as e:
        raise HTTPException(502, str(e)) from e


@router.post("/train/jobs/logs")
def train_job_logs(body: JobIdRequest, offset: int = 0):
    try:
        return _train_client(body).tail_logs(body.job_id, offset)
    except Exception as e:
        raise HTTPException(502, str(e)) from e


def _infer_client(server: str = "", token: str = "") -> TrainClient:
    return _train_client(TrainProxyRequest(server=server or None, token=token or None))


@router.post("/infer/test-image")
async def infer_test_image(
    file: UploadFile = File(...),
    model: str = Form(...),
    server: str = Form(""),
    token: str = Form(""),
    imgsz: int = Form(640),
    conf: float = Form(0.25),
    device: str = Form(""),
    timeout_sec: int = Form(180),
    client_task_id: str = Form(""),
):
    if not model.strip():
        raise HTTPException(400, "请填写模型路径")
    cfg = load_app_config()
    categories = cfg.get("categories") or ["object"]
    run_id = f"img_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    cancel_event = threading.Event()
    infer_title, infer_meta = resolve_task_run_title(
        "infer",
        f"图像推理 · {file.filename or 'upload'}",
        client_task_id,
        task_registry,
    )
    try:
        infer_task_id = task_registry.begin_run(
            "infer",
            infer_title,
            client_task_id=client_task_id,
            default_task_id=f"infer_{run_id}",
            meta={"mode": "image", "filename": file.filename or "upload", "run_id": run_id, **infer_meta},
            stopper=cancel_event.set,
            message="推理中…",
        )
    except TaskAlreadyRunningError as e:
        raise HTTPException(409, str(e)) from e
    run_dir = TEMP_DIR / "infer" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    suffix = _require_upload_ext(file, IMAGE_UPLOAD_EXTENSIONS, "图片")
    upload_path = run_dir / f"upload{suffix}"
    try:
        await _save_upload_limited(file, upload_path, max_bytes=MAX_IMAGE_UPLOAD_BYTES, label="图片")
        client = _infer_client(server, token)
        if cancel_event.is_set():
            return {"cancelled": True, "task_id": infer_task_id, "run_id": run_id, "mode": "image"}
        result = infer_image_file(
            client,
            upload_path,
            model=model.strip(),
            imgsz=imgsz,
            conf=conf,
            device=device.strip(),
            timeout_sec=timeout_sec,
            categories=categories,
            output_dir=run_dir,
            save_name="preview.jpg",
        )
        preview = result.get("preview") or "preview.jpg"
        rec = task_registry.get(infer_task_id)
        if cancel_event.is_set() or (rec and rec.status == "stopped"):
            return {
                "cancelled": True,
                "task_id": infer_task_id,
                "run_id": run_id,
                "mode": "image",
            }
        task_registry.complete(
            infer_task_id,
            f"检出 {result.get('detection_count', 0)} 个目标",
            meta={
                "detection_count": result.get("detection_count", 0),
                "preview_url": f"/files/infer/{run_id}/{preview}",
                "run_id": run_id,
                "mode": "image",
            },
        )
        return {
            **result,
            "task_id": infer_task_id,
            "run_id": run_id,
            "preview_url": f"/files/infer/{run_id}/{preview}",
            "mode": "image",
        }
    except FileNotFoundError as e:
        task_registry.fail(infer_task_id, str(e))
        raise HTTPException(404, str(e)) from e
    except ValueError as e:
        task_registry.fail(infer_task_id, str(e))
        raise HTTPException(400, str(e)) from e
    except Exception as e:
        logger.exception("图像推理失败")
        task_registry.fail(infer_task_id, str(e))
        raise HTTPException(502, str(e)) from e


@router.post("/infer/test-video")
async def infer_test_video(
    file: UploadFile = File(...),
    model: str = Form(...),
    server: str = Form(""),
    token: str = Form(""),
    imgsz: int = Form(640),
    conf: float = Form(0.25),
    device: str = Form(""),
    timeout_sec: int = Form(180),
    interval: int = Form(30),
    max_frames: int = Form(30),
    client_task_id: str = Form(""),
):
    if not model.strip():
        raise HTTPException(400, "请填写模型路径")
    cfg = load_app_config()
    categories = cfg.get("categories") or ["object"]
    run_dir_root = TEMP_DIR / "infer"
    run_dir_root.mkdir(parents=True, exist_ok=True)
    suffix = _require_upload_ext(file, VIDEO_UPLOAD_EXTENSIONS, "视频")
    upload_path = run_dir_root / f"upload_{uuid.uuid4().hex[:12]}_{safe_stem(file.filename or 'video')}{suffix}"
    cancel_event = threading.Event()
    infer_title, infer_meta = resolve_task_run_title(
        "infer",
        f"视频推理 · {file.filename or 'video'}",
        client_task_id,
        task_registry,
    )
    try:
        infer_task_id = task_registry.begin_run(
            "infer",
            infer_title,
            client_task_id=client_task_id,
            default_task_id=f"infer_vid_{uuid.uuid4().hex[:10]}",
            meta={"mode": "video", "filename": file.filename or "video", **infer_meta},
            stopper=cancel_event.set,
            message="推理中…",
        )
    except TaskAlreadyRunningError as e:
        raise HTTPException(409, str(e)) from e
    try:
        await _save_upload_limited(file, upload_path, max_bytes=MAX_INFER_UPLOAD_BYTES, label="视频")
        client = _infer_client(server, token)
        result = infer_video_file(
            client,
            upload_path,
            model=model.strip(),
            output_root=run_dir_root,
            interval=interval,
            max_frames=max_frames,
            imgsz=imgsz,
            conf=conf,
            device=device.strip(),
            timeout_sec=timeout_sec,
            categories=categories,
            should_stop=cancel_event.is_set,
        )
        run_id = result["run_id"]
        for fr in result.get("frames") or []:
            preview = fr.get("preview") or ""
            if preview:
                fr["preview_url"] = f"/files/infer/{run_id}/frames/{preview}"
        upload_path.unlink(missing_ok=True)
        rec = task_registry.get(infer_task_id)
        if cancel_event.is_set() or (rec and rec.status == "stopped"):
            return {"cancelled": True, "task_id": infer_task_id, "mode": "video"}
        task_registry.complete(
            infer_task_id,
            f"采样 {result.get('sampled_frames', 0)} 帧 · 共 {result.get('total_detections', 0)} 个检测",
            meta={
                "sampled_frames": result.get("sampled_frames", 0),
                "total_detections": result.get("total_detections", 0),
                "run_id": run_id,
                "mode": "video",
                "preview_url": (result.get("frames") or [{}])[0].get("preview_url") or "",
                "frames": [
                    {
                        "frame_index": fr.get("frame_index"),
                        "preview_url": fr.get("preview_url"),
                        "detection_count": fr.get("detection_count", 0),
                    }
                    for fr in (result.get("frames") or [])
                ],
            },
        )
        return {**result, "task_id": infer_task_id, "mode": "video"}
    except FileNotFoundError as e:
        task_registry.fail(infer_task_id, str(e))
        raise HTTPException(404, str(e)) from e
    except ValueError as e:
        task_registry.fail(infer_task_id, str(e))
        raise HTTPException(400, str(e)) from e
    except Exception as e:
        logger.exception("视频推理失败")
        task_registry.fail(infer_task_id, str(e))
        raise HTTPException(502, str(e)) from e


@router.post("/automation/stop")
def automation_stop(run_id: str | None = None):
    stop_automation(run_id)
    return {"stopped": True, "run_id": run_id}


@router.post("/automation/run-stream")
async def automation_run_stream(
    config: str = Form(...),
    video: UploadFile | None = File(None),
    test_image: UploadFile | None = File(None),
    client_task_id: str = Form(""),
):
    try:
        cfg = json.loads(config)
    except json.JSONDecodeError as exc:
        raise HTTPException(400, "无效的配置 JSON") from exc

    steps = cfg.get("steps") or []
    if not steps:
        raise HTTPException(400, "请至少勾选一个自动化步骤")

    run_id = uuid.uuid4().hex[:12]
    temp_paths: list[Path] = []
    video_path: Path | None = None
    test_path: Path | None = None
    TEMP_DIR.mkdir(parents=True, exist_ok=True)

    step_labels = {"produce": "切帧", "annotate": "标注", "train": "训练", "test": "测试"}
    default_auto_title = "自动化 · " + "→".join(step_labels.get(s, s) for s in steps)
    auto_title, auto_meta = resolve_task_run_title(
        "automation",
        default_auto_title,
        client_task_id,
        task_registry,
    )

    def _auto_stopper() -> None:
        stop_automation(run_id)

    try:
        auto_task_id = task_registry.begin_run(
            "automation",
            auto_title,
            client_task_id=client_task_id,
            default_task_id=f"auto_{run_id}",
            meta={"run_id": run_id, "steps": steps, **auto_meta},
            stopper=_auto_stopper,
            message="运行中…",
        )
    except TaskAlreadyRunningError as e:
        raise HTTPException(409, str(e)) from e

    if video and video.filename:
        suffix = _require_upload_ext(video, VIDEO_UPLOAD_EXTENSIONS, "视频")
        video_path = TEMP_DIR / f"auto_video_{uuid.uuid4().hex[:12]}_{safe_stem(video.filename)}{suffix}"
        await _save_upload_limited(video, video_path, max_bytes=MAX_VIDEO_UPLOAD_BYTES, label="视频")
        temp_paths.append(video_path)
    if test_image and test_image.filename:
        suffix = _require_upload_ext(test_image, IMAGE_UPLOAD_EXTENSIONS, "图片")
        test_path = TEMP_DIR / f"auto_test_{uuid.uuid4().hex[:12]}_{safe_stem(test_image.filename)}{suffix}"
        await _save_upload_limited(test_image, test_path, max_bytes=MAX_IMAGE_UPLOAD_BYTES, label="图片")
        temp_paths.append(test_path)

    event_q: Queue = Queue()

    def on_event(ev: dict[str, Any]) -> None:
        event_q.put(ev)

    def worker() -> None:
        try:
            run_automation_pipeline(
                steps=steps,
                config=cfg,
                video_path=video_path,
                test_image_path=test_path,
                on_event=on_event,
                run_id=run_id,
                task_id=auto_task_id,
            )
        except Exception as e:
            if str(e) != "自动化已停止":
                event_q.put({"type": "error", "message": str(e)})
        finally:
            event_q.put({"type": "finished", "run_id": run_id})
            for p in temp_paths:
                p.unlink(missing_ok=True)

    threading.Thread(target=worker, daemon=True).start()

    async def gen():
        yield f"data: {json.dumps({'type': 'started', 'run_id': run_id, 'task_id': auto_task_id}, ensure_ascii=False)}\n\n"
        while True:
            item = await asyncio.to_thread(event_q.get)
            if item.get("type") == "finished":
                yield f"data: {json.dumps({'type': 'finished'}, ensure_ascii=False)}\n\n"
                break
            yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")
