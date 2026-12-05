"""流水线自动化：按步骤串联制作 → 标注 → 训练 → 测试（支持多实例并行）。"""
from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from app.config import DATA_DIR, OUTPUT_DIR, TEMP_DIR, load_app_config
from app.services.detector import DetectParams
from app.services.image_queue import classify_images
from app.services.job_manager import job_manager
from app.services.model_infer import infer_image_file
from app.services.batch_utils import image_matches_batch_prefix, yolo_dataset_for_batch
from app.services.task_registry import TaskAlreadyRunningError, resolve_task_run_title, task_registry
from app.services.train_client import TrainClient, build_yolo_zip
from app.services.video_splitter import default_output_subdir, extract_frames
from app.services.path_utils import safe_child

logger = logging.getLogger("aidor.automation")

EventCallback = Callable[[dict[str, Any]], None]


@dataclass
class AutomationController:
    stop_requested: bool = False
    task_id: str = ""
    annotate_job_id: str = ""
    train_job_id: str = ""
    train_client: TrainClient | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def request_stop(self) -> None:
        with self._lock:
            self.stop_requested = True

    def reset(self) -> None:
        with self._lock:
            self.stop_requested = False

    def should_stop(self) -> bool:
        with self._lock:
            return self.stop_requested


_automation_runs: dict[str, AutomationController] = {}
_automation_lock = threading.Lock()


def get_automation_controller(run_id: str | None = None) -> AutomationController | None:
    if not run_id:
        return None
    with _automation_lock:
        return _automation_runs.get(run_id)


def stop_automation(run_id: str | None = None, *, annotate_job_id: str | None = None) -> None:
    with _automation_lock:
        if run_id:
            targets = [run_id] if run_id in _automation_runs else []
        else:
            targets = list(_automation_runs.keys())
    for rid in targets:
        ctrl = get_automation_controller(rid)
        if ctrl:
            ctrl.request_stop()
            ajid = ctrl.annotate_job_id or annotate_job_id
            if ajid:
                job_manager.stop(ajid)
            tjid = ctrl.train_job_id
            client = ctrl.train_client
            if tjid and client:
                try:
                    client.stop_job(tjid)
                except Exception as e:
                    logger.warning("停止自动化训练 Job 失败 job=%s: %s", tjid, e)
                train_task_id = f"train_{tjid}"
                train_rec = task_registry.get(train_task_id)
                if train_rec and train_rec.status in ("running", "pending"):
                    task_registry.update(train_task_id, status="stopped", message="已停止")
        tid = ctrl.task_id if ctrl and ctrl.task_id else f"auto_{rid}"
        task_registry.stop(tid)
    if annotate_job_id:
        job_manager.stop(annotate_job_id)


# 兼容旧引用
automation_controller = AutomationController()


def _emit(cb: EventCallback | None, event: dict[str, Any]) -> None:
    if cb:
        cb(event)


def _check_stop(ctrl: AutomationController, cb: EventCallback | None) -> None:
    if ctrl.should_stop():
        _emit(cb, {"type": "log", "level": "warn", "message": "用户已请求停止流水线"})
        raise RuntimeError("自动化已停止")


def _wait_annotate_done(
    ctrl: AutomationController,
    cb: EventCallback | None,
    job_id: str,
    poll_sec: float = 1.0,
) -> dict[str, Any]:
    while True:
        _check_stop(ctrl, cb)
        snap = job_manager.status(job_id)
        if not snap.get("running"):
            return snap
        _emit(
            cb,
            {
                "type": "progress",
                "step": "annotate",
                "processed": snap.get("processed", 0),
                "total": snap.get("total", 0),
                "message": f"标注进度 {snap.get('processed', 0)}/{snap.get('total', 0)}",
            },
        )
        time.sleep(poll_sec)


def _wait_train_job(
    client: TrainClient,
    job_id: str,
    ctrl: AutomationController,
    cb: EventCallback | None,
    poll_sec: float = 5.0,
    max_wait_sec: int = 7200,
) -> dict[str, Any]:
    deadline = time.time() + max_wait_sec
    terminal = {"completed", "succeeded", "failed", "cancelled", "stopped"}
    last_status = "unknown"
    while time.time() < deadline:
        _check_stop(ctrl, cb)
        st = client.get_job(job_id)
        last_status = (st.get("status") or "unknown").lower()
        progress = st.get("progress")
        msg = f"训练状态：{st.get('status', 'unknown')}"
        if progress is not None:
            msg += f" · {progress}%"
        _emit(cb, {"type": "progress", "step": "train", "message": msg, "status": last_status})
        if last_status in terminal:
            return st
        time.sleep(poll_sec)
    raise TimeoutError(f"等待训练完成超时（{max_wait_sec}s），最近状态：{last_status}")


def _trained_model_path(status: dict[str, Any]) -> str:
    for key in ("best_model", "best_model_path", "model_path", "artifact_path", "weights_path"):
        value = status.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    artifacts = status.get("artifacts")
    if isinstance(artifacts, dict):
        for key in ("best", "best_model", "weights", "model"):
            value = artifacts.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""


def run_automation_pipeline(
    *,
    steps: list[str],
    config: dict[str, Any],
    video_path: Path | None = None,
    test_image_path: Path | None = None,
    on_event: EventCallback | None = None,
    run_id: str | None = None,
    task_id: str | None = None,
    client_task_id: str | None = None,
) -> dict[str, Any]:
    rid = run_id or uuid.uuid4().hex[:12]
    ctrl = AutomationController()
    with _automation_lock:
        _automation_runs[rid] = ctrl
    ctrl.reset()

    if not task_id:
        step_labels = {"produce": "切帧", "annotate": "标注", "train": "训练", "test": "测试"}
        default_auto_title = "自动化 · " + "→".join(step_labels.get(s, s) for s in steps)
        auto_title, auto_meta = resolve_task_run_title(
            "automation",
            default_auto_title,
            client_task_id,
            task_registry,
        )

        def _auto_stopper() -> None:
            stop_automation(rid)

        try:
            task_id = task_registry.begin_run(
                "automation",
                auto_title,
                client_task_id=client_task_id,
                default_task_id=f"auto_{rid}",
                meta={"run_id": rid, "steps": steps, **auto_meta},
                stopper=_auto_stopper,
                message="运行中…",
            )
        except TaskAlreadyRunningError:
            with _automation_lock:
                _automation_runs.pop(rid, None)
            raise
    ctrl.task_id = task_id or ""

    cfg = load_app_config()
    input_dir = Path(config.get("input_dir") or cfg.get("input_dir", str(DATA_DIR))).resolve()
    output_dir = Path(config.get("output_dir") or cfg.get("output_dir", str(OUTPUT_DIR))).resolve()
    train_cfg = cfg.get("train") or {}
    server = (config.get("train_server") or train_cfg.get("server") or "").strip()
    token = config.get("train_token") if config.get("train_token") is not None else train_cfg.get("token", "")
    model_path = (config.get("train_model") or train_cfg.get("wl_job_model") or "").strip()
    train_out = (config.get("train_out") or train_cfg.get("wl_job_out") or "").strip()

    summary: dict[str, Any] = {"steps_done": [], "batch_subdir": "", "run_id": rid}
    batch_subdir = (config.get("produce_subdir") or "").strip()
    prefix = (config.get("annotate_batch_prefix") or batch_subdir or "").strip().strip("/")
    annotate_job_id = ""

    try:
        if "train" in steps and "test" in steps and not config.get("wait_train_complete", True):
            raise ValueError("自动化包含「模型测试」时必须等待训练完成")

        if "produce" in steps:
            _check_stop(ctrl, on_event)
            task_registry.update(task_id, message="视频切帧中…", progress=5.0)
            _emit(on_event, {"type": "step", "step": "produce", "status": "start", "message": "开始视频切帧"})
            if not video_path or not video_path.is_file():
                raise ValueError("已勾选「视频切帧」但未提供视频文件")
            stem = video_path.stem
            batch_subdir = batch_subdir or default_output_subdir(stem)
            try:
                target = safe_child(input_dir, batch_subdir)
            except ValueError as exc:
                raise ValueError("非法批次子目录") from exc
            target.mkdir(parents=True, exist_ok=True)
            result = extract_frames(
                video_path,
                target,
                mode=config.get("produce_mode", "interval"),
                interval=int(config.get("produce_interval", 30)),
                seconds=float(config.get("produce_seconds", 1)),
                max_frames=int(config.get("produce_max_frames", 0)),
                prefix=str(config.get("produce_prefix", "frame")),
            )
            batch_subdir = batch_subdir.replace("\\", "/")
            summary["batch_subdir"] = batch_subdir
            summary["produce_count"] = result.get("count", 0)
            summary["steps_done"].append("produce")
            _emit(
                on_event,
                {
                    "type": "step",
                    "step": "produce",
                    "status": "done",
                    "message": f"切帧完成：{result.get('count', 0)} 张 → {batch_subdir}",
                },
            )
            task_registry.update(task_id, meta={"batch_subdir": batch_subdir, "produce_count": result.get("count", 0)})

        if "annotate" in steps:
            _check_stop(ctrl, on_event)
            task_registry.update(task_id, message="批量标注中…", progress=30.0)
            prefix = (config.get("annotate_batch_prefix") or batch_subdir or prefix or "").strip().strip("/")
            if "produce" not in steps and not prefix:
                raise ValueError("未指定标注批次：请填写「标注批次前缀」或勾选「视频切帧」步骤")
            queues = classify_images(str(input_dir))
            pending = queues.get("pending") or []
            if prefix:
                targets = [p for p in pending if image_matches_batch_prefix(p, prefix)]
            else:
                targets = pending
            if not targets:
                raise ValueError(f"没有待标注图片（批次前缀：{prefix or '全部'}，input_dir={input_dir}）")
            _emit(
                on_event,
                {
                    "type": "step",
                    "step": "annotate",
                    "status": "start",
                    "message": f"开始批量 AI 标注：{len(targets)} 张",
                },
            )
            params = DetectParams(
                categories=cfg.get("categories") or ["object"],
                custom_prompt=str(cfg.get("custom_prompt") or ""),
                x_offset=int(cfg.get("x_offset", 0)),
                y_offset=int(cfg.get("y_offset", 0)),
                box_scale_x=float(cfg.get("box_scale_x", 1.0)),
                box_scale_y=float(cfg.get("box_scale_y", 1.0)),
            )
            yolo_base = config.get("yolo_dataset_name") or cfg.get("yolo_dataset_name", "example")
            yolo_name = yolo_dataset_for_batch(prefix or batch_subdir, yolo_base)
            annotate_started = job_manager.start(
                input_dir=str(input_dir),
                output_dir=str(output_dir),
                params=params,
                output_formats=cfg.get("output_formats") or ["yolo", "annotated"],
                yolo_dataset_name=yolo_name,
                yolo_val_ratio=float(config.get("yolo_val_ratio", cfg.get("yolo_val_ratio", 0.2))),
                image_delay_seconds=float(config.get("image_delay_seconds", cfg.get("image_delay_seconds", 2))),
                pending_only=False,
                images=targets,
                client_task_id=None,
            )
            if not annotate_started:
                raise RuntimeError("无法启动批量标注")
            annotate_job_id = annotate_started["job_id"]
            ctrl.annotate_job_id = annotate_job_id
            summary["annotate_job_id"] = annotate_job_id
            task_registry.update(task_id, meta={"annotate_job_id": annotate_job_id, "annotate_total": len(targets)})
            snap = _wait_annotate_done(ctrl, on_event, annotate_job_id)
            note = str(snap.get("note") or "")
            if note == "任务不存在" or note.startswith("异常") or snap.get("stopped") or ctrl.should_stop():
                raise RuntimeError(f"批量标注未完成：{note or '已停止'}")
            if int(snap.get("success") or 0) <= 0:
                raise RuntimeError("批量标注未产生有效标注，已中止后续训练/测试")
            summary["annotate"] = {
                "processed": snap.get("processed", 0),
                "success": snap.get("success", 0),
                "skipped": snap.get("skipped", 0),
            }
            summary["steps_done"].append("annotate")
            _emit(
                on_event,
                {
                    "type": "step",
                    "step": "annotate",
                    "status": "done",
                    "message": f"标注完成：成功 {snap.get('success', 0)} · 跳过 {snap.get('skipped', 0)}",
                },
            )

        job_id = ""
        if "train" in steps:
            _check_stop(ctrl, on_event)
            task_registry.update(task_id, message="训练进行中…", progress=55.0)
            if not server:
                raise ValueError("未配置训练服务器地址")
            if not model_path:
                raise ValueError("未配置训练模型路径")
            client = TrainClient(server, token or "")
            ctrl.train_client = client
            _emit(on_event, {"type": "step", "step": "train", "status": "start", "message": "连接训练服务并导入 YOLO"})
            client.ping()
            ds_name = config.get("train_dataset_name") or cfg.get("yolo_dataset_name", "example")
            if prefix or batch_subdir:
                ds_name = yolo_dataset_for_batch(prefix or batch_subdir, ds_name)
            datasets = client.list_datasets()
            ds_id = ""
            for d in datasets or []:
                if d.get("name") == ds_name:
                    ds_id = d.get("id") or ""
                    break
            if not ds_id:
                created = client.create_dataset(ds_name, "detect", cfg.get("categories") or ["object"])
                ds_id = created.get("id") or ""
            if not ds_id:
                raise RuntimeError("无法获取或创建 Dataset")
            yolo_name = yolo_dataset_for_batch(prefix or batch_subdir, config.get("yolo_dataset_name") or cfg.get("yolo_dataset_name", "example"))
            zip_path = build_yolo_zip(output_dir, yolo_name)
            client.import_yolo_zip(ds_id, zip_path)
            _emit(on_event, {"type": "log", "message": f"YOLO 已导入 Dataset：{ds_name}"})
            payload = {
                "dataset_id": ds_id,
                "model": model_path,
                "task": "detect",
                "epochs": int(config.get("train_epochs", train_cfg.get("epochs", 5))),
                "imgsz": int(config.get("train_imgsz", train_cfg.get("imgsz", 640))),
                "batch": int(config.get("train_batch", train_cfg.get("batch", 8))),
                "device": train_cfg.get("device", "") or 0,
                "output_dir": train_out,
                "priority": 0,
                "yolo": {"workers": 0, "patience": 50},
                "extra_args": {},
            }
            job = client.create_job(payload)
            job_id = job.get("id") or ""
            if not job_id:
                raise RuntimeError("创建训练 Job 失败")
            ctrl.train_job_id = job_id
            train_task_id = f"train_{job_id}"
            train_task_id = task_registry.begin_run(
                "train",
                f"训练 Job {job_id[:8]}…",
                default_task_id=train_task_id,
                meta={
                    "job_id": job_id,
                    "source": "automation",
                    "automation_id": task_id,
                    "parent_task_id": task_id,
                },
                stopper=lambda jid=job_id, c=client: c.stop_job(jid),
            )
            try:
                client.start_job(job_id)
            except Exception:
                task_registry.fail(train_task_id, "训练启动失败", meta={"job_id": job_id})
                raise
            summary["train_job_id"] = job_id
            task_registry.update(task_id, meta={"train_job_id": job_id})
            _emit(on_event, {"type": "log", "message": f"训练 Job 已启动：{job_id}"})
            trained_model = ""
            if config.get("wait_train_complete", True):
                st = _wait_train_job(client, job_id, ctrl, on_event)
                summary["train_status"] = st.get("status")
                st_lower = (st.get("status") or "").lower()
                if st_lower in ("completed", "succeeded", "success", "done"):
                    trained_model = _trained_model_path(st)
                    task_registry.complete(
                        train_task_id,
                        f"状态：{st.get('status', 'unknown')}",
                        meta={"job_id": job_id, "status": st.get("status")},
                    )
                elif st_lower in ("failed", "cancelled", "stopped"):
                    task_registry.fail(
                        train_task_id,
                        f"状态：{st.get('status', 'unknown')}",
                        meta={"job_id": job_id, "status": st.get("status")},
                    )
                    _emit(
                        on_event,
                        {
                            "type": "step",
                            "step": "train",
                            "status": "failed",
                            "message": f"训练失败或已停止：{st.get('status', 'unknown')}",
                        },
                    )
                    raise RuntimeError(f"训练失败或已停止：{st.get('status', 'unknown')}")
            summary["steps_done"].append("train")
            if trained_model:
                model_path = trained_model
                summary["trained_model"] = trained_model
            elif config.get("wait_train_complete", True):
                _emit(on_event, {"type": "log", "level": "warn", "message": "训练服务未返回新模型路径，测试将继续使用配置模型"})
            _emit(
                on_event,
                {
                    "type": "step",
                    "step": "train",
                    "status": "done",
                    "message": f"训练步骤完成 · Job {job_id}",
                },
            )

        if "test" in steps:
            _check_stop(ctrl, on_event)
            task_registry.update(task_id, message="模型测试中…", progress=85.0)
            if not server:
                raise ValueError("未配置训练服务器地址")
            if not model_path:
                raise ValueError("未配置模型路径")
            if not test_image_path or not test_image_path.is_file():
                raise ValueError("已勾选「模型测试」但未提供测试图片")
            client = TrainClient(server, token or "")
            _emit(on_event, {"type": "step", "step": "test", "status": "start", "message": "开始模型推理测试"})
            run_dir = TEMP_DIR / "infer" / f"auto_{int(time.time())}"
            run_dir.mkdir(parents=True, exist_ok=True)
            one = infer_image_file(
                client,
                test_image_path,
                model=model_path,
                imgsz=int(config.get("test_imgsz", 640)),
                conf=float(config.get("test_conf", 0.25)),
                categories=cfg.get("categories") or ["object"],
                output_dir=run_dir,
                save_name="preview.jpg",
            )
            preview = one.get("preview") or "preview.jpg"
            run_id_infer = run_dir.name
            summary["test"] = {
                "detection_count": one.get("detection_count", 0),
                "preview_url": f"/files/infer/{run_id_infer}/{preview}",
            }
            task_registry.update(
                task_id,
                meta={"test_preview_url": summary["test"]["preview_url"], "test_detection_count": one.get("detection_count", 0)},
            )
            summary["steps_done"].append("test")
            _emit(
                on_event,
                {
                    "type": "step",
                    "step": "test",
                    "status": "done",
                    "message": f"测试完成：检出 {one.get('detection_count', 0)} 个目标",
                    "preview_url": summary["test"]["preview_url"],
                },
            )

        task_registry.complete(task_id, "流水线已全部完成", meta=summary)
        _emit(on_event, {"type": "done", "summary": summary, "message": "自动化流水线已全部完成"})
        return summary
    except Exception as e:
        if ctrl.should_stop() or str(e) == "自动化已停止":
            task_registry.update(task_id, status="stopped", message="已停止")
            if ctrl.train_job_id:
                train_task_id = f"train_{ctrl.train_job_id}"
                train_rec = task_registry.get(train_task_id)
                if train_rec and train_rec.status in ("running", "pending"):
                    task_registry.update(train_task_id, status="stopped", message="已停止")
        else:
            task_registry.fail(task_id, str(e))
        _emit(on_event, {"type": "error", "message": str(e)})
        raise
    finally:
        with _automation_lock:
            _automation_runs.pop(rid, None)
