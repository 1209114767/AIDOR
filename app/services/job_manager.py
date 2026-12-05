"""批量标注任务管理（支持多任务并行，线程安全）。"""
from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.services.detector import DetectParams, detect_image
from app.services.exporter import save_detection_outputs
from app.services.image_queue import rel_path_for, resolve_image_paths
from app.services.task_registry import TaskAlreadyRunningError, resolve_task_run_title, task_registry

logger = logging.getLogger("aidor.job")


class PendingQueueBusyError(Exception):
    """全量待标注队列已有任务在运行。"""


@dataclass
class JobState:
    job_id: str = ""
    running: bool = False
    paused: bool = False
    stop_requested: bool = False
    total: int = 0
    processed: int = 0
    success: int = 0
    skipped: int = 0
    current_file: str = ""
    current_rel_path: str = ""
    queue_mode: str = "pending"
    note: str = ""
    last_result: dict[str, Any] | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    registry_task_id: str = ""
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _pause_event: threading.Event = field(default_factory=threading.Event, repr=False)

    def __post_init__(self):
        self._pause_event.set()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "job_id": self.job_id,
                "running": self.running,
                "paused": self.paused,
                "total": self.total,
                "processed": self.processed,
                "success": self.success,
                "skipped": self.skipped,
                "current_file": self.current_file,
                "current_rel_path": self.current_rel_path,
                "queue_mode": self.queue_mode,
                "note": self.note,
                "last_result": self.last_result,
            }

    def push_event(self, event: dict[str, Any]) -> None:
        with self._lock:
            self.events.append(event)
            if len(self.events) > 500:
                self.events = self.events[-500:]

    def pop_events(self) -> list[dict[str, Any]]:
        with self._lock:
            ev = self.events[:]
            self.events.clear()
            return ev


@dataclass
class _JobInstance:
    state: JobState
    thread: threading.Thread | None = None


class AnnotationJobManager:
    def __init__(self) -> None:
        self._jobs: dict[str, _JobInstance] = {}
        self._finished: dict[str, tuple[dict[str, Any], float]] = {}
        self._lock = threading.Lock()

    @property
    def state(self) -> JobState:
        """兼容旧代码：返回首个运行中任务的状态，否则空状态。"""
        with self._lock:
            for inst in self._jobs.values():
                if inst.state.running:
                    return inst.state
            if self._jobs:
                return next(iter(self._jobs.values())).state
        return JobState()

    def _get_instance(self, job_id: str) -> _JobInstance | None:
        with self._lock:
            return self._jobs.get(job_id)

    def _remember_finished(self, job_id: str, state: JobState) -> None:
        snap = state.snapshot()
        snap["events"] = state.pop_events()
        with self._lock:
            self._finished[job_id] = (snap, time.time())
            cutoff = time.time() - 3600
            for old_id, (_, ts) in list(self._finished.items()):
                if ts < cutoff:
                    self._finished.pop(old_id, None)

    def list_job_ids(self, *, running_only: bool = False) -> list[str]:
        with self._lock:
            if running_only:
                return [jid for jid, inst in self._jobs.items() if inst.state.running]
            return list(self._jobs.keys())

    def start(
        self,
        input_dir: str,
        output_dir: str,
        params: DetectParams,
        output_formats: list[str],
        yolo_dataset_name: str,
        yolo_val_ratio: float,
        image_delay_seconds: float = 2.0,
        pending_only: bool = True,
        images: list[str] | None = None,
        job_id: str | None = None,
        client_task_id: str | None = None,
    ) -> dict[str, str] | None:
        jid = job_id or uuid.uuid4().hex[:12]
        state = JobState(job_id=jid)
        state.running = True
        state.queue_mode = "pending" if pending_only and not images else ("custom" if images else "all")

        if pending_only and not images:
            with self._lock:
                for inst in self._jobs.values():
                    if inst.state.running and inst.state.queue_mode == "pending":
                        raise PendingQueueBusyError("已有全量待标注任务正在运行，请等待完成或先停止")

        queue_label = len(images) if images else "待标注队列"
        annot_title, annot_meta = resolve_task_run_title(
            "annotate",
            f"批量标注 · {queue_label}",
            client_task_id,
            task_registry,
        )
        try:
            task_id = task_registry.begin_run(
                "annotate",
                annot_title,
                client_task_id=client_task_id,
                default_task_id=f"annot_{jid}",
                meta={"job_id": jid, "queue_mode": state.queue_mode, **annot_meta},
                stopper=lambda: self.stop(jid),
                message="启动中…",
            )
        except TaskAlreadyRunningError:
            state.running = False
            raise
        state.registry_task_id = task_id

        inst = _JobInstance(state=state)

        def run() -> None:
            reg_task_id = state.registry_task_id or f"annot_{jid}"
            try:
                root, files, rels = resolve_image_paths(
                    input_dir,
                    pending_only=pending_only,
                    images=images,
                    yolo_dataset_name=yolo_dataset_name,
                )
                state.total = len(files)
                task_registry.update(
                    reg_task_id,
                    message=f"共 {state.total} 张",
                    meta={
                        "job_id": jid,
                        "images": rels,
                        "total": state.total,
                        "queue_mode": state.queue_mode,
                        "processed": 0,
                        "success": 0,
                        "skipped": 0,
                    },
                )
                if not files:
                    prefix_hint = ""
                    if images:
                        prefix_hint = f"（指定 {len(images)} 条路径）"
                    elif pending_only:
                        prefix_hint = f"（input_dir={input_dir}）"
                    state.note = f"待标注列表为空{prefix_hint}" if pending_only else "未找到图像"
                    state.total = 0
                    task_registry.complete(reg_task_id, state.note)
                    return

                for idx, image_path in enumerate(files):
                    with state._lock:
                        if state.stop_requested:
                            state.note = "已停止"
                            break

                    while True:
                        with state._lock:
                            if not state.paused:
                                break
                        time.sleep(0.2)

                    with state._lock:
                        if state.stop_requested:
                            break

                    state.current_file = image_path.name
                    state.current_rel_path = rels[idx] if idx < len(rels) else rel_path_for(root, image_path)
                    state.note = "检测中…"
                    pct = round((idx / max(state.total, 1)) * 100, 1)
                    task_registry.update(
                        reg_task_id,
                        progress=pct,
                        message=f"{state.current_rel_path} ({idx + 1}/{state.total})",
                        meta={
                            "current_rel_path": state.current_rel_path,
                            "current_file": state.current_file,
                            "processed": state.processed,
                            "success": state.success,
                            "skipped": state.skipped,
                        },
                    )

                    if idx > 0 and image_delay_seconds > 0:
                        for _ in range(int(image_delay_seconds * 10)):
                            with state._lock:
                                if state.stop_requested:
                                    break
                            time.sleep(0.1)

                    detection = detect_image(
                        image_path,
                        params,
                        should_stop=lambda: state.stop_requested,
                    )
                    if not detection or detection.get("valid_object_count", 0) == 0:
                        state.skipped += 1
                        state.processed = idx + 1
                        state.push_event(
                            {
                                "type": "skip",
                                "job_id": jid,
                                "file": image_path.name,
                                "rel_path": state.current_rel_path,
                                "reason": "无有效目标",
                            }
                        )
                        continue

                    paths = save_detection_outputs(
                        image_path,
                        detection,
                        Path(output_dir),
                        params.categories,
                        output_formats,
                        yolo_dataset_name,
                        yolo_val_ratio,
                        artifact_rel=state.current_rel_path,
                    )
                    state.success += 1
                    state.processed = idx + 1
                    ann = paths.get("annotated_path")
                    web_url = None
                    if ann:
                        try:
                            rel_out = Path(ann).resolve().relative_to(Path(output_dir).resolve())
                            web_url = f"/files/output/{rel_out.as_posix()}"
                        except ValueError:
                            pass
                    state.last_result = {
                        "job_id": jid,
                        "file": image_path.name,
                        "rel_path": state.current_rel_path,
                        "objects": detection.get("valid_object_count", 0),
                        "annotated_path": str(ann) if ann else None,
                        "web_url": web_url,
                    }
                    state.push_event({"type": "success", **state.last_result})

            except Exception as e:
                logger.exception("批量标注异常 job=%s", jid)
                state.note = f"异常: {e}"
                task_registry.fail(reg_task_id, state.note)
            finally:
                with state._lock:
                    state.running = False
                    state.current_file = ""
                    state.current_rel_path = ""
                    if not state.note:
                        state.note = "完成"
                if state.stop_requested:
                    task_registry.update(reg_task_id, status="stopped", message=state.note or "已停止", progress=100.0)
                elif "异常" not in (state.note or ""):
                    task_registry.complete(
                        reg_task_id,
                        state.note or "完成",
                        meta={"success": state.success, "skipped": state.skipped, "processed": state.processed},
                    )
                with self._lock:
                    self._jobs.pop(jid, None)
                self._remember_finished(jid, state)

        thread = threading.Thread(target=run, daemon=True)
        inst.thread = thread
        with self._lock:
            self._jobs[jid] = inst
        thread.start()
        return {"job_id": jid, "task_id": task_id}

    def stop(self, job_id: str | None = None) -> None:
        if not job_id:
            return
        ids = [job_id]
        for jid in ids:
            inst = self._get_instance(jid)
            if not inst:
                continue
            with inst.state._lock:
                inst.state.stop_requested = True
                inst.state.paused = False
                inst.state._pause_event.set()
            reg_tid = inst.state.registry_task_id or f"annot_{jid}"
            task_registry.stop(reg_tid)

    def stop_all(self) -> None:
        for jid in self.list_job_ids(running_only=True):
            self.stop(jid)

    def pause(self, job_id: str | None = None) -> None:
        if not job_id:
            return
        inst = self._get_instance(job_id)
        if not inst:
            return
        with inst.state._lock:
            inst.state.paused = True
            inst.state._pause_event.clear()

    def resume(self, job_id: str | None = None) -> None:
        if not job_id:
            return
        inst = self._get_instance(job_id)
        if not inst:
            return
        with inst.state._lock:
            inst.state.paused = False
            inst.state._pause_event.set()

    def _aggregate_snapshot(self) -> dict[str, Any]:
        with self._lock:
            instances = list(self._jobs.values())

        jobs = [inst.state.snapshot() for inst in instances]
        running_jobs = [j for j in jobs if j.get("running")]
        primary = running_jobs[0] if running_jobs else (jobs[0] if jobs else None)

        all_events: list[dict[str, Any]] = []
        for inst in instances:
            all_events.extend(inst.state.pop_events())

        agg = {
            "running": bool(running_jobs),
            "running_count": len(running_jobs),
            "jobs": jobs,
            "primary_job_id": primary.get("job_id") if primary else None,
            "total": sum(j.get("total", 0) for j in running_jobs) or (primary or {}).get("total", 0),
            "processed": sum(j.get("processed", 0) for j in running_jobs),
            "success": sum(j.get("success", 0) for j in running_jobs),
            "skipped": sum(j.get("skipped", 0) for j in running_jobs),
            "current_file": (primary or {}).get("current_file", ""),
            "current_rel_path": (primary or {}).get("current_rel_path", ""),
            "queue_mode": (primary or {}).get("queue_mode", "pending"),
            "note": (primary or {}).get("note", "") if len(running_jobs) <= 1 else f"{len(running_jobs)} 个标注任务并行",
            "last_result": (primary or {}).get("last_result"),
            "events": all_events,
        }
        return agg

    def status(self, job_id: str | None = None) -> dict[str, Any]:
        if job_id:
            inst = self._get_instance(job_id)
            if not inst:
                with self._lock:
                    finished = self._finished.get(job_id)
                if finished:
                    snap = dict(finished[0])
                    snap.setdefault("running", False)
                    snap.setdefault("job_id", job_id)
                    snap.setdefault("events", [])
                    return snap
                return {"running": False, "job_id": job_id, "note": "任务不存在", "events": []}
            snap = inst.state.snapshot()
            snap["events"] = inst.state.pop_events()
            return snap
        return self._aggregate_snapshot()


job_manager = AnnotationJobManager()
