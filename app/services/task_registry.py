"""全局任务注册表 — 支持多任务并行追踪与 JSON 持久化。"""
from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

from app.config import TASKS_HISTORY_PATH

logger = logging.getLogger("aidor.tasks")

TaskStopper = Callable[[], None]

_ACTIVE_STATUSES = frozenset({"running", "pending"})
_REUSE_FOR_RUN_STATUSES = frozenset({"draft", "pending", "completed", "failed", "stopped"})

_RUN_META_KEYS = (
    "job_id",
    "run_id",
    "processed",
    "success",
    "skipped",
    "current_rel_path",
    "current_file",
    "count",
    "frame_count",
    "latest_frame",
    "latest_frame_url",
    "preview_url",
    "detection_count",
    "annotate_job_id",
    "train_job_id",
)


class TaskAlreadyRunningError(RuntimeError):
    """任务已在运行中，不可重复启动。"""

    pass

_KIND_TITLE_PREFIX = {
    "produce": "视频切帧",
    "annotate": "批量标注",
    "train": "训练",
    "infer": "推理",
    "automation": "自动化",
}

_TITLE_STRIP_PREFIXES = (
    "视频切帧 · ",
    "批量标注 · ",
    "训练 Job ",
    "训练 · ",
    "图像推理 · ",
    "视频推理 · ",
    "自动化 · ",
)


def resolve_task_run_title(
    kind: str,
    default_title: str,
    client_task_id: str | None,
    registry: "TaskRegistry",
) -> tuple[str, dict[str, Any]]:
    """复用 client_task_id 时保留用户 display_title，避免运行时标题覆盖任务名。"""
    cid = (client_task_id or "").strip()
    rec = registry.get(cid) if cid else None
    if not rec or rec.kind != kind:
        return default_title, {}
    display = (rec.meta or {}).get("display_title")
    if not display:
        for prefix in _TITLE_STRIP_PREFIXES:
            if rec.title.startswith(prefix):
                display = rec.title[len(prefix) :].strip()
                break
    if not display or display == rec.id:
        return default_title, {}
    prefix = _KIND_TITLE_PREFIX.get(kind, "任务")
    return f"{prefix} · {display}", {"display_title": display}


def task_display_title(rec: "TaskRecord") -> str:
    display = (rec.meta or {}).get("display_title")
    if isinstance(display, str) and display.strip():
        return display.strip()
    title = rec.title or ""
    for prefix in _TITLE_STRIP_PREFIXES:
        if title.startswith(prefix):
            stripped = title[len(prefix) :].strip()
            if stripped and stripped != rec.id:
                return stripped
    if title.strip() and title.strip() != rec.id:
        return title.strip()
    return rec.id


def ensure_unique_display_title(
    registry: "TaskRegistry",
    kind: str,
    title: str,
    exclude_id: str | None = None,
) -> str:
    candidate = (title or "").strip()
    if not candidate:
        return candidate
    exclude = (exclude_id or "").strip()
    with registry._lock:
        used = {
            task_display_title(t).lower()
            for t in registry._tasks.values()
            if t.kind == kind and t.id != exclude
        }
    if candidate.lower() not in used:
        return candidate
    n = 2
    while f"{candidate} ({n})".lower() in used:
        n += 1
    return f"{candidate} ({n})"


@dataclass
class TaskRecord:
    id: str
    kind: str
    title: str
    status: str = "running"
    progress: float = 0.0
    message: str = ""
    meta: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    _stopper: TaskStopper | None = field(default=None, repr=False)

    def snapshot(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "title": self.title,
            "status": self.status,
            "progress": self.progress,
            "message": self.message,
            "meta": self.meta,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class TaskRegistry:
    def __init__(self, max_history: int = 500) -> None:
        self._lock = threading.Lock()
        self._tasks: dict[str, TaskRecord] = {}
        self._max_history = max_history
        self._persist_lock = threading.Lock()
        self._persist_timer: threading.Timer | None = None
        self._load_from_disk()

    def create(
        self,
        kind: str,
        title: str,
        *,
        task_id: str | None = None,
        meta: dict[str, Any] | None = None,
        stopper: TaskStopper | None = None,
    ) -> TaskRecord:
        tid = task_id or uuid.uuid4().hex[:12]
        rec = TaskRecord(
            id=tid,
            kind=kind,
            title=title,
            meta=dict(meta or {}),
            _stopper=stopper,
        )
        with self._lock:
            self._tasks[tid] = rec
            self._prune_locked()
        self._persist(force=True)
        return rec

    def restart_for_run(
        self,
        task_id: str,
        title: str,
        *,
        meta: dict[str, Any] | None = None,
        stopper: TaskStopper | None = None,
        message: str = "运行中…",
    ) -> TaskRecord | None:
        with self._lock:
            rec = self._tasks.get(task_id)
            if not rec:
                return None
            rec.title = title.strip() or rec.title
            rec.status = "running"
            rec.progress = 0.0
            rec.message = message
            if meta:
                rec.meta.update(meta)
            for key in _RUN_META_KEYS:
                rec.meta.pop(key, None)
            rec._stopper = stopper
            rec.updated_at = time.time()
        self._persist(force=True)
        return rec

    def begin_run(
        self,
        kind: str,
        title: str,
        *,
        client_task_id: str | None = None,
        default_task_id: str | None = None,
        meta: dict[str, Any] | None = None,
        stopper: TaskStopper | None = None,
        message: str = "运行中…",
    ) -> str:
        cid = (client_task_id or "").strip()
        rec = self.get(cid) if cid else None
        if rec and rec.kind != kind:
            raise TaskAlreadyRunningError(f"任务 ID 已被「{rec.kind}」类型占用，无法启动「{kind}」")
        if rec and rec.kind == kind:
            if rec.status in _REUSE_FOR_RUN_STATUSES:
                self.restart_for_run(cid, title, meta=meta, stopper=stopper, message=message)
                return cid
            if rec.status in _ACTIVE_STATUSES:
                raise TaskAlreadyRunningError(f"任务「{task_display_title(rec)}」正在运行中，请等待完成或先停止")
        tid = default_task_id or uuid.uuid4().hex[:12]
        self.create(kind, title, task_id=tid, meta=meta, stopper=stopper)
        if message != "运行中…":
            self.update(tid, message=message)
        return tid

    def get(self, task_id: str) -> TaskRecord | None:
        with self._lock:
            return self._tasks.get(task_id)

    def update(
        self,
        task_id: str,
        *,
        title: str | None = None,
        status: str | None = None,
        progress: float | None = None,
        message: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> None:
        terminal = False
        with self._lock:
            rec = self._tasks.get(task_id)
            if not rec:
                return
            if title is not None:
                rec.title = title.strip() or rec.title
            if status is not None:
                rec.status = status
                if status in ("completed", "failed", "stopped", "draft"):
                    terminal = True
            if progress is not None:
                rec.progress = max(0.0, min(100.0, float(progress)))
            if message is not None:
                rec.message = message
            if meta:
                rec.meta.update(meta)
            rec.updated_at = time.time()
        self._persist(force=terminal)

    def complete(self, task_id: str, message: str = "完成", *, meta: dict[str, Any] | None = None) -> None:
        self.update(task_id, status="completed", progress=100.0, message=message, meta=meta)

    def fail(self, task_id: str, message: str, *, meta: dict[str, Any] | None = None) -> None:
        self.update(task_id, status="failed", message=message, meta=meta)

    def stop(self, task_id: str, message: str = "已停止") -> bool:
        with self._lock:
            rec = self._tasks.get(task_id)
            if not rec:
                return False
            if rec.status in ("stopped", "completed", "failed", "draft"):
                return rec.status == "stopped"
            stopper = rec._stopper
            rec._stopper = None
            rec.status = "stopped"
            rec.message = message
            rec.updated_at = time.time()
        if stopper:
            try:
                stopper()
            except Exception as e:
                logger.warning("任务停止回调失败 task_id=%s: %s", task_id, e)
        self._persist(force=True)
        return True

    def list_tasks(self, *, active_only: bool = False) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._tasks.values())
        out = [t.snapshot() for t in sorted(items, key=lambda x: x.created_at, reverse=True)]
        if active_only:
            out = [t for t in out if t["status"] in _ACTIVE_STATUSES]
        return out

    def running_count(self) -> int:
        with self._lock:
            return sum(1 for t in self._tasks.values() if t.status in _ACTIVE_STATUSES)

    def stop_all(self, kinds: list[str] | None = None) -> int:
        stopped = 0
        with self._lock:
            ids = [
                t.id
                for t in self._tasks.values()
                if t.status in _ACTIVE_STATUSES and (not kinds or t.kind in kinds)
            ]
        for tid in ids:
            if self.stop(tid):
                stopped += 1
        return stopped

    def delete(self, task_id: str) -> bool:
        with self._lock:
            rec = self._tasks.pop(task_id, None)
        if not rec:
            return False
        if rec.status in _ACTIVE_STATUSES:
            stopper = rec._stopper
            if stopper:
                try:
                    stopper()
                except Exception as e:
                    logger.warning("任务删除停止回调失败 task_id=%s: %s", task_id, e)
        self._persist(force=True)
        return True

    def _prune_locked(self) -> None:
        if len(self._tasks) <= self._max_history:
            return
        done = [
            t for t in self._tasks.values() if t.status in ("completed", "failed", "stopped", "draft")
        ]
        done.sort(key=lambda x: x.updated_at)
        for t in done[: max(0, len(self._tasks) - self._max_history)]:
            self._tasks.pop(t.id, None)

    def _load_from_disk(self) -> None:
        if not TASKS_HISTORY_PATH.is_file():
            return
        try:
            raw = json.loads(TASKS_HISTORY_PATH.read_text(encoding="utf-8"))
            items = raw if isinstance(raw, list) else raw.get("tasks", [])
            if not isinstance(items, list):
                return
            with self._lock:
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    tid = str(item.get("id") or "").strip()
                    if not tid:
                        continue
                    status = str(item.get("status") or "completed")
                    message = str(item.get("message") or "")
                    if status in _ACTIVE_STATUSES:
                        status = "stopped"
                        message = "服务重启，任务已中断" + (f" · {message}" if message else "")
                    self._tasks[tid] = TaskRecord(
                        id=tid,
                        kind=str(item.get("kind") or "annotate"),
                        title=str(item.get("title") or tid),
                        status=status,
                        progress=float(item.get("progress") or 0),
                        message=message,
                        meta=dict(item.get("meta") or {}),
                        created_at=float(item.get("created_at") or time.time()),
                        updated_at=float(item.get("updated_at") or time.time()),
                    )
                self._prune_locked()
            logger.info("已加载 %d 条任务历史", len(self._tasks))
        except Exception as e:
            logger.warning("加载任务历史失败: %s", e)

    def _persist(self, *, force: bool = False) -> None:
        if force:
            self._flush_persist()
            return
        with self._persist_lock:
            if self._persist_timer:
                return
            self._persist_timer = threading.Timer(1.0, self._flush_persist)
            self._persist_timer.daemon = True
            self._persist_timer.start()

    def _flush_persist(self) -> None:
        with self._persist_lock:
            self._persist_timer = None
        with self._lock:
            snapshots = [t.snapshot() for t in self._tasks.values()]
        snapshots.sort(key=lambda x: x["updated_at"], reverse=True)
        try:
            TASKS_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
            tmp = TASKS_HISTORY_PATH.with_suffix(".json.tmp")
            tmp.write_text(
                json.dumps({"tasks": snapshots}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            tmp.replace(TASKS_HISTORY_PATH)
        except Exception as e:
            logger.warning("保存任务历史失败: %s", e)


task_registry = TaskRegistry()
