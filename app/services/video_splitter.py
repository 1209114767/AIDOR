"""视频切帧 — 导出单张图片到输入目录。"""
from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2

logger = logging.getLogger("aidor.video")

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".flv", ".wmv"}
FrameCallback = Callable[[str, int], None]
EventCallback = Callable[[dict[str, Any]], None]
CancelCallback = Callable[[], bool]


class ExtractCancelled(Exception):
    """切帧被用户取消。"""


def extract_frames(
    video_path: Path,
    output_dir: Path,
    *,
    mode: str = "interval",
    interval: int = 30,
    seconds: float = 1.0,
    max_frames: int = 0,
    prefix: str = "frame",
    jpeg_quality: int = 95,
    on_frame: FrameCallback | None = None,
    should_cancel: CancelCallback | None = None,
) -> dict:
    """从视频提取帧并保存为图片。"""
    if not video_path.is_file():
        raise FileNotFoundError(f"视频不存在: {video_path}")

    ext = video_path.suffix.lower()
    if ext not in VIDEO_EXTENSIONS:
        raise ValueError(f"不支持的视频格式: {ext}")

    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"无法打开视频: {video_path.name}")

    try:
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        mode = (mode or "interval").lower()
        interval = max(1, int(interval))
        seconds = max(0.1, float(seconds))
        max_frames = max(0, int(max_frames))

        if mode == "seconds":
            step = max(1, int(round(src_fps * seconds)))
        else:
            step = interval

        saved: list[str] = []
        frame_idx = 0
        next_save = 0
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), max(50, min(jpeg_quality, 100))]

        while True:
            if should_cancel and should_cancel():
                raise ExtractCancelled("切帧已取消")
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx >= next_save:
                name = f"{prefix}_{len(saved) + 1:06d}.jpg"
                out_path = output_dir / name
                if cv2.imwrite(str(out_path), frame, encode_params):
                    saved.append(name)
                    if on_frame:
                        on_frame(name, len(saved))
                next_save = frame_idx + step
                if max_frames and len(saved) >= max_frames:
                    break
            frame_idx += 1

        if not saved:
            raise ValueError("未能从视频中提取任何帧，请检查视频或调小间隔")

        return {
            "count": len(saved),
            "output_dir": str(output_dir),
            "files": saved,
            "video": video_path.name,
            "source_fps": round(src_fps, 3),
            "total_frames": total,
            "frame_size": {"width": width, "height": height},
            "mode": mode,
            "step_frames": step,
        }
    finally:
        cap.release()


def safe_stem(name: str) -> str:
    stem = Path(name).stem
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in stem) or "video"


def is_video_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS


def list_videos_in_dir(directory: Path, *, recursive: bool = True) -> list[Path]:
    """列出目录下所有视频文件（可按需递归子目录）。"""
    if not directory.is_dir():
        raise FileNotFoundError(f"目录不存在: {directory}")

    if recursive:
        candidates = directory.rglob("*")
    else:
        candidates = directory.iterdir()

    videos = [p for p in candidates if is_video_file(p)]
    return sorted(videos, key=lambda p: str(p.relative_to(directory)).lower())


def default_output_subdir(video_stem: str) -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe = safe_stem(video_stem)
    return f"video_frames/{safe}_{ts}"


def default_batch_output_subdir(folder_name: str) -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe = safe_stem(folder_name) or "batch"
    return f"video_frames/batch_{safe}_{ts}"


def extract_videos_batch(
    video_paths: list[Path],
    batch_root: Path,
    input_root: Path,
    *,
    mode: str = "interval",
    interval: int = 30,
    seconds: float = 1.0,
    max_frames: int = 0,
    prefix: str = "frame",
    per_video_subdir: bool = True,
    on_event: EventCallback | None = None,
    should_cancel: CancelCallback | None = None,
) -> dict:
    """批量切帧：默认每个视频输出到 batch_root/<视频名>/ 下。"""
    if not video_paths:
        raise ValueError("未找到可处理的视频文件")

    batch_root.mkdir(parents=True, exist_ok=True)
    root = input_root.resolve()
    results: list[dict] = []
    errors: list[dict] = []
    total_frames = 0
    rel_batch = str(batch_root.relative_to(root)).replace("\\", "/")

    if on_event:
        on_event(
            {
                "type": "batch_start",
                "subdir": rel_batch,
                "video_total": len(video_paths),
            }
        )

    for video_index, video_path in enumerate(video_paths, start=1):
        if should_cancel and should_cancel():
            raise ExtractCancelled("切帧已取消")
        out_dir = batch_root / safe_stem(video_path.name) if per_video_subdir else batch_root
        rel_out = str(out_dir.relative_to(root)).replace("\\", "/")
        if on_event:
            on_event(
                {
                    "type": "video_start",
                    "video": video_path.name,
                    "video_index": video_index,
                    "video_total": len(video_paths),
                    "subdir": rel_out,
                }
            )

        def make_frame_cb(video_name: str, subdir_rel: str):
            def _cb(name: str, video_count: int) -> None:
                if not on_event:
                    return
                nonlocal total_frames
                total_frames += 1
                rel = f"{subdir_rel}/{name}".replace("\\", "/")
                on_event(
                    {
                        "type": "frame",
                        "video": video_name,
                        "name": name,
                        "rel": rel,
                        "url": f"/files/input/{rel}",
                        "video_count": video_count,
                        "total": total_frames,
                        "subdir": subdir_rel,
                        "batch_subdir": rel_batch,
                    }
                )

            return _cb

        try:
            one = extract_frames(
                video_path,
                out_dir,
                mode=mode,
                interval=interval,
                seconds=seconds,
                max_frames=max_frames,
                prefix=prefix,
                on_frame=make_frame_cb(video_path.name, rel_out) if on_event else None,
                should_cancel=should_cancel,
            )
            one["subdir"] = rel_out
            results.append(one)
            if on_event:
                on_event(
                    {
                        "type": "video_done",
                        "video": video_path.name,
                        "count": one["count"],
                        "subdir": rel_out,
                        "total": total_frames,
                    }
                )
        except ExtractCancelled:
            raise
        except (FileNotFoundError, ValueError) as e:
            errors.append({"video": video_path.name, "error": str(e)})
            logger.warning("切帧失败 %s: %s", video_path.name, e)
            if on_event:
                on_event({"type": "video_error", "video": video_path.name, "error": str(e)})

    if not results:
        msg = errors[0]["error"] if errors else "未能处理任何视频"
        raise ValueError(msg)

    result = {
        "batch_subdir": rel_batch,
        "subdir": rel_batch,
        "video_count": len(results),
        "total_frames": total_frames,
        "videos": results,
        "errors": errors,
    }
    if on_event:
        on_event({"type": "done", **result})
    return result


def extract_single_video_streaming(
    video_path: Path,
    output_dir: Path,
    input_root: Path,
    *,
    mode: str = "interval",
    interval: int = 30,
    seconds: float = 1.0,
    max_frames: int = 0,
    prefix: str = "frame",
    on_event: EventCallback | None = None,
    should_cancel: CancelCallback | None = None,
) -> dict:
    root = input_root.resolve()
    rel_subdir = str(output_dir.relative_to(root)).replace("\\", "/")

    if on_event:
        on_event(
            {
                "type": "video_start",
                "video": video_path.name,
                "video_index": 1,
                "video_total": 1,
                "subdir": rel_subdir,
            }
        )

    def _on_frame(name: str, video_count: int) -> None:
        if not on_event:
            return
        rel = f"{rel_subdir}/{name}".replace("\\", "/")
        on_event(
            {
                "type": "frame",
                "video": video_path.name,
                "name": name,
                "rel": rel,
                "url": f"/files/input/{rel}",
                "video_count": video_count,
                "total": video_count,
                "subdir": rel_subdir,
                "batch_subdir": rel_subdir,
            }
        )

    result = extract_frames(
        video_path,
        output_dir,
        mode=mode,
        interval=interval,
        seconds=seconds,
        max_frames=max_frames,
        prefix=prefix,
        on_frame=_on_frame if on_event else None,
        should_cancel=should_cancel,
    )
    result["subdir"] = rel_subdir
    payload = {
        "type": "done",
        "subdir": rel_subdir,
        "batch_subdir": rel_subdir,
        "video_count": 1,
        "total_frames": result["count"],
        "count": result["count"],
        "video": result["video"],
        "videos": [result],
        "errors": [],
    }
    if on_event:
        on_event({"type": "video_done", "video": video_path.name, "count": result["count"], "subdir": rel_subdir, "total": result["count"]})
        on_event(payload)
    return payload
