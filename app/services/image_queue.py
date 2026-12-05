"""待标注 / 已标注 图像队列分类。"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from app.config import DATA_DIR, OUTPUT_DIR, load_app_config
from app.services.batch_utils import yolo_dataset_for_batch
from app.services.detector import list_image_files
from app.services.path_utils import safe_child
from app.services.artifact_keys import artifact_image_name, artifact_stem_candidates

logger = logging.getLogger("aidor.queue")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _output_dir() -> Path:
    cfg = load_app_config()
    return Path(cfg.get("output_dir", str(OUTPUT_DIR)))


def _input_dir() -> Path:
    cfg = load_app_config()
    return Path(cfg.get("input_dir", str(DATA_DIR)))


def _dataset_name() -> str:
    cfg = load_app_config()
    return str(cfg.get("yolo_dataset_name", "example") or "example").replace("\\", "_").replace("/", "_")


def _batch_prefix_from_rel(rel: str) -> str:
    r = (rel or "").strip().replace("\\", "/")
    if "/" not in r:
        return ""
    return r.rsplit("/", 1)[0]


def _candidate_datasets(rel: str, explicit: str | None = None) -> list[str]:
    datasets: list[str] = []
    if explicit:
        datasets.append(explicit)
    default = _dataset_name()
    if default not in datasets:
        datasets.append(default)
    prefix = _batch_prefix_from_rel(rel)
    if prefix:
        batch_ds = yolo_dataset_for_batch(prefix, default)
        if batch_ds not in datasets:
            datasets.append(batch_ds)
    return datasets


def _has_annotation(rel: str, output_dir: Path, dataset: str) -> bool:
    for stem in artifact_stem_candidates(rel):
        json_path = output_dir / f"{stem}_result.json"
        if json_path.is_file():
            try:
                data = json.loads(json_path.read_text(encoding="utf-8"))
                if data.get("manual") is True:
                    return True
                if data.get("valid_object_count", 0) > 0:
                    return True
                objs = data.get("objects") or []
                if any(o.get("valid") for o in objs):
                    return True
            except Exception:
                pass

    yolo_root = output_dir / dataset
    for stem in artifact_stem_candidates(rel):
        for split in ("train", "val"):
            label = yolo_root / "labels" / split / f"{stem}.txt"
            if label.is_file() and label.read_text(encoding="utf-8").strip():
                return True
    return False


def _is_image_annotated(stem: str, rel: str, output_dir: Path, explicit_dataset: str | None = None) -> bool:
    for ds in _candidate_datasets(rel, explicit_dataset):
        if _has_annotation(rel, output_dir, ds):
            return True
    return False


def classify_images(input_dir: str | Path | None = None, *, yolo_dataset_name: str | None = None) -> dict:
    root = Path(input_dir) if input_dir else _input_dir()
    output_dir = _output_dir()

    all_files = list_image_files(root)
    pending: list[str] = []
    completed: list[str] = []

    for fp in all_files:
        try:
            rel = str(fp.relative_to(root.resolve()))
        except ValueError:
            rel = str(fp)
        if _is_image_annotated(fp.stem, rel, output_dir, yolo_dataset_name):
            completed.append(rel)
        else:
            pending.append(rel)

    return {
        "input_dir": str(root),
        "output_dir": str(output_dir),
        "total": len(all_files),
        "pending": pending,
        "completed": completed,
        "counts": {
            "total": len(all_files),
            "pending": len(pending),
            "completed": len(completed),
        },
    }


def rel_path_for(root: Path, image_path: Path) -> str:
    try:
        return str(image_path.resolve().relative_to(root.resolve()))
    except ValueError:
        return image_path.name


def resolve_image_paths(
    input_dir: str | Path,
    *,
    pending_only: bool = True,
    images: list[str] | None = None,
    yolo_dataset_name: str | None = None,
) -> tuple[Path, list[Path], list[str]]:
    """解析批量任务要处理的图像路径。默认仅待标注队列。"""
    root = Path(input_dir)
    if images:
        paths: list[Path] = []
        rels: list[str] = []
        for rel in images:
            try:
                p = safe_child(root, rel)
            except ValueError:
                continue
            if p.is_file():
                paths.append(p)
                rels.append(rel)
        return root, paths, rels

    if pending_only:
        info = classify_images(root, yolo_dataset_name=yolo_dataset_name)
        rels = info["pending"]
        paths = [root / rel for rel in rels]
        return root, paths, rels

    paths = list_image_files(root)
    rels = [rel_path_for(root, p) for p in paths]
    return root, paths, rels


def _safe_under(root: Path, rel: str) -> Path:
    return safe_child(root, rel)


def remove_annotation_artifacts(
    rel: str,
    output_dir: Path,
    dataset: str,
) -> list[str]:
    """删除单张图的所有标注输出，保留输入目录原图。"""
    removed: list[str] = []

    def _unlink(path: Path) -> None:
        if path.is_file():
            path.unlink()
            removed.append(str(path))

    filename = Path(rel).name
    for stem in artifact_stem_candidates(rel):
        _unlink(output_dir / f"{stem}_result.json")
        for path in output_dir.glob(f"{stem}_annotated_*"):
            if path.is_file():
                _unlink(path)

        yolo_root = output_dir / dataset
        for split in ("train", "val"):
            _unlink(yolo_root / "labels" / split / f"{stem}.txt")
            _unlink(yolo_root / "images" / split / filename)
            _unlink(yolo_root / "images" / split / artifact_image_name(rel, Path(filename).suffix))

        voc_root = output_dir / "VOCdevkit" / "VOC2007"
        _unlink(voc_root / "Annotations" / f"{stem}.xml")
        _unlink(voc_root / "JPEGImages" / filename)
        _unlink(voc_root / "JPEGImages" / f"{stem}{Path(filename).suffix}")

    return removed


def clear_pending_images(
    input_dir: str | Path | None = None,
    images: list[str] | None = None,
) -> dict:
    """删除待标注原图（不可恢复）。"""
    info = classify_images(input_dir)
    root = Path(info["input_dir"])
    pending_set = set(info["pending"])
    targets = images if images is not None else info["pending"]
    deleted: list[str] = []
    errors: list[dict[str, str]] = []

    for rel in targets:
        try:
            if rel not in pending_set:
                errors.append({"file": rel, "error": "不在待标注队列，已跳过"})
                continue
            path = _safe_under(root, rel)
            if path.is_file():
                path.unlink()
                deleted.append(rel)
        except Exception as e:
            errors.append({"file": rel, "error": str(e)})

    return {"deleted": deleted, "count": len(deleted), "errors": errors}


def clear_completed_annotations(
    input_dir: str | Path | None = None,
    images: list[str] | None = None,
) -> dict:
    """清除已标注输出，原图保留并回到待标注队列。"""
    info = classify_images(input_dir)
    root = Path(info["input_dir"])
    output_dir = Path(info["output_dir"])
    completed_set = set(info["completed"])
    targets = images if images is not None else info["completed"]
    cleared: list[str] = []
    errors: list[dict[str, str]] = []

    for rel in targets:
        try:
            if rel not in completed_set:
                errors.append({"file": rel, "error": "不在已标注队列，已跳过"})
                continue
            _safe_under(root, rel)  # 校验路径
            for ds in _candidate_datasets(rel):
                remove_annotation_artifacts(rel, output_dir, ds)
            cleared.append(rel)
        except Exception as e:
            errors.append({"file": rel, "error": str(e)})

    return {"cleared": cleared, "count": len(cleared), "errors": errors}
