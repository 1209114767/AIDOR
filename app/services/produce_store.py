"""数据制作：批次列表、预览、导入与导出。"""
from __future__ import annotations

import io
import shutil
import zipfile
from datetime import datetime
from pathlib import Path

from app.services.detector import list_image_files
from app.services.path_utils import ensure_under, safe_child

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
PRODUCE_ROOT_NAMES = ("video_frames", "produce_imports")
MAX_ZIP_IMAGE_COUNT = 20000
MAX_ZIP_UNCOMPRESSED_BYTES = 4 * 1024 * 1024 * 1024
# 输入根目录下保留的数据集/源码目录，不可当作切帧批次删除
BATCH_DENY_NAMES = frozenset(
    {"example", "videos", "video_sources", "raw_videos", "annotations", "labels", "datasets"}
)


def safe_subdir(root: Path, rel: str) -> Path:
    return safe_child(root, rel)


def _iter_batch_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        f for f in directory.rglob("*")
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
    )


def _count_images(directory: Path) -> int:
    return len(_iter_batch_images(directory))


def _unique_dest(target: Path, filename: str) -> tuple[Path, str | None]:
    dest = target / filename
    if not dest.exists():
        return dest, None
    stem = dest.stem
    suffix = dest.suffix
    idx = 2
    while True:
        candidate = target / f"{stem}_{idx}{suffix}"
        if not candidate.exists():
            return candidate, candidate.name
        idx += 1


def list_source_videos(
    input_root: Path,
    *,
    folder_path: str = "",
    recursive: bool = True,
) -> list[dict]:
    """列出输入目录下的原始视频数据源。"""
    from app.services.video_splitter import list_videos_in_dir

    root = input_root.resolve()
    found: list[Path] = []
    seen: set[str] = set()

    def add_videos(base: Path) -> None:
        if not base.is_dir():
            return
        try:
            videos = list_videos_in_dir(base, recursive=recursive)
        except FileNotFoundError:
            return
        for v in videos:
            key = str(v.resolve())
            if key in seen:
                continue
            seen.add(key)
            found.append(v)

    folder = (folder_path or "").strip()
    if folder:
        fp = Path(folder)
        scan = (root / fp).resolve() if not fp.is_absolute() else fp.resolve()
        try:
            scan = ensure_under(root, scan)
        except ValueError as exc:
            raise ValueError("文件夹路径必须在输入目录下")
        if not scan.is_dir():
            raise FileNotFoundError(f"目录不存在: {scan}")
        add_videos(scan)
    else:
        add_videos(root)
        for sub in ("videos", "video_sources", "raw_videos"):
            add_videos(root / sub)

    items: list[dict] = []
    for v in sorted(found, key=lambda p: str(p.relative_to(root)).lower()):
        rel = str(v.relative_to(root)).replace("\\", "/")
        items.append({"name": v.name, "rel": rel, "type": "video"})
    return items


def list_batches(input_root: Path) -> list[dict]:
    """列出数据制作批次（含切帧与导入目录）。"""
    root = input_root.resolve()
    seen: set[str] = set()
    batches: list[dict] = []

    for base_name in PRODUCE_ROOT_NAMES:
        base = root / base_name
        if not base.is_dir():
            continue
        for d in sorted(base.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if not d.is_dir():
                continue
            rel = str(d.relative_to(root)).replace("\\", "/")
            if rel in seen:
                continue
            count = _count_images(d)
            if count == 0:
                continue
            seen.add(rel)
            mtime = datetime.fromtimestamp(d.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
            batches.append({"subdir": rel, "count": count, "modified": mtime})

    # 兼容历史/自定义批次名（如直接写在 input 根下的「新切帧任务 1」）
    for d in sorted(root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not d.is_dir():
            continue
        rel = str(d.relative_to(root)).replace("\\", "/")
        if rel in seen or rel in BATCH_DENY_NAMES or rel in PRODUCE_ROOT_NAMES:
            continue
        count = _count_images(d)
        if count == 0:
            continue
        seen.add(rel)
        mtime = datetime.fromtimestamp(d.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        batches.append({"subdir": rel, "count": count, "modified": mtime})

    return batches


def list_batch_images(
    input_root: Path,
    subdir: str,
    *,
    limit: int = 60,
    offset: int = 0,
) -> dict:
    target = safe_subdir(input_root, subdir)
    if not target.is_dir():
        raise FileNotFoundError(f"批次不存在: {subdir}")

    files = _iter_batch_images(target)
    total = len(files)
    limit = max(1, min(int(limit), 200))
    offset = max(0, int(offset))
    page = files[offset : offset + limit]

    images = []
    for f in page:
        rel = str(f.relative_to(input_root.resolve())).replace("\\", "/")
        images.append({"name": f.name, "rel": rel})

    return {
        "subdir": subdir,
        "total": total,
        "offset": offset,
        "limit": limit,
        "images": images,
    }


def import_image_files(input_root: Path, subdir: str, files: list[tuple[str, bytes]]) -> dict:
    target = safe_subdir(input_root, subdir)
    target.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    renamed: list[dict[str, str]] = []
    for name, data in files:
        safe_name = Path(name).name
        if Path(safe_name).suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        dest, new_name = _unique_dest(target, safe_name)
        dest.write_bytes(data)
        saved.append(dest.name)
        if new_name:
            renamed.append({"from": safe_name, "to": new_name})
    if not saved:
        raise ValueError("未导入任何有效图片")
    return {"subdir": subdir, "count": len(saved), "files": saved, "overwritten": [], "renamed": renamed}


def import_zip_images(input_root: Path, subdir: str, zip_bytes: bytes) -> dict:
    target = safe_subdir(input_root, subdir)
    target.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    renamed: list[dict[str, str]] = []
    total_size = 0
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = Path(info.filename).name
            if Path(name).suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            total_size += int(info.file_size or 0)
            if total_size > MAX_ZIP_UNCOMPRESSED_BYTES:
                raise ValueError("Zip 解压后文件过大")
            if len(saved) >= MAX_ZIP_IMAGE_COUNT:
                raise ValueError(f"Zip 图片数量超过限制: {MAX_ZIP_IMAGE_COUNT}")
            dest, new_name = _unique_dest(target, name)
            dest.write_bytes(zf.read(info))
            saved.append(dest.name)
            if new_name:
                renamed.append({"from": name, "to": new_name})
    if not saved:
        raise ValueError("Zip 中未找到有效图片")
    return {"subdir": subdir, "count": len(saved), "files": saved[:20], "total": len(saved), "overwritten": [], "renamed": renamed}


def _is_produce_batch_subdir(subdir: str, input_root: Path | None = None) -> bool:
    rel = (subdir or "").strip().strip("/\\").replace("\\", "/")
    if not rel:
        return False
    if any(rel == name or rel.startswith(f"{name}/") for name in PRODUCE_ROOT_NAMES):
        return True
    if not input_root:
        return False
    top = rel.split("/")[0]
    if top in BATCH_DENY_NAMES or top in PRODUCE_ROOT_NAMES:
        return False
    try:
        target = safe_subdir(input_root, rel)
    except ValueError:
        return False
    if not target.is_dir():
        return False
    # 允许删除 input 根下仅含图片的 legacy 批次目录
    return _count_images(target) > 0


def delete_batch(input_root: Path, subdir: str) -> dict:
    """永久删除单个数据制作批次目录。"""
    if not _is_produce_batch_subdir(subdir, input_root):
        raise ValueError("只能删除数据制作批次目录（video_frames、produce_imports 或含切帧图片的批次文件夹）")
    target = safe_subdir(input_root, subdir)
    if not target.is_dir():
        raise FileNotFoundError(f"批次不存在: {subdir}")
    count = _count_images(target)
    shutil.rmtree(target)
    return {"subdir": subdir, "count": count}


def clear_batches(input_root: Path, subdirs: list[str] | None = None) -> dict:
    """删除一个或多个批次；subdirs 为空时删除全部已处理批次。"""
    targets = subdirs if subdirs is not None else [b["subdir"] for b in list_batches(input_root)]
    deleted: list[str] = []
    errors: list[dict] = []
    image_count = 0
    for sub in targets:
        try:
            info = delete_batch(input_root, sub)
            deleted.append(sub)
            image_count += info.get("count", 0)
        except (FileNotFoundError, ValueError) as e:
            errors.append({"subdir": sub, "error": str(e)})
    return {
        "deleted": deleted,
        "count": len(deleted),
        "image_count": image_count,
        "errors": errors,
    }


def build_batch_export_zip(input_root: Path, subdir: str, exports_dir: Path) -> tuple[Path, int]:
    target = safe_subdir(input_root, subdir)
    files = _iter_batch_images(target)
    if not files:
        raise FileNotFoundError("批次中没有可导出的图片")

    exports_dir.mkdir(parents=True, exist_ok=True)
    safe_name = subdir.replace("/", "_").replace("\\", "_")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    zip_path = exports_dir / f"produce_{safe_name}_{ts}.zip"

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        folder = Path(subdir).name or "images"
        for f in files:
            arc = str(f.relative_to(target)).replace("\\", "/")
            zf.write(f, f"{folder}/{arc}")
        zf.writestr(
            "README.txt",
            f"AIDOR produce export\nsubdir={subdir}\nimages={len(files)}\ntime={ts}\n",
        )
    zip_path.write_bytes(buf.getvalue())
    return zip_path, len(files)
