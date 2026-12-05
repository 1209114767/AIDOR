"""已标注结果打包导出。"""
from __future__ import annotations

import io
import zipfile
from datetime import datetime
from pathlib import Path

from app.services.artifact_keys import artifact_image_name, artifact_stem_candidates
from app.services.batch_utils import yolo_dataset_for_batch
from app.services.image_queue import classify_images


def _latest_annotated(output_dir: Path, stem: str) -> Path | None:
    matches = sorted(output_dir.glob(f"{stem}_annotated_*"))
    return matches[-1] if matches else None


def _collect_targets(
    input_dir: str | Path | None,
    images: list[str] | None,
) -> tuple[Path, Path, str, list[str]]:
    info = classify_images(input_dir)
    root = Path(info["input_dir"])
    output_dir = Path(info["output_dir"])
    dataset = _dataset_from_config()
    targets = images if images is not None else info["completed"]
    return root, output_dir, dataset, list(targets)


def _dataset_from_config() -> str:
    from app.config import load_app_config

    cfg = load_app_config()
    return str(cfg.get("yolo_dataset_name", "example") or "example").replace("\\", "_").replace("/", "_")


def _candidate_datasets(rel: str, default: str) -> list[str]:
    out = [default]
    if "/" in (rel or "").replace("\\", "/"):
        batch_ds = yolo_dataset_for_batch(str(Path(rel).parent).replace("\\", "/"), default)
        if batch_ds not in out:
            out.append(batch_ds)
    return out


def _zip_write_file(zf: zipfile.ZipFile, path: Path, arcname: str) -> bool:
    if path.is_file():
        zf.write(path, arcname)
        return True
    return False


def build_completed_export_zip(
    input_dir: str | Path | None = None,
    images: list[str] | None = None,
    export_format: str = "yolo",
) -> tuple[Path, int]:
    """打包已标注结果，返回 (zip 路径, 包含图像数)。"""
    root, output_dir, dataset, targets = _collect_targets(input_dir, images)
    if not targets:
        raise ValueError("没有可导出的已标注图像")

    fmt = (export_format or "yolo").lower()
    if fmt not in {"yolo", "json", "annotated", "voc", "all"}:
        raise ValueError(f"不支持的导出格式: {export_format}")

    voc_root = output_dir / "VOCdevkit" / "VOC2007"

    exports_dir = output_dir / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    scope = "subset" if images is not None else "all"
    zip_name = f"aidor_{fmt}_{scope}_{ts}.zip"
    zip_path = exports_dir / zip_name

    buf = io.BytesIO()
    file_count = 0

    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        if fmt in {"yolo", "all"}:
            written_meta: set[str] = set()
            for rel in targets:
                for ds in _candidate_datasets(rel, dataset):
                    yolo_root = output_dir / ds
                    for split in ("train", "val"):
                        for stem in artifact_stem_candidates(rel):
                            label = yolo_root / "labels" / split / f"{stem}.txt"
                            img_names = [Path(rel).name, artifact_image_name(rel, Path(rel).suffix)]
                            for f, kind in [(label, "labels"), *[(yolo_root / "images" / split / n, "images") for n in img_names]]:
                                if not f.is_file():
                                    continue
                                arc_prefix = f"yolo/{ds}/" if fmt == "all" else ""
                                arc = f"{arc_prefix}{kind}/{split}/{f.name}"
                                if _zip_write_file(zf, f, arc):
                                    file_count += 1
                    if ds not in written_meta:
                        prefix = f"yolo/{ds}/" if fmt == "all" else ""
                        if _zip_write_file(zf, yolo_root / "classes.txt", f"{prefix}classes.txt"):
                            file_count += 1
                        if _zip_write_file(zf, output_dir / f"{ds}.yaml", f"{prefix}{ds}.yaml"):
                            file_count += 1
                        written_meta.add(ds)

        if fmt in {"json", "all"}:
            for rel in targets:
                for stem in artifact_stem_candidates(rel):
                    json_path = output_dir / f"{stem}_result.json"
                    arc = f"json/{json_path.name}" if fmt == "all" else json_path.name
                    if _zip_write_file(zf, json_path, arc):
                        file_count += 1
                        break

        if fmt in {"annotated", "all"}:
            for rel in targets:
                for stem in artifact_stem_candidates(rel):
                    ann = _latest_annotated(output_dir, stem)
                    if not ann:
                        continue
                    arc = f"annotated/{ann.name}" if fmt == "all" else ann.name
                    if _zip_write_file(zf, ann, arc):
                        file_count += 1
                        break

        if fmt in {"voc", "all"}:
            for rel in targets:
                target_written = False
                for stem in artifact_stem_candidates(rel):
                    for img_name in (Path(rel).name, f"{stem}{Path(rel).suffix}"):
                        xml_path = voc_root / "Annotations" / f"{stem}.xml"
                        img_path = voc_root / "JPEGImages" / img_name
                        if fmt == "all":
                            if _zip_write_file(zf, xml_path, f"voc/Annotations/{xml_path.name}"):
                                file_count += 1
                                target_written = True
                            if _zip_write_file(zf, img_path, f"voc/JPEGImages/{img_path.name}"):
                                file_count += 1
                                target_written = True
                        else:
                            if _zip_write_file(zf, xml_path, f"Annotations/{xml_path.name}"):
                                file_count += 1
                                target_written = True
                            if _zip_write_file(zf, img_path, f"JPEGImages/{img_path.name}"):
                                file_count += 1
                                target_written = True
                    if target_written:
                        break

        manifest = (
            f"AIDOR export\n"
            f"format={fmt}\n"
            f"images={len(targets)}\n"
            f"dataset={dataset}\n"
            f"time={ts}\n"
        )
        zf.writestr("README.txt", manifest)

    if file_count == 0:
        raise FileNotFoundError("未找到匹配的标注文件，请确认已保存标注并勾选对应导出格式")

    zip_path.write_bytes(buf.getvalue())
    return zip_path, len(targets)
