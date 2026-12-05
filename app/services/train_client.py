"""wl-train-api 客户端。"""
from __future__ import annotations

import io
import json
import logging
import zipfile
from pathlib import Path
from typing import Any

import requests

logger = logging.getLogger("aidor.train")


class TrainClient:
    def __init__(self, base_url: str, api_key: str = "") -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    def _headers(self) -> dict[str, str]:
        return {"X-API-Key": self.api_key} if self.api_key else {}

    def _request(self, method: str, path: str, **kwargs) -> requests.Response:
        url = self.base_url + path
        headers = kwargs.pop("headers", {}) or {}
        headers.update(self._headers())
        # (connect_timeout, read_timeout) — 连接失败快速返回，长任务仍保留足够读超时
        timeout = kwargs.pop("timeout", (8, 120))
        return requests.request(method, url, headers=headers, timeout=timeout, **kwargs)

    def ping(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        r = self._request("GET", "/health", timeout=(5, 15))
        r.raise_for_status()
        out["health"] = r.json()
        try:
            r2 = self._request("GET", "/meta/capabilities", timeout=(5, 15))
            if r2.status_code == 200:
                out["capabilities"] = r2.json()
        except Exception as e:
            out["capabilities_error"] = str(e)
        return out

    def verify_key(self) -> dict[str, Any]:
        r = self._request("GET", "/auth/me", timeout=(5, 15))
        r.raise_for_status()
        return r.json()

    def list_datasets(self) -> list[dict[str, Any]]:
        r = self._request("GET", "/datasets", timeout=(5, 30))
        r.raise_for_status()
        return r.json()

    def create_dataset(self, name: str, task: str, names: list[str]) -> dict[str, Any]:
        body = {"name": name, "type": task, "names": names}
        r = self._request("POST", "/datasets", json=body)
        r.raise_for_status()
        return r.json()

    def import_yolo_zip(self, dataset_id: str, zip_path: Path) -> dict[str, Any]:
        with open(zip_path, "rb") as f:
            files = {"file": (zip_path.name, f, "application/zip")}
            r = self._request("POST", f"/datasets/{dataset_id}/imports/yolo", files=files)
        r.raise_for_status()
        return r.json() if r.content else {"ok": True}

    def create_job(self, body: dict[str, Any]) -> dict[str, Any]:
        r = self._request("POST", "/jobs", json=body)
        r.raise_for_status()
        return r.json()

    def start_job(self, job_id: str) -> dict[str, Any]:
        r = self._request("POST", f"/jobs/{job_id}/start")
        if r.status_code in (200, 409):
            return r.json() if r.content else {"ok": True}
        r.raise_for_status()
        return r.json()

    def stop_job(self, job_id: str) -> dict[str, Any]:
        r = self._request("POST", f"/jobs/{job_id}/stop", params={"timeout_sec": 30})
        r.raise_for_status()
        return r.json() if r.content else {"ok": True}

    def delete_job(self, job_id: str) -> None:
        r = self._request("DELETE", f"/jobs/{job_id}")
        r.raise_for_status()

    def get_job(self, job_id: str) -> dict[str, Any]:
        r = self._request("GET", f"/jobs/{job_id}")
        r.raise_for_status()
        return r.json()

    def tail_logs(self, job_id: str, offset: int = 0) -> dict[str, Any]:
        r = self._request("GET", f"/jobs/{job_id}/logs", params={"offset": offset})
        r.raise_for_status()
        return r.json()

    def list_artifacts(self, job_id: str) -> Any:
        r = self._request("GET", f"/jobs/{job_id}/artifacts")
        r.raise_for_status()
        return r.json()

    def infer_detect(
        self,
        *,
        model: str,
        file_path: Path,
        imgsz: int = 640,
        conf: float = 0.25,
        device: str = "",
        timeout_sec: int = 180,
    ) -> dict[str, Any]:
        data: dict[str, str] = {
            "model": model,
            "imgsz": str(int(imgsz)),
            "conf": str(float(conf)),
        }
        if device:
            data["device"] = device
        with open(file_path, "rb") as f:
            files = {"file": (file_path.name, f, "application/octet-stream")}
            r = self._request(
                "POST",
                "/infer/detect",
                files=files,
                data=data,
                params={"timeout_sec": max(30, min(int(timeout_sec), 600))},
                timeout=(10, max(60, int(timeout_sec) + 30)),
            )
        r.raise_for_status()
        return r.json() if r.content else {"ok": True}


def build_yolo_zip(output_dir: Path, dataset_name: str) -> Path:
    """将本地 YOLO 数据集打包为 zip。"""
    dataset_name = (dataset_name or "").strip()
    if not dataset_name or Path(dataset_name).is_absolute() or "/" in dataset_name or "\\" in dataset_name:
        raise ValueError("非法数据集名称")
    yolo_root = output_dir / dataset_name
    if not yolo_root.is_dir():
        raise FileNotFoundError(f"YOLO 数据集目录不存在: {yolo_root}")

    zip_path = output_dir / f"{dataset_name}_yolo.zip"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for split in ("train", "val"):
            for kind in ("images", "labels"):
                d = yolo_root / kind / split
                if not d.is_dir():
                    continue
                for f in d.iterdir():
                    if f.is_file():
                        arc = f"{kind}/{split}/{f.name}"
                        zf.write(f, arc)
    zip_path.write_bytes(buf.getvalue())
    return zip_path
