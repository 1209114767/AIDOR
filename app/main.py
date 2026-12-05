"""AIDOR Web 入口。"""
from __future__ import annotations

from pathlib import Path
from ipaddress import ip_address
from urllib.parse import urlsplit
import re

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.config import DATA_DIR, OUTPUT_DIR, TEMP_DIR, WEB_DIR, load_app_config
from app.logging_setup import setup_logging
from app.routes.api import router as api_router
from app.services.path_utils import ensure_under

setup_logging()

app = FastAPI(title="AIDOR", description="AI 图像标注与训练 Web 版", version="2.0.0")

# This workbench exposes local files and credentials; it is not a public API.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "[::1]"])

@app.middleware("http")
async def local_access_only(request: Request, call_next):
    try:
        local = request.client is not None and ip_address(request.client.host).is_loopback
    except ValueError:
        local = False
    if not local:
        return HTMLResponse("Local access only", status_code=403)
    if request.headers.get("sec-fetch-site") == "cross-site":
        return HTMLResponse("Cross-site request forbidden", status_code=403)
    origin = request.headers.get("origin")
    if origin:
        parsed = urlsplit(origin)
        if parsed.scheme not in {"http", "https"} or parsed.netloc != request.headers.get("host"):
            return HTMLResponse("Cross-origin request forbidden", status_code=403)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    return response

static_dir = WEB_DIR / "static"
templates_dir = WEB_DIR / "templates"
static_dir.mkdir(exist_ok=True)
templates_dir.mkdir(exist_ok=True)

app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
templates = Jinja2Templates(directory=str(templates_dir))

app.include_router(api_router)


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request, "index.html")


@app.get("/files/output/{file_path:path}")
async def serve_output(file_path: str, output_dir: str | None = None):
    root = Path(output_dir).resolve() if output_dir else OUTPUT_DIR.resolve()
    try:
        full = ensure_under(root, root / file_path)
    except ValueError:
        return HTMLResponse("Forbidden", status_code=403)
    if not full.is_file():
        return HTMLResponse("Not found", status_code=404)
    return FileResponse(full)


@app.get("/files/infer/{run_id}/{file_path:path}")
async def serve_infer(run_id: str, file_path: str):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id or ""):
        return HTMLResponse("Forbidden", status_code=403)
    infer_root = (TEMP_DIR / "infer").resolve()
    root = (TEMP_DIR / "infer" / run_id).resolve()
    try:
        ensure_under(infer_root, root)
        full = ensure_under(root, root / file_path)
    except ValueError:
        return HTMLResponse("Forbidden", status_code=403)
    if not full.is_file():
        return HTMLResponse("Not found", status_code=404)
    return FileResponse(full)


@app.get("/files/input/{file_path:path}")
async def serve_input(file_path: str, input_dir: str | None = None):
    cfg = load_app_config()
    input_root = Path(input_dir or cfg.get("input_dir", str(DATA_DIR))).resolve()
    try:
        full = ensure_under(input_root, input_root / file_path)
    except ValueError:
        return HTMLResponse("Forbidden", status_code=403)
    if not full.is_file():
        return HTMLResponse("Not found", status_code=404)
    return FileResponse(full)
