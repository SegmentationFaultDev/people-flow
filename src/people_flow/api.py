"""Local video analysis with bounded uploads and separate detector instances."""

import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from threading import BoundedSemaphore, Lock
from uuid import uuid4

import cv2
from fastapi import APIRouter, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .api_models import AnalysisResponse
from .assets import model_path
from .detection import make_detector
from .pipeline import VideoConfig, process_video

BASE_PATH = "/video-analysis"
app = FastAPI(
    title="People Flow",
    version=__version__,
    docs_url=f"{BASE_PATH}/docs",
    redoc_url=f"{BASE_PATH}/redoc",
    openapi_url=f"{BASE_PATH}/openapi.json",
)
router = APIRouter(prefix=BASE_PATH)
cv2.setNumThreads(2)
ROOT = Path(__file__).parent
WEB_APP = ROOT / "web" / "app"
app.mount(
    f"{BASE_PATH}/assets", StaticFiles(directory=WEB_APP / "assets", check_dir=False), name="assets"
)
app.mount(f"{BASE_PATH}/fonts", StaticFiles(directory=ROOT / "web" / "fonts"), name="fonts")
MAX_BYTES = 128 * 1024 * 1024
RESULT_FILES = {
    "annotated.webm": "video/webm",
    "report.json": "application/json",
    "events.csv": "text/csv",
    "latency.csv": "text/csv",
}
CAPACITY = BoundedSemaphore(2)
LOCK = Lock()
ACTIVE: set[str] = set()


def results_root() -> Path:
    return Path(
        os.environ.get(
            "PEOPLE_FLOW_RESULTS_DIR", str(Path(tempfile.gettempdir()) / "people-flow-results")
        )
    )


def create_job() -> tuple[str, Path]:
    root = results_root()
    root.mkdir(parents=True, exist_ok=True)
    with LOCK:
        completed = sorted(
            (
                path
                for path in root.iterdir()
                if re.fullmatch(r"[a-f0-9]{32}", path.name)
                and path.name not in ACTIVE
                and (path / ".people-flow-result").is_file()
            ),
            key=lambda path: path.stat().st_mtime,
        )
        for path in completed[:-7]:
            shutil.rmtree(path)
        key = uuid4().hex
        directory = root / key
        directory.mkdir()
        (directory / ".people-flow-result").touch()
        ACTIVE.add(key)
    return key, directory


@app.get("/", include_in_schema=False)
def redirect_to_app():
    return RedirectResponse(f"{BASE_PATH}/")


@router.get("/", include_in_schema=False)
def index():
    if not (WEB_APP / "index.html").is_file():
        raise HTTPException(503, "Build the web interface: cd frontend && npm ci && npm run build")
    return FileResponse(WEB_APP / "index.html")


@router.get("/health")
def health():
    return {
        "status": "ok",
        "yolox_ready": model_path().is_file(),
        "ssdlite_ready": model_path("ssdlite").is_file(),
        "detectors": ["yolox", "hog", "ssdlite"],
    }


@router.post(
    "/analyze",
    response_model=AnalysisResponse,
    summary="Обработать видео и посчитать людей",
    description=(
        "С region возвращает входы, выходы и наблюдаемую занятость многоугольной области. "
        "Без region возвращает пересечения горизонтальной линии up/down. "
        "Формат успешного ответа определяется полем mode."
    ),
)
def analyze(
    file: UploadFile = File(...),
    detector: str = Form("yolox"),
    line_y: float = Form(0.72),
    confidence: float = Form(0.35),
    max_frames: int = Form(900),
    region: str | None = Form(None),
):
    if detector not in {"yolox", "hog", "ssdlite"}:
        raise HTTPException(400, "Unknown detector")
    if not 0 < confidence < 1:
        raise HTTPException(400, "Confidence must be between zero and one")
    try:
        points = None
        if region is not None:
            if len(region) > 8192:
                raise ValueError("Region JSON is too large")
            points = json.loads(region)
            if points is None:
                raise ValueError("Region must contain polygon vertices")
        config = VideoConfig(line_y=line_y, max_frames=max_frames, region=points)
    except ValueError as error:
        raise HTTPException(400, str(error)) from None
    if not CAPACITY.acquire(blocking=False):
        raise HTTPException(503, "Two videos are already processing; retry later")
    key = None
    directory = None
    completed = False
    try:
        key, directory = create_job()
        source = directory / "input.video"
        with source.open("wb") as stream:
            size = 0
            while chunk := file.file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_BYTES:
                    raise HTTPException(413, "Maximum video size is 128 MiB")
                stream.write(chunk)
        if not size:
            raise HTTPException(400, "The uploaded file is empty")
        instance = make_detector(detector, model_path(detector), confidence)
        report = process_video(source, directory, instance, config)
        source.unlink()
        completed = True
        return {
            **report,
            "result_id": key,
            "files": {name: f"{BASE_PATH}/results/{key}/{name}" for name in RESULT_FILES},
        }
    except FileNotFoundError:
        command = (
            "people-flow setup --detector ssdlite" if detector == "ssdlite" else "people-flow setup"
        )
        raise HTTPException(503, f"Run {command} to download the selected model") from None
    except (ValueError, RuntimeError, cv2.error, OSError) as error:
        raise HTTPException(422, str(error)) from None
    finally:
        if directory is not None and not completed:
            shutil.rmtree(directory, ignore_errors=True)
        with LOCK:
            ACTIVE.discard(key)
        CAPACITY.release()


@router.get("/results/{result_id}/{filename}", include_in_schema=False)
def result(result_id: str, filename: str):
    if not re.fullmatch(r"[a-f0-9]{32}", result_id) or filename not in RESULT_FILES:
        raise HTTPException(404, "Unknown result")
    path = results_root() / result_id / filename
    if not path.is_file():
        raise HTTPException(404, "Result not found or expired")
    return FileResponse(path, media_type=RESULT_FILES[filename])


app.include_router(router)
