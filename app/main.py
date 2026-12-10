"""ProctorVision - real-time interview fraud detection (FastAPI app).

Run:   uvicorn app.main:app --port 8001
App:   http://127.0.0.1:8001        (candidate webcam page + reviewer dashboard)
Docs:  http://127.0.0.1:8001/docs   (Swagger UI)
"""
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import config
from app.detector import decode_image
from app.rules import frame_conditions
from app.session import detector, store

MAX_FRAME_BYTES = 3 * 1024 * 1024  # 3 MB per frame
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

app = FastAPI(
    title="ProctorVision API",
    description="Detects phones, extra persons and candidate absence in interview webcam frames with YOLOv8.",
    version="1.0.0",
)


class SessionCreate(BaseModel):
    candidate_name: str = Field(..., min_length=2, max_length=80, examples=["Dev Patel"])


async def _read_image(file: UploadFile):
    data = await file.read()
    if len(data) > MAX_FRAME_BYTES:
        raise HTTPException(status_code=413, detail="Frame larger than 3 MB")
    try:
        return decode_image(data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/health", tags=["system"])
def health():
    return {
        "status": "ok",
        "model": config.MODEL_PATH,
        "person_confidence": config.PERSON_CONF,
        "phone_confidence": config.PHONE_CONF,
        "min_consecutive_frames": config.MIN_CONSECUTIVE_FRAMES,
    }


@app.post("/api/analyze", tags=["detection"])
async def analyze_image(file: UploadFile = File(...)):
    """Analyse one image without a session (quick test of the detector)."""
    frame = await _read_image(file)
    result = detector.detect(frame)
    return {**result.to_dict(), "conditions": sorted(frame_conditions(result.persons, result.phones))}


@app.post("/api/sessions", status_code=201, tags=["sessions"])
def start_session(body: SessionCreate):
    session = store.create(body.candidate_name.strip())
    return session.report()


@app.post("/api/sessions/{session_id}/frames", tags=["sessions"])
async def submit_frame(session_id: str, frame: UploadFile = File(...)):
    """Send one webcam frame (JPEG). Returns what was detected and the live status."""
    session = store.get_active(session_id)
    if session is None:
        if store.load(session_id) is None:
            raise HTTPException(status_code=404, detail="Session not found")
        raise HTTPException(status_code=409, detail="Session is not active")
    image = await _read_image(frame)
    result = detector.detect(image)
    return session.process(image, result)


@app.post("/api/sessions/{session_id}/end", tags=["sessions"])
def end_session(session_id: str):
    if store.get_active(session_id) is None:
        raise HTTPException(status_code=404, detail="No active session with this id")
    return store.finish(session_id)


@app.get("/api/sessions", tags=["reviewer"])
def list_sessions():
    """All sessions, newest first, without the event details."""
    return [
        {k: r[k] for k in ("id", "candidate_name", "status", "started_at", "duration", "frames_analyzed", "integrity_score")}
        | {"violations": len(r["events"])}
        for r in store.list()
    ]


@app.get("/api/sessions/{session_id}", tags=["reviewer"])
def get_session(session_id: str):
    """Full report: integrity score, summary per violation type and a timestamped event list."""
    report = store.load(session_id)
    if report is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return report


@app.get("/api/sessions/{session_id}/events/{event_id}/snapshot", tags=["reviewer"])
def get_snapshot(session_id: str, event_id: int):
    """Evidence image saved when the violation started (with detection boxes drawn)."""
    path = store.snapshot_path(session_id, event_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Snapshot not found")
    return FileResponse(path, media_type="image/jpeg")


@app.delete("/api/sessions/{session_id}", status_code=204, tags=["reviewer"])
def delete_session(session_id: str):
    if not store.delete(session_id):
        raise HTTPException(status_code=404, detail="Session not found")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")
