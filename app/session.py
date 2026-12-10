"""Proctoring sessions: one per candidate interview.

A session collects analysed frames, keeps a ViolationTracker, saves an evidence
snapshot when a violation starts, and writes its report to data/sessions/<id>.json
so the reviewer can see it (both the API and the webcam script use this store).
"""
import json
import logging
import shutil
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from app import config
from app.detector import Detector, FrameResult, annotate
from app.rules import VIOLATION_TYPES, ViolationTracker, frame_conditions, integrity_score


log = logging.getLogger("proctorvision")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _retry(action, attempts: int = 6, delay: float = 0.15):
    """Windows (and OneDrive syncing) can briefly lock a file that was just written or read.
    Retry a few times instead of failing the request."""
    for i in range(attempts):
        try:
            return action()
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(delay)


class Session:
    def __init__(self, candidate_name: str, store: "SessionStore"):
        self.id = uuid.uuid4().hex[:10]
        self.candidate_name = candidate_name
        self.started_at = _now_iso()
        self.ended_at: str | None = None
        self.status = "active"
        self.frames_analyzed = 0
        self.duration = 0.0
        self.last_frame: dict = {"persons": 0, "phones": 0}
        self.tracker = ViolationTracker()
        self._t0 = time.monotonic()
        self._store = store

    def elapsed(self) -> float:
        return time.monotonic() - self._t0

    def process(self, frame: np.ndarray, result: FrameResult, t: float | None = None) -> dict:
        """Apply the rules to one analysed frame. t = seconds since session start."""
        t = self.elapsed() if t is None else t
        self.frames_analyzed += 1
        self.duration = round(t, 2)
        self.last_frame = {"persons": result.persons, "phones": result.phones}

        started = self.tracker.update(frame_conditions(result.persons, result.phones), t)
        for event in started:  # save evidence for every new violation
            event["snapshot"] = self._store.save_snapshot(self.id, event["id"], annotate(frame, result))

        self._store.save(self)
        return {
            "session_id": self.id,
            "t": round(t, 2),
            "persons": result.persons,
            "phones": result.phones,
            "detections": result.to_dict()["detections"],
            "active_violations": self.tracker.active_types(),
            "new_events": started,
            "events_so_far": len(self.tracker.events),
            "integrity_score": integrity_score(self.tracker.events),
        }

    def end(self, t: float | None = None) -> dict:
        t = self.elapsed() if t is None else t
        self.tracker.finish(t)
        self.duration = round(t, 2)
        self.status = "completed"
        self.ended_at = _now_iso()
        self._store.save(self)
        return self.report()

    def report(self) -> dict:
        events = self.tracker.events
        summary = {
            vtype: {
                "count": sum(1 for e in events if e["type"] == vtype),
                "total_seconds": round(sum(e["duration"] for e in events if e["type"] == vtype), 2),
            }
            for vtype in VIOLATION_TYPES
        }
        return {
            "id": self.id,
            "candidate_name": self.candidate_name,
            "status": self.status,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "duration": self.duration,
            "frames_analyzed": self.frames_analyzed,
            "integrity_score": integrity_score(events),
            "violation_summary": summary,
            "events": events,
            "last_frame": self.last_frame,
        }


class SessionStore:
    """Keeps active sessions in memory and every report on disk as JSON."""

    def __init__(self, data_dir: Path = config.DATA_DIR):
        self.sessions_dir = Path(data_dir) / "sessions"
        self.snapshots_dir = Path(data_dir) / "snapshots"
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self.active: dict[str, Session] = {}
        self._lock = threading.Lock()

    # ---- create / save ----
    def create(self, candidate_name: str) -> Session:
        session = Session(candidate_name, self)
        with self._lock:
            self.active[session.id] = session
        self.save(session)
        return session

    def save(self, session: Session) -> None:
        path = self.sessions_dir / f"{session.id}.json"
        tmp = path.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(session.report(), indent=2))
            _retry(lambda: tmp.replace(path))  # atomic: a reader never sees a half-written file
        except OSError as exc:  # never fail a frame because the report file is locked
            log.warning("Could not save session %s yet (%s); will retry on the next frame", session.id, exc)

    def save_snapshot(self, session_id: str, event_id: int, image: np.ndarray) -> str:
        folder = self.snapshots_dir / session_id
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"event_{event_id}.jpg"
        cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return f"{session_id}/event_{event_id}.jpg"

    def finish(self, session_id: str) -> dict:
        with self._lock:
            session = self.active.pop(session_id)
        return session.end()

    # ---- read ----
    def get_active(self, session_id: str) -> Session | None:
        return self.active.get(session_id)

    def load(self, session_id: str) -> dict | None:
        if session_id in self.active:
            return self.active[session_id].report()
        path = self.sessions_dir / f"{session_id}.json"
        if not path.exists():
            return None
        return json.loads(_retry(path.read_text))

    def list(self) -> list[dict]:
        reports = []
        for path in self.sessions_dir.glob("*.json"):
            try:
                reports.append(json.loads(path.read_text()))
            except (json.JSONDecodeError, OSError):  # file being written or locked right now
                continue
        for r in reports:  # sessions not in memory any more (e.g. server restarted) can't continue
            if r["status"] == "active" and r["id"] not in self.active:
                r["status"] = "interrupted"
        return sorted(reports, key=lambda r: r["started_at"], reverse=True)

    def snapshot_path(self, session_id: str, event_id: int) -> Path:
        return self.snapshots_dir / session_id / f"event_{event_id}.jpg"

    def delete(self, session_id: str) -> bool:
        self.active.pop(session_id, None)
        path = self.sessions_dir / f"{session_id}.json"
        if not path.exists():
            return False
        _retry(path.unlink)
        folder = self.snapshots_dir / session_id
        if folder.exists():
            try:
                _retry(lambda: shutil.rmtree(folder))
            except OSError as exc:  # a locked snapshot is left behind, the session is still deleted
                log.warning("Could not remove all snapshots of %s: %s", session_id, exc)
        return True


# Shared instances (the model is loaded once, when this module is imported).
detector = Detector()
store = SessionStore()
