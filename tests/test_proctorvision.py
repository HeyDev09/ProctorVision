"""Tests. Run:  pytest -v

The first run downloads the YOLOv8 nano model (~6 MB). Real-image tests use the
sample photos that ship inside the ultralytics package (bus.jpg, zidane.jpg).
"""
import os
import tempfile
from pathlib import Path

os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="proctorvision_test_")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import ultralytics  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402
from app.rules import ViolationTracker, event_penalty, frame_conditions, integrity_score  # noqa: E402

client = TestClient(app)
ASSETS = Path(ultralytics.__file__).parent / "assets"
CROWD = (ASSETS / "bus.jpg").read_bytes()  # several people
BLANK = cv2.imencode(".jpg", np.full((480, 640, 3), 200, np.uint8))[1].tobytes()  # nobody


# ---------- rules (no model needed) ----------

def test_frame_conditions():
    assert frame_conditions(persons=1, phones=0) == set()
    assert frame_conditions(persons=0, phones=0) == {"absent"}
    assert frame_conditions(persons=2, phones=0) == {"multiple_persons"}
    assert frame_conditions(persons=1, phones=1) == {"phone"}


def test_single_bad_frame_is_not_a_violation():
    tracker = ViolationTracker(min_frames=3)
    tracker.update({"phone"}, 0.0)
    tracker.update(set(), 0.5)
    tracker.update({"phone"}, 1.0)
    assert tracker.events == []


def test_violation_starts_after_consecutive_frames_and_ends_after_clear_frames():
    tracker = ViolationTracker(min_frames=3)
    for t in (0.0, 0.5, 1.0):
        tracker.update({"phone"}, t)
    assert tracker.active_types() == ["phone"]
    assert tracker.events[0]["start"] == 0.0
    for t in (1.5, 2.0, 2.5):
        tracker.update(set(), t)
    assert tracker.active_types() == []
    assert tracker.events[0]["end"] == 1.5
    assert tracker.events[0]["duration"] == 1.5


def test_integrity_score():
    phone = {"type": "phone", "duration": 5.0}      # 15 + 1 * 5   = 20
    absent = {"type": "absent", "duration": 10.0}   # 5 + 0.5 * 10 = 10
    assert event_penalty(phone) == 20.0
    assert integrity_score([phone, absent]) == 70.0
    long_phone = {"type": "phone", "duration": 600.0}
    assert event_penalty(long_phone) == 40.0         # capped per event
    assert integrity_score([long_phone] * 3) == 0.0  # never below 0


# ---------- detector on real images ----------

def test_detects_multiple_persons():
    res = client.post("/api/analyze", files={"file": ("bus.jpg", CROWD, "image/jpeg")}).json()
    assert res["persons"] >= 2
    assert "multiple_persons" in res["conditions"]


def test_empty_frame_means_absent():
    res = client.post("/api/analyze", files={"file": ("blank.jpg", BLANK, "image/jpeg")}).json()
    assert res["persons"] == 0
    assert res["conditions"] == ["absent"]


def test_rejects_non_image():
    res = client.post("/api/analyze", files={"file": ("x.jpg", b"not an image", "image/jpeg")})
    assert res.status_code == 400


# ---------- full session through the API ----------

def test_session_flow():
    session = client.post("/api/sessions", json={"candidate_name": "Test Candidate"}).json()
    sid = session["id"]

    for _ in range(3):
        status = client.post(f"/api/sessions/{sid}/frames", files={"frame": ("f.jpg", CROWD, "image/jpeg")}).json()
    assert status["active_violations"] == ["multiple_persons"]

    for _ in range(3):
        status = client.post(f"/api/sessions/{sid}/frames", files={"frame": ("f.jpg", BLANK, "image/jpeg")}).json()
    assert status["active_violations"] == ["absent"]

    report = client.post(f"/api/sessions/{sid}/end").json()
    assert report["status"] == "completed"
    assert [e["type"] for e in report["events"]] == ["multiple_persons", "absent"]
    assert all(e["end"] is not None for e in report["events"])
    assert report["integrity_score"] < 100

    snap = client.get(f"/api/sessions/{sid}/events/1/snapshot")
    assert snap.status_code == 200 and snap.headers["content-type"] == "image/jpeg"

    listed = client.get("/api/sessions").json()
    assert any(s["id"] == sid and s["violations"] == 2 for s in listed)

    # ended sessions don't accept frames
    again = client.post(f"/api/sessions/{sid}/frames", files={"frame": ("f.jpg", BLANK, "image/jpeg")})
    assert again.status_code == 409

    assert client.delete(f"/api/sessions/{sid}").status_code == 204
    assert client.get(f"/api/sessions/{sid}").status_code == 404


def test_validation_and_not_found():
    assert client.post("/api/sessions", json={"candidate_name": "x"}).status_code == 422
    assert client.get("/api/sessions/nope").status_code == 404
