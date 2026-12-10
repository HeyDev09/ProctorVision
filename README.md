# ProctorVision — Real-Time Interview Fraud Detection

ProctorVision watches a candidate's webcam during an online interview or test and flags signs of cheating:

- **Mobile phone** in view
- **Multiple persons** in the frame
- **Candidate absent** from the frame

Frames are analysed with a pre-trained **YOLOv8** object-detection model. Each violation is logged with
**start/end timestamps** and an **evidence snapshot**, and every session gets an **integrity score** out of 100.
Reviewers see the results in a dashboard served by a **FastAPI** backend.

## Features

- Browser-based proctoring: the candidate page captures the webcam and sends ~2 frames/second to the API.
- Standalone OpenCV script that proctors straight from the webcam or a video file.
- Debouncing: a violation starts only after it is seen in 3 frames in a row, so one bad frame isn't a false alarm.
- Integrity score per session, violation summary, timeline and evidence snapshots with detection boxes.
- REST API with Swagger docs at `/docs`.

## Tech stack

| Layer | Technology |
|---|---|
| Detection | YOLOv8 nano (Ultralytics, pre-trained on COCO) |
| Video / images | OpenCV |
| Backend API | Python, FastAPI, Pydantic |
| Storage | JSON reports + JPEG snapshots on disk |
| Frontend | HTML, CSS, JavaScript (getUserMedia, Canvas, Fetch API) |
| Tests | pytest + FastAPI TestClient |

## How it works

```
Webcam ──► browser (getUserMedia → canvas → JPEG)          or   scripts/proctor_webcam.py (cv2.VideoCapture)
                │  POST /api/sessions/{id}/frames                         │
                ▼                                                          ▼
           FastAPI ──► detector.py   YOLOv8: count persons (class 0) and phones (class 67)
                   ──► rules.py      conditions → debounced violation events → integrity score
                   ──► session.py    session state, evidence snapshots, JSON report in data/
                ▼
           Reviewer dashboard ──► GET /api/sessions, /api/sessions/{id}, snapshots
```

**Per-frame rules**

| Condition | Violation |
|---|---|
| a cell phone is detected (confidence ≥ 0.35) | `phone` |
| 2 or more persons detected (confidence ≥ 0.50) | `multiple_persons` |
| no person detected | `absent` |

**Integrity score** = 100 − Σ penalty per event, where penalty = base + per-second × duration (max 40 per event):

| Violation | Base | Per second |
|---|---|---|
| Mobile phone | 15 | 1.0 |
| Multiple persons | 10 | 1.0 |
| Candidate absent | 5 | 0.5 |

All thresholds and penalties are in `app/config.py`.

## Project structure

```
ProctorVision/
├── app/
│   ├── main.py        FastAPI app and endpoints, serves the dashboard
│   ├── config.py      thresholds, penalties, paths
│   ├── detector.py    YOLOv8 wrapper, box drawing, image decoding
│   ├── rules.py       violation conditions, debouncing tracker, integrity score
│   └── session.py     sessions, evidence snapshots, JSON report store
├── static/            index.html, style.css, app.js (candidate + reviewer pages)
├── scripts/
│   └── proctor_webcam.py   OpenCV webcam / video-file proctoring
├── tests/             pytest tests
├── data/              created at runtime: sessions/*.json, snapshots/ (git-ignored)
├── requirements.txt
├── setup.bat / run.bat / webcam.bat   Windows helper scripts
└── README.md
```

## Setup and run (Windows)

1. Install **Python 3.10+** (tick "Add Python to PATH").
2. Double-click **`setup.bat`** (installs FastAPI, Ultralytics, PyTorch and OpenCV; ~5 minutes the first time).
3. Double-click **`run.bat`**, open **<http://127.0.0.1:8001>**.
   - **Candidate** tab: enter a name → **Start session** → allow camera access.
     Try holding up a phone, having someone stand behind you, or leaving the frame.
   - **End session** → the **Reviewer** tab shows the score, timeline and evidence.
4. API docs: <http://127.0.0.1:8001/docs>

The YOLOv8 nano model (`yolov8n.pt`, ~6 MB) downloads automatically on first use.

**Webcam script (no browser):** double-click `webcam.bat`, or

```bat
venv\Scripts\activate
python scripts\proctor_webcam.py --name "Your Name"
python scripts\proctor_webcam.py --name "Test" --source path\to\video.mp4
```

Press **Q** in the video window to stop. The report also appears in the Reviewer tab.

**Tests:** `venv\Scripts\activate` then `pytest -v`

## API endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/health` | Model and thresholds in use |
| POST | `/api/analyze` | Analyse one image without a session |
| POST | `/api/sessions` | Start a session (`candidate_name`) |
| POST | `/api/sessions/{id}/frames` | Send a webcam frame (multipart field `frame`) |
| POST | `/api/sessions/{id}/end` | End the session, get the final report |
| GET | `/api/sessions` | List sessions (reviewer) |
| GET | `/api/sessions/{id}` | Full report: score, summary, timestamped events |
| GET | `/api/sessions/{id}/events/{event_id}/snapshot` | Evidence image |
| DELETE | `/api/sessions/{id}` | Delete a session and its snapshots |

## Limitations and next steps

- Detects objects only: no face recognition (same person throughout?), gaze or head-pose tracking, or audio.
- Small or partly hidden phones can be missed; low light reduces accuracy.
- The pre-trained COCO model was not fine-tuned on proctoring footage.
- Next steps: face verification, gaze estimation, audio detection of a second voice,
  fine-tuning YOLOv8 on webcam images of phones, and a message queue for many concurrent sessions.

## Privacy

Frames are processed by the local server and are not stored, except evidence snapshots of violations in `data/`
(git-ignored). Proctoring should only be used with the candidate's informed consent.

## License note

YOLOv8 (Ultralytics) is licensed under AGPL-3.0.
