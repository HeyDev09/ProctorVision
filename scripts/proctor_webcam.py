"""Proctor a session straight from the webcam (or a video file) with OpenCV.

    python scripts/proctor_webcam.py --name "Dev Patel"
    python scripts/proctor_webcam.py --name "Test" --source sample_video.mp4

A window shows the live feed with detection boxes and status. Press Q to stop.
The report is saved in data/sessions/, so it also appears in the reviewer dashboard.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # so "import app" works

import cv2  # noqa: E402

from app.detector import annotate  # noqa: E402
from app.session import detector, store  # noqa: E402


def draw_status(frame, status: dict):
    active = status["active_violations"]
    color = (0, 0, 255) if active else (0, 170, 0)
    text = "VIOLATION: " + ", ".join(active) if active else "OK"
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 34), (30, 30, 30), -1)
    cv2.putText(frame, f"{text}   persons={status['persons']} phones={status['phones']}   "
                       f"score={status['integrity_score']}", (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def main():
    parser = argparse.ArgumentParser(description="ProctorVision webcam proctoring")
    parser.add_argument("--name", required=True, help="Candidate name")
    parser.add_argument("--source", default="0", help="Webcam index (0) or path to a video file")
    parser.add_argument("--fps", type=float, default=2.0, help="Frames analysed per second (default 2)")
    parser.add_argument("--no-window", action="store_true", help="Don't show the video window")
    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        sys.exit(f"Could not open video source {args.source!r}")

    is_file = not isinstance(source, int)
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    session = store.create(args.name)
    print(f"Session {session.id} started for {args.name}. Press Q in the window to stop.")

    interval = 1.0 / args.fps
    next_t = 0.0
    frame_index = 0
    start = time.monotonic()
    status = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        # time of this frame: video time for files, wall-clock time for the webcam
        t = frame_index / video_fps if is_file else time.monotonic() - start
        frame_index += 1
        if t < next_t:  # only analyse a few frames per second (saves CPU)
            continue
        next_t = t + interval

        result = detector.detect(frame)
        status = session.process(frame, result, t=t)
        for event in status["new_events"]:
            print(f"[{t:6.1f}s] VIOLATION: {event['label']} (since {event['start']:.1f}s)")

        if not args.no_window:
            view = annotate(frame, result)
            draw_status(view, status)
            cv2.imshow("ProctorVision (press Q to stop)", view)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break

    cap.release()
    cv2.destroyAllWindows()
    end_t = (frame_index / video_fps) if is_file else time.monotonic() - start
    store.active.pop(session.id, None)
    report = session.end(t=end_t)

    print("\n===== Session report =====")
    print(f"Candidate:       {report['candidate_name']}")
    print(f"Duration:        {report['duration']} s   frames analysed: {report['frames_analyzed']}")
    print(f"Integrity score: {report['integrity_score']} / 100")
    for e in report["events"]:
        print(f"  {e['start']:7.1f}s - {e['end']:7.1f}s  ({e['duration']:5.1f}s)  {e['label']}")
    if not report["events"]:
        print("  No violations.")
    print(f"Saved to data/sessions/{report['id']}.json")


if __name__ == "__main__":
    main()
