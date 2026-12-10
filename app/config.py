"""All tunable settings in one place (override any of them with environment variables)."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent

# Where session reports (JSON) and evidence snapshots (JPEG) are saved.
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))

# YOLOv8 model. "yolov8n.pt" (nano) is downloaded automatically on first run (~6 MB).
MODEL_PATH = os.getenv("MODEL_PATH", "yolov8n.pt")
IMAGE_SIZE = int(os.getenv("IMAGE_SIZE", "640"))

# COCO class ids used by the pre-trained YOLOv8 model.
PERSON_CLASS = 0
PHONE_CLASS = 67  # "cell phone"

# Minimum confidence to accept a detection. Phones are small, so a lower threshold.
PERSON_CONF = float(os.getenv("PERSON_CONF", "0.50"))
PHONE_CONF = float(os.getenv("PHONE_CONF", "0.35"))

# A condition must be seen in this many analysed frames IN A ROW before a violation
# starts (and be gone for this many frames before it ends). Stops one bad frame
# from creating a false alarm.
MIN_CONSECUTIVE_FRAMES = int(os.getenv("MIN_CONSECUTIVE_FRAMES", "3"))

# Integrity score: start at 100, each violation event subtracts
#   base penalty + per-second penalty x duration   (capped per event)
PENALTIES = {
    #  type                base  per_second
    "phone":            (15.0, 1.0),
    "multiple_persons": (10.0, 1.0),
    "absent":           (5.0, 0.5),
}
MAX_PENALTY_PER_EVENT = 40.0

# Human-readable labels for the UI and reports.
VIOLATION_LABELS = {
    "phone": "Mobile phone detected",
    "multiple_persons": "Multiple persons in frame",
    "absent": "Candidate not in frame",
}
