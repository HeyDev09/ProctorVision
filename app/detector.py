"""Object detection with a pre-trained YOLOv8 model.

YOLO ("You Only Look Once") finds every object in an image in a single pass of
the neural network, so it is fast enough for real-time video. The pre-trained
model is trained on the COCO dataset (80 classes), which already includes
"person" (class 0) and "cell phone" (class 67) - so no training is needed.
"""
import threading
from dataclasses import dataclass, field

import cv2
import numpy as np
from ultralytics import YOLO

from app import config


@dataclass
class Detection:
    label: str          # "person" or "phone"
    confidence: float   # 0..1
    box: list[int]      # [x1, y1, x2, y2] in pixels


@dataclass
class FrameResult:
    persons: int = 0
    phones: int = 0
    detections: list[Detection] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "persons": self.persons,
            "phones": self.phones,
            "detections": [d.__dict__ for d in self.detections],
        }


class Detector:
    def __init__(self, model_path: str = config.MODEL_PATH):
        self.model = YOLO(model_path)
        self._lock = threading.Lock()  # one prediction at a time (API may call from many threads)

    def detect(self, frame: np.ndarray) -> FrameResult:
        """Run YOLOv8 on one BGR frame and count persons and phones."""
        min_conf = min(config.PERSON_CONF, config.PHONE_CONF)
        with self._lock:
            results = self.model.predict(
                frame,
                conf=min_conf,
                classes=[config.PERSON_CLASS, config.PHONE_CLASS],  # ignore the other 78 classes
                imgsz=config.IMAGE_SIZE,
                verbose=False,
            )
        result = FrameResult()
        boxes = results[0].boxes
        for cls_id, conf, xyxy in zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist()):
            cls_id = int(cls_id)
            if cls_id == config.PERSON_CLASS and conf >= config.PERSON_CONF:
                result.persons += 1
                label = "person"
            elif cls_id == config.PHONE_CLASS and conf >= config.PHONE_CONF:
                result.phones += 1
                label = "phone"
            else:
                continue
            result.detections.append(Detection(label, round(conf, 3), [int(v) for v in xyxy]))
        return result


def annotate(frame: np.ndarray, result: FrameResult) -> np.ndarray:
    """Draw bounding boxes and labels on a copy of the frame (used for evidence snapshots)."""
    out = frame.copy()
    for d in result.detections:
        color = (0, 0, 255) if d.label == "phone" else (0, 200, 0)  # BGR: red phones, green persons
        x1, y1, x2, y2 = d.box
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        text = f"{d.label} {d.confidence:.2f}"
        cv2.putText(out, text, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return out


def decode_image(data: bytes) -> np.ndarray:
    """Turn uploaded JPEG/PNG bytes into an OpenCV BGR image."""
    frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Could not decode image. Send a JPEG or PNG.")
    return frame
