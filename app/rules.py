"""Turns per-frame detections into violation events, and computes the integrity score.

Per frame we check three conditions:
    phone             -> at least one cell phone detected
    multiple_persons  -> two or more persons detected
    absent            -> no person detected

To avoid false alarms from a single bad frame, a violation only STARTS after the
condition is seen in MIN_CONSECUTIVE_FRAMES frames in a row, and only ENDS after
it has been gone for the same number of frames (this is called debouncing).
"""
from dataclasses import dataclass

from app import config

VIOLATION_TYPES = ("phone", "multiple_persons", "absent")


def frame_conditions(persons: int, phones: int) -> set[str]:
    conditions = set()
    if phones > 0:
        conditions.add("phone")
    if persons >= 2:
        conditions.add("multiple_persons")
    if persons == 0:
        conditions.add("absent")
    return conditions


@dataclass
class _TypeState:
    seen_streak: int = 0        # consecutive frames WITH the condition
    clear_streak: int = 0       # consecutive frames WITHOUT the condition
    streak_start: float = 0.0   # time of the first frame of the current "seen" streak
    clear_start: float = 0.0    # time of the first frame of the current "clear" streak
    active: dict | None = None  # the open event, if any


class ViolationTracker:
    def __init__(self, min_frames: int = config.MIN_CONSECUTIVE_FRAMES):
        self.min_frames = min_frames
        self.state = {t: _TypeState() for t in VIOLATION_TYPES}
        self.events: list[dict] = []
        self._next_id = 1

    def update(self, conditions: set[str], t: float) -> list[dict]:
        """Feed one analysed frame (at time t seconds). Returns events that STARTED on this frame."""
        started = []
        for vtype, st in self.state.items():
            if vtype in conditions:
                if st.seen_streak == 0:
                    st.streak_start = t
                st.seen_streak += 1
                st.clear_streak = 0
                if st.active is None and st.seen_streak >= self.min_frames:
                    st.active = {
                        "id": self._next_id,
                        "type": vtype,
                        "label": config.VIOLATION_LABELS[vtype],
                        "start": round(st.streak_start, 2),
                        "end": None,
                        "duration": 0.0,
                    }
                    self._next_id += 1
                    self.events.append(st.active)
                    started.append(st.active)
            else:
                if st.clear_streak == 0:
                    st.clear_start = t
                st.clear_streak += 1
                st.seen_streak = 0
                if st.active is not None and st.clear_streak >= self.min_frames:
                    self._close(st, st.clear_start)
            if st.active is not None:  # keep duration of open events up to date
                st.active["duration"] = round(max(0.0, t - st.active["start"]), 2)
        return started

    def finish(self, t: float) -> None:
        """Close every open event at the end of the session."""
        for st in self.state.values():
            if st.active is not None:
                self._close(st, t)

    @staticmethod
    def _close(st: _TypeState, end_t: float) -> None:
        st.active["end"] = round(end_t, 2)
        st.active["duration"] = round(max(0.0, end_t - st.active["start"]), 2)
        st.active = None

    def active_types(self) -> list[str]:
        return [t for t, st in self.state.items() if st.active is not None]


def event_penalty(event: dict) -> float:
    base, per_second = config.PENALTIES[event["type"]]
    return min(config.MAX_PENALTY_PER_EVENT, base + per_second * event["duration"])


def integrity_score(events: list[dict]) -> float:
    """100 = clean session. Each violation subtracts base + per-second x duration (capped)."""
    return round(max(0.0, 100.0 - sum(event_penalty(e) for e in events)), 1)
