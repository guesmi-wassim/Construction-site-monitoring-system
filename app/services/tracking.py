from collections import deque
from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class TrackState:
    tracker_id: int
    instance_id: int
    class_name: str
    history: deque[bool]
    first_seen_seconds: float
    last_seen_seconds: float
    raw_bbox: list[float]
    smoothed_bbox: list[float]
    speed_px_s: float = 0.0
    max_speed_px_s: float = 0.0
    missed_frames: int = 0
    confirmed: bool = False
    last_observation_seconds: float | None = None
    zone_id: int | None = None

    @property
    def stability_score(self) -> float:
        if not self.history:
            return 0.0
        return sum(self.history) / len(self.history)

    @property
    def detection_count(self) -> int:
        return sum(self.history)


class TrackManager:
    def __init__(
        self,
        *,
        min_hits: int,
        stability_window: int,
        min_stability: float,
        smoothing_alpha: float,
        lost_timeout_seconds: float,
    ) -> None:
        self._min_hits = min_hits
        self._history_size = stability_window
        self._min_stability = min_stability
        self._smoothing_alpha = smoothing_alpha
        self._lost_timeout_seconds = lost_timeout_seconds
        self._states: dict[int, TrackState] = {}
        self._next_instance_id = 1

    @property
    def states(self) -> tuple[TrackState, ...]:
        return tuple(self._states.values())

    def update(
        self,
        detections: list[dict[str, Any]],
        timestamp_seconds: float,
    ) -> list[TrackState | None]:
        tracker_ids = {
            int(detection["tracker_id"])
            for detection in detections
            if detection.get("tracker_id") is not None
        }

        expired_ids = [
            tracker_id
            for tracker_id, state in self._states.items()
            if timestamp_seconds - state.last_seen_seconds > self._lost_timeout_seconds
        ]
        for tracker_id in expired_ids:
            del self._states[tracker_id]

        for tracker_id, state in self._states.items():
            if tracker_id not in tracker_ids:
                state.history.append(False)
                state.missed_frames += 1
                state.speed_px_s = 0.0

        output: list[TrackState | None] = []
        updated_ids: set[int] = set()
        for detection in detections:
            raw_tracker_id = detection.get("tracker_id")
            if raw_tracker_id is None:
                output.append(None)
                continue

            tracker_id = int(raw_tracker_id)
            state = self._states.get(tracker_id)
            bbox = [float(value) for value in detection["bbox"]]
            if state is None:
                history: deque[bool] = deque(maxlen=self._history_size)
                history.append(True)
                state = TrackState(
                    tracker_id=tracker_id,
                    instance_id=self._next_instance_id,
                    class_name=str(detection["class_name"]),
                    history=history,
                    first_seen_seconds=timestamp_seconds,
                    last_seen_seconds=timestamp_seconds,
                    raw_bbox=bbox,
                    smoothed_bbox=bbox.copy(),
                )
                self._next_instance_id += 1
                self._states[tracker_id] = state
            elif tracker_id not in updated_ids:
                state.history.append(True)
                old_center = _bbox_center(state.smoothed_bbox)
                delta_time = timestamp_seconds - state.last_seen_seconds
                state.raw_bbox = bbox
                state.smoothed_bbox = smooth_bbox(
                    state.smoothed_bbox,
                    bbox,
                    self._smoothing_alpha,
                )
                new_center = _bbox_center(state.smoothed_bbox)
                state.speed_px_s = (
                    _distance(old_center, new_center) / delta_time
                    if delta_time > 0
                    else 0.0
                )
                state.max_speed_px_s = max(state.max_speed_px_s, state.speed_px_s)
                state.last_seen_seconds = timestamp_seconds
                state.missed_frames = 0
                state.class_name = str(detection["class_name"])

            state.confirmed = state.confirmed or (
                state.detection_count >= self._min_hits
                and state.stability_score >= self._min_stability
            )
            updated_ids.add(tracker_id)
            output.append(state)

        return output


def smooth_bbox(previous: list[float], current: list[float], alpha: float) -> list[float]:
    return [
        alpha * current_value + (1.0 - alpha) * previous_value
        for previous_value, current_value in zip(previous, current)
    ]


def _bbox_center(bbox: list[float]) -> tuple[float, float]:
    return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)


def _distance(first: tuple[float, float], second: tuple[float, float]) -> float:
    return ((second[0] - first[0]) ** 2 + (second[1] - first[1]) ** 2) ** 0.5
