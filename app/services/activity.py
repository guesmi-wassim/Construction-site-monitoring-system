from collections.abc import Iterable
from collections import defaultdict
from dataclasses import dataclass
from typing import Any


WORKER_CLASSES = {"person", "worker", "construction worker"}
MACHINERY_CLASSES = {
    "truck", "dump truck", "dump_truck", "excavator", "bulldozer", "crane",
    "forklift", "tractor", "front loader", "wheel loader", "concrete mixer",
    "cement mixer", "dumptruck", "mobile crane", "tower crane", "concrete pump",
    "machinery", "machine",
}


def classify_zone_activity(
    *,
    analysis_type: str,
    sample_count: int,
    duration_seconds: float,
    worker_count: int,
    machinery_count: int,
    moving_worker_count: int,
    moving_machinery_count: int,
    minimum_observations: int,
    minimum_duration_seconds: float,
) -> dict:
    """Classify a zone conservatively using temporal evidence.

    A still image cannot prove movement, so its status is always UNKNOWN.
    A video is INACTIVE only when enough observations cover a sufficient
    time window and no relevant worker/equipment was detected.
    """
    evidence = {
        "sample_count": sample_count,
        "duration_seconds": round(duration_seconds, 2),
        "worker_detections": worker_count,
        "machinery_detections": machinery_count,
        "moving_workers": moving_worker_count,
        "moving_machinery": moving_machinery_count,
    }

    if analysis_type == "image":
        return {
            "status": "UNKNOWN",
            "confidence": 0.0,
            "evidence": evidence | {"reason": "A single image cannot establish movement or inactivity."},
        }

    enough_data = sample_count >= minimum_observations and duration_seconds >= minimum_duration_seconds
    if not enough_data:
        return {
            "status": "UNKNOWN",
            "confidence": 0.25,
            "evidence": evidence | {"reason": "Not enough video observations or observation time."},
        }

    moving_count = moving_worker_count + moving_machinery_count
    if moving_count > 0:
        confidence = min(0.65 + 0.05 * moving_count, 0.95)
        return {
            "status": "ACTIVE",
            "confidence": round(confidence, 2),
            "evidence": evidence | {"reason": "Movement was measured across tracked video observations."},
        }

    if worker_count == 0 and machinery_count == 0:
        confidence = min(0.60 + 0.02 * sample_count, 0.90)
        return {
            "status": "INACTIVE",
            "confidence": round(confidence, 2),
            "evidence": evidence | {"reason": "No relevant workers or machinery were detected during a sufficient observation window."},
        }

    return {
        "status": "UNKNOWN",
        "confidence": 0.35,
        "evidence": evidence | {"reason": "Objects were present, but movement was not confirmed."},
    }


def new_zone_counters() -> dict:
    return {
        "sample_count": 0,
        "first_timestamp": None,
        "last_timestamp": 0.0,
        "worker_count": 0,
        "machinery_count": 0,
        "moving_worker_count": 0,
        "moving_machinery_count": 0,
        "detections": defaultdict(int),
        "max_speed_px_s": 0.0,
    }


def _normalise_class_name(class_name: str) -> str:
    return class_name.strip().lower().replace("_", " ").replace("-", " ")


def is_worker(class_name: str) -> bool:
    return _normalise_class_name(class_name) in WORKER_CLASSES


def is_machinery(class_name: str) -> bool:
    return _normalise_class_name(class_name) in MACHINERY_CLASSES


@dataclass(slots=True)
class _ZoneActivityState:
    status: str = "UNKNOWN"
    first_timestamp: float | None = None
    last_timestamp: float | None = None
    active_candidate_since: float | None = None
    inactive_candidate_since: float | None = None
    sample_count: int = 0
    moving_sample_count: int = 0
    max_movement_px_s: float = 0.0
    active_duration_seconds: float = 0.0


class ZoneActivityMonitor:
    def __init__(
        self,
        zone_ids: Iterable[int],
        *,
        active_threshold: float,
        inactive_threshold: float,
        active_duration_seconds: float,
        inactive_duration_seconds: float,
        minimum_observations: int,
        minimum_duration_seconds: float,
    ) -> None:
        self._states = {zone_id: _ZoneActivityState() for zone_id in zone_ids}
        self._active_threshold = active_threshold
        self._inactive_threshold = inactive_threshold
        self._active_duration_seconds = active_duration_seconds
        self._inactive_duration_seconds = inactive_duration_seconds
        self._minimum_observations = minimum_observations
        self._minimum_duration_seconds = minimum_duration_seconds

    def update(
        self,
        timestamp_seconds: float,
        movement_by_zone: dict[int, float],
    ) -> list[dict[str, Any]]:
        events = []
        for zone_id, state in self._states.items():
            movement = movement_by_zone.get(zone_id, 0.0)
            if state.first_timestamp is None:
                state.first_timestamp = timestamp_seconds
            if state.last_timestamp is not None and state.status == "ACTIVE":
                state.active_duration_seconds += max(0.0, timestamp_seconds - state.last_timestamp)
            state.last_timestamp = timestamp_seconds
            state.sample_count += 1
            state.max_movement_px_s = max(state.max_movement_px_s, movement)

            elapsed = timestamp_seconds - state.first_timestamp
            enough_evidence = (
                state.sample_count >= self._minimum_observations
                and elapsed >= self._minimum_duration_seconds
            )
            previous_status = state.status

            if movement >= self._active_threshold:
                state.moving_sample_count += 1
                if state.active_candidate_since is None:
                    state.active_candidate_since = timestamp_seconds
                state.inactive_candidate_since = None
                if (
                    enough_evidence
                    and timestamp_seconds - state.active_candidate_since >= self._active_duration_seconds
                ):
                    state.status = "ACTIVE"
            elif movement <= self._inactive_threshold:
                if state.inactive_candidate_since is None:
                    state.inactive_candidate_since = timestamp_seconds
                state.active_candidate_since = None
                if (
                    enough_evidence
                    and timestamp_seconds - state.inactive_candidate_since >= self._inactive_duration_seconds
                ):
                    state.status = "INACTIVE"
            else:
                state.active_candidate_since = None
                state.inactive_candidate_since = None

            if state.status != previous_status:
                events.append(
                    {
                        "type": "zone_activity_changed",
                        "zone_id": zone_id,
                        "timestamp_seconds": round(timestamp_seconds, 3),
                        "previous_status": previous_status,
                        "status": state.status,
                    }
                )
        return events

    def result(
        self,
        zone_id: int,
        *,
        worker_detections: int,
        machinery_detections: int,
        moving_workers: int,
        moving_machinery: int,
    ) -> dict[str, Any]:
        state = self._states[zone_id]
        duration = (
            state.last_timestamp - state.first_timestamp
            if state.first_timestamp is not None and state.last_timestamp is not None
            else 0.0
        )
        enough_evidence = (
            state.sample_count >= self._minimum_observations
            and duration >= self._minimum_duration_seconds
        )
        status = state.status if enough_evidence else "UNKNOWN"
        if status == "ACTIVE":
            confidence = min(0.65 + 0.05 * state.moving_sample_count, 0.95)
            reason = "Movement above the active threshold was sustained."
        elif status == "INACTIVE":
            confidence = min(0.60 + 0.02 * state.sample_count, 0.90)
            reason = "Movement remained below the inactive threshold for the required duration."
        else:
            confidence = 0.25
            reason = "Insufficient evidence or no sustained activity state was established."

        return {
            "status": status,
            "confidence": round(confidence, 2),
            "evidence": {
                "sample_count": state.sample_count,
                "duration_seconds": round(duration, 2),
                "active_duration_seconds": round(state.active_duration_seconds, 2),
                "max_movement_px_s": round(state.max_movement_px_s, 2),
                "worker_detections": worker_detections,
                "machinery_detections": machinery_detections,
                "moving_workers": moving_workers,
                "moving_machinery": moving_machinery,
                "reason": reason,
            },
        }
