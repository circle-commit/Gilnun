"""Per-class confidence thresholds for the 31-class sidewalk YOLO11m v2 detector.

Calibrated on a leak-free 50/50 split of 4,938 portrait-cropped evaluation frames
(4,739 first-person walking frames + 199 sidewalk recordings) using safety-weighted
F_beta objectives:
- Small ground hazards (`trash_bin`) use a lower floor (`0.22`) to recover recall (+6.0%p).
- Core safety hazards (`truck`, `bus`, `motorcycle`, `wheelchair`, `stroller`, `dog`,
  `fire_hydrant`, `bench`) keep the sensitive `0.25` floor.
- High-precision hazards (`bicycle`, `bollard`, `barricade`, `traffic_cone`, `scooter`,
  `car`, `person`) use loss-free / near-loss-free thresholds (`0.28..0.42`) that trim false
  positives while preserving safety recall.
- High-clutter street furniture (`pole`, `tree_trunk`, `movable_signage`, `trash`, `chair`,
  `table`, `carrier`) use higher thresholds (`0.42..0.55`) to cut visual & tracker false
  alarms by 18-24%.

Keep in sync with:
- `frontend/IOS_Swift/Gilnun/ObjectDetector.swift`
- `frontend/Android/app/src/main/java/com/kojingapla/glass/ObjectDetector.kt`
"""

from __future__ import annotations

DEFAULT_CONFIDENCE_THRESHOLD: float = 0.25

CLASS_CONFIDENCE_THRESHOLDS: dict[str, float] = {
    "person": 0.42,
    "car": 0.35,
    "truck": 0.25,
    "bus": 0.25,
    "bicycle": 0.28,
    "motorcycle": 0.25,
    "scooter": 0.35,
    "wheelchair": 0.25,
    "stroller": 0.25,
    "traffic_light": 0.30,
    "traffic_sign": 0.30,
    "pole": 0.45,
    "bollard": 0.30,
    "bench": 0.25,
    "tree_trunk": 0.48,
    "movable_signage": 0.55,
    "potted_plant": 0.30,
    "parking_meter": 0.30,
    "stop": 0.30,
    "table": 0.42,
    "barricade": 0.30,
    "chair": 0.42,
    "fire_hydrant": 0.25,
    "kiosk": 0.30,
    "carrier": 0.42,
    "dog": 0.25,
    "traffic_light_controller": 0.30,
    "power_controller": 0.30,
    "traffic_cone": 0.32,
    "trash": 0.42,
    "trash_bin": 0.22,
}

NMS_CONFIDENCE_THRESHOLD: float = min(
    DEFAULT_CONFIDENCE_THRESHOLD,
    *CLASS_CONFIDENCE_THRESHOLDS.values(),
)


def minimum_confidence(label: str, default: float = DEFAULT_CONFIDENCE_THRESHOLD) -> float:
    """Return the calibrated minimum confidence threshold for `label`."""

    return CLASS_CONFIDENCE_THRESHOLDS.get(label, default)
