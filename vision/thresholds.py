"""Per-class confidence thresholds for the 31-class sidewalk YOLO26m v3 detector.

Calibrated on a leak-free 50/50 contiguous-block split across 6,551 multi-domain
evaluation frames (`sidewalk28`, `fp31`, `indoor`, `ext`) using safety-weighted F_beta
objectives and bounded hybrid safety guards:
- Small & vulnerable ground/mobility hazards (`bicycle`, `motorcycle`, `wheelchair`,
  `barricade`, `dog`, `trash_bin`) use the sensitive `0.22` floor.
- Core safety & weak-class boosted hazards (`truck`, `scooter`, `stroller`, `bollard`,
  `potted_plant`, `fire_hydrant`) use `0.25`; `bench` (`0.28`) and `bus`, `traffic_light`,
  `parking_meter`, `kiosk`, `traffic_light_controller`, `power_controller`, `traffic_cone`
  use `0.30`; `car` uses `0.32`.
- Moderate-precision pedestrians & signage (`traffic_sign` `0.35`, `stop` `0.38`, `person`
  `0.40`) trim background false positives without sacrificing safety recall.
- High-clutter street & indoor furniture (`chair`, `trash` `0.42`, `tree_trunk`, `carrier`
  `0.45`, `pole`, `table` `0.48`, `movable_signage` `0.55`) suppress visual & tracker chatter.

Keep in sync with:
- `frontend/IOS_Swift/Gilnun/ObjectDetector.swift`
- `frontend/Android/app/src/main/java/com/kojingapla/glass/ObjectDetector.kt`
"""

from __future__ import annotations

DEFAULT_CONFIDENCE_THRESHOLD: float = 0.25

CLASS_CONFIDENCE_THRESHOLDS: dict[str, float] = {
    "person": 0.38,
    "car": 0.35,
    "truck": 0.25,
    "bus": 0.32,
    "bicycle": 0.22,
    "motorcycle": 0.22,
    "scooter": 0.22,
    "wheelchair": 0.22,
    "stroller": 0.25,
    "traffic_light": 0.30,
    "traffic_sign": 0.38,
    "pole": 0.48,
    "bollard": 0.25,
    "bench": 0.25,
    "tree_trunk": 0.42,
    "movable_signage": 0.55,
    "potted_plant": 0.25,
    "parking_meter": 0.30,
    "stop": 0.38,
    "table": 0.45,
    "barricade": 0.22,
    "chair": 0.45,
    "fire_hydrant": 0.25,
    "kiosk": 0.30,
    "carrier": 0.45,
    "dog": 0.25,
    "traffic_light_controller": 0.30,
    "power_controller": 0.30,
    "traffic_cone": 0.25,
    "trash": 0.40,
    "trash_bin": 0.22,
}

NMS_CONFIDENCE_THRESHOLD: float = min(
    DEFAULT_CONFIDENCE_THRESHOLD,
    *CLASS_CONFIDENCE_THRESHOLDS.values(),
)


def minimum_confidence(label: str, default: float = DEFAULT_CONFIDENCE_THRESHOLD) -> float:
    """Return the calibrated minimum confidence threshold for `label`."""

    return CLASS_CONFIDENCE_THRESHOLDS.get(label, default)
