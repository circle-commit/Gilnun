"""Per-class confidence thresholds for the 34-class sidewalk YOLO26m v4 detector.

Calibrated on a leak-free 50/50 contiguous-block split across all 5 multi-domain
evaluation suites (`sidewalk28`, `fp31`, `indoor`, `ext`, `nav34`) using safety-weighted
F_beta objectives and bounded hybrid safety guards (`OUTDOOR_ONLY_INDOOR_GUARD` on
`crosswalk`, `bollard`, `traffic_sign`, `movable_signage`):
- Small & vulnerable ground/mobility hazards (`motorcycle`, `scooter`, `bollard`,
  `potted_plant`, `barricade`) use the sensitive `0.18` floor; `bus` and `door` use `0.20`;
  `person` and `wheelchair` use `0.22`; `trash_bin` uses `0.24`.
- Core elevation & vehicle hazards (`truck`, `stroller`, `bench`, `fire_hydrant`, `stairs`)
  use `0.25`; `bicycle` and `dog` use `0.28`; `parking_meter`, `kiosk`, `carrier`,
  `traffic_light_controller`, `power_controller` use `0.30`; `tree_trunk` uses `0.32`.
- Outdoor navigation & signage (`crosswalk` `0.35`, `car`, `traffic_sign`, `traffic_cone`
  `0.38`, `movable_signage`, `stop`, `table`, `trash` `0.40`, `traffic_light` `0.45`,
  `pole` `0.48`, `chair` `0.55`) balance high recall with low indoor/street false alarms.

Keep in sync with:
- `frontend/IOS_Swift/Gilnun/ObjectDetector.swift`
- `frontend/Android/app/src/main/java/com/kojingapla/glass/ObjectDetector.kt`
"""

from __future__ import annotations

DEFAULT_CONFIDENCE_THRESHOLD: float = 0.25

CLASS_CONFIDENCE_THRESHOLDS: dict[str, float] = {
    "person": 0.22,
    "car": 0.38,
    "truck": 0.25,
    "bus": 0.20,
    "bicycle": 0.28,
    "motorcycle": 0.18,
    "scooter": 0.18,
    "wheelchair": 0.22,
    "stroller": 0.25,
    "traffic_light": 0.45,
    "traffic_sign": 0.38,
    "pole": 0.48,
    "bollard": 0.18,
    "bench": 0.25,
    "tree_trunk": 0.32,
    "movable_signage": 0.40,
    "potted_plant": 0.18,
    "parking_meter": 0.30,
    "stop": 0.40,
    "table": 0.40,
    "barricade": 0.18,
    "chair": 0.55,
    "fire_hydrant": 0.25,
    "kiosk": 0.30,
    "carrier": 0.30,
    "dog": 0.28,
    "traffic_light_controller": 0.30,
    "power_controller": 0.30,
    "traffic_cone": 0.38,
    "trash": 0.40,
    "trash_bin": 0.24,
    "crosswalk": 0.35,
    "door": 0.20,
    "stairs": 0.25,
}

NMS_CONFIDENCE_THRESHOLD: float = min(
    DEFAULT_CONFIDENCE_THRESHOLD,
    *CLASS_CONFIDENCE_THRESHOLDS.values(),
)


def minimum_confidence(label: str, default: float = DEFAULT_CONFIDENCE_THRESHOLD) -> float:
    """Return the calibrated minimum confidence threshold for `label`."""

    return CLASS_CONFIDENCE_THRESHOLDS.get(label, default)
