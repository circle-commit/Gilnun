"""Generate fixtures that pin the iOS live-guidance port to the Python backend.

The Swift test replays every case and must produce exactly the same results.
Time and template choice are made deterministic on both sides.

Usage (standard library only):
    python3 frontend/IOS_Swift/Tests/guidance_fixtures.py OUTPUT.json
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import random
import sys
import types
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "backend"))
sys.path.insert(0, str(REPO_ROOT))

from services import guidance_message_service as gms  # noqa: E402
from services import safety_service, vision_service  # noqa: E402
from vision import tracker_logic  # noqa: E402


FRAME_WIDTH = 1080
FRAME_HEIGHT = 1920
LABELS = list(vision_service.KOREAN_LABELS)
EVENT_TYPES = ["new_object", "closer", "risk_increased", "entered_front_zone", "approaching"]
BOUNDARY_AREAS = [0.01, 0.016, 0.018, 0.025, 0.035, 0.04, 0.055, 0.08, 0.09, 0.11, 0.16]
BOUNDARY_VERTICALS = [0.42, 0.48, 0.52, 0.54, 0.58, 0.6, 0.64, 0.68, 0.72, 0.76, 0.8, 0.84, 0.86, 0.88, 0.9]
ZERO_COOLDOWNS = {"global": 0.0, "object": 0.0, "situation": 0.0, "signature": 0.0, "stale_after": 12.0}
DEFAULT_COOLDOWNS = {"global": 1.5, "object": 6.0, "situation": 8.0, "signature": 10.0, "stale_after": 12.0}


class FakeClock:
    now = 0.0

    def monotonic(self) -> float:
        return self.now


CLOCK = FakeClock()
gms.time = types.SimpleNamespace(monotonic=CLOCK.monotonic)
tracker_logic.monotonic = CLOCK.monotonic

CAPTURED_TEMPLATES: list[list[list]] = []


def _first_template(weighted_templates):
    """Record the candidates and pick the first one, like Swift's `random` returning 0."""

    CAPTURED_TEMPLATES.append([[template, weight] for template, weight in weighted_templates])
    return weighted_templates[0][0]


gms._choose_weighted_template = _first_template


def make_event_tracker(cooldowns: dict) -> gms.GuidanceEventTracker:
    return gms.GuidanceEventTracker(
        global_cooldown_seconds=cooldowns["global"],
        object_cooldown_seconds=cooldowns["object"],
        situation_cooldown_seconds=cooldowns["situation"],
        signature_cooldown_seconds=cooldowns["signature"],
        stale_after_seconds=cooldowns["stale_after"],
    )


def position_for(bbox: list[float]) -> str:
    return vision_service._position_from_bbox(bbox, FRAME_WIDTH)


def random_bbox(rng: random.Random) -> list[float]:
    width = rng.uniform(20, 700)
    height = rng.uniform(20, 1400)
    x1 = rng.uniform(0, FRAME_WIDTH - width)
    y1 = rng.uniform(0, FRAME_HEIGHT - height)
    return [round(x1, 2), round(y1, 2), round(x1 + width, 2), round(y1 + height, 2)]


def random_detection(rng: random.Random) -> dict:
    """Detection with independent random fields, including exact threshold values."""

    label = rng.choice(LABELS + ["unknown_object"])
    area = rng.uniform(0, 0.25) if rng.random() < 0.7 else rng.choice(BOUNDARY_AREAS)
    vertical = rng.uniform(0, 1) if rng.random() < 0.7 else rng.choice(BOUNDARY_VERTICALS)
    return {
        "label": label,
        "korean_label": vision_service.KOREAN_LABELS.get(label, label),
        "confidence": round(rng.uniform(0.2, 1.0), 4),
        "bbox_xyxy": random_bbox(rng),
        "position": rng.choice(["left", "center", "right"]),
        "area_ratio": round(area, 6),
        "vertical_ratio": round(vertical, 4),
        "approaching": rng.random() < 0.25,
    }


def enriched(detections: list[dict]) -> list[dict]:
    return gms.enrich_and_prioritize_detections(detections, {})


def rules_cases(rng: random.Random) -> list[dict]:
    cases = []
    for _ in range(800):
        detection = random_detection(rng)
        result = enriched([detection])[0]
        cases.append(
            {
                "detection": detection,
                "front_danger_zone": result["front_danger_zone"],
                "risk_score": result["risk_score"],
                "risk_level": result["risk_level"],
                "distance_level": gms._distance_level(
                    detection["label"],
                    max(0.0, min(1.0, detection["area_ratio"])),
                    max(0.0, min(1.0, detection["vertical_ratio"])),
                ),
                "object_group": gms._object_group(detection["label"]),
                "particle": gms._particle_for(detection["korean_label"]),
            }
        )
    return cases


def priority_cases(rng: random.Random) -> list[dict]:
    cases = []
    for _ in range(150):
        detections = [random_detection(rng) for _ in range(rng.randint(1, 8))]
        # Duplicate a few rows so ties exercise the stable sort.
        if len(detections) > 1 and rng.random() < 0.3:
            detections.append(dict(detections[0]))
        for index, detection in enumerate(detections):
            detection["index"] = index
        order = [detection["index"] for detection in enriched(detections)]
        for detection in detections:
            del detection["index"]
        cases.append({"detections": detections, "order": order})
    return cases


def template_cases(rng: random.Random) -> list[dict]:
    cases = []
    for _ in range(800):
        detection = random_detection(rng)
        event_type = rng.choice(EVENT_TYPES)
        CAPTURED_TEMPLATES.clear()
        message = gms.build_detection_message(enriched([detection])[0], event_type)
        cases.append(
            {
                "detection": detection,
                "event_type": event_type,
                "templates": CAPTURED_TEMPLATES[0],
                "message": message,
            }
        )
    return cases


class MovingObject:
    """An object that persists across frames with slowly changing geometry."""

    next_id = 1

    def __init__(self, rng: random.Random, label: str | None = None) -> None:
        self.rng = rng
        self.id = MovingObject.next_id
        MovingObject.next_id += 1
        self.label = label or rng.choice(LABELS)
        self.width = rng.uniform(60, 500)
        self.height = rng.uniform(120, 1100)
        self.center_x = rng.uniform(self.width / 2, FRAME_WIDTH - self.width / 2)
        self.bottom = rng.uniform(self.height, FRAME_HEIGHT)
        self.confidence = rng.uniform(0.3, 0.95)
        self.approaching = False

    def step(self) -> None:
        rng = self.rng
        scale = rng.choice([1.0, 1.0, 1.05, 1.12, 1.25, 0.9])
        self.width = min(FRAME_WIDTH * 0.9, self.width * scale)
        self.height = min(FRAME_HEIGHT * 0.9, self.height * scale)
        self.center_x = min(FRAME_WIDTH - self.width / 2, max(self.width / 2, self.center_x + rng.uniform(-90, 90)))
        self.bottom = min(FRAME_HEIGHT, max(self.height, self.bottom + rng.uniform(-60, 120)))
        self.confidence = min(0.99, max(0.2, self.confidence + rng.uniform(-0.15, 0.15)))
        if rng.random() < 0.2:
            self.approaching = not self.approaching

    def bbox(self) -> list[float]:
        return [
            round(self.center_x - self.width / 2, 2),
            round(self.bottom - self.height, 2),
            round(self.center_x + self.width / 2, 2),
            round(self.bottom, 2),
        ]

    def detection(self, *, with_track_id: bool = True, bbox: list[float] | None = None, track_id: int | None = None) -> dict:
        bbox = bbox or self.bbox()
        detection = {
            "label": self.label,
            "korean_label": vision_service.KOREAN_LABELS[self.label],
            "confidence": round(self.confidence, 4),
            "bbox_xyxy": bbox,
            "position": position_for(bbox),
            "area_ratio": vision_service._area_ratio_from_bbox(bbox, FRAME_WIDTH, FRAME_HEIGHT),
            "vertical_ratio": vision_service._vertical_ratio_from_bbox(bbox, FRAME_HEIGHT),
            "frame_width": FRAME_WIDTH,
            "approaching": self.approaching,
        }
        if with_track_id:
            detection["track_id"] = track_id if track_id is not None else self.id
        return detection

    def upper_box(self) -> list[float]:
        """A second, smaller box over the same object, like an upper-body detection."""

        x1, y1, x2, y2 = self.bbox()
        return [x1, y1, x2, round(y1 + (y2 - y1) * self.rng.uniform(0.4, 0.75), 2)]


def next_time(rng: random.Random, now: float) -> float:
    return round(now + rng.choice([0.2, 0.2, 0.2, 0.2, 0.4, 1.0, 1.6, 3.0, 7.0, 13.0]), 3)


def event_sequences(rng: random.Random) -> list[dict]:
    sequences = []
    for sequence_index in range(80):
        cooldowns = ZERO_COOLDOWNS if sequence_index % 2 else DEFAULT_COOLDOWNS
        # Every fourth sequence has no track ids, which pins the 192 px bucket fallback.
        with_track_ids = sequence_index % 4 != 3
        tracker = make_event_tracker(cooldowns)
        # Half the sequences use one class, so objects of the same class meet in one scene.
        shared_label = rng.choice(LABELS) if sequence_index % 2 == 0 else None
        objects = [MovingObject(rng, shared_label) for _ in range(rng.randint(1, 5))]
        now = 100.0
        frames = []
        for _ in range(40):
            now = next_time(rng, now)
            for obj in objects:
                obj.step()
            if rng.random() < 0.1:
                objects.append(MovingObject(rng, shared_label))
            if len(objects) > 1 and rng.random() < 0.08:
                objects.pop(rng.randrange(len(objects)))

            detections = [obj.detection(with_track_id=with_track_ids) for obj in objects if rng.random() > 0.15]
            for obj in objects:
                if rng.random() < 0.08:
                    detections.append(obj.detection(with_track_id=with_track_ids, bbox=obj.upper_box(), track_id=obj.id + 10000))
            CLOCK.now = now
            events = tracker.choose_events(enriched(detections), limit=2)
            frames.append(
                {
                    "now": now,
                    "detections": detections,
                    "events": [
                        {
                            "event": event["event"],
                            "label": event["detection"]["label"],
                            "position": event["detection"]["position"],
                            "message": event["message"],
                        }
                        for event in events
                    ],
                }
            )
        sequences.append({"cooldowns": cooldowns, "frames": frames})
    return sequences


CROSSING_LABELS = ["person", "person", "bicycle", "car", "scooter", "motorcycle", "pole"]


class CrossingMover:
    """A mover beside the path whose approach the tracker flags, sometimes from the side ("crossing").
    Its flag goes off for a while and comes back, often with a bigger box (a higher risk level) or
    the same size (the same level), so new approaches start inside the cooldowns (R2)."""

    def __init__(self, rng: random.Random, track_id: int) -> None:
        self.rng = rng
        self.track_id = track_id
        self.label = rng.choice(CROSSING_LABELS)
        self.width = rng.uniform(70, 200)
        self.height = self.width * rng.uniform(1.6, 2.6)
        side = rng.choice([-1, 1])
        # Mostly beside the path (not reaching the frame's middle), sometimes drifting toward it.
        self.center_x = FRAME_WIDTH / 2 + side * rng.uniform(260, 440)
        self.drift = -side * rng.choice([0.0, 0.0, rng.uniform(2, 12)])
        self.bottom = rng.uniform(self.height + 300, FRAME_HEIGHT - 200)
        self.confidence = rng.uniform(0.6, 0.95)
        self.approaching = rng.random() < 0.5
        self.crossing_rate = rng.choice([0.0, 0.3, 0.8, 1.0, 1.0])
        self.phase_left = rng.uniform(0.4, 2.5)

    def step(self, dt: float) -> None:
        rng = self.rng
        self.phase_left -= dt
        if self.phase_left <= 0:
            self.approaching = not self.approaching
            if self.approaching:
                # The re-armed approach: the same size, a bit bigger or much bigger.
                jump = rng.choice([1.0, 1.0, 1.15, 1.4, 1.8])
                self.width = min(FRAME_WIDTH * 0.4, self.width * jump)
                self.height = min(FRAME_HEIGHT * 0.8, self.height * jump)
                self.bottom = min(FRAME_HEIGHT, self.bottom + (jump - 1) * self.height * 0.4)
                self.crossing_rate = rng.choice([0.0, 0.3, 0.8, 1.0, 1.0])
                self.phase_left = rng.choice([0.2, 0.4, 0.6, 1.0, 1.6])
            else:
                # Off for less than, exactly, or more than the 2 s re-arm time.
                self.phase_left = rng.choice([0.4, 1.0, 1.8, 2.0, 2.2, 2.4, 2.8, 3.6])
        if self.approaching:
            scale = rng.choice([1.0, 1.02, 1.04])
            self.width = min(FRAME_WIDTH * 0.4, self.width * scale)
            self.height = min(FRAME_HEIGHT * 0.8, self.height * scale)
        self.center_x = min(FRAME_WIDTH - self.width / 2, max(self.width / 2, self.center_x + self.drift * dt / 0.2 + rng.uniform(-4, 4)))
        self.bottom = min(FRAME_HEIGHT, max(self.height, self.bottom + rng.uniform(-6, 6)))
        self.confidence = min(0.99, max(0.5, self.confidence + rng.uniform(-0.05, 0.05)))

    def detection(self) -> dict:
        bbox = [
            round(self.center_x - self.width / 2, 2),
            round(self.bottom - self.height, 2),
            round(self.center_x + self.width / 2, 2),
            round(self.bottom, 2),
        ]
        crossing = self.approaching and self.rng.random() < self.crossing_rate
        return {
            "label": self.label,
            "korean_label": vision_service.KOREAN_LABELS[self.label],
            "confidence": round(self.confidence, 4),
            "bbox_xyxy": bbox,
            "position": position_for(bbox),
            "area_ratio": vision_service._area_ratio_from_bbox(bbox, FRAME_WIDTH, FRAME_HEIGHT),
            "vertical_ratio": vision_service._vertical_ratio_from_bbox(bbox, FRAME_HEIGHT),
            "frame_width": FRAME_WIDTH,
            "approaching": self.approaching,
            "crossing": crossing,
            "track_id": self.track_id,
        }


def crossing_event_sequences() -> list[dict]:
    """Event choice with movers flagged as crossing (R2): the flag that lasts for the whole
    approach, the walking-line rules it switches on, and re-armed approaches at a higher (or the
    same) risk level inside the situation cooldown. Own random stream, so the other fixtures stay
    as they were."""

    rng = random.Random(20261120)
    original = gms._is_crossing_escalation
    used = {"escalations": 0, "same_level_rearms": 0, "crossing_events": 0, "sticky": 0}

    def watched(detection, state):
        result = original(detection, state)
        if result:
            used["escalations"] += 1
        elif (
            detection.get("crossing")
            and not gms._is_fixed(str(detection.get("label", "")))
            and state.approach_since is not None
            and state.approach_spoken_at > 0
            and state.approach_spoken_at == state.last_spoken_at
            and detection.get("risk_level") == state.spoken_risk_level
        ):
            used["same_level_rearms"] += 1
        return result

    gms._is_crossing_escalation = watched
    sequences = []
    try:
        for sequence_index in range(120):
            cooldowns = ZERO_COOLDOWNS if sequence_index % 4 == 3 else DEFAULT_COOLDOWNS
            tracker = make_event_tracker(cooldowns)
            movers = [CrossingMover(rng, track_id) for track_id in range(1, rng.randint(1, 3) + 1)]
            now = 100.0
            frames = []
            for _ in range(60):
                dt = rng.choice([0.2, 0.2, 0.2, 0.2, 0.4, 1.0])
                now = round(now + dt, 3)
                for mover in movers:
                    mover.step(dt)
                detections = [mover.detection() for mover in movers if rng.random() > 0.08]
                CLOCK.now = now
                events = tracker.choose_events(enriched(detections), limit=2)
                for event in events:
                    detection = event["detection"]
                    if detection.get("crossing"):
                        used["crossing_events"] += 1
                        sent = next(d for d in detections if d.get("track_id") == detection.get("track_id"))
                        if not sent["crossing"]:
                            used["sticky"] += 1
                frames.append(
                    {
                        "now": now,
                        "detections": detections,
                        "events": [
                            {
                                "event": event["event"],
                                "label": event["detection"]["label"],
                                "position": event["detection"]["position"],
                                "message": event["message"],
                                "track_id": event["detection"]["track_id"],
                                "crossing": bool(event["detection"].get("crossing")),
                            }
                            for event in events
                        ],
                    }
                )
            sequences.append({"cooldowns": cooldowns, "frames": frames})
    finally:
        gms._is_crossing_escalation = original
    minimums = {"escalations": 15, "same_level_rearms": 15, "crossing_events": 150, "sticky": 20}
    for name, minimum in minimums.items():
        if used[name] < minimum:
            raise SystemExit(f"crossing_event_sequences cover too few {name} cases: {used}")
    return sequences


class TrackerCoverage:
    """Counts the matching situations the fixtures exercise, so a generator or seed change cannot
    silently drop the cases that tell matching orders and tie-breaks apart."""

    def __init__(self) -> None:
        self.contested = 0
        self.predicted = 0
        self.reacquired = 0
        self.edge_sized = 0

    def observe(self, tracker: tracker_logic.ApproachTracker, detections: list[tracker_logic.Detection], now: float) -> None:
        active = [track for track in tracker._tracks.values() if now - track.last_seen <= tracker.max_track_age_seconds]
        lost = [
            track
            for track in tracker._tracks.values()
            if tracker.max_track_age_seconds < now - track.last_seen <= tracker.forget_after_seconds
        ]
        per_detection = [0] * len(detections)
        per_track: dict[int, int] = {}
        for index, detection in enumerate(detections):
            for track in active:
                if track.label != detection.label:
                    continue
                plain = tracker_logic.iou(track.bbox_xyxy, detection.bbox_xyxy)
                predicted = tracker._predicted_box(track, now)
                moved = tracker_logic.iou(predicted, detection.bbox_xyxy) if predicted is not None else 0.0
                if max(plain, moved) >= tracker.min_iou:
                    per_detection[index] += 1
                    per_track[track.track_id] = per_track.get(track.track_id, 0) + 1
                    if plain < tracker.min_iou <= moved:
                        self.predicted += 1
            if any(track.label == detection.label and tracker_logic.iou(track.bbox_xyxy, detection.bbox_xyxy) >= tracker.min_iou for track in lost):
                self.reacquired += 1
        if any(count > 1 for count in per_detection) or any(count > 1 for count in per_track.values()):
            self.contested += 1

    def check(self) -> None:
        minimums = {"contested": 400, "predicted": 60, "reacquired": 500, "edge_sized": 80}
        for name, minimum in minimums.items():
            if getattr(self, name) < minimum:
                raise SystemExit(f"approach_sequences cover too few {name} cases: {getattr(self, name)} < {minimum}")


class ClusterObject:
    """One of a few same-class objects close together: walkers side by side, a row of parked cars,
    bollards. Moves sideways a fraction of its width per frame, sometimes grows, and can slide in
    from a frame edge."""

    def __init__(self, rng: random.Random, label: str, center_x: float, width: float, height: float, bottom: float) -> None:
        self.rng = rng
        self.label = label
        self.center_x = center_x
        self.width = width
        self.height = height
        self.bottom = bottom
        crossing = rng.uniform(0.6, 0.9) * rng.choice([-1, 1])
        self.speed = rng.choice([0.0, 0.0, rng.uniform(-0.8, 0.8), rng.uniform(-0.4, 0.4), crossing]) * width
        self.growth = rng.choice([1.0, 1.0, rng.uniform(1.06, 1.12)])

    def step(self, dt: float) -> None:
        frames = dt / 0.2
        self.center_x += self.speed * frames + self.rng.uniform(-6, 6)
        scale = self.growth ** frames
        self.width = min(FRAME_WIDTH * 0.8, self.width * scale)
        self.height = min(FRAME_HEIGHT * 0.8, self.height * scale)
        self.bottom = min(FRAME_HEIGHT, self.bottom + (scale - 1) * self.height * 0.3)

    def bbox(self) -> list[float] | None:
        x1 = max(0.0, self.center_x - self.width / 2)
        x2 = min(float(FRAME_WIDTH), self.center_x + self.width / 2)
        if x2 - x1 < 8:
            return None
        return [round(x1, 2), round(max(0.0, self.bottom - self.height), 2), round(x2, 2), round(self.bottom, 2)]


def cluster_frames(rng: random.Random) -> list[tuple[float, list[dict]]]:
    label = rng.choice(["person", "car", "bollard", "bicycle", "pole"])
    width = rng.uniform(60, 260)
    height = width * rng.uniform(1.2, 3.0)
    count = rng.randint(2, 3)
    start = rng.uniform(width / 2, FRAME_WIDTH - width * (count + 1))
    if rng.random() < 0.25:
        start = -width * rng.uniform(0.2, 0.8)  # partly outside the left edge
    spacing = width * rng.uniform(0.5, 1.1)
    bottom = rng.uniform(height + 50, FRAME_HEIGHT)
    objects = [
        ClusterObject(rng, label, start + spacing * index, width * rng.uniform(0.9, 1.1), height, bottom + rng.uniform(-40, 40))
        for index in range(count)
    ]
    now = 50.0
    frames = []
    for _ in range(30):
        dt = rng.choice([0.2, 0.2, 0.2, 0.4, 1.2])
        now = round(now + dt, 3)
        detections = []
        for obj in objects:
            obj.step(dt)
            box = obj.bbox()
            if box is None or rng.random() < 0.12:
                continue
            detections.append({"label": obj.label, "bbox": box})
            if rng.random() < 0.15:
                # A second, smaller box over the same object, sharing its top-left corner.
                shrink = rng.uniform(0.75, 0.9)
                x1, y1, x2, y2 = box
                detections.append({"label": obj.label, "bbox": [x1, y1, round(x1 + (x2 - x1) * shrink, 2), round(y1 + (y2 - y1) * shrink, 2)]})
            elif rng.random() < 0.08:
                detections.append({"label": obj.label, "bbox": list(box)})
        rng.shuffle(detections)
        frames.append((now, detections))
    return frames


def crossing_frames(rng: random.Random) -> list[tuple[float, list[dict]]]:
    """Walkers cross in front of another of the same class standing still, too fast for the boxes
    of two frames to overlap much, and cover them for a frame or two."""

    label = rng.choice(["person", "person", "bicycle", "car"])
    standing_width = rng.uniform(80, 160)
    left, top = rng.uniform(300, 780), rng.uniform(600, 900)
    standing_box = [left, top, left + standing_width, top + standing_width * 3]

    def new_crosser() -> dict:
        width = rng.uniform(110, 220)
        direction = rng.choice([-1, 1])
        return {
            "width": width,
            "speed": rng.uniform(0.55, 0.9) * width * direction,
            "x": rng.uniform(0, 120) if direction > 0 else rng.uniform(FRAME_WIDTH - 120 - width, FRAME_WIDTH - width),
            "top": rng.uniform(550, 850),
        }

    crosser = new_crosser()
    now = 50.0
    frames = []
    for _ in range(30):
        dt = rng.choice([0.2, 0.2, 0.2, 0.2, 0.4])
        now = round(now + dt, 3)
        crosser["x"] += crosser["speed"] * dt / 0.2 + rng.uniform(-4, 4)
        if crosser["x"] > FRAME_WIDTH or crosser["x"] + crosser["width"] < 0:
            crosser = new_crosser()
        x, width = crosser["x"], crosser["width"]
        box = [round(max(0.0, x), 2), round(crosser["top"], 2), round(min(float(FRAME_WIDTH), x + width), 2), round(crosser["top"] + width * 2.8, 2)]
        detections = []
        if box[2] - box[0] > 8:
            detections.append({"label": label, "bbox": box})
        covered = tracker_logic.iou(tuple(box), tuple(standing_box)) > 0.2
        if not covered or rng.random() < 0.3:
            jitter = [rng.uniform(-3, 3) for _ in range(4)]
            detections.append({"label": label, "bbox": [round(value + offset, 2) for value, offset in zip(standing_box, jitter)]})
        rng.shuffle(detections)
        frames.append((now, detections))
    return frames


def moving_frames(rng: random.Random) -> list[tuple[float, list[dict]]]:
    objects = [MovingObject(rng) for _ in range(rng.randint(1, 4))]
    now = 50.0
    frames = []
    for _ in range(30):
        now = round(now + rng.choice([0.2, 0.2, 0.2, 0.3, 0.6, 1.2]), 3)
        for obj in objects:
            obj.step()
        detections = [{"label": obj.label, "bbox": obj.bbox()} for obj in objects if rng.random() > 0.1]
        rng.shuffle(detections)
        frames.append((now, detections))
    return frames


def approach_sequences(rng: random.Random) -> list[dict]:
    coverage = TrackerCoverage()
    sequences = []
    for sequence_index in range(140):
        tracker = tracker_logic.ApproachTracker(min_growth_ratio=1.28, center_band_only=False)
        kind = sequence_index % 7
        source = moving_frames(rng) if kind < 3 else cluster_frames(rng) if kind < 5 else crossing_frames(rng)
        frames = []
        for now, detections in source:
            inputs = [tracker_logic.Detection(detection["label"], 0.9, tuple(detection["bbox"])) for detection in detections]
            coverage.observe(tracker, inputs, now)
            results = tracker.update_tracks(inputs, frame_width=FRAME_WIDTH, frame_height=FRAME_HEIGHT, now=now)
            alerts = []
            for index, result in enumerate(results):
                if result.alert:
                    alerts.append({"index": index, "track_id": result.track_id, "growth_ratio": result.alert.growth_ratio})
                    box = inputs[index].bbox_xyxy
                    if box[0] <= 0.01 * FRAME_WIDTH or box[2] >= 0.99 * FRAME_WIDTH:
                        coverage.edge_sized += 1
            frames.append(
                {
                    "now": now,
                    "detections": detections,
                    "track_ids": [result.track_id for result in results],
                    "alerts": alerts,
                }
            )
        sequences.append({"frames": frames})
    coverage.check()
    return sequences


class _Value:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value

    def tolist(self):
        return list(self.value)


class _Box:
    def __init__(self, class_id: int, confidence: float, bbox: list[float]) -> None:
        self.cls = [_Value(class_id)]
        self.conf = [_Value(confidence)]
        self.xyxy = [_Value(bbox)]


class _YoloResult:
    """Just enough of an Ultralytics result for `vision_service._parse_yolo_result`."""

    names = dict(enumerate(LABELS))

    def __init__(self, raw_detections: list[dict]) -> None:
        self.boxes = [
            _Box(LABELS.index(raw["label"]), raw["confidence"], raw["bbox"]) for raw in raw_detections
        ]
        self.orig_shape = (FRAME_HEIGHT, FRAME_WIDTH)


EGO_SPEEDS = [0.0, 0.2, 0.29, 0.3, 0.6, 0.9, 1.1, 1.3, 1.6]


def ego_approach_sequences() -> list[dict]:
    """The approach test with the user's walking taken out (G5): the same frame generators, with a
    walking speed, focal length, camera pitch and sometimes a LiDAR distance per frame. Their own
    random stream, so the other fixtures stay as they were."""

    rng = random.Random(20261118)
    decided = {True: 0, False: 0}
    comes_at_user = tracker_logic.ApproachTracker._comes_at_user

    def watched(tracker, *args):
        result = comes_at_user(tracker, *args)
        decided[result] += 1
        return result

    tracker_logic.ApproachTracker._comes_at_user = watched
    sequences = []
    try:
        for sequence_index in range(240):
            tracker = tracker_logic.ApproachTracker(min_growth_ratio=1.28, center_band_only=False)
            kind = sequence_index % 3
            source = moving_frames(rng) if kind == 0 else cluster_frames(rng) if kind == 1 else crossing_frames(rng)
            focal = rng.choice([1371.0, 1484.0, 1371.0, 0.0])
            speed = rng.choice(EGO_SPEEDS)
            # The camera's heading: unknown, or turned up to 20 degrees and swaying.
            yaw = None if sequence_index % 3 == 2 else round(rng.uniform(-0.35, 0.35), 4)
            frames = []
            for now, detections in source:
                if rng.random() < 0.15:
                    speed = rng.choice(EGO_SPEEDS)
                ego = None
                yaw = round(yaw + rng.uniform(-0.03, 0.03), 4) if yaw is not None else None
                if rng.random() > 0.1:
                    ego = {"speed": speed, "focal_length": focal, "pitch": round(rng.uniform(-0.05, 0.35), 4), "camera_yaw": yaw}
                distances = [round(rng.uniform(1.0, 12.0), 3) if rng.random() < 0.15 else None for _ in detections]
                inputs = [tracker_logic.Detection(detection["label"], 0.9, tuple(detection["bbox"])) for detection in detections]
                results = tracker.update_tracks(
                    inputs,
                    frame_width=FRAME_WIDTH,
                    frame_height=FRAME_HEIGHT,
                    now=now,
                    ego=tracker_logic.EgoMotion(**ego) if ego else None,
                    distances=distances,
                )
                frames.append(
                    {
                        "now": now,
                        "detections": detections,
                        "ego": ego,
                        "distances": distances,
                        "heading": _hex(tracker.current_heading),
                        "track_ids": [result.track_id for result in results],
                        "alerts": [
                            {"index": index, "track_id": result.track_id, "growth_ratio": result.alert.growth_ratio,
                             "crossing": result.alert.crossing}
                            for index, result in enumerate(results)
                            if result.alert
                        ],
                    }
                )
            sequences.append({"frames": frames})
    finally:
        tracker_logic.ApproachTracker._comes_at_user = comes_at_user
    # The sideways trend (R2) turns one of the 30 "no" decisions of the walking test into a "yes".
    if decided[True] < 150 or decided[False] < 25:
        raise SystemExit(f"ego approach fixtures no longer exercise both outcomes of the walking test: {decided}")
    return sequences + turned_walk_sequences()


WALK_FOCAL = 1371.0
WALK_CAMERA_HEIGHT = 1.25
WALK_OBJECTS = {  # width across, length along, height
    "person": (0.5, 0.3, 1.7),
    "pole": (0.25, 0.25, 2.8),
    "car": (1.8, 4.5, 1.5),
    "scooter": (0.5, 1.1, 1.1),
    "bicycle": (0.6, 1.7, 1.1),
}


def _walk_box(lateral: float, distance: float, label: str, yaw: float) -> list[float] | None:
    width, length, height = WALK_OBJECTS[label]
    xs, ys = [], []
    for dx in (-width / 2, width / 2):
        for dz in (-length / 2, length / 2):
            x, z = lateral + dx, distance + dz
            camera_x = x * math.cos(yaw) - z * math.sin(yaw)
            camera_z = x * math.sin(yaw) + z * math.cos(yaw)
            if camera_z < 0.5:
                return None
            for y in (0.0, height):
                xs.append(FRAME_WIDTH / 2 + WALK_FOCAL * camera_x / camera_z)
                ys.append(FRAME_HEIGHT / 2 + WALK_FOCAL * (WALK_CAMERA_HEIGHT - y) / camera_z)
    box = [max(0.0, min(xs)), max(0.0, min(ys)), min(float(FRAME_WIDTH), max(xs)), min(float(FRAME_HEIGHT), max(ys))]
    if box[2] - box[0] < 20 or box[3] - box[1] < 20 or (box[2] - box[0]) * (box[3] - box[1]) < 0.004 * FRAME_WIDTH * FRAME_HEIGHT:
        return None
    return [round(value, 2) for value in box]


def _hex(value: float | None) -> str | None:
    """Exact float for the fixtures: JSON readers may round long decimals by one ulp."""

    return None if value is None else value.hex()


def turned_walk_sequences() -> list[dict]:
    """Walks with the phone held turned off the walking direction and swaying, past parked cars and
    scooters, toward people and poles in the walking line, some coming at the user: the walking
    direction (focus of expansion with the camera yaw) is found and used. Own random stream."""

    rng = random.Random(20261119)
    used = {"heading_frames": 0, "heading_corridor": 0, "crossing": 0}
    comes_at_user = tracker_logic.ApproachTracker._comes_at_user

    def watched(tracker, track, frame_width, frame_height, ego, distance, heading=None):
        if heading is not None and ego.camera_yaw is not None and abs(heading - ego.camera_yaw) >= 5.0 * math.pi / 180:
            used["heading_corridor"] += 1
        return comes_at_user(tracker, track, frame_width, frame_height, ego, distance, heading)

    tracker_logic.ApproachTracker._comes_at_user = watched
    sequences = []
    try:
        for sequence_index in range(60):
            tracker = tracker_logic.ApproachTracker(min_growth_ratio=1.28, center_band_only=False)
            offset = math.radians(rng.choice([-15, -10, -6, 0, 6, 10, 15, 26]))
            # A third of the walks turn mid-way (a bend or a street corner), some lose the camera
            # yaw for a while (motion updates paused).
            turn = math.radians(rng.choice([15, -20, 90, -90])) if sequence_index % 3 == 1 else 0.0
            yaw_gap = sequence_index % 6 == 5
            speed = rng.uniform(0.9, 1.4)
            objects = []
            for _ in range(rng.randint(2, 5)):
                label = rng.choice(list(WALK_OBJECTS))
                lateral = rng.choice([rng.uniform(-0.4, 0.4), rng.uniform(1.2, 3.2) * rng.choice([-1, 1])])
                objects.append((label, lateral, rng.uniform(8.0, 20.0), rng.choice([0.0, 0.0, 0.0, 1.0, 2.0])))
            frames = []
            walked = 0.0
            now = 100.0
            for frame in range(80):
                elapsed = now - 100.0
                body = turn * min(1.0, max(0.0, (elapsed - 6.0) / 1.0))
                yaw = offset + body + math.radians(2.0) * math.sin(2 * math.pi * 0.9 * now)
                detections = []
                for label, lateral, start, own in objects:
                    distance = start - walked - own * (now - 100.0)
                    # After a turn the street ahead is a new one: the same layout seen from the new
                    # walking direction (the camera keeps the same offset from it).
                    bbox = _walk_box(lateral, distance, label, yaw - body)
                    if bbox is not None and rng.random() > 0.05:
                        jitter = [round(value + rng.uniform(-2.0, 2.0), 2) for value in bbox]
                        detections.append({"label": label, "bbox": jitter})
                camera_yaw = None if yaw_gap and 4.0 <= elapsed < 13.0 else round(yaw, 6)
                ego = {"speed": round(speed, 4), "focal_length": WALK_FOCAL, "pitch": 0.0, "camera_yaw": camera_yaw}
                inputs = [tracker_logic.Detection(d["label"], 0.9, tuple(d["bbox"])) for d in detections]
                results = tracker.update_tracks(
                    inputs, frame_width=FRAME_WIDTH, frame_height=FRAME_HEIGHT, now=now, ego=tracker_logic.EgoMotion(**ego)
                )
                if tracker.current_heading is not None:
                    used["heading_frames"] += 1
                frames.append(
                    {
                        "now": now,
                        "detections": detections,
                        "ego": ego,
                        "distances": [None] * len(detections),
                        "heading": _hex(tracker.current_heading),
                        "track_ids": [result.track_id for result in results],
                        "alerts": [
                            {"index": index, "track_id": result.track_id, "growth_ratio": result.alert.growth_ratio,
                             "crossing": result.alert.crossing}
                            for index, result in enumerate(results)
                            if result.alert
                        ],
                    }
                )
                used["crossing"] += sum(1 for result in results if result.alert and result.alert.crossing)
                now = round(now + 0.2, 3)
                walked += speed * 0.2
            sequences.append({"frames": frames})
    finally:
        tracker_logic.ApproachTracker._comes_at_user = comes_at_user
    # The sideways trend flags in-line things seen with the phone turned past the corridor (R2).
    if used["heading_frames"] < 600 or used["heading_corridor"] < 80 or used["crossing"] < 20:
        raise SystemExit(f"turned-phone walks no longer exercise the walking direction: {used}")
    return sequences


def scene_sequences(rng: random.Random) -> list[dict]:
    sequences = []
    for _ in range(60):
        vision_service._APPROACH_TRACKER = tracker_logic.ApproachTracker(min_growth_ratio=1.28, center_band_only=False)
        gms.GUIDANCE_TRACKER = gms.GuidanceEventTracker()
        objects = [MovingObject(rng) for _ in range(rng.randint(1, 5))]
        now = 1000.0
        frames = []
        for _ in range(40):
            now = round(now + rng.choice([0.2, 0.2, 0.2, 0.2, 0.4, 1.0, 2.0, 13.0]), 3)
            for obj in objects:
                obj.step()
            if rng.random() < 0.1:
                objects.append(MovingObject(rng))

            raw = []
            for obj in objects:
                if rng.random() < 0.15:
                    continue
                jitter = [rng.uniform(-0.004, 0.004) for _ in range(4)]
                bbox = [value + offset for value, offset in zip(obj.bbox(), jitter)]
                raw.append({"label": obj.label, "confidence": obj.confidence + rng.uniform(-1e-5, 1e-5), "bbox": bbox})
            # Tiny boxes are dropped by the 1% area filter.
            if rng.random() < 0.3:
                x, y = rng.uniform(0, FRAME_WIDTH - 60), rng.uniform(0, FRAME_HEIGHT - 60)
                raw.append({"label": rng.choice(LABELS), "confidence": rng.uniform(0.35, 0.9), "bbox": [x, y, x + 50, y + 50]})
            raw.sort(key=lambda item: -item["confidence"])

            CLOCK.now = now
            with contextlib.redirect_stderr(io.StringIO()):
                detections = vision_service._parse_yolo_result(_YoloResult(raw), FRAME_WIDTH, FRAME_HEIGHT)
            detections = vision_service._mark_approaching_objects(detections, FRAME_WIDTH, FRAME_HEIGHT)
            prioritized = safety_service.prioritize_detections(detections)
            guidance = gms.build_guidance(prioritized)
            frames.append(
                {
                    "now": now,
                    "raw": raw,
                    "voice_guide": guidance["voice_guide"],
                    "detections": [
                        {
                            "label": detection["label"],
                            "position": detection["position"],
                            "approaching": detection["approaching"],
                            "risk_score": detection["risk_score"],
                            "risk_level": detection["risk_level"],
                            "track_id": detection["track_id"],
                        }
                        for detection in prioritized
                    ],
                }
            )
        sequences.append({"frames": frames})
    return sequences


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: guidance_fixtures.py OUTPUT.json")

    rng = random.Random(20261002)
    fixtures = {
        "frame_width": FRAME_WIDTH,
        "frame_height": FRAME_HEIGHT,
        "rules": rules_cases(rng),
        "priority": priority_cases(rng),
        "templates": template_cases(rng),
        "event_sequences": event_sequences(rng),
        "crossing_event_sequences": crossing_event_sequences(),
        "approach_sequences": approach_sequences(rng),
        "ego_approach_sequences": ego_approach_sequences(),
        "scene_sequences": scene_sequences(rng),
    }
    Path(sys.argv[1]).write_text(json.dumps(fixtures, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
