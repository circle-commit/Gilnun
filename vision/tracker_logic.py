"""Lightweight object approach tracking for monocular camera detections.

This module intentionally avoids heavy trackers. For assistive alerts, the core
signal is often enough: if an object's bounding box area grows consistently near
the center of the frame, it is likely getting closer.

Each detection is matched to at most one track, and each track to at most one
detection, so every object keeps one id across frames. The live guidance keys
what it has told the user by that id.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from time import monotonic
from typing import Iterable


@dataclass(frozen=True)
class Detection:
    """A normalized detector output used by the tracker.

    bbox_xyxy is in pixel coordinates: [x1, y1, x2, y2].
    """

    label: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]


@dataclass(frozen=True)
class EgoMotion:
    """The user's own motion and the camera geometry (iOS only; the backend has no motion data).

    Without it the tracker flags every steadily growing box, and walking at 1.2 m/s makes every
    standing thing within about 7 m grow that fast.
    """

    speed: float  # walking speed in m/s along the camera's view (0 standing)
    focal_length: float  # in upright frame pixels; the principal point is the frame center
    pitch: float  # how far the camera looks below the horizon, radians (from gravity)
    camera_height: float = 1.25  # assumed phone height above the ground
    # The camera's heading about the vertical in radians, positive turning right, from an arbitrary
    # zero (integrated device-motion rotation about gravity). With it the walking direction is
    # found from how standing things spread out in the picture (focus of expansion).
    camera_yaw: float | None = None

    @staticmethod
    def pitch_from_gravity(x: float, y: float, z: float) -> float | None:
        """Pitch below the horizon from CoreMotion gravity (device coordinates, pointing down)."""

        length = math.sqrt(x * x + y * y + z * z)
        if length <= 0.1:
            return None
        return math.asin(max(-1.0, min(1.0, -z / length)))


# Width across the path of an object (a vehicle parked along it), for the heading fit.
WIDTH_ACROSS = {"car": 1.8, "truck": 2.5, "bus": 2.5, "motorcycle": 0.8, "bicycle": 0.6, "scooter": 0.5, "person": 0.5}

# Length of a vehicle parked along the path: its far end shows on the inner side of its box.
LENGTH_ALONG_PATH = {"car": 4.5, "truck": 4.5, "bus": 4.5, "motorcycle": 2.0, "bicycle": 1.7, "scooter": 1.1}

# Depth of what stands at about one distance (a person), front to back, for the passing check.
DEPTH_ACROSS_VIEW = 0.3


def ground_distance(bbox_xyxy, frame_height: float, ego: EgoMotion) -> float | None:
    """Horizontal distance to where the box bottom meets the ground; None when the bottom is cut
    off by the frame or sits less than 2 degrees below the horizon."""

    y2 = bbox_xyxy[3]
    if not (y2 < 0.99 * frame_height) or not (ego.focal_length > 0):
        return None
    below = ego.pitch + math.atan((y2 - frame_height / 2) / ego.focal_length)
    if not (below >= 2 * math.pi / 180):
        return None
    return ego.camera_height / math.tan(below)


def lateral_offsets(bbox_xyxy, label: str, frame_width: float, frame_height: float, ego: EgoMotion,
                    lidar_distance: float | None, walking_line: float | None = None) -> tuple[float, float] | None:
    """Lateral offsets (m) of the box's left and right edges from the walking line (the image
    column walking_line, by default the frame's middle column)."""

    z = lidar_distance if lidar_distance is not None else ground_distance(bbox_xyxy, frame_height, ego)
    if z is None:
        return None
    x1, _y1, x2, _y2 = bbox_xyxy
    center_x = walking_line if walking_line is not None else frame_width / 2
    inner_depth = z + LENGTH_ALONG_PATH.get(label, 0.0)
    left = (x1 - center_x) * (inner_depth if x1 > center_x else z) / ego.focal_length
    right = (x2 - center_x) * (inner_depth if x2 < center_x else z) / ego.focal_length
    return (left, right)


@dataclass
class TrackState:
    """State for one approximate object track."""

    track_id: int
    label: str
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    last_seen: float
    area_history: list[float] = field(default_factory=list)
    center_history: list[tuple[float, float]] = field(default_factory=list)
    box_history: list[tuple[float, float, float, float]] = field(default_factory=list)
    time_history: list[float] = field(default_factory=list)
    offset_history: list[tuple[float, float] | None] = field(default_factory=list)
    # Per box of box_history: (box, distance, camera yaw), to take the offsets again from the walking
    # direction found later; None without the camera yaw or a distance.
    line_history: list[tuple[tuple[float, float, float, float], float, float] | None] = field(default_factory=list)
    # The last heading_window seconds of sightings: (time, camera yaw, box, distance or None).
    heading_samples: list[tuple[float, float, tuple[float, float, float, float], float | None]] = field(default_factory=list)
    # The last cross_window seconds of (time, x1, x2, distance, camera yaw), for the sideways trend;
    # frames with a camera yaw and a distance only.
    cross_history: list[tuple[float, float, float, float, float]] = field(default_factory=list)


@dataclass(frozen=True)
class ApproachAlert:
    """A high-level alert emitted when an object appears to be approaching."""

    track_id: int
    label: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    growth_ratio: float
    direction: str
    message: str
    # Approaching only because it closes in on the walking line from the side (needs the camera
    # yaw): a slow walker, stroller or wheelchair on a collision course, or a car reversing across.
    crossing: bool = False


@dataclass(frozen=True)
class TrackResult:
    """The track one detection was matched to, and its approach alert if it is approaching."""

    track_id: int
    alert: ApproachAlert | None


def bbox_area(bbox_xyxy: tuple[float, float, float, float]) -> float:
    x1, y1, x2, y2 = bbox_xyxy
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def bbox_center(bbox_xyxy: tuple[float, float, float, float]) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox_xyxy
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = bbox_area(a) + bbox_area(b) - intersection
    return intersection / union if union > 0 else 0.0


def horizontal_direction(center_x: float, frame_width: int) -> str:
    """Convert an x position into left/center/right guidance."""

    if center_x < frame_width * 0.35:
        return "left"
    if center_x > frame_width * 0.65:
        return "right"
    return "center"


def _greedy_one_to_one(pairs: list[tuple[float, int, int]]) -> list[tuple[int, int]]:
    """Best score first; ties go to the earlier detection, then the older track.

    pairs are (score, detection index, track id). Each detection and each track is used once.
    """

    used_detections: set[int] = set()
    used_tracks: set[int] = set()
    chosen = []
    for _score, detection_index, track_id in sorted(pairs, key=lambda pair: (-pair[0], pair[1], pair[2])):
        if detection_index in used_detections or track_id in used_tracks:
            continue
        used_detections.add(detection_index)
        used_tracks.add(track_id)
        chosen.append((detection_index, track_id))
    return chosen


class ApproachTracker:
    """Track boxes by IoU and alert when a track's box area grows over time."""

    def __init__(
        self,
        *,
        min_iou: float = 0.25,
        max_track_age_seconds: float = 1.0,
        forget_after_seconds: float = 12.0,
        history_size: int = 5,
        min_growth_ratio: float = 1.35,
        center_band_only: bool = False,
        min_own_speed: float = 0.7,
        own_speed_per_meter: float = 0.12,
        corridor_half_width: float = 0.5,
        max_corridor_distance: float = 12.0,
        min_ego_speed: float = 0.3,
    ) -> None:
        # With the user's motion known, a growing box is flagged only when the object itself comes
        # at the user (closing speed minus walking speed at least max(min_own_speed,
        # own_speed_per_meter * distance)), or when it stands across the walking corridor
        # (corridor_half_width each side of the walking line) within max_corridor_distance.
        self.min_own_speed = min_own_speed
        self.own_speed_per_meter = own_speed_per_meter
        self.corridor_half_width = corridor_half_width
        self.max_corridor_distance = max_corridor_distance
        # Below this walking speed (standing, or the estimator not yet sure the user walks) the box
        # growth is the object's own, and the growth test alone decides, as without motion data.
        self.min_ego_speed = min_ego_speed
        self.min_iou = min_iou
        # A track seen within this time continues its history; one seen earlier is lost, and is
        # picked up again (same id, fresh history) only by a box overlapping where it was.
        self.max_track_age_seconds = max_track_age_seconds
        # The live guidance remembers an object for 12 s; a lost track is kept as long, so a parked
        # car hidden by passers-by for a few seconds keeps its id and is not announced again.
        self.forget_after_seconds = max(forget_after_seconds, max_track_age_seconds)
        self.history_size = history_size
        self.min_growth_ratio = min_growth_ratio
        self.center_band_only = center_band_only
        self._tracks: dict[int, TrackState] = {}
        self._next_track_id = 1
        # Walking direction from the focus of expansion (only with ego.camera_yaw).
        self.heading_window = 4.0  # s of sightings fitted, and of estimates pooled
        self.heading_min_growth = 1.15  # box growth over the window for an estimate ...
        self.heading_min_span = 1.0  # ... over at least this long
        self.heading_min_estimates = 3
        self.heading_hold = 8.0  # s kept after the last update ...
        self.heading_max_turn = 12 * math.pi / 180  # ... unless the camera turned this much since
        self.heading_max_offset = 25 * math.pi / 180  # and only this close to the camera's view
        # An estimate whose sightings span this much camera turn is not used (a turn inside the fit),
        # one fitted at a camera yaw this far from now is dropped (a turn since), and the heading is
        # dropped when a track's estimates disagree with it by this much (a mover sets them).
        self.heading_max_fit_turn = 10 * math.pi / 180
        self.heading_max_drift = 8 * math.pi / 180
        self.heading_max_disagreement = 8 * math.pi / 180
        # Sideways trend (needs ego.camera_yaw): a track that passed the growth test but neither comes
        # at the user fast enough nor stands in the corridor is still flagged when, over the last
        # cross_window seconds (at least cross_min_span, cross_min_samples frames), its inner edge
        # moved at least cross_min_drift toward the walking line along a straight line (the drift at
        # least cross_residual_factor times the scatter around it), it is within cross_max_offset of
        # the line, the user reaches it within cross_max_time, and at that rate its box overlaps the
        # corridor by then. Bearings against the walking direction when known, else against the
        # window's mean camera yaw.
        self.cross_window = 2.0
        self.cross_min_span = 1.5
        self.cross_min_samples = 6
        self.cross_min_drift = 0.5
        self.cross_residual_factor = 6.0
        self.cross_max_offset = 2.0
        self.cross_max_time = 8.0
        self.cross_min_distance = 0.5  # the fitted distance never goes below this
        self._crossing_decided = False  # the last _comes_at_user said yes by the sideways trend
        # (time, heading, weight, track id, mean camera yaw of the fit)
        self._heading_estimates: list[tuple[float, float, float, int, float]] = []
        self._heading: tuple[float, float, float] | None = None  # (value, time, camera yaw then)
        self.current_heading: float | None = None

    def reset(self) -> None:
        """Forget every track and the walking direction (port of ApproachTracker.reset)."""

        self._tracks.clear()
        self._next_track_id = 1
        self._heading_estimates = []
        self._heading = None
        self.current_heading = None

    def update(
        self,
        detections: Iterable[Detection],
        *,
        frame_width: int,
        frame_height: int | None = None,
        now: float | None = None,
        ego: EgoMotion | None = None,
        distances: list[float | None] | None = None,
    ) -> list[ApproachAlert]:
        """Update tracks with a new frame and return approach alerts."""

        results = self.update_tracks(detections, frame_width=frame_width, frame_height=frame_height, now=now,
                                     ego=ego, distances=distances)
        return [result.alert for result in results if result.alert]

    def update_tracks(
        self,
        detections: Iterable[Detection],
        *,
        frame_width: int,
        frame_height: int | None = None,
        now: float | None = None,
        ego: EgoMotion | None = None,
        distances: list[float | None] | None = None,
    ) -> list[TrackResult]:
        """Update tracks with a new frame; one result per detection, in the same order.

        ego and distances (LiDAR, per detection) are optional; without ego (or without
        frame_height) the result is the plain growth test, as on the backend.
        """

        timestamp = monotonic() if now is None else now
        detections = list(detections)
        distances = list(distances or [])
        # Without the frame height or a focal length the walking cannot be taken out: plain growth test.
        if frame_height is None or (ego is not None and not ego.focal_length > 0):
            ego = None
        self._forget_old_tracks(timestamp)

        active = [track for track in self._tracks.values() if timestamp - track.last_seen <= self.max_track_age_seconds]
        lost = [track for track in self._tracks.values() if timestamp - track.last_seen > self.max_track_age_seconds]
        assigned: dict[int, TrackState] = {}

        # Tracks seen just now: overlap with where each was, or where it would be by now if it
        # kept moving the same way (a walker passing in front of another keeps their own ids).
        pairs = []
        for index, detection in enumerate(detections):
            for track in active:
                if track.label != detection.label:
                    continue
                score = iou(track.bbox_xyxy, detection.bbox_xyxy)
                predicted = self._predicted_box(track, timestamp)
                if predicted is not None:
                    score = max(score, iou(predicted, detection.bbox_xyxy))
                if score >= self.min_iou:
                    pairs.append((score, index, track.track_id))
        for index, track_id in _greedy_one_to_one(pairs):
            assigned[index] = self._tracks[track_id]

        # Back after a gap, in the same place: the same object, with a fresh history.
        pairs = []
        for index, detection in enumerate(detections):
            if index in assigned:
                continue
            for track in lost:
                if track.label != detection.label:
                    continue
                score = iou(track.bbox_xyxy, detection.bbox_xyxy)
                if score >= self.min_iou:
                    pairs.append((score, index, track.track_id))
        for index, track_id in _greedy_one_to_one(pairs):
            track = self._tracks[track_id]
            track.area_history.clear()
            track.center_history.clear()
            track.box_history.clear()
            track.time_history.clear()
            track.offset_history.clear()
            track.line_history.clear()
            track.heading_samples.clear()
            track.cross_history.clear()
            assigned[index] = track

        matched = []
        for index, detection in enumerate(detections):
            track = assigned.get(index)
            if track is None:
                track = TrackState(
                    track_id=self._next_track_id,
                    label=detection.label,
                    bbox_xyxy=detection.bbox_xyxy,
                    confidence=detection.confidence,
                    last_seen=timestamp,
                )
                self._next_track_id += 1
                self._tracks[track.track_id] = track
            matched.append(track)
        current_heading = self._update_heading(matched, detections, frame_width, frame_height, timestamp, ego, distances)
        self.current_heading = current_heading

        results = []
        for index, detection in enumerate(detections):
            track = matched[index]
            track.bbox_xyxy = detection.bbox_xyxy
            track.confidence = detection.confidence
            track.last_seen = timestamp
            track.area_history.append(bbox_area(detection.bbox_xyxy))
            track.center_history.append(bbox_center(detection.bbox_xyxy))
            track.box_history.append(detection.bbox_xyxy)
            track.time_history.append(timestamp)
            distance = distances[index] if index < len(distances) else None
            line_entry = None
            if ego is not None and ego.camera_yaw is not None:
                line_distance = distance if distance is not None else ground_distance(detection.bbox_xyxy, frame_height, ego)
                if line_distance is not None:
                    line_entry = (detection.bbox_xyxy, line_distance, ego.camera_yaw)
            track.line_history.append(line_entry)
            track.offset_history.append(
                None if ego is None else lateral_offsets(detection.bbox_xyxy, detection.label, frame_width, frame_height, ego, distance)
            )
            if ego is not None and ego.camera_yaw is not None:
                cross_distance = distance if distance is not None else ground_distance(detection.bbox_xyxy, frame_height, ego)
                if cross_distance is not None:
                    x1, _y1, x2, _y2 = detection.bbox_xyxy
                    track.cross_history.append((timestamp, x1, x2, cross_distance, ego.camera_yaw))
            else:
                track.cross_history.clear()
            track.cross_history = [s for s in track.cross_history if not (timestamp - s[0] > self.cross_window + 1e-6)]
            del track.offset_history[:-self.history_size]
            del track.line_history[:-self.history_size]
            del track.area_history[:-self.history_size]
            del track.center_history[:-self.history_size]
            del track.box_history[:-self.history_size]
            del track.time_history[:-self.history_size]

            alert = self._build_alert_if_approaching(track, frame_width, frame_height)
            if alert is not None and ego is not None and ego.speed >= self.min_ego_speed:
                if not self._comes_at_user(track, frame_width, frame_height, ego, distance, current_heading):
                    alert = None
                elif self._crossing_decided:
                    alert = replace(alert, crossing=True)
            results.append(TrackResult(track.track_id, alert))

        return results

    def _update_heading(self, matched: list[TrackState], detections: list[Detection], frame_width: float,
                        frame_height: float, now: float, ego: EgoMotion | None,
                        distances: list[float | None]) -> float | None:
        """Walking direction for this frame in camera-yaw terms (focus of expansion of standing
        things), None to use the frame's middle column. Port of ApproachTracker.updateHeading."""

        if ego is None or ego.camera_yaw is None:
            return None
        yaw = ego.camera_yaw
        f = ego.focal_length
        center_x = frame_width / 2
        # The heading found so far, while it still holds; after a corner the fit starts afresh.
        reference = self._heading[0] if self._heading_usable(now, yaw) else yaw

        def cut(b):
            return b[1] <= 0.01 * frame_height or b[3] >= 0.99 * frame_height

        for index, track in enumerate(matched):
            box = detections[index].bbox_xyxy
            track.heading_samples = [s for s in track.heading_samples if not (now - s[0] > self.heading_window + 1e-6)]
            given = distances[index] if index < len(distances) else None
            sample_distance = given if given is not None else ground_distance(box, frame_height, ego)
            track.heading_samples.append((now, yaw, box, sample_distance))
            if not (ego.speed >= self.min_ego_speed):
                continue
            old = track.heading_samples[0]
            if not (now - old[0] >= self.heading_min_span - 1e-6):
                continue
            if cut(old[2]) or cut(box) or not (old[2][3] > old[2][1]):
                continue
            z = given if given is not None else ground_distance(box, frame_height, ego)
            if z is None:
                continue
            centre = yaw + math.atan(((box[0] + box[2]) / 2 - center_x) / f)
            use_right = centre >= reference
            n = sum_s = sum_u = sum_ss = sum_su = sum_uu = sum_width = 0.0
            first_s = None
            last_s = 0.0
            usable = True
            for s_time, s_yaw, b, s_distance in track.heading_samples:
                edge = b[2] if use_right else b[0]
                if cut(b) or not (b[3] > b[1]) or not (edge > 0.01 * frame_width) or not (edge < 0.99 * frame_width):
                    usable = False
                    break
                angle = math.atan((edge - center_x) / f)
                bearing = s_yaw + angle - reference
                turn = s_yaw - reference
                nearer = max(0.0, (1.0 if use_right else -1.0) * WIDTH_ACROSS.get(track.label, 0.0) * math.sin(turn))
                depth_scale = s_distance / (s_distance + nearer) if s_distance is not None else 1.0
                size = (b[3] - b[1]) * depth_scale * math.cos(angle) / math.cos(bearing)
                scale = size / (first_s if first_s is not None else size)
                if first_s is None:
                    first_s = size
                u = math.tan(bearing)
                n += 1
                sum_s += scale
                sum_u += u
                sum_ss += scale * scale
                sum_su += scale * u
                sum_uu += u * u
                sum_width += b[2] - b[0]
                last_s = scale
            if not usable or not (n >= 4):
                continue
            growth = last_s
            if not (growth >= self.heading_min_growth):
                continue
            closing_speed = z * (growth - 1) / (now - old[0])
            if not (closing_speed - ego.speed < max(self.min_own_speed, self.own_speed_per_meter * z)):
                continue
            # Deming regression of u on s (s noisier than u): an ordinary fit would pull the
            # focus of expansion toward the object.
            sxx = sum_ss / n - (sum_s / n) * (sum_s / n)
            syy = sum_uu / n - (sum_u / n) * (sum_u / n)
            sxy = sum_su / n - (sum_s / n) * (sum_u / n)
            if not (sxx > 0):
                continue
            width_ratio = 1.25 * (sum_width / n) / f
            lam = width_ratio * width_ratio
            slope = 0.0
            if abs(sxy) > 1e-12:
                d = syy - lam * sxx
                slope = (d + math.sqrt(d * d + 4 * lam * sxy * sxy)) / (2 * sxy)
            estimate = reference + math.atan((sum_u - slope * sum_s) / n)
            # The camera turned during the fit (a bend in the walk, a pan): no estimate.
            sample_yaws = [sample[1] for sample in track.heading_samples]
            if max(sample_yaws) - min(sample_yaws) > self.heading_max_fit_turn:
                continue
            yaw_total = 0.0
            for sample_yaw in sample_yaws:
                yaw_total += sample_yaw
            self._heading_estimates.append((now, estimate, growth - 1, track.track_id, yaw_total / len(sample_yaws)))
        self._heading_estimates = [e for e in self._heading_estimates if not (now - e[0] > self.heading_window + 1e-6)]
        # Estimates fitted before the camera turned more than heading_max_drift no longer say where
        # the user walks now.
        before = len(self._heading_estimates)
        self._heading_estimates = [e for e in self._heading_estimates if not (abs(yaw - e[4]) > self.heading_max_drift)]
        if len(self._heading_estimates) < before and len(self._heading_estimates) < self.heading_min_estimates:
            self._heading = None
        if len(self._heading_estimates) >= self.heading_min_estimates:
            ordered = sorted(self._heading_estimates, key=lambda e: (e[1], e[0], e[3]))
            total = 0.0
            for e in ordered:
                total += e[2]
            acc = 0.0
            for e in ordered:
                acc += e[2]
                if acc >= total / 2:
                    # The turn check measures from the camera yaw of the evidence, not from now.
                    self._heading = (e[1], now, e[4])
                    break
            # Every standing thing should point at the same walking direction; one that does not
            # (someone crossing slowly, seen as standing) makes the fit untrustworthy.
            chosen = self._heading[0]
            per_track: dict[int, list[float]] = {}
            for e in self._heading_estimates:
                per_track.setdefault(e[3], []).append(e[1])
            for estimates in per_track.values():
                ordered_estimates = sorted(estimates)
                if abs(ordered_estimates[len(ordered_estimates) // 2] - chosen) > self.heading_max_disagreement:
                    self._heading = None
                    break
        if not self._heading_usable(now, yaw):
            return None
        return self._heading[0]

    def _heading_usable(self, now: float, yaw: float) -> bool:
        h = self._heading
        return (
            h is not None
            and now - h[1] <= self.heading_hold + 1e-6
            and abs(yaw - h[2]) <= self.heading_max_turn
            and abs(h[0] - yaw) <= self.heading_max_offset
        )

    def _predicted_box(
        self,
        track: TrackState,
        timestamp: float,
    ) -> tuple[float, float, float, float] | None:
        if len(track.box_history) < 2:
            return None
        previous_time, last_time = track.time_history[-2], track.time_history[-1]
        if last_time - previous_time <= 0:
            return None
        (previous_x, previous_y), (last_x, last_y) = track.center_history[-2], track.center_history[-1]
        shift_x = (last_x - previous_x) * (timestamp - last_time) / (last_time - previous_time)
        shift_y = (last_y - previous_y) * (timestamp - last_time) / (last_time - previous_time)
        x1, y1, x2, y2 = track.bbox_xyxy
        return (x1 + shift_x, y1 + shift_y, x2 + shift_x, y2 + shift_y)

    def _build_alert_if_approaching(
        self,
        track: TrackState,
        frame_width: int,
        frame_height: int | None,
    ) -> ApproachAlert | None:
        if len(track.area_history) < 3:
            return None

        center_x, _ = track.center_history[-1]
        direction = horizontal_direction(center_x, frame_width)

        # For very noisy scenes, center_band_only reduces alerts to the walking path.
        if self.center_band_only and direction != "center":
            return None

        # Every measure must show steady growth; the alert reports the smallest.
        growth_ratio = None
        for sizes in _approach_size_series(track.box_history, frame_width, frame_height):
            ratio = sizes[-1] / max(sizes[0], 1.0)
            is_monotonic_enough = sizes[-1] > sizes[-2] > sizes[-3]
            if ratio < self.min_growth_ratio or not is_monotonic_enough:
                return None
            growth_ratio = ratio if growth_ratio is None else min(growth_ratio, ratio)

        return ApproachAlert(
            track_id=track.track_id,
            label=track.label,
            confidence=track.confidence,
            bbox_xyxy=track.bbox_xyxy,
            growth_ratio=round(growth_ratio, 2),
            direction=direction,
            message=f"{track.label} approaching from {direction}",
        )

    def _comes_at_user(self, track: TrackState, frame_width: float, frame_height: float, ego: EgoMotion,
                       lidar_distance: float | None, heading: float | None = None) -> bool:
        """For a track that passed the growth test: whether it comes at the user on its own, stands
        in the walking corridor, or closes in on it from the side (then _crossing_decided is set),
        once the user's own walking is taken out.

        Distance z of the box bottom (LiDAR, else the ground plane); closing speed from the
        smallest growth of the uncut box height / width over the history, v = z * (last / first - 1)
        / span; own speed v - ego.speed. Without a distance the growth test alone decides.
        """

        boxes = track.box_history
        first, last = boxes[0], boxes[-1]
        z = lidar_distance if lidar_distance is not None else ground_distance(last, frame_height, ego)
        self._crossing_decided = False
        if z is None:
            return True
        checked = [boxes[0], *boxes[-3:]]
        cut_top_or_bottom = any(y1 <= 0.01 * frame_height or y2 >= 0.99 * frame_height for _x1, y1, _x2, y2 in checked)
        cut_side = any(x1 <= 0.01 * frame_width or x2 >= 0.99 * frame_width for x1, _y1, x2, _y2 in checked)
        ratios = []
        if not cut_top_or_bottom and first[3] > first[1]:
            ratios.append((last[3] - last[1]) / (first[3] - first[1]))
        if not cut_side and first[2] > first[0]:
            ratios.append((last[2] - last[0]) / (first[2] - first[0]))
        if not ratios and bbox_area(first) > 0:
            ratios.append(math.sqrt(bbox_area(last) / bbox_area(first)))
        span = track.time_history[-1] - track.time_history[0]
        if not (span > 0) or not ratios:
            return True
        closing_speed = z * (min(ratios) - 1) / span
        if closing_speed - ego.speed >= max(self.min_own_speed, self.own_speed_per_meter * z):
            return True
        if not (z <= self.max_corridor_distance):
            return False
        if heading is not None and ego.camera_yaw is not None and abs(heading - ego.camera_yaw) >= 5.0 * math.pi / 180:
            # With the walking direction known, every box's offsets are taken from it.
            offsets = []
            for entry in track.line_history:
                if entry is None:
                    continue
                box, entry_distance, entry_yaw = entry
                o = lateral_offsets(box, track.label, frame_width, frame_height, ego, entry_distance,
                                    frame_width / 2 + ego.focal_length * math.tan(heading - entry_yaw))
                if o is not None:
                    offsets.append(o)
        else:
            offsets = [o for o in track.offset_history if o is not None]
        if not offsets:
            return False
        # Summed in order, like the Swift port (Python 3.12+ sum() of floats is compensated).
        left_total = 0.0
        right_total = 0.0
        for offset_left, offset_right in offsets:
            left_total += offset_left
            right_total += offset_right
        left = left_total / len(offsets)
        right = right_total / len(offsets)
        if left <= self.corridor_half_width and right >= -self.corridor_half_width:
            return True
        self._crossing_decided = self._crosses_corridor(track, frame_width, ego, z / max(closing_speed, ego.speed), heading)
        return self._crossing_decided

    def _crosses_corridor(self, track: TrackState, frame_width: float, ego: EgoMotion, time_to_reach: float,
                          heading: float | None) -> bool:
        """Whether the track's inner edge, bearings in the gyro's frame (sway removed), closes in on
        the walking line steadily enough to overlap the corridor when the user reaches it."""

        samples = track.cross_history
        if len(samples) < self.cross_min_samples or not (time_to_reach <= self.cross_max_time):
            return False
        last_time = samples[-1][0]
        span = last_time - samples[0][0]
        if not (span >= self.cross_min_span):
            return False
        yaw_total = 0.0
        for sample in samples:
            yaw_total += sample[4]
        reference = heading if heading is not None else yaw_total / len(samples)
        center_x = frame_width / 2
        along = LENGTH_ALONG_PATH.get(track.label, 0.0)
        times = [sample[0] - last_time for sample in samples]
        distance_now, distance_slope = _line_fit(times, [sample[3] for sample in samples])
        lefts = []
        rights = []
        for index, (_t, x1, x2, _d, yaw) in enumerate(samples):
            z = max(self.cross_min_distance, distance_now + distance_slope * times[index])
            turn = yaw - reference
            left_angle = math.atan((x1 - center_x) / ego.focal_length) + turn
            right_angle = math.atan((x2 - center_x) / ego.focal_length) + turn
            lefts.append(math.tan(left_angle) * (z + along if left_angle > 0 else z))
            rights.append(math.tan(right_angle) * (z + along if right_angle < 0 else z))
        left_now, left_slope = _line_fit(times, lefts)
        right_now, right_slope = _line_fit(times, rights)
        left_then = left_now + left_slope * time_to_reach
        right_then = right_now + right_slope * time_to_reach
        if heading is None:
            # Without the walking direction the bearings are taken from where the camera points on
            # average. With the phone held turned from the walking direction, everything standing
            # drifts toward the middle of the view as the user walks and would pass the tests below.
            # Where each edge's path passes the user does not depend on that turn: the object must
            # cover the corridor there. Each edge is placed on its bearing ray in one frame (each
            # sample's turn from it rotated in, depth and offset alike), so its passing offset is the
            # same for any turn. Which corner an image edge shows, the object's near or far end,
            # depends on the walking direction, not on where the camera points: for something
            # standing, an edge on the right of the path shows the far end on the left of the box,
            # one on the left the far end on its right. Its passing offset tells the side, so the
            # edge is taken at whichever of the two depths keeps it farther out. An edge cut by the
            # frame side moves like the other one (the object is rigid) from where the cut is.
            left_cut = any(sample[1] <= 0.01 * frame_width for sample in samples)
            right_cut = any(sample[2] >= 0.99 * frame_width for sample in samples)
            if left_cut and right_cut:
                return False
            extent = LENGTH_ALONG_PATH.get(track.label, DEPTH_ACROSS_VIEW)
            left_pass = -math.inf
            right_pass = math.inf
            for extra in (0.0, extent):
                left = self._edge_path(samples, 1, times, distance_now, distance_slope, extra, reference, center_x,
                                       ego.focal_length)
                right = self._edge_path(samples, 2, times, distance_now, distance_slope, extra, reference, center_x,
                                        ego.focal_length)
                left_moves = right if left_cut else left
                right_moves = left if right_cut else right
                left_pass = max(left_pass, _passing_offset(left[0], left_moves[1], left[2], left_moves[3]))
                right_pass = min(right_pass, _passing_offset(right[0], right_moves[1], right[2], right_moves[3]))
            if not (left_pass <= self.corridor_half_width and right_pass >= -self.corridor_half_width):
                return False
        if left_now + right_now > 0:
            drift = -left_slope * span
            return (drift >= max(self.cross_min_drift, self.cross_residual_factor * _residual(times, lefts, left_now, left_slope))
                    and left_now <= self.cross_max_offset and left_then <= self.corridor_half_width
                    and right_then >= -self.corridor_half_width)
        drift = right_slope * span
        return (drift >= max(self.cross_min_drift, self.cross_residual_factor * _residual(times, rights, right_now, right_slope))
                and -right_now <= self.cross_max_offset and right_then >= -self.corridor_half_width
                and left_then <= self.corridor_half_width)

    def _edge_path(self, samples, edge: int, times: list[float], distance_now: float, distance_slope: float,
                   extra: float, reference: float, center_x: float, focal_length: float) -> tuple[float, float, float, float]:
        """One box edge's ground point, `extra` m beyond the fitted distance on its bearing ray, in the
        frame turned `reference` from the gyro's zero: (offset now, its slope, distance now, its slope)."""

        offsets = []
        depths = []
        for index, sample in enumerate(samples):
            depth = max(self.cross_min_distance, distance_now + distance_slope * times[index]) + extra
            bearing = (sample[edge] - center_x) / focal_length
            turn = sample[4] - reference
            cosine = math.cos(turn)
            sine = math.sin(turn)
            offsets.append(depth * (bearing * cosine + sine))
            depths.append(depth * (cosine - bearing * sine))
        offset_now, offset_slope = _line_fit(times, offsets)
        depth_now, depth_slope = _line_fit(times, depths)
        return offset_now, offset_slope, depth_now, depth_slope

    def _forget_old_tracks(self, timestamp: float) -> None:
        expired = [
            track_id
            for track_id, track in self._tracks.items()
            if timestamp - track.last_seen > self.forget_after_seconds
        ]
        for track_id in expired:
            del self._tracks[track_id]


def _line_fit(times: list[float], values: list[float]) -> tuple[float, float]:
    """Least-squares line through (t, y): its value at t = 0 and its slope (summed in order, like Swift)."""

    count = float(len(times))
    sum_t = 0.0
    sum_y = 0.0
    for index in range(len(times)):
        sum_t += times[index]
        sum_y += values[index]
    mean_t = sum_t / count
    mean_y = sum_y / count
    sxx = 0.0
    sxy = 0.0
    for index in range(len(times)):
        sxx += (times[index] - mean_t) * (times[index] - mean_t)
        sxy += (times[index] - mean_t) * (values[index] - mean_y)
    slope = sxy / sxx if sxx > 0 else 0.0
    return mean_y - slope * mean_t, slope


def _passing_offset(offset: float, offset_slope: float, distance: float, distance_slope: float) -> float:
    """Signed distance from the user at which a point `offset` m to the side and `distance` m ahead,
    moving (offset_slope, distance_slope) m/s relative to the user, passes: its straight path's
    nearest approach, positive on the right. The same in any frame turned about the user."""

    speed = math.sqrt(offset_slope * offset_slope + distance_slope * distance_slope)
    return (distance * offset_slope - offset * distance_slope) / speed if speed > 0 else offset


def _residual(times: list[float], values: list[float], value: float, slope: float) -> float:
    """Root-mean-square distance of the values from the fitted line."""

    total = 0.0
    for index in range(len(times)):
        error = values[index] - (value + slope * times[index])
        total += error * error
    return math.sqrt(total / len(times))


def _approach_size_series(
    boxes: list[tuple[float, float, float, float]],
    frame_width: int,
    frame_height: int | None,
) -> list[list[float]]:
    """The sizes whose growth means "coming closer", one series per measure, for a track's history.

    The box area, for every box. A box cut off by the left or right frame edge also grows when
    more of the object slides into view, and its area shrinks while the object slides out, so its
    height must grow as well; one cut off at the top or bottom (a pole, or a person close enough
    to lose their feet) must also grow in width. Only the boxes the approach test reads (the first
    and the last three) decide whether a box is cut off.
    """

    series = [[bbox_area(box) for box in boxes]]
    checked = [boxes[0], *boxes[-3:]]
    left_edge, right_edge = 0.01 * frame_width, 0.99 * frame_width
    if any(x1 <= left_edge or x2 >= right_edge for x1, _y1, x2, _y2 in checked):
        series.append([max(0.0, y2 - y1) * max(0.0, y2 - y1) for _x1, y1, _x2, y2 in boxes])
    elif frame_height is not None:
        top_edge, bottom_edge = 0.01 * frame_height, 0.99 * frame_height
        if any(y1 <= top_edge or y2 >= bottom_edge for _x1, y1, _x2, y2 in checked):
            series.append([max(0.0, x2 - x1) * max(0.0, x2 - x1) for x1, _y1, x2, _y2 in boxes])
    return series
