"""The user's own walking taken out of the approach test (review item G5)."""

import math
import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from vision.tracker_logic import ApproachTracker, Detection, EgoMotion  # noqa: E402
from vision.walking_speed import WalkingSpeedEstimator  # noqa: E402


WIDTH, HEIGHT = 1080, 1920
FOCAL = 1371.0  # 43 degrees across the upright frame's width
CAMERA_HEIGHT = 1.25
WALKING = EgoMotion(speed=1.1, focal_length=FOCAL, pitch=0.0)


def box(left: float, right: float, distance: float, height: float, inner_distance: float | None = None):
    """Box of an object standing on the ground, seen by a level camera 1.25 m high: its edges
    `left` and `right` meters from the walking line, its near face `distance` meters ahead. A car
    parked along the path shows its far end (`inner_distance`) on its inner side."""

    left_depth = inner_distance if inner_distance and left > 0 else distance
    right_depth = inner_distance if inner_distance and right < 0 else distance
    return (
        WIDTH / 2 + FOCAL * left / left_depth,
        HEIGHT / 2 + FOCAL * (CAMERA_HEIGHT - height) / distance,
        WIDTH / 2 + FOCAL * right / right_depth,
        HEIGHT / 2 + FOCAL * CAMERA_HEIGHT / distance,
    )


def flags(boxes, label: str, ego: EgoMotion | None = None, distances=None) -> list[bool]:
    tracker = ApproachTracker(min_growth_ratio=1.28)
    result = []
    for index, bbox in enumerate(boxes):
        tracked = tracker.update_tracks(
            [Detection(label, 0.9, bbox)],
            frame_width=WIDTH,
            frame_height=HEIGHT,
            now=1.0 + 0.2 * index,
            ego=ego,
            distances=distances,
        )
        result.append(tracked[0].alert is not None)
    return result


def parked_car(start: float, closing: float):
    """A car parked 2.2-4.0 m right of the walking line, its near end `start` m ahead, closing at
    `closing` m/s (the user's walking plus its own speed)."""

    distances = [start - closing * 0.2 * frame for frame in range(6)]
    return [box(2.2, 4.0, distance, 1.5, inner_distance=distance + 4.5) for distance in distances]


class EgoMotionTrackerTest(unittest.TestCase):
    def test_a_car_parked_beside_the_path_is_not_approaching_while_the_user_walks_past(self) -> None:
        boxes = parked_car(6.0, 1.1)
        self.assertTrue(any(flags(boxes, "car")), "without motion data the walking alone flags it")
        self.assertFalse(any(flags(boxes, "car", WALKING)))

    def test_a_car_that_comes_at_the_user_is_still_approaching(self) -> None:
        boxes = parked_car(8.0, 1.1 + 1.5)
        self.assertEqual(flags(boxes, "car", WALKING), flags(boxes, "car"))
        self.assertTrue(flags(boxes, "car", WALKING)[-1])

    def test_a_person_standing_in_the_walking_line_is_still_flagged(self) -> None:
        # The user walks into them: the early warning stays.
        boxes = [box(-0.25, 0.25, 7.0 - 1.1 * 0.2 * frame, 1.7) for frame in range(6)]
        self.assertTrue(flags(boxes, "person", WALKING)[-1])

    def test_beside_the_walking_corridor_a_standing_person_is_not_flagged(self) -> None:
        inside = [box(0.45, 0.95, 7.0 - 1.1 * 0.2 * frame, 1.7) for frame in range(6)]
        outside = [box(0.55, 1.05, 7.0 - 1.1 * 0.2 * frame, 1.7) for frame in range(6)]
        self.assertTrue(flags(inside, "person", WALKING)[-1])
        self.assertTrue(flags(outside, "person")[-1])
        self.assertFalse(any(flags(outside, "person", WALKING)))

    def test_standing_still_the_growth_test_alone_decides(self) -> None:
        # Standing, or the estimator not yet sure the user walks: a slow mover beside the path
        # keeps its flag, as without motion data.
        boxes = parked_car(6.0, 1.1)
        expected = flags(boxes, "car")
        for speed in (0.0, 0.29):
            ego = EgoMotion(speed=speed, focal_length=FOCAL, pitch=0.0)
            self.assertEqual(flags(boxes, "car", ego), expected)

    def test_without_a_distance_the_growth_test_alone_decides(self) -> None:
        # The box bottom is cut off by the frame and there is no LiDAR reading.
        boxes = [(x1, y1, x2, HEIGHT) for x1, y1, x2, _y2 in parked_car(6.0, 1.1)]
        self.assertEqual(flags(boxes, "car", WALKING), flags(boxes, "car"))

    def test_a_lidar_distance_replaces_the_ground_plane(self) -> None:
        # The same boxes, but LiDAR says the car is 20 m away: that far, growing this fast means
        # it comes at the user much faster than the user walks.
        boxes = parked_car(6.0, 1.1)
        self.assertFalse(any(flags(boxes, "car", WALKING)))
        self.assertTrue(any(flags(boxes, "car", WALKING, distances=[20.0])))

    def test_camera_pitch_from_gravity(self) -> None:
        self.assertEqual(EgoMotion.pitch_from_gravity(0.0, -1.0, 0.0), 0.0)
        tilted = EgoMotion.pitch_from_gravity(0.0, -math.cos(math.radians(10)), -math.sin(math.radians(10)))
        self.assertAlmostEqual(math.degrees(tilted), 10.0, places=6)
        self.assertIsNone(EgoMotion.pitch_from_gravity(0.0, 0.0, 0.05))


def turned_box(lateral: float, distance: float, width: float, length: float, height: float, yaw: float):
    """Box of a ground object `lateral` m beside the walking line, its center `distance` m
    ahead, seen by a level camera turned `yaw` radians to the right of the walking direction."""

    points = []
    for dx in (-width / 2, width / 2):
        for dz in (-length / 2, length / 2):
            x, z = lateral + dx, distance + dz
            camera_x = x * math.cos(yaw) - z * math.sin(yaw)
            camera_z = x * math.sin(yaw) + z * math.cos(yaw)
            for y in (0.0, height):
                points.append((WIDTH / 2 + FOCAL * camera_x / camera_z, HEIGHT / 2 + FOCAL * (CAMERA_HEIGHT - y) / camera_z))
    return (min(x for x, _ in points), min(y for _, y in points), max(x for x, _ in points), max(y for _, y in points))


def walk_turned(objects, yaw_degrees: float, with_yaw: bool, nearest: float = 1.0):
    """The user walks 1.1 m/s with the phone turned; yields (frame, distance walked, results)."""

    tracker = ApproachTracker(min_growth_ratio=1.28)
    yaw = math.radians(yaw_degrees)
    for frame in range(80):
        walked = 1.1 * 0.2 * frame
        visible = [obj for obj in objects if obj[2] - walked > nearest]
        detections = [Detection(label, 0.9, turned_box(x, z - walked, w, l, h, yaw)) for label, x, z, w, l, h in visible]
        ego = EgoMotion(speed=1.1, focal_length=FOCAL, pitch=0.0, camera_yaw=yaw if with_yaw else None)
        yield walked, visible, tracker.update_tracks(detections, frame_width=WIDTH, frame_height=HEIGHT, now=1.0 + 0.2 * frame, ego=ego)


def first_flag_distance(obj, yaw_degrees: float, with_yaw: bool):
    for walked, visible, results in walk_turned([obj], yaw_degrees, with_yaw):
        if results and results[0].alert:
            return obj[2] - walked - obj[4] / 2
    return None


class WalkingDirectionTest(unittest.TestCase):
    """The phone held turned off the walking direction (the walking line is not the frame's middle)."""

    PERSON = ("person", 0.0, 16.0, 0.5, 0.3, 1.7)
    POLE = ("pole", 0.0, 16.0, 0.25, 0.25, 2.8)

    def test_a_person_ahead_is_flagged_in_time_with_the_phone_turned(self) -> None:
        for yaw in (10.0, 15.0, -10.0):
            without = first_flag_distance(self.PERSON, yaw, with_yaw=False)
            found = first_flag_distance(self.PERSON, yaw, with_yaw=True)
            self.assertLess(without, 4.0, f"without the camera yaw the turned phone delays it ({yaw})")
            self.assertGreaterEqual(found, 6.0, f"with the camera yaw the walking line is found ({yaw})")

    def test_a_pole_ahead_is_flagged_in_time_with_the_phone_turned(self) -> None:
        self.assertGreaterEqual(first_flag_distance(self.POLE, 15.0, with_yaw=True), 4.0)

    def test_held_straight_the_walking_direction_changes_nothing(self) -> None:
        for yaw in (0.0, 4.0):
            self.assertEqual(first_flag_distance(self.PERSON, yaw, True), first_flag_distance(self.PERSON, yaw, False))

    def test_parked_cars_are_not_taken_into_the_walking_line_with_the_phone_turned_toward_them(self) -> None:
        cars = [("car", 3.1, 8.0 + 6 * k, 1.8, 4.5, 1.5) for k in range(3)]

        def flags(with_yaw: bool) -> int:
            return sum(1 for _w, _v, results in walk_turned(cars, 10.0, with_yaw, nearest=3.0) for result in results if result.alert)

        self.assertLess(flags(True), flags(False) / 2)


SIZES = {"person": (0.5, 0.3, 1.7), "pole": (0.25, 0.25, 2.8), "car": (1.8, 4.5, 1.5)}


def street_walk(objects, camera_yaw, view_yaw, frames: int = 90, speed: float = 1.1):
    """The user walks `speed` m/s along a street of `objects` (label, lateral, ahead, lateral speed),
    seen with the camera turned `view_yaw(t)` from the walking direction; the gyro reports
    `camera_yaw(t)`. Returns per frame (walked, indexes of the objects in view, results, heading)."""

    tracker = ApproachTracker(min_growth_ratio=1.28)
    out = []
    for frame in range(frames):
        t = 0.2 * frame
        walked = speed * t
        detections, indexes = [], []
        for index, (label, lateral, ahead, lateral_speed) in enumerate(objects):
            width, length, height = SIZES[label]
            if ahead - walked <= 1.0:
                continue
            bbox = turned_box(lateral + lateral_speed * t, ahead - walked, width, length, height, view_yaw(t))
            if bbox[2] - bbox[0] > 10 and 0 < bbox[2] and bbox[0] < WIDTH:
                detections.append(Detection(label, 0.9, (max(0.0, bbox[0]), bbox[1], min(float(WIDTH), bbox[2]), bbox[3])))
                indexes.append(index)
        ego = EgoMotion(speed=speed, focal_length=FOCAL, pitch=0.0, camera_yaw=camera_yaw(t))
        results = tracker.update_tracks(detections, frame_width=WIDTH, frame_height=HEIGHT, now=1.0 + t, ego=ego)
        out.append((walked, indexes, results, tracker.current_heading))
    return out, tracker


def first_flag(walk, index: int, ahead: float, length: float):
    for walked, indexes, results, _heading in walk:
        if index in indexes and results[indexes.index(index)].alert:
            return ahead - walked - length / 2
    return None


class WalkingDirectionRobustnessTest(unittest.TestCase):
    def test_someone_crossing_slowly_does_not_skew_the_walking_line(self) -> None:
        # Phone held straight, a pole in the walking line, a person crossing at 0.3 m/s ahead.
        walk, _ = street_walk([("pole", 0.0, 16.0, 0.0), ("person", 3.0, 14.0, -0.3)], lambda t: 0.0, lambda t: 0.0)
        self.assertGreaterEqual(first_flag(walk, 0, 16.0, 0.25), 6.0)

    def test_after_a_bend_the_old_walking_direction_is_not_used(self) -> None:
        # The path bends 20 degrees; the user and the phone turn with it. A person stands on the new path.
        def bend(t: float) -> float:
            return math.radians(20) * min(1.0, max(0.0, t - 4.0))

        walk, _ = street_walk([("person", 0.0, 12.0, 0.0)], bend, lambda t: 0.0)
        self.assertGreaterEqual(first_flag(walk, 0, 12.0, 0.3), 6.3)

    def test_after_a_street_corner_the_walking_direction_is_found_again(self) -> None:
        # Phone held 10 degrees right; the user turns a corner at 6 s into a street like the first.
        def corner(t: float) -> float:
            return math.radians(10) + math.radians(90) * min(1.0, max(0.0, t - 6.0))

        objects = [("car", 2.6, 8.0 + 6 * k, 0.0) for k in range(4)] + [("pole", -1.3, 10.0, 0.0), ("person", 0.0, 26.0, 0.0)]
        walk, _ = street_walk(objects, corner, lambda t: math.radians(10), frames=120)
        after = [heading for frame, (_w, _i, _r, heading) in enumerate(walk) if frame * 0.2 > 10.0]
        found = [heading for heading in after if heading is not None]
        self.assertTrue(found, "the walking direction is found again after the corner")
        self.assertAlmostEqual(found[-1], math.radians(90), delta=math.radians(1.5))
        self.assertGreaterEqual(first_flag(walk, 5, 26.0, 0.3), 6.0)

    def test_the_walking_direction_is_dropped_after_a_while_without_evidence_and_on_reset(self) -> None:
        walk, tracker = street_walk([("car", 2.6, 8.0 + 6 * k, 0.0) for k in range(4)], lambda t: math.radians(10), lambda t: math.radians(10), frames=40)
        self.assertIsNotNone(walk[-1][3])
        ego = EgoMotion(speed=1.1, focal_length=FOCAL, pitch=0.0, camera_yaw=math.radians(10))
        tracker.update_tracks([], frame_width=WIDTH, frame_height=HEIGHT, now=1.0 + 8.0 + 8.5, ego=ego)
        self.assertIsNone(tracker.current_heading, "held at most 8 s after the last estimate")
        walk, tracker = street_walk([("car", 2.6, 8.0 + 6 * k, 0.0) for k in range(4)], lambda t: math.radians(10), lambda t: math.radians(10), frames=40)
        tracker.reset()
        tracker.update_tracks([], frame_width=WIDTH, frame_height=HEIGHT, now=9.2, ego=ego)
        self.assertIsNone(tracker.current_heading)


SIZES["bicycle"] = (0.6, 1.7, 1.1)


def crossing_times(walk, lateral, lateral_speed, half_width):
    """Times of the first crossing flag and of entry into the 0.5 m walking corridor."""

    flagged = entered = None
    for frame, (_walked, indexes, results, _heading) in enumerate(walk):
        t = 0.2 * frame
        if entered is None and abs(lateral + lateral_speed * t) - half_width <= 0.5:
            entered = t
        if flagged is None and 0 in indexes:
            alert = results[indexes.index(0)].alert
            if alert and alert.crossing:
                flagged = t
    return flagged, entered


class CrossingMoverTest(unittest.TestCase):
    """A slow mover on a collision course from the side (review item R2)."""

    def test_a_bicycle_closing_in_from_the_side_is_flagged_before_it_reaches_the_walking_line(self) -> None:
        walk, _ = street_walk([("bicycle", 2.4, 8.0, -0.3)], lambda t: 0.0, lambda t: 0.0, frames=60)
        flagged, entered = crossing_times(walk, 2.4, -0.3, 0.3)
        self.assertIsNotNone(flagged)
        self.assertLessEqual(flagged, entered - 1.0)

    def test_without_the_camera_yaw_nothing_is_flagged_as_crossing(self) -> None:
        walk, _ = street_walk([("bicycle", 2.4, 8.0, -0.3)], lambda t: None, lambda t: 0.0, frames=60)
        self.assertFalse(any(result.alert and result.alert.crossing for _w, _i, results, _h in walk for result in results))

    def test_parked_cars_beside_the_path_are_never_flagged_as_crossing(self) -> None:
        for degrees in (0.0, 10.0):
            yaw = math.radians(degrees)
            walk, _ = street_walk([("car", 3.1, 8.0 + 6 * k, 0.0) for k in range(4)], lambda t: yaw, lambda t: yaw)
            crossing = [result for _w, _i, results, _h in walk for result in results if result.alert and result.alert.crossing]
            self.assertEqual(crossing, [], f"phone turned {degrees} degrees")

    def test_a_person_standing_beside_the_path_is_not_crossing_with_the_phone_held_turned(self) -> None:
        # Turned 30 degrees, beyond heading_max_offset: no walking direction, and the person's
        # bearing drifts toward the middle of the view as the user walks.
        for lateral, degrees in ((1.0, 30.0), (-1.0, -30.0)):
            yaw = math.radians(degrees)
            walk, _ = street_walk([("person", lateral, 9.0, 0.0)], lambda t: yaw, lambda t: yaw, frames=40)
            self.assertTrue(any(result.alert for _w, _i, results, _h in walk for result in results))
            crossing = [result for _w, _i, results, _h in walk for result in results if result.alert and result.alert.crossing]
            self.assertEqual(crossing, [], f"person {lateral} m beside the path, phone turned {degrees} degrees")


    def test_a_parked_bicycle_or_person_just_beside_the_path_is_not_crossing_with_the_phone_held_turned(self) -> None:
        # A bicycle along the path 1.0 m to the side (inner edge 0.7 m) and a person 0.8 m to the side
        # (inner edge 0.55 m), the phone held 26-30 degrees off or turning 5 degrees per second. The
        # image edge nearer the middle then shows the bicycle's far end and the person's far side.
        cases = [
            ("bicycle", 1.0, 26.0, 0.8, None),
            ("bicycle", 1.0, 26.0, 1.1, None),
            ("bicycle", -1.0, -26.0, 1.1, None),
            ("bicycle", 1.0, None, 1.1, 5.0),
            ("person", 0.8, 30.0, 1.1, None),
            ("person", 0.8, 26.0, 1.1, None),
            ("person", -0.8, -30.0, 0.8, None),
            ("person", 0.8, None, 1.1, 5.0),
        ]
        for label, lateral, degrees, speed, rate in cases:
            if rate is None:
                view = lambda t, d=degrees: math.radians(d)
            else:
                view = lambda t, r=rate: math.radians(min(40.0, r * t))
            ahead = 9.0 if rate is None else 10.0
            walk, _ = street_walk([(label, lateral, ahead, 0.0)], view, view, frames=int((ahead - 1.0) / speed / 0.2), speed=speed)
            self.assertTrue(any(result.alert for _w, _i, results, _h in walk for result in results))
            crossing = [result for _w, _i, results, _h in walk for result in results if result.alert and result.alert.crossing]
            self.assertEqual(crossing, [], f"{label} {lateral} m beside the path, phone {degrees} degrees / {rate} deg/s at {speed} m/s")


class WalkingSpeedEstimatorTest(unittest.TestCase):
    def test_unknown_before_any_motion_sample(self) -> None:
        self.assertIsNone(WalkingSpeedEstimator().speed(1.0))

    def test_steps_at_1_7_per_second_read_as_walking_speed(self) -> None:
        estimator = WalkingSpeedEstimator()
        for sample in range(26):
            time = sample * 0.1
            estimator.add(time, 0.2 * math.sin(2 * math.pi * 1.7 * time))
        self.assertAlmostEqual(estimator.speed(2.5), 0.55 * 1.7, delta=0.05)

    def test_standing_reads_zero_soon_after_the_last_step(self) -> None:
        estimator = WalkingSpeedEstimator()
        for sample in range(40):
            time = sample * 0.1
            value = 0.2 * math.sin(2 * math.pi * 1.7 * time) if time < 2.5 else 0.0
            estimator.add(time, value)
        self.assertEqual(estimator.speed(3.9), 0.0)

    def test_sensor_noise_alone_is_no_walking(self) -> None:
        estimator = WalkingSpeedEstimator()
        for sample in range(50):
            estimator.add(sample * 0.1, 0.03 * (1 if sample % 2 else -1))
        self.assertEqual(estimator.speed(5.0), 0.0)

    def test_an_uneven_rhythm_is_unknown(self) -> None:
        # Vibration on a bus floor: peaks 0.35-0.9 s apart.
        estimator = WalkingSpeedEstimator()
        time = 0.0
        for gap in [0.4, 0.9, 0.35, 0.8, 0.4, 0.9]:
            for value in (0.2, -0.1):
                estimator.add(time, value)
                time += gap / 2
        self.assertIsNone(estimator.speed(time))

    def test_vertical_acceleration_comes_from_gravity(self) -> None:
        # Phone upright: gravity along -y, so an upward push is +y user acceleration.
        estimator = WalkingSpeedEstimator()
        for sample in range(26):
            time = sample * 0.1
            estimator.add_motion(time, (0.0, 0.2 * math.sin(2 * math.pi * 1.7 * time), 0.0), (0.0, -1.0, 0.0))
        self.assertAlmostEqual(estimator.speed(2.5), 0.55 * 1.7, delta=0.05)


if __name__ == "__main__":
    unittest.main()
