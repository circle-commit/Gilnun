"""Guidance keyed by track id (G2) and changes compared with what was announced (G3)."""

import sys
import types
import unittest
from pathlib import Path


BACKEND_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_ROOT.parent
for root in (BACKEND_ROOT, REPO_ROOT):
    if str(root) not in sys.path:
        sys.path.append(str(root))

from services import guidance_message_service as gms  # noqa: E402
from services import vision_service  # noqa: E402
from vision.tracker_logic import ApproachTracker, Detection  # noqa: E402


WIDTH, HEIGHT = 1080, 1920


class FakeClock:
    def __init__(self, now: float = 100.0) -> None:
        self.now = now

    def monotonic(self) -> float:
        return self.now


def box(label: str, bbox, *, confidence: float = 0.9, track_id=None, approaching: bool = False) -> dict:
    x1, y1, x2, y2 = bbox
    center_x = (x1 + x2) / 2
    position = "left" if center_x < WIDTH / 3 else "right" if center_x > WIDTH * 2 / 3 else "center"
    detection = {
        "label": label,
        "korean_label": vision_service.KOREAN_LABELS.get(label, label),
        "confidence": confidence,
        "bbox_xyxy": [x1, y1, x2, y2],
        "position": position,
        "area_ratio": round((x2 - x1) * (y2 - y1) / (WIDTH * HEIGHT), 6),
        "vertical_ratio": round(y2 / HEIGHT, 4),
        "frame_width": WIDTH,
        "approaching": approaching,
    }
    if track_id is not None:
        detection["track_id"] = track_id
    return detection


class GuidanceTrackingTest(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = FakeClock()
        self._original_time = gms.time
        self._original_choose = gms._choose_weighted_template
        gms.time = types.SimpleNamespace(monotonic=self.clock.monotonic)
        gms._choose_weighted_template = lambda templates: templates[0][0]
        self.tracker = gms.GuidanceEventTracker()

    def tearDown(self) -> None:
        gms.time = self._original_time
        gms._choose_weighted_template = self._original_choose

    def frame(self, *detections: dict, at: float) -> list[tuple[str, str]]:
        self.clock.now = at
        events = self.tracker.choose_events(gms.enrich_and_prioritize_detections(list(detections), {}), limit=2)
        return [(event["event"], event["message"]) for event in events]

    def test_approach_that_starts_during_a_cooldown_is_announced_after_it(self) -> None:
        # G3: the flag turns on 0.4 s after the car was announced, inside the 1.5 s global gap.
        car = (420, 900, 640, 1080)
        self.assertEqual([event for event, _ in self.frame(box("car", car, track_id=1), at=100.0)], ["new_object"])
        self.assertEqual(self.frame(box("car", car, track_id=1, approaching=True), at=100.4), [])
        self.assertEqual(self.frame(box("car", car, track_id=1, approaching=True), at=101.0), [])
        spoken = self.frame(box("car", car, track_id=1, approaching=True), at=101.6)
        self.assertEqual([event for event, _ in spoken], ["approaching"])
        self.assertEqual(self.frame(box("car", car, track_id=1, approaching=True), at=103.0), [])

    def test_approach_is_still_announced_when_the_flag_flickers_off(self) -> None:
        car = (420, 900, 640, 1080)
        self.frame(box("car", car, track_id=1), at=100.0)
        self.frame(box("car", car, track_id=1, approaching=True), at=100.4)
        # The flag is off on the frame the gap ends, 1.2 s after it was last on.
        spoken = self.frame(box("car", car, track_id=1), at=101.6)
        self.assertEqual([event for event, _ in spoken], ["approaching"])

    def test_a_new_approach_after_the_flag_was_off_for_two_seconds_is_news(self) -> None:
        person = (470, 700, 610, 1300)
        self.frame(box("person", person, track_id=1), at=100.0)
        self.frame(box("person", person, track_id=1), at=100.2)
        self.frame(box("person", person, track_id=1, approaching=True), at=100.4)
        self.assertEqual(self.frame(box("person", person, track_id=1), at=101.0), [])
        self.assertEqual(self.frame(box("person", person, track_id=1), at=102.0), [])
        # Off since 100.4: the approach ended at 102.4. The next one is news, but like any repeat
        # it waits out the 10 s cooldown of the same sentence.
        self.assertEqual(self.frame(box("person", person, track_id=1), at=102.6), [])
        self.assertEqual(self.frame(box("person", person, track_id=1, approaching=True), at=110.0), [])
        spoken = self.frame(box("person", person, track_id=1, approaching=True), at=111.0)
        self.assertEqual([event for event, _ in spoken], ["approaching"])

    def test_another_car_coming_down_the_walking_line_is_not_held_by_the_first(self) -> None:
        # G2: car A was announced as approaching in the walking line; car B (its own track) comes
        # at the user 3 s later and is said at once instead of after the 8 s class cooldown.
        self.frame(box("car", (420, 900, 640, 1080), track_id=1, approaching=True), at=100.0)
        spoken = self.frame(
            box("car", (420, 900, 640, 1080), track_id=1, approaching=True),
            box("car", (500, 950, 760, 1150), track_id=2, approaching=True),
            at=103.0,
        )
        self.assertEqual([event for event, _ in spoken], ["approaching"])

    def test_one_object_crossing_the_old_bucket_edge_is_not_announced_again(self) -> None:
        # G2: the 192 px column changes at x=576; the track id does not.
        self.frame(box("person", (480, 700, 620, 1300), track_id=7), at=100.0)
        self.assertEqual(len(self.frame(box("person", (480, 700, 620, 1300), track_id=7), at=100.2)), 1)
        for step in range(1, 8):
            x1 = 480 + 10 * step
            self.assertEqual(self.frame(box("person", (x1, 700, x1 + 140, 1300), track_id=7), at=100.2 + 0.2 * step), [])

    def test_bucket_key_is_kept_for_callers_without_track_ids(self) -> None:
        self.frame(box("person", (480, 700, 620, 1300)), at=100.0)
        self.assertEqual(len(self.frame(box("person", (480, 700, 620, 1300)), at=100.2)), 1)
        self.assertEqual(self.frame(box("person", (490, 700, 630, 1300)), at=100.4), [])

    def test_slow_growth_is_compared_with_what_was_announced(self) -> None:
        # G3: the box grows a little every frame, never 0.035 at once, but 0.05 since it was said.
        self.frame(box("bollard", (500, 1200, 580, 1500), track_id=3), at=100.0)
        self.assertEqual(len(self.frame(box("bollard", (500, 1200, 580, 1500), track_id=3), at=100.2)), 1)
        events = []
        for step in range(1, 40):
            grow = 4 * step
            frame = self.frame(box("bollard", (500 - grow, 1200 - grow, 580 + grow, 1500 + grow // 4), track_id=3), at=100.2 + 0.2 * step)
            events += [(100.2 + 0.2 * step, event) for event, _ in frame]
        # Said again once the object cooldown is over, although no frame grew by 0.035.
        self.assertTrue(events)
        self.assertIn(events[0][1], {"risk_increased", "closer"})
        self.assertGreaterEqual(events[0][0], 106.2 - 1e-9)

    def test_walking_past_a_car_parked_beside_the_path_it_is_named_once(self) -> None:
        # The box grows as the user walks toward the car, more than the "closer" threshold since it
        # was named, but the car stays beside the path.
        spoken = []
        for step in range(41):
            bbox = (820 - 3 * step, 900 - 4 * step, 1040, 1080 + 2 * step)
            spoken += self.frame(box("car", bbox, track_id=1), at=100.0 + 0.2 * step)
        self.assertEqual([event for event, _ in spoken], ["new_object"])

    def test_stepping_into_the_walking_line_right_after_its_side_sentence(self) -> None:
        self.frame(box("person", (150, 700, 290, 1300), track_id=4), at=100.0)
        self.assertEqual(len(self.frame(box("person", (150, 700, 290, 1300), track_id=4), at=100.2)), 1)
        # Into the center third 0.6 s later: more urgent than the side sentence just said about
        # the same person, so it does not wait for the global gap.
        spoken = self.frame(box("person", (420, 700, 560, 1300), track_id=4), at=100.8)
        self.assertEqual([event for event, _ in spoken], ["entered_front_zone"])

    def test_stepping_into_the_walking_line_while_another_object_was_just_said(self) -> None:
        self.frame(box("person", (150, 700, 290, 1300), track_id=4), at=100.0)
        self.assertEqual(len(self.frame(box("person", (150, 700, 290, 1300), track_id=4), at=100.2)), 1)
        car = box("car", (800, 900, 1040, 1080), track_id=9)
        self.assertEqual(len(self.frame(box("person", (150, 700, 290, 1300), track_id=4), car, at=101.8)), 1)
        # The person steps into the center third inside the gap after the car's sentence: the
        # front entry is not lost with that frame but said once the gap is over.
        self.assertEqual(self.frame(box("person", (420, 700, 560, 1300), track_id=4), car, at=102.0), [])
        self.assertEqual(self.frame(box("person", (430, 700, 570, 1300), track_id=4), car, at=102.6), [])
        spoken = self.frame(box("person", (440, 700, 580, 1300), track_id=4), car, at=103.4)
        self.assertEqual([event for event, _ in spoken], ["entered_front_zone"])

    def test_a_person_coming_at_the_user_is_warned_right_after_the_first_sentence(self) -> None:
        # The first sentence is about the person standing ahead; one frame later the person is
        # flagged approaching and the warning comes at once, not 1.5 s (about 4 m) later.
        person = (480, 760, 600, 1150)
        self.frame(box("person", person, track_id=5), at=100.0)
        first = self.frame(box("person", person, track_id=5), at=100.2)
        self.assertEqual([event for event, _ in first], ["new_object"])
        warning = self.frame(box("person", (476, 750, 604, 1170), track_id=5, approaching=True), at=100.4)
        self.assertEqual([event for event, _ in warning], ["approaching"])
        self.assertIn("멈춰", warning[0][1])

    def test_a_row_of_parked_cars_beside_the_path_is_not_narrated_car_by_car(self) -> None:
        spoken = []
        for step in range(30):
            now = 100.0 + 0.2 * step
            # A new parked car comes into view on the right every 2 s.
            cars = [
                box("car", (760 + 10 * (step - start), 900, 1000 + 10 * (step - start), 1080), track_id=10 + start)
                for start in range(0, step + 1, 10)
            ]
            spoken += self.frame(*cars, at=now)
        self.assertEqual([event for event, _ in spoken], ["new_object"])

    def test_two_boxes_of_one_person_do_not_both_skip_the_class_cooldown(self) -> None:
        whole = (450, 700, 630, 1300)
        upper = (450, 700, 630, 1000)
        self.frame(box("person", whole, track_id=1, approaching=True), box("person", upper, track_id=2), at=100.0)
        spoken = self.frame(
            box("person", whole, track_id=1, approaching=True),
            box("person", upper, track_id=2, approaching=True),
            at=101.6,
        )
        self.assertEqual(spoken, [])

    def test_beside_the_path_an_approach_waits_for_the_class_cooldown(self) -> None:
        self.frame(box("car", (800, 900, 1000, 1080), track_id=1, approaching=True), at=100.0)
        spoken = self.frame(
            box("car", (800, 900, 1000, 1080), track_id=1, approaching=True),
            box("car", (820, 950, 1040, 1150), track_id=2, approaching=True),
            at=103.0,
        )
        self.assertEqual(spoken, [])


    def test_a_mover_closing_in_from_the_side_does_not_wait_for_the_class_cooldown(self) -> None:
        # R2: the second car is beside the path, but the tracker saw it closing in on the walking
        # line ("crossing"): its first approach is said like one in the walking line.
        for crossing, expected in ((False, []), (True, ["approaching"])):
            self.setUp()
            self.frame(box("car", (800, 900, 1000, 1080), track_id=1, approaching=True), at=100.0)
            second = box("car", (820, 950, 1040, 1150), track_id=2, approaching=True)
            if crossing:
                second["crossing"] = True
            spoken = self.frame(box("car", (800, 900, 1000, 1080), track_id=1, approaching=True), second, at=103.0)
            self.assertEqual([event for event, _ in spoken], expected, f"crossing={crossing}")

    def test_a_crossing_mover_coming_back_at_a_higher_risk_is_warned_again(self) -> None:
        # Its approach is chosen at high risk; the flag is off for 2.4 s, then it is back at
        # critical inside the 8 s situation cooldown. Only a crossing mover is said again.
        small, big = (60, 880, 160, 1100), (40, 700, 260, 1500)
        for crossing in (False, True):
            self.setUp()

            def person(bbox, approaching=True):
                detection = box("person", bbox, track_id=4, approaching=approaching)
                if crossing and approaching:
                    detection["crossing"] = True
                return detection

            self.assertEqual([e for e, _ in self.frame(person(small), at=100.0)], ["approaching"])
            for step in range(13):
                self.frame(person(small, approaching=False), at=100.2 + 0.2 * step)
            spoken = self.frame(person(big), at=103.0)
            self.assertEqual([event for event, _ in spoken], ["approaching"] if crossing else [], f"crossing={crossing}")

    def test_a_crossing_flag_lasts_for_the_whole_approach(self) -> None:
        # Flagged once, the mover counts as on its way into the walking line until its approach
        # ends, even on frames where the sideways trend is not decisive.
        self.frame(box("person", (60, 880, 160, 1100), track_id=4, approaching=True) | {"crossing": True}, at=100.0)
        self.assertTrue(self.tracker._states["person#4"].crossing_approach)
        self.frame(box("person", (60, 880, 160, 1100), track_id=4, approaching=True), at=100.2)
        self.assertTrue(self.tracker._states["person#4"].crossing_approach)
        for step in range(11):
            self.frame(box("person", (60, 880, 160, 1100), track_id=4), at=100.4 + 0.2 * step)
        self.assertFalse(self.tracker._states["person#4"].crossing_approach, "a new approach starts unflagged")


class SidePersonWordingTest(unittest.TestCase):
    def test_someone_coming_from_the_side_is_said_to_be_coming(self) -> None:
        original = gms._choose_weighted_template
        captured = []
        gms._choose_weighted_template = lambda templates: captured.append(templates) or templates[0][0]
        try:
            for approaching in (True, False):
                captured.clear()
                detection = gms.enrich_and_prioritize_detections([box("person", (100, 700, 240, 1300), approaching=approaching)], {})[0]
                gms.build_detection_message(detection, "approaching" if approaching else "new_object")
                texts = [template for template, _weight in captured[0]]
                passing = [text for text in texts if "지나가고" in text or "살짝 주의" in text]
                if approaching:
                    self.assertEqual(passing, [])
                    self.assertTrue(any("다가오고" in text for text in texts))
                else:
                    self.assertTrue(passing)
        finally:
            gms._choose_weighted_template = original


class ApproachTrackerMatchingTest(unittest.TestCase):
    def test_overlapping_people_get_their_own_tracks(self) -> None:
        # G11: three overlapping people that survive NMS; one track each, and no track gets three
        # areas in one frame (that used to raise a false approach on the first frame).
        tracker = ApproachTracker(min_growth_ratio=1.28)
        frame = [
            Detection("person", 0.9, (100, 100, 300, 600)),
            Detection("person", 0.9, (180, 100, 380, 600)),
            Detection("person", 0.9, (260, 100, 460, 600)),
        ]
        results = tracker.update_tracks(frame, frame_width=WIDTH, frame_height=HEIGHT, now=1.0)
        self.assertEqual(len({result.track_id for result in results}), 3)
        self.assertTrue(all(result.alert is None for result in results))

    def test_each_track_takes_one_box_of_the_next_frame(self) -> None:
        tracker = ApproachTracker(min_growth_ratio=1.28)
        first = tracker.update_tracks(
            [Detection("person", 0.9, (100, 100, 300, 600)), Detection("person", 0.9, (400, 100, 600, 600))],
            frame_width=WIDTH,
            now=1.0,
        )
        second = tracker.update_tracks(
            [Detection("person", 0.9, (410, 100, 610, 600)), Detection("person", 0.9, (110, 100, 310, 600))],
            frame_width=WIDTH,
            now=1.2,
        )
        self.assertEqual([result.track_id for result in second], [first[1].track_id, first[0].track_id])

    def test_growing_box_raises_an_alert(self) -> None:
        tracker = ApproachTracker(min_growth_ratio=1.28)
        alerts = []
        for index, bbox in enumerate([(500, 500, 580, 700), (495, 490, 585, 715), (490, 480, 590, 730)]):
            alerts = tracker.update([Detection("person", 0.9, bbox)], frame_width=WIDTH, frame_height=HEIGHT, now=1.0 + 0.2 * index)
        self.assertEqual(len(alerts), 1)

    def test_a_box_sliding_in_from_the_frame_edge_is_not_approaching(self) -> None:
        tracker = ApproachTracker(min_growth_ratio=1.28)
        results = []
        for index, x2 in enumerate([200, 420, 640, 860]):
            results = tracker.update_tracks([Detection("car", 0.9, (0, 900, x2, 1120))], frame_width=WIDTH, frame_height=HEIGHT, now=1.0 + 0.2 * index)
        self.assertIsNone(results[0].alert)

    def test_a_box_cut_off_at_the_edge_that_grows_taller_is_approaching(self) -> None:
        tracker = ApproachTracker(min_growth_ratio=1.28)
        results = []
        for index, (y1, y2) in enumerate([(800, 1100), (760, 1150), (700, 1220), (640, 1300)]):
            results = tracker.update_tracks([Detection("bicycle", 0.9, (900, y1, 1080, y2))], frame_width=WIDTH, frame_height=HEIGHT, now=1.0 + 0.2 * index)
        self.assertIsNotNone(results[0].alert)

    def test_a_track_lost_for_two_seconds_keeps_its_id_with_a_fresh_history(self) -> None:
        tracker = ApproachTracker(min_growth_ratio=1.28)
        bboxes = [(500, 500, 580, 700), (495, 490, 585, 715), (490, 480, 590, 730)]
        for index, bbox in enumerate(bboxes):
            first_id = tracker.update_tracks([Detection("person", 0.9, bbox)], frame_width=WIDTH, now=1.0 + 0.2 * index)[0].track_id
        back = tracker.update_tracks([Detection("person", 0.9, (484, 468, 596, 748))], frame_width=WIDTH, now=3.6)
        self.assertEqual(back[0].track_id, first_id)
        self.assertIsNone(back[0].alert)

    def test_a_walker_passing_in_front_of_another_keeps_their_id(self) -> None:
        # A stands still; B walks left across the frame 92 px per frame and covers A, who is missed
        # for a frame. B's box overlaps A's last box more than its own, but not where B was heading.
        tracker = ApproachTracker(min_growth_ratio=1.28)
        a_box = (480, 700, 600, 1120)
        b_boxes = [(800, 650, 960, 1210), (708, 650, 868, 1210), (616, 650, 776, 1210), (524, 650, 684, 1210)]
        b_ids = []
        for index, b in enumerate(b_boxes[:3]):
            results = tracker.update_tracks(
                [Detection("person", 0.9, a_box), Detection("person", 0.9, b)], frame_width=WIDTH, now=1.0 + 0.2 * index
            )
            a_id = results[0].track_id
            b_ids.append(results[1].track_id)
        covered = tracker.update_tracks([Detection("person", 0.9, b_boxes[3])], frame_width=WIDTH, now=1.6)
        self.assertEqual(covered[0].track_id, b_ids[-1])
        self.assertNotEqual(covered[0].track_id, a_id)

    def test_a_box_sliding_out_at_the_frame_edge_is_not_approaching(self) -> None:
        # Walking past a car parked 4 m to the right: its box is cut off by the right edge and its
        # visible part shrinks, while its height grows (x1.29 squared) with the user's walking.
        tracker = ApproachTracker(min_growth_ratio=1.28)
        boxes = [
            (898.84, 852.42, 1080, 1026.06),
            (909.83, 852.07, 1080, 1031.02),
            (921.51, 851.69, 1080, 1036.29),
            (933.95, 851.29, 1080, 1041.91),
            (947.23, 850.86, 1080, 1047.91),
        ]
        alerts = []
        for index, bbox in enumerate(boxes):
            alerts += tracker.update([Detection("car", 0.9, bbox)], frame_width=WIDTH, frame_height=HEIGHT, now=16.6 + 0.2 * index)
        self.assertEqual(alerts, [])

    def test_a_pole_cut_off_at_the_top_does_not_approach_from_box_jitter(self) -> None:
        # The user stands still 4 m from a lamp post; its box touches the top edge and its width
        # jitters by a few pixels. Width squared grows x1.30, the area only x1.14.
        tracker = ApproachTracker(min_growth_ratio=1.28)
        boxes = [
            (560.27, 0, 613.62, 1192.27),
            (558.85, 0, 617.2, 1191.57),
            (556.28, 0, 615.22, 1191.48),
            (557.99, 0, 617.88, 1192.26),
            (556.65, 0, 617.48, 1191.36),
        ]
        alerts = []
        for index, bbox in enumerate(boxes):
            alerts += tracker.update([Detection("pole", 0.9, bbox)], frame_width=WIDTH, frame_height=HEIGHT, now=36.2 + 0.2 * index)
        self.assertEqual(alerts, [])

    def test_a_box_cut_off_at_the_top_that_grows_in_width_and_area_is_approaching(self) -> None:
        # A person walking at the user with the phone tilted down: the head is cut off by the top
        # edge, and the box grows in width and area.
        tracker = ApproachTracker(min_growth_ratio=1.28)
        boxes = [(500, 0, 580, 900), (494, 0, 586, 960), (488, 0, 592, 1020), (480, 0, 600, 1090)]
        alerts = []
        for index, bbox in enumerate(boxes):
            alerts = tracker.update([Detection("person", 0.9, bbox)], frame_width=WIDTH, frame_height=HEIGHT, now=1.0 + 0.2 * index)
        self.assertEqual(len(alerts), 1)

    def test_backend_detections_carry_their_track_ids(self) -> None:
        original = vision_service._APPROACH_TRACKER
        vision_service._APPROACH_TRACKER = ApproachTracker(min_growth_ratio=1.28)
        try:
            detections = [
                {"label": "person", "confidence": 0.9, "bbox_xyxy": [100, 100, 300, 600], "approaching": False},
                {"label": "car", "confidence": 0.9, "bbox_xyxy": [500, 800, 900, 1100], "approaching": False},
            ]
            marked = vision_service._mark_approaching_objects(detections, WIDTH, HEIGHT)
            self.assertEqual([detection["track_id"] for detection in marked], [1, 2])
        finally:
            vision_service._APPROACH_TRACKER = original


if __name__ == "__main__":
    unittest.main()
