import CoreGraphics
import Foundation

// Guidance keyed by track id (review item G2) and changes compared with what was announced (G3).
// The first half ports backend/tests/test_guidance_tracking.py; the rest covers what only the iOS
// app does (rollback of unheard sentences, calmer speech).

func runTrackingTests() {
    runTrackedGuidanceTests()
    runApproachTrackerMatchingTests()
    runTrackedRollbackTests()
    runCalmerTrackingTests()
    runCrossingGuidanceTests()
}

private func tracked(
    _ label: String,
    _ box: (Double, Double, Double, Double),
    id: Int? = nil,
    approaching: Bool = false,
    crossing: Bool = false,
    confidence: Double = 0.9,
    meters: Double? = nil
) -> SceneDetection {
    let (x1, y1, x2, y2) = box
    var detection = SceneDetection(
        label: label,
        koreanLabel: SceneAnalyzer.koreanLabels[label] ?? label,
        confidence: confidence,
        bbox: BoundingBox(x1: x1, y1: y1, x2: x2, y2: y2),
        frameWidth: 1080,
        position: HorizontalPosition(centerX: (x1 + x2) / 2, frameWidth: 1080),
        areaRatio: ((x2 - x1) * (y2 - y1) / (1080 * 1920) * 1_000_000).rounded() / 1_000_000,
        verticalRatio: (y2 / 1920 * 10_000).rounded() / 10_000
    )
    detection.trackID = id
    detection.approaching = approaching
    detection.crossing = crossing
    detection.distanceMeters = meters
    return detection
}

private func spoken(_ tracker: GuidanceEventTracker, _ detections: [SceneDetection], at now: Double) -> [GuidanceEvent] {
    tracker.chooseEvents(GuidanceRules.enrichAndPrioritize(detections), now: now)
}

private func types(_ events: [GuidanceEvent]) -> [GuidanceEventType] {
    events.map(\.type)
}

private func runTrackedGuidanceTests() {
    let car = (420.0, 900.0, 640.0, 1080.0)

    // G3: the flag turns on 0.4 s after the car was announced, inside the 1.5 s global gap.
    let late = GuidanceEventTracker { _ in 0 }
    expect(types(spoken(late, [tracked("car", car, id: 1)], at: 100.0)) == [.newObject], "tracking: the car is announced")
    expect(spoken(late, [tracked("car", car, id: 1, approaching: true)], at: 100.4).isEmpty, "tracking: its approach waits for the gap")
    expect(spoken(late, [tracked("car", car, id: 1, approaching: true)], at: 101.0).isEmpty, "tracking: still inside the gap")
    let lateApproach = spoken(late, [tracked("car", car, id: 1, approaching: true)], at: 101.6)
    expect(types(lateApproach) == [.approaching], "tracking: the approach is said after the gap, not lost")
    // A car is critical from its first frame: its approach could not cut off its own first
    // sentence by urgency, so it is marked as following it up.
    expect(lateApproach.first?.isApproachFollowUp == true, "tracking: the approach follows up the car's own sentence")
    expect(spoken(late, [tracked("car", car, id: 1, approaching: true)], at: 103.0).isEmpty, "tracking: and said once")

    // The flag is off on the frame the gap ends, 1.2 s after it was last on.
    let flicker = GuidanceEventTracker { _ in 0 }
    _ = spoken(flicker, [tracked("car", car, id: 1)], at: 100.0)
    _ = spoken(flicker, [tracked("car", car, id: 1, approaching: true)], at: 100.4)
    expect(types(spoken(flicker, [tracked("car", car, id: 1)], at: 101.6)) == [.approaching], "tracking: an approach is still said when the flag flickers off")

    // A new approach after the flag was off for 2 s is news, but waits out the 10 s cooldown of
    // the same sentence.
    let person = (470.0, 700.0, 610.0, 1300.0)
    let again = GuidanceEventTracker { _ in 0 }
    _ = spoken(again, [tracked("person", person, id: 1)], at: 100.0)
    _ = spoken(again, [tracked("person", person, id: 1)], at: 100.2)
    _ = spoken(again, [tracked("person", person, id: 1, approaching: true)], at: 100.4)
    for time in [101.0, 102.0, 102.6] {
        expect(spoken(again, [tracked("person", person, id: 1)], at: time).isEmpty, "tracking: nothing new at \(time)")
    }
    expect(spoken(again, [tracked("person", person, id: 1, approaching: true)], at: 110.0).isEmpty, "tracking: a second approach waits for the sentence cooldown")
    expect(types(spoken(again, [tracked("person", person, id: 1, approaching: true)], at: 111.0)) == [.approaching], "tracking: then it is said")

    // G2: car B, its own track, comes down the walking line 3 s after car A was announced coming.
    let second = GuidanceEventTracker { _ in 0 }
    _ = spoken(second, [tracked("car", car, id: 1, approaching: true)], at: 100.0)
    let carB = spoken(second, [tracked("car", car, id: 1, approaching: true), tracked("car", (500, 950, 760, 1150), id: 2, approaching: true)], at: 103.0)
    expect(types(carB) == [.approaching] && carB.first?.detection.trackID == 2, "tracking: another car coming down the walking line is not held by the first")
    expect(carB.first?.isApproachFollowUp == false, "tracking: another car's approach does not follow up the first car's sentence")

    // Beside the path, the second approach waits for the class cooldown as before.
    let parkedPair = GuidanceEventTracker { _ in 0 }
    _ = spoken(parkedPair, [tracked("car", (800, 900, 1000, 1080), id: 1, approaching: true)], at: 100.0)
    expect(
        spoken(parkedPair, [tracked("car", (800, 900, 1000, 1080), id: 1, approaching: true), tracked("car", (820, 950, 1040, 1150), id: 2, approaching: true)], at: 103.0).isEmpty,
        "tracking: beside the path an approach waits for the class cooldown"
    )

    // G2: the 192 px column changes at x=576; the track id does not.
    let drift = GuidanceEventTracker { _ in 0 }
    _ = spoken(drift, [tracked("person", (480, 700, 620, 1300), id: 7)], at: 100.0)
    expect(spoken(drift, [tracked("person", (480, 700, 620, 1300), id: 7)], at: 100.2).count == 1, "tracking: the person is announced")
    for step in 1..<8 {
        let x1 = 480.0 + 10 * Double(step)
        expect(spoken(drift, [tracked("person", (x1, 700, x1 + 140, 1300), id: 7)], at: 100.2 + 0.2 * Double(step)).isEmpty, "tracking: crossing the old bucket edge is no new object (step \(step))")
    }

    // Without track ids the 192 px column still tells objects apart.
    let buckets = GuidanceEventTracker { _ in 0 }
    _ = spoken(buckets, [tracked("person", (480, 700, 620, 1300))], at: 100.0)
    expect(spoken(buckets, [tracked("person", (480, 700, 620, 1300))], at: 100.2).count == 1, "tracking: bucket key, announced")
    expect(spoken(buckets, [tracked("person", (490, 700, 630, 1300))], at: 100.4).isEmpty, "tracking: bucket key, same column")

    // G3: the box grows a little every frame, never 0.035 at once, but much more since it was said.
    let slow = GuidanceEventTracker { _ in 0 }
    _ = spoken(slow, [tracked("bollard", (500, 1200, 580, 1500), id: 3)], at: 100.0)
    expect(spoken(slow, [tracked("bollard", (500, 1200, 580, 1500), id: 3)], at: 100.2).count == 1, "tracking: the bollard is announced")
    var grown: [(Double, GuidanceEventType)] = []
    for step in 1..<40 {
        let grow = 4.0 * Double(step)
        let time = 100.2 + 0.2 * Double(step)
        let box = (500 - grow, 1200 - grow, 580 + grow, 1500 + (grow / 4).rounded(.down))
        grown += spoken(slow, [tracked("bollard", box, id: 3)], at: time).map { (time, $0.type) }
    }
    expect(
        grown.first.map { [.riskIncreased, .closer].contains($0.1) && $0.0 >= 106.2 - 1e-9 } == true,
        "tracking: slow growth is said once the object cooldown is over, got \(grown)"
    )

    // Walking past a car parked beside the path: its box grows more than the "closer" threshold
    // since it was named, but it stays beside the path and is named once.
    let pastParked = GuidanceEventTracker { _ in 0 }
    var pastSpoken: [GuidanceEventType] = []
    for step in 0...40 {
        let box = (820 - 3.0 * Double(step), 900 - 4.0 * Double(step), 1040.0, 1080 + 2.0 * Double(step))
        pastSpoken += types(spoken(pastParked, [tracked("car", box, id: 1)], at: 100.0 + 0.2 * Double(step)))
    }
    expect(pastSpoken == [.newObject], "tracking: walking past a car parked beside the path it is named once, got \(pastSpoken)")

    // Into the center third 0.6 s after its side sentence: more urgent than what was just said
    // about the same person, so it does not wait for the global gap.
    let step = GuidanceEventTracker { _ in 0 }
    _ = spoken(step, [tracked("person", (150, 700, 290, 1300), id: 4)], at: 100.0)
    expect(spoken(step, [tracked("person", (150, 700, 290, 1300), id: 4)], at: 100.2).count == 1, "tracking: side sentence")
    expect(types(spoken(step, [tracked("person", (420, 700, 560, 1300), id: 4)], at: 100.8)) == [.enteredFrontZone], "tracking: stepping into the walking line right after its side sentence")

    // Inside the gap after a sentence about another object, the front entry waits and comes.
    let other = GuidanceEventTracker { _ in 0 }
    let parked = tracked("car", (800, 900, 1040, 1080), id: 9)
    _ = spoken(other, [tracked("person", (150, 700, 290, 1300), id: 4)], at: 100.0)
    _ = spoken(other, [tracked("person", (150, 700, 290, 1300), id: 4)], at: 100.2)
    expect(spoken(other, [tracked("person", (150, 700, 290, 1300), id: 4), parked], at: 101.8).count == 1, "tracking: the car is announced")
    expect(spoken(other, [tracked("person", (420, 700, 560, 1300), id: 4), parked], at: 102.0).isEmpty, "tracking: the front entry waits for the gap")
    expect(spoken(other, [tracked("person", (430, 700, 570, 1300), id: 4), parked], at: 102.6).isEmpty, "tracking: still waiting")
    expect(types(spoken(other, [tracked("person", (440, 700, 580, 1300), id: 4), parked], at: 103.4)) == [.enteredFrontZone], "tracking: then the front entry is said")

    // A person standing ahead is announced; one frame later they are flagged approaching and the
    // warning comes at once, not 1.5 s (about 4 m) later.
    let headOn = GuidanceEventTracker { _ in 0 }
    _ = spoken(headOn, [tracked("person", (480, 760, 600, 1150), id: 5)], at: 100.0)
    expect(types(spoken(headOn, [tracked("person", (480, 760, 600, 1150), id: 5)], at: 100.2)) == [.newObject], "tracking: the person ahead is announced")
    let warning = spoken(headOn, [tracked("person", (476, 750, 604, 1170), id: 5, approaching: true)], at: 100.4)
    expect(types(warning) == [.approaching] && warning.first?.message.contains("멈춰") == true, "tracking: the person coming at the user is warned at once, got \(warning.map(\.message))")
    expect(warning.first?.isApproachFollowUp == true, "tracking: the warning follows up the person's own sentence")

    // Beside the path an approach does not cut off the sentence about the same object.
    let besideFollowUp = GuidanceEventTracker { _ in 0 }
    _ = spoken(besideFollowUp, [tracked("car", (800, 900, 1000, 1080), id: 6)], at: 100.0)
    let besideApproach = spoken(besideFollowUp, [tracked("car", (800, 900, 1000, 1080), id: 6, approaching: true)], at: 101.6)
    expect(
        types(besideApproach) == [.approaching] && besideApproach.first?.isApproachFollowUp == false,
        "tracking: beside the path an approach is not marked to cut in, got \(types(besideApproach))"
    )

    // A new parked car comes into view on the right every 2 s.
    let row = GuidanceEventTracker { _ in 0 }
    var rowSpoken: [GuidanceEventType] = []
    for frame in 0..<30 {
        let cars = stride(from: 0, through: frame, by: 10).map { start -> SceneDetection in
            let shift = 10.0 * Double(frame - start)
            return tracked("car", (760 + shift, 900, 1000 + shift, 1080), id: 10 + start)
        }
        rowSpoken += types(spoken(row, cars, at: 100.0 + 0.2 * Double(frame)))
    }
    expect(rowSpoken == [.newObject], "tracking: a row of parked cars beside the path is not narrated car by car, got \(rowSpoken)")

    // Two boxes over one person (whole body, upper body) do not both skip the class cooldown.
    let twice = GuidanceEventTracker { _ in 0 }
    let whole = (450.0, 700.0, 630.0, 1300.0)
    let upper = (450.0, 700.0, 630.0, 1000.0)
    _ = spoken(twice, [tracked("person", whole, id: 1, approaching: true), tracked("person", upper, id: 2)], at: 100.0)
    expect(
        spoken(twice, [tracked("person", whole, id: 1, approaching: true), tracked("person", upper, id: 2, approaching: true)], at: 101.6).isEmpty,
        "tracking: the upper-body box is no second person coming"
    )
}

private func runApproachTrackerMatchingTests() {
    func update(_ tracker: ApproachTracker, _ boxes: [(String, (Double, Double, Double, Double))], at now: Double) -> [TrackedBox] {
        tracker.update(
            boxes.map { (label: $0.0, bbox: BoundingBox(x1: $0.1.0, y1: $0.1.1, x2: $0.1.2, y2: $0.1.3)) },
            frameWidth: 1080,
            frameHeight: 1920,
            now: now
        )
    }

    // G11: three overlapping people that survive NMS get one track each, and no track gets three
    // areas in one frame (that used to raise a false approach on the first frame).
    let crowd = update(ApproachTracker(minGrowthRatio: 1.28), [("person", (100, 100, 300, 600)), ("person", (180, 100, 380, 600)), ("person", (260, 100, 460, 600))], at: 1.0)
    expect(Set(crowd.map(\.trackID)).count == 3 && crowd.allSatisfy { $0.growthRatio == nil }, "tracker: overlapping people get their own tracks")

    let pair = ApproachTracker(minGrowthRatio: 1.28)
    let first = update(pair, [("person", (100, 100, 300, 600)), ("person", (400, 100, 600, 600))], at: 1.0)
    let next = update(pair, [("person", (410, 100, 610, 600)), ("person", (110, 100, 310, 600))], at: 1.2)
    expect(next.map(\.trackID) == [first[1].trackID, first[0].trackID], "tracker: each track takes one box of the next frame")

    let growing = ApproachTracker(minGrowthRatio: 1.28)
    var grown: [TrackedBox] = []
    for (index, box) in [(500.0, 500.0, 580.0, 700.0), (495, 490, 585, 715), (490, 480, 590, 730)].enumerated() {
        grown = update(growing, [("person", box)], at: 1.0 + 0.2 * Double(index))
    }
    expect(grown.first?.growthRatio != nil, "tracker: a growing box is approaching")

    // A car sliding in from the left edge grows only because more of it comes into view.
    let sliding = ApproachTracker(minGrowthRatio: 1.28)
    var slid: [TrackedBox] = []
    for (index, right) in [200.0, 420, 640, 860].enumerated() {
        slid = update(sliding, [("car", (0, 900, right, 1120))], at: 1.0 + 0.2 * Double(index))
    }
    expect(slid.first?.growthRatio == nil, "tracker: a box sliding in from the frame edge is not approaching")

    // Cut off at the right edge but growing taller: coming closer.
    let cut = ApproachTracker(minGrowthRatio: 1.28)
    var taller: [TrackedBox] = []
    for (index, extent) in [(800.0, 1100.0), (760, 1150), (700, 1220), (640, 1300)].enumerated() {
        taller = update(cut, [("bicycle", (900, extent.0, 1080, extent.1))], at: 1.0 + 0.2 * Double(index))
    }
    expect(taller.first?.growthRatio != nil, "tracker: a box cut off at the edge that grows taller is approaching")

    // Walking past a car parked 4 m to the right: its box is cut off by the right edge and its
    // visible part shrinks, while its height grows (x1.29 squared) with the user's walking.
    let exit = ApproachTracker(minGrowthRatio: 1.28)
    var exiting: [TrackedBox] = []
    let exitBoxes = [
        (898.84, 852.42, 1080.0, 1026.06), (909.83, 852.07, 1080, 1031.02), (921.51, 851.69, 1080, 1036.29),
        (933.95, 851.29, 1080, 1041.91), (947.23, 850.86, 1080, 1047.91),
    ]
    for (index, box) in exitBoxes.enumerated() {
        exiting += update(exit, [("car", box)], at: 16.6 + 0.2 * Double(index))
    }
    expect(exiting.allSatisfy { $0.growthRatio == nil }, "tracker: a box sliding out at the frame edge is not approaching")

    // The user stands still 4 m from a lamp post; its box touches the top edge and its width
    // jitters by a few pixels. Width squared grows x1.30, the area only x1.14.
    let pole = ApproachTracker(minGrowthRatio: 1.28)
    var jittering: [TrackedBox] = []
    let poleBoxes = [
        (560.27, 0.0, 613.62, 1192.27), (558.85, 0, 617.2, 1191.57), (556.28, 0, 615.22, 1191.48),
        (557.99, 0, 617.88, 1192.26), (556.65, 0, 617.48, 1191.36),
    ]
    for (index, box) in poleBoxes.enumerated() {
        jittering += update(pole, [("pole", box)], at: 36.2 + 0.2 * Double(index))
    }
    expect(jittering.allSatisfy { $0.growthRatio == nil }, "tracker: a pole cut off at the top does not approach from box jitter")

    // A person walking at the user with the phone tilted down: the head is cut off by the top
    // edge, and the box grows in width and area.
    let headCut = ApproachTracker(minGrowthRatio: 1.28)
    var cutPerson: [TrackedBox] = []
    for (index, box) in [(500.0, 0.0, 580.0, 900.0), (494, 0, 586, 960), (488, 0, 592, 1020), (480, 0, 600, 1090)].enumerated() {
        cutPerson = update(headCut, [("person", box)], at: 1.0 + 0.2 * Double(index))
    }
    expect(cutPerson.first?.growthRatio != nil, "tracker: a box cut off at the top that grows in width and area is approaching")

    // Lost for 2 s, back in the same place: same id, fresh history (no alert on its first frame).
    let gap = ApproachTracker(minGrowthRatio: 1.28)
    var lastID = 0
    for (index, box) in [(500.0, 500.0, 580.0, 700.0), (495, 490, 585, 715), (490, 480, 590, 730)].enumerated() {
        lastID = update(gap, [("person", box)], at: 1.0 + 0.2 * Double(index))[0].trackID
    }
    let back = update(gap, [("person", (484, 468, 596, 748))], at: 3.6)
    expect(back.first?.trackID == lastID && back.first?.growthRatio == nil, "tracker: a track lost for 2 s keeps its id with a fresh history")

    // Forgotten after 12 s.
    let forgotten = update(gap, [("person", (484, 468, 596, 748))], at: 15.7)
    expect(forgotten.first?.trackID != lastID, "tracker: a track unseen for over 12 s is forgotten")

    // A stands still; B walks left 92 px per frame and covers A, who is missed for a frame. B's
    // box overlaps A's last box more than its own, but not where B was heading.
    let passing = ApproachTracker(minGrowthRatio: 1.28)
    let standing = (480.0, 700.0, 600.0, 1120.0)
    let walker = [(800.0, 650.0, 960.0, 1210.0), (708, 650, 868, 1210), (616, 650, 776, 1210), (524, 650, 684, 1210)]
    var standingID = 0
    var walkerID = 0
    for (index, box) in walker.prefix(3).enumerated() {
        let results = update(passing, [("person", standing), ("person", box)], at: 1.0 + 0.2 * Double(index))
        standingID = results[0].trackID
        walkerID = results[1].trackID
    }
    let covering = update(passing, [("person", walker[3])], at: 1.6)
    expect(covering.first?.trackID == walkerID && walkerID != standingID, "tracker: a walker passing in front of another keeps their id")

    // The analyzer hands the ids to the guidance.
    let analyzer = SceneAnalyzer()
    let frame = CGSize(width: 1080, height: 1920)
    let raw = [
        RawDetection(label: "person", confidence: 0.9, bbox: BoundingBox(x1: 100, y1: 300, x2: 300, y2: 800)),
        RawDetection(label: "car", confidence: 0.9, bbox: BoundingBox(x1: 500, y1: 800, x2: 900, y2: 1100)),
    ]
    let firstIDs = Set(analyzer.analyze(raw, frameSize: frame, now: 1.0).detections.compactMap(\.trackID))
    let nextIDs = Set(analyzer.analyze(raw, frameSize: frame, now: 1.2).detections.compactMap(\.trackID))
    expect(firstIDs == [1, 2] && nextIDs == firstIDs, "analyzer: every detection carries its track id, the same in the next frame")

    // A car coming down the walking line: named first, then flagged approaching. Its approach
    // outranks its own first sentence in the speech queue although both are critical.
    let carAnalyzer = SceneAnalyzer()
    var carResults: [(time: Double, result: LiveSceneResult)] = []
    for step in 0..<10 {
        let scale = pow(1.06, Double(step))
        let width = 200 * scale
        let height = 140 * scale
        let bottom = 1000 + 10 * Double(step)
        let box = BoundingBox(x1: 540 - width / 2, y1: bottom - height, x2: 540 + width / 2, y2: bottom)
        let time = 100.0 + 0.2 * Double(step)
        carResults.append((time, carAnalyzer.analyze([RawDetection(label: "car", confidence: 0.9, bbox: box)], frameSize: frame, now: time)))
    }
    let spokenCar = carResults.filter { !$0.result.voiceGuide.isEmpty }
    expect(spokenCar.count == 2, "analyzer: the car is named, then said to be coming, got \(spokenCar.map(\.result.voiceGuide))")
    if spokenCar.count == 2 {
        let first = spokenCar[0].result.speechPriority
        let approach = spokenCar[1].result.speechPriority
        expect(
            first.urgency == .critical && approach.urgency == .critical && approach.isApproachFollowUp && approach > first,
            "analyzer: the car's approach cuts off its first sentence, got \(first) then \(approach)"
        )
    }
}

private func runTrackedRollbackTests() {
    // The approach is said, then the front entry recorded over it; the approach sentence is the
    // one dropped. The approach was never heard, so it comes back while the car still approaches.
    let tracker = GuidanceEventTracker { _ in 0 }
    let side = (100.0, 900.0, 300.0, 1080.0)
    let center = (440.0, 900.0, 640.0, 1080.0)
    let approach = spoken(tracker, [tracked("car", side, id: 1, approaching: true)], at: 10.0)
    expect(types(approach) == [.approaching], "tracking rollback: the car's approach is said first, got \(types(approach))")
    expect(spoken(tracker, [tracked("car", side, id: 1, approaching: true)], at: 11.0).isEmpty, "tracking rollback: not repeated")
    let front = spoken(tracker, [tracked("car", center, id: 1)], at: 11.6)
    expect(types(front) == [.enteredFrontZone], "tracking rollback: then it enters the walking line, got \(types(front))")
    if let commit = approach.first?.commit {
        tracker.rollback(commit)
    }
    expect(spoken(tracker, [tracked("car", center, id: 1, approaching: true)], at: 12.4).isEmpty, "tracking rollback: the gap after the front entry holds")
    expect(
        types(spoken(tracker, [tracked("car", center, id: 1, approaching: true)], at: 13.2)) == [.approaching],
        "tracking rollback: the approach never heard comes back although a newer sentence recorded over it"
    )

    // Heard: dropping a newer sentence about the same car leaves the heard approach in place
    // (the same approach goes on: the flag is never off for 2 s).
    let heard = GuidanceEventTracker { _ in 0 }
    _ = spoken(heard, [tracked("car", side, id: 1, approaching: true)], at: 10.0)
    _ = spoken(heard, [tracked("car", side, id: 1, approaching: true)], at: 11.0)
    let entered = spoken(heard, [tracked("car", center, id: 1)], at: 11.6)
    expect(types(entered) == [.enteredFrontZone], "tracking rollback: the car enters the walking line, got \(types(entered))")
    if let commit = entered.first?.commit {
        heard.rollback(commit)
    }
    let back = spoken(heard, [tracked("car", center, id: 1, approaching: true)], at: 12.4)
    expect(types(back) == [.enteredFrontZone], "tracking rollback: only the dropped front entry comes back, got \(types(back))")

    // The approach of a never-announced car is dropped: it is new again and its approach is said.
    let fresh = GuidanceEventTracker { _ in 0 }
    let firstApproach = spoken(fresh, [tracked("car", center, id: 3, approaching: true)], at: 20.0)
    if let commit = firstApproach.first?.commit {
        fresh.rollback(commit)
    }
    expect(types(spoken(fresh, [tracked("car", center, id: 3, approaching: true)], at: 20.2)) == [.approaching], "tracking rollback: a first approach never heard is said again")

    // A sentence about a car beside the path holds newcomers on that side; dropped, it does not.
    let row = GuidanceEventTracker { _ in 0 }
    let parked = spoken(row, [tracked("car", (800, 900, 1000, 1080), id: 1)], at: 30.0)
    expect(spoken(row, [tracked("car", (800, 900, 1000, 1080), id: 1), tracked("car", (860, 950, 1060, 1150), id: 2)], at: 31.6).isEmpty, "tracking rollback: the second parked car waits")
    if let commit = parked.first?.commit {
        row.rollback(commit)
    }
    let newcomers = spoken(row, [tracked("car", (800, 900, 1000, 1080), id: 1), tracked("car", (860, 950, 1060, 1150), id: 2)], at: 31.8)
    expect(types(newcomers) == [.newObject], "tracking rollback: with the side sentence withdrawn a parked car is announced, got \(types(newcomers))")
}

private func runCalmerTrackingTests() {
    // A pole in the path is announced; the user drifts so it is beside the path and out of reach
    // (calmer speech skips it) for 2 s; back in the path it is said to be in front again.
    let calm = GuidanceEventTracker(cooldowns: .init(), calmerSpeech: true) { _ in 0 }
    let inPath = (500.0, 1100.0, 570.0, 1400.0)
    let beside = (230.0, 1100.0, 300.0, 1400.0)
    var said: [GuidanceEventType] = []
    for frame in 0..<6 {
        said += types(spoken(calm, [tracked("pole", inPath, id: 1, meters: 4)], at: 10.0 + 0.2 * Double(frame)))
    }
    expect(said == [.newObject], "calmer tracking: the pole in the path is announced, got \(said)")
    for frame in 0..<10 {
        expect(spoken(calm, [tracked("pole", beside, id: 1, meters: 3.8)], at: 11.2 + 0.2 * Double(frame)).isEmpty, "calmer tracking: beside the path it is quiet")
    }
    expect(types(spoken(calm, [tracked("pole", inPath, id: 1, meters: 3.5)], at: 13.2)) == [.enteredFrontZone], "calmer tracking: back in the path it is said again")
}

/// R2: a mover the tracker saw closing in on the walking line from the side ("crossing"). Ports
/// the crossing tests of backend/tests/test_guidance_tracking.py, plus the iOS speech queue.
private func runCrossingGuidanceTests() {
    // Its first approach does not wait for the class cooldown, like one in the walking line.
    for crossing in [false, true] {
        let tracker = GuidanceEventTracker { _ in 0 }
        _ = spoken(tracker, [tracked("car", (800, 900, 1000, 1080), id: 1, approaching: true)], at: 100.0)
        let second = spoken(tracker, [
            tracked("car", (800, 900, 1000, 1080), id: 1, approaching: true),
            tracked("car", (820, 950, 1040, 1150), id: 2, approaching: true, crossing: crossing),
        ], at: 103.0)
        expect(types(second) == (crossing ? [.approaching] : []), "crossing: class cooldown (crossing \(crossing)), got \(types(second))")
    }

    // The regression case of the measured runs: a long critical sentence about a car is playing;
    // the person closing in from the side is said as critical and as a follow-up, so it cuts in.
    // Without the flag it waits behind the car's sentence (and was often dropped unheard).
    for crossing in [false, true] {
        let tracker = GuidanceEventTracker { _ in 0 }
        let car = tracked("car", (800, 900, 1040, 1080), id: 9)
        let carEvents = spoken(tracker, [car], at: 100.0)
        expect(types(carEvents) == [.newObject], "crossing: the car is named, got \(types(carEvents))")
        _ = spoken(tracker, [car, tracked("person", (60, 880, 160, 1100), id: 4, approaching: true, crossing: crossing)], at: 101.4)
        let events = spoken(tracker, [car, tracked("person", (60, 880, 160, 1100), id: 4, approaching: true, crossing: crossing)], at: 101.6)
        expect(types(events) == [.approaching], "crossing: the person's approach is chosen (crossing \(crossing)), got \(types(events))")
        guard let event = events.first else { continue }
        expect(event.isApproachFollowUp == crossing && event.isCrossingApproach == crossing, "crossing: follow-up flag (crossing \(crossing))")
        expect(event.speechUrgency == (crossing ? .critical : event.detection.riskLevel), "crossing: urgency (crossing \(crossing))")
        var queue = GuidanceSpeechQueue<String>(lifetime: 2.0)
        let playing = SpeechPriority(urgency: .critical)
        let decision = queue.offer("person", priority: SpeechPriority(events: [event]), now: 101.6, playing: playing)
        expect(decision.speakNow == crossing, "crossing: cuts in behind the car's sentence only when crossing (crossing \(crossing))")
    }

    // A crossing approach neither holds back nor cuts off the approach of a car coming down the
    // walking line, as without the flag (the review's case). (A): the person's sentence plays when
    // the car's first approach is chosen; it cuts in. (B): the car's warning plays when the
    // person's first approach is chosen; it is not cut off, and the person waits.
    for crossing in [false, true] {
        let person = tracked("person", (60, 700, 140, 900), id: 4, approaching: true, crossing: crossing)
        let car = tracked("car", (420, 800, 660, 1000), id: 9, approaching: true)

        let personFirst = GuidanceEventTracker { _ in 0 }
        let personEvents = spoken(personFirst, [person], at: 100.0)
        let carEvents = spoken(personFirst, [person, car], at: 101.6)
        expect(types(personEvents) == [.approaching] && types(carEvents) == [.approaching], "crossing (A): both approaches are chosen (crossing \(crossing)), got \(types(personEvents)) \(types(carEvents))")
        if let personEvent = personEvents.first, let carEvent = carEvents.first {
            expect(personEvent.isCrossingApproach == crossing && carEvent.detection.label == "car" && carEvent.isInLineApproach, "crossing (A): the events (crossing \(crossing))")
            var queue = GuidanceSpeechQueue<String>(lifetime: 2.0)
            let decision = queue.offer("car", priority: SpeechPriority(events: [carEvent]), now: 101.6, playing: SpeechPriority(events: [personEvent]))
            expect(decision.speakNow && decision.dropped.isEmpty, "crossing (A): the car's approach cuts in on the person's sentence (crossing \(crossing))")
        }

        let carFirst = GuidanceEventTracker { _ in 0 }
        let carWarning = spoken(carFirst, [car], at: 100.0)
        let personLater = spoken(carFirst, [car, person], at: 101.6)
        expect(types(carWarning) == [.approaching] && types(personLater) == [.approaching], "crossing (B): both approaches are chosen (crossing \(crossing)), got \(types(carWarning)) \(types(personLater))")
        if let carEvent = carWarning.first, let personEvent = personLater.first {
            var queue = GuidanceSpeechQueue<String>(lifetime: 2.0)
            let carPriority = SpeechPriority(events: [carEvent])
            let decision = queue.offer("person", priority: SpeechPriority(events: [personEvent]), now: 101.6, playing: carPriority)
            expect(!decision.speakNow && queue.waiting?.item == "person", "crossing (B): the person waits for the car's warning (crossing \(crossing))")
            // The car's warning waits behind a parked car's sentence: the person does not push it out.
            var behindParked = GuidanceSpeechQueue<String>(lifetime: 2.0)
            _ = behindParked.offer("car", priority: carPriority, now: 101.0, playing: SpeechPriority(urgency: .critical))
            let pushed = behindParked.offer("person", priority: SpeechPriority(events: [personEvent]), now: 101.6, playing: SpeechPriority(urgency: .critical))
            expect(!pushed.speakNow && pushed.dropped == ["person"] && behindParked.waiting?.item == "car", "crossing (B): a waiting car warning keeps its place (crossing \(crossing))")
        }
    }

    // Two crossing approaches rank as they would without the raise. (C): a high-risk person's
    // crossing sentence plays when a critical bicycle's first crossing approach is chosen; it
    // cuts in, as it did before the raise. (D): the other way round the person waits.
    for crossing in [false, true] {
        let person = tracked("person", (60, 700, 140, 900), id: 4, approaching: true, crossing: crossing)
        let bicycle = tracked("bicycle", (700, 900, 1060, 1500), id: 7, approaching: true, crossing: crossing)
        let tracker = GuidanceEventTracker { _ in 0 }
        let personEvents = spoken(tracker, [person], at: 100.0)
        let bicycleEvents = spoken(tracker, [person, bicycle], at: 101.6)
        expect(types(personEvents) == [.approaching] && types(bicycleEvents) == [.approaching], "crossing (C): both approaches are chosen (crossing \(crossing)), got \(types(personEvents)) \(types(bicycleEvents))")
        guard let personEvent = personEvents.first, let bicycleEvent = bicycleEvents.first else { continue }
        expect(
            personEvent.detection.riskLevel == .high && bicycleEvent.detection.riskLevel == .critical
                && personEvent.isCrossingApproach == crossing && bicycleEvent.isCrossingApproach == crossing
                && !bicycleEvent.isInLineApproach,
            "crossing (C): the events (crossing \(crossing)), got \(personEvent.detection.riskLevel) \(bicycleEvent.detection.riskLevel)"
        )
        let personPriority = SpeechPriority(events: [personEvent])
        let bicyclePriority = SpeechPriority(events: [bicycleEvent])
        var queue = GuidanceSpeechQueue<String>(lifetime: 2.0)
        let decision = queue.offer("bicycle", priority: bicyclePriority, now: 101.6, playing: personPriority)
        expect(decision.speakNow && decision.dropped.isEmpty, "crossing (C): the critical bicycle cuts in on the high person's sentence (crossing \(crossing))")
        var reverse = GuidanceSpeechQueue<String>(lifetime: 2.0)
        let waits = reverse.offer("person", priority: personPriority, now: 101.6, playing: bicyclePriority)
        expect(!waits.speakNow && reverse.waiting?.item == "person", "crossing (D): the high person waits for the critical bicycle (crossing \(crossing))")
    }

    // The same risk, high: the person's crossing sentence plays when the first approach of a
    // person far ahead in the walking line, also high, is chosen. Before the raise that warning
    // waited; with it, the more direct threat cuts in (see `SpeechPriority`). The other way round
    // the crossing person waits.
    for crossing in [false, true] {
        let person = tracked("person", (60, 700, 140, 900), id: 4, approaching: true, crossing: crossing)
        let ahead = tracked("person", (520, 350, 560, 400), id: 12, approaching: true)
        let tracker = GuidanceEventTracker { _ in 0 }
        let personEvents = spoken(tracker, [person], at: 100.0)
        let aheadEvents = spoken(tracker, [person, ahead], at: 101.6)
        expect(types(personEvents) == [.approaching] && types(aheadEvents) == [.approaching], "crossing (E): both approaches are chosen (crossing \(crossing)), got \(types(personEvents)) \(types(aheadEvents))")
        guard let personEvent = personEvents.first, let aheadEvent = aheadEvents.first else { continue }
        expect(
            personEvent.detection.riskLevel == .high && aheadEvent.detection.riskLevel == .high
                && aheadEvent.detection.trackID == 12 && aheadEvent.isInLineApproach && !aheadEvent.isApproachFollowUp,
            "crossing (E): the events (crossing \(crossing)), got \(personEvent.detection.riskLevel) \(aheadEvent.detection.riskLevel)"
        )
        var queue = GuidanceSpeechQueue<String>(lifetime: 2.0)
        let decision = queue.offer("ahead", priority: SpeechPriority(events: [aheadEvent]), now: 101.6, playing: SpeechPriority(events: [personEvent]))
        expect(decision.speakNow == crossing, "crossing (E): an approach in the walking line as urgent cuts in on a crossing sentence only (crossing \(crossing))")
        var reverse = GuidanceSpeechQueue<String>(lifetime: 2.0)
        let waits = reverse.offer("person", priority: SpeechPriority(events: [personEvent]), now: 101.6, playing: SpeechPriority(events: [aheadEvent]))
        expect(!waits.speakNow && reverse.waiting?.item == "person", "crossing (E): the crossing person waits for it (crossing \(crossing))")
    }

    // Chosen at high risk, the flag off for 2.4 s, back at critical inside the 8 s situation
    // cooldown: only a crossing mover is warned again.
    for crossing in [false, true] {
        let tracker = GuidanceEventTracker { _ in 0 }
        let first = spoken(tracker, [tracked("person", (60, 880, 160, 1100), id: 4, approaching: true, crossing: crossing)], at: 100.0)
        expect(types(first) == [.approaching], "crossing: first approach, got \(types(first))")
        for step in 0..<13 {
            _ = spoken(tracker, [tracked("person", (60, 880, 160, 1100), id: 4)], at: 100.2 + 0.2 * Double(step))
        }
        let again = spoken(tracker, [tracked("person", (40, 700, 260, 1500), id: 4, approaching: true, crossing: crossing)], at: 103.0)
        expect(types(again) == (crossing ? [.approaching] : []), "crossing: escalation (crossing \(crossing)), got \(types(again))")
    }

    // Flagged once, the mover counts as crossing for the rest of its approach.
    let sticky = GuidanceEventTracker { _ in 0 }
    _ = spoken(sticky, [tracked("car", (800, 900, 1000, 1080), id: 1, approaching: true)], at: 100.0)
    let flaggedFrame = spoken(sticky, [tracked("car", (800, 900, 1000, 1080), id: 1, approaching: true), tracked("car", (820, 950, 1040, 1150), id: 2, approaching: true, crossing: true)], at: 100.2)
    expect(flaggedFrame.isEmpty, "crossing: inside the global gap nothing is said")
    var later: [GuidanceEvent] = []
    for step in 1...14 {
        later += spoken(sticky, [tracked("car", (800, 900, 1000, 1080), id: 1, approaching: true), tracked("car", (820, 950, 1040, 1150), id: 2, approaching: true)], at: 100.2 + 0.2 * Double(step))
    }
    expect(
        later.count == 1 && later.first?.detection.trackID == 2 && later.first?.isCrossingApproach == true,
        "crossing: the flag lasts for the whole approach, got \(later.map { "\($0.type) \($0.detection.trackID ?? -1)" })"
    )
}
