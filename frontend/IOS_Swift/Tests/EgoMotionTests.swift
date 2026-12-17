import CoreGraphics
import Foundation

// The user's own walking taken out of the approach test (review item G5). Ports
// backend/tests/test_ego_motion.py, plus the analyzer wiring.

private let width = 1080.0
private let height = 1920.0
private let focal = 1371.0  // 43 degrees across the upright frame's width
private let cameraHeight = 1.25
private let walking = EgoMotion(speed: 1.1, focalLength: focal, pitch: 0)

/// Box of an object standing on the ground, seen by a level camera 1.25 m high: its edges `left`
/// and `right` meters from the walking line, its near face `distance` meters ahead. A car parked
/// along the path shows its far end (`innerDistance`) on its inner side.
private func groundBox(_ left: Double, _ right: Double, _ distance: Double, _ objectHeight: Double, innerDistance: Double? = nil) -> BoundingBox {
    let leftDepth = (innerDistance != nil && left > 0) ? innerDistance! : distance
    let rightDepth = (innerDistance != nil && right < 0) ? innerDistance! : distance
    return BoundingBox(
        x1: width / 2 + focal * left / leftDepth,
        y1: height / 2 + focal * (cameraHeight - objectHeight) / distance,
        x2: width / 2 + focal * right / rightDepth,
        y2: height / 2 + focal * cameraHeight / distance
    )
}

private func flags(_ boxes: [BoundingBox], _ label: String, ego: EgoMotion? = nil, distances: [Double?] = []) -> [Bool] {
    let tracker = ApproachTracker(minGrowthRatio: 1.28)
    return boxes.enumerated().map { index, box in
        tracker.update([(label: label, bbox: box)], frameWidth: width, frameHeight: height, now: 1.0 + 0.2 * Double(index), ego: ego, distances: distances)[0].growthRatio != nil
    }
}

/// A car parked 2.2-4.0 m right of the walking line, its near end `start` m ahead, closing at
/// `closing` m/s (the user's walking plus its own speed).
private func parkedCar(_ start: Double, closing: Double) -> [BoundingBox] {
    (0..<6).map { frame in
        let distance = start - closing * 0.2 * Double(frame)
        return groundBox(2.2, 4.0, distance, 1.5, innerDistance: distance + 4.5)
    }
}

func runEgoMotionTests() {
    let parked = parkedCar(6.0, closing: 1.1)
    expect(flags(parked, "car").contains(true), "ego: without motion data the walking alone flags a parked car")
    expect(!flags(parked, "car", ego: walking).contains(true), "ego: a car parked beside the path is not approaching while the user walks past")

    let coming = parkedCar(8.0, closing: 1.1 + 1.5)
    expect(flags(coming, "car", ego: walking) == flags(coming, "car") && flags(coming, "car", ego: walking).last == true, "ego: a car that comes at the user is still approaching")

    let standing = (0..<6).map { groundBox(-0.25, 0.25, 7.0 - 1.1 * 0.2 * Double($0), 1.7) }
    expect(flags(standing, "person", ego: walking).last == true, "ego: a person standing in the walking line is still flagged")

    let inside = (0..<6).map { groundBox(0.45, 0.95, 7.0 - 1.1 * 0.2 * Double($0), 1.7) }
    let outside = (0..<6).map { groundBox(0.55, 1.05, 7.0 - 1.1 * 0.2 * Double($0), 1.7) }
    expect(flags(inside, "person", ego: walking).last == true, "ego: a person reaching into the walking corridor is flagged")
    expect(flags(outside, "person").last == true && !flags(outside, "person", ego: walking).contains(true), "ego: beside the walking corridor a standing person is not flagged")

    for speed in [0.0, 0.29] {
        let ego = EgoMotion(speed: speed, focalLength: focal, pitch: 0)
        expect(flags(parked, "car", ego: ego) == flags(parked, "car"), "ego: standing (\(speed) m/s) the growth test alone decides")
    }

    let cut = parked.map { BoundingBox(x1: $0.x1, y1: $0.y1, x2: $0.x2, y2: height) }
    expect(flags(cut, "car", ego: walking) == flags(cut, "car"), "ego: without a distance the growth test alone decides")
    expect(flags(parked, "car", ego: walking, distances: [20.0]).contains(true), "ego: a LiDAR distance replaces the ground plane")

    expect(EgoMotion.pitch(gravity: (x: 0, y: -1, z: 0)) == 0, "ego: level camera has no pitch")
    let tilted = EgoMotion.pitch(gravity: (x: 0, y: -cos(10 * Double.pi / 180), z: -sin(10 * Double.pi / 180)))
    expect(tilted.map { abs($0 * 180 / Double.pi - 10) < 1e-6 } == true, "ego: pitch from gravity, got \(String(describing: tilted))")
    expect(EgoMotion.pitch(gravity: (x: 0, y: 0, z: 0.05)) == nil, "ego: no pitch without gravity")

    runWalkingSpeedEstimatorTests()
    runAnalyzerEgoTests()
    runWalkingDirectionTests()
    runCameraYawTrackerTests()
    runSidePersonWordingTests()
    runWalkingDirectionRobustnessTests()
    runCrossingMoverTests()
}

/// Box of a ground object `lateral` m beside the walking line, its center `distance` m ahead,
/// seen by a level camera turned `yaw` radians to the right of the walking direction.
private func turnedBox(_ lateral: Double, _ distance: Double, _ width: Double, _ length: Double, _ objectHeight: Double, yaw: Double) -> BoundingBox {
    var xs: [Double] = []
    var ys: [Double] = []
    for dx in [-width / 2, width / 2] {
        for dz in [-length / 2, length / 2] {
            let x = lateral + dx
            let z = distance + dz
            let cameraX = x * cos(yaw) - z * sin(yaw)
            let cameraZ = x * sin(yaw) + z * cos(yaw)
            for y in [0.0, objectHeight] {
                xs.append(width_ / 2 + focal * cameraX / cameraZ)
                ys.append(height / 2 + focal * (cameraHeight - y) / cameraZ)
            }
        }
    }
    return BoundingBox(x1: xs.min()!, y1: ys.min()!, x2: xs.max()!, y2: ys.max()!)
}

private let width_ = width

private struct GroundObject {
    let label: String
    let lateral: Double
    let distance: Double
    let width: Double
    let length: Double
    let height: Double
}

/// The user walks 1.1 m/s with the phone turned; per frame the distance walked, the objects in
/// view and the tracker's results.
private func walkTurned(_ objects: [GroundObject], yawDegrees: Double, withYaw: Bool, nearest: Double = 1.0) -> [(walked: Double, visible: [GroundObject], results: [TrackedBox])] {
    let tracker = ApproachTracker(minGrowthRatio: 1.28)
    let yaw = yawDegrees * Double.pi / 180
    return (0..<80).map { frame in
        let walked = 1.1 * 0.2 * Double(frame)
        let visible = objects.filter { $0.distance - walked > nearest }
        let boxes = visible.map { (label: $0.label, bbox: turnedBox($0.lateral, $0.distance - walked, $0.width, $0.length, $0.height, yaw: yaw)) }
        let ego = EgoMotion(speed: 1.1, focalLength: focal, pitch: 0, cameraYaw: withYaw ? yaw : nil)
        return (walked, visible, tracker.update(boxes, frameWidth: width, frameHeight: height, now: 1.0 + 0.2 * Double(frame), ego: ego))
    }
}

private func firstFlagDistance(_ object: GroundObject, yawDegrees: Double, withYaw: Bool) -> Double? {
    for step in walkTurned([object], yawDegrees: yawDegrees, withYaw: withYaw) where step.results.first?.growthRatio != nil {
        return object.distance - step.walked - object.length / 2
    }
    return nil
}

private func runWalkingDirectionTests() {
    let person = GroundObject(label: "person", lateral: 0, distance: 16, width: 0.5, length: 0.3, height: 1.7)
    let pole = GroundObject(label: "pole", lateral: 0, distance: 16, width: 0.25, length: 0.25, height: 2.8)
    for yaw in [10.0, 15.0, -10.0] {
        let without = firstFlagDistance(person, yawDegrees: yaw, withYaw: false)
        let found = firstFlagDistance(person, yawDegrees: yaw, withYaw: true)
        expect(without.map { $0 < 4.0 } == true, "walking direction: without the camera yaw a turned phone (\(yaw)) delays the person, got \(String(describing: without))")
        expect(found.map { $0 >= 6.0 } == true, "walking direction: with the camera yaw the person ahead is flagged in time (\(yaw)), got \(String(describing: found))")
    }
    expect(firstFlagDistance(pole, yawDegrees: 15, withYaw: true).map { $0 >= 4.0 } == true, "walking direction: the pole ahead is flagged in time with the phone turned")
    for yaw in [0.0, 4.0] {
        expect(firstFlagDistance(person, yawDegrees: yaw, withYaw: true) == firstFlagDistance(person, yawDegrees: yaw, withYaw: false),
               "walking direction: held straight (\(yaw)) it changes nothing")
    }
    let cars = (0..<3).map { GroundObject(label: "car", lateral: 3.1, distance: 8.0 + 6 * Double($0), width: 1.8, length: 4.5, height: 1.5) }
    func flags(_ withYaw: Bool) -> Int {
        walkTurned(cars, yawDegrees: 10, withYaw: withYaw, nearest: 3.0).reduce(0) { $0 + $1.results.filter { $0.growthRatio != nil }.count }
    }
    expect(Double(flags(true)) < Double(flags(false)) / 2, "walking direction: parked cars stay out of the walking line with the phone turned toward them, \(flags(true)) vs \(flags(false))")
}

private func runCameraYawTrackerTests() {
    let level = (x: 0.0, y: -1.0, z: 0.0)
    let turning = CameraYawTracker()
    expect(turning.yaw(at: 0) == nil, "camera yaw: unknown before any sample")
    for sample in 0...10 {
        // Rotation about the device's +y axis (up, held upright) turns the camera left.
        turning.add(time: Double(sample) * 0.1, rotationRate: (x: 0, y: 0.5, z: 0), gravity: level)
    }
    let at = turning.yaw(at: 1.0)
    expect(at.map { abs($0 + 0.5) < 1e-9 } == true, "camera yaw: turning left is negative, got \(String(describing: at))")
    expect(turning.yaw(at: 0.55).map { abs($0 + 0.275) < 1e-9 } == true, "camera yaw: interpolated at the capture time")
    expect(turning.yaw(at: 1.1).map { abs($0 + 0.55) < 1e-9 } == true, "camera yaw: carried on briefly after the newest sample")
    expect(turning.yaw(at: 1.2) == nil, "camera yaw: not carried on for long")
    turning.add(time: 2.0, rotationRate: (x: 0, y: 0, z: 0), gravity: level)
    expect(turning.yaw(at: 1.5) == nil && turning.yaw(at: 2.0).map { abs($0 + 0.5) < 1e-9 } == true, "camera yaw: no integration across a gap in the samples")
}

private func runWalkingSpeedEstimatorTests() {
    expect(WalkingSpeedEstimator().speed(at: 1.0) == nil, "walking speed: unknown before any motion sample")

    let walker = WalkingSpeedEstimator()
    for sample in 0..<26 {
        let time = Double(sample) * 0.1
        walker.add(time: time, verticalAcceleration: 0.2 * sin(2 * Double.pi * 1.7 * time))
    }
    expect(walker.speed(at: 2.5).map { abs($0 - 0.55 * 1.7) < 0.05 } == true, "walking speed: 1.7 steps per second, got \(String(describing: walker.speed(at: 2.5)))")

    let stopping = WalkingSpeedEstimator()
    for sample in 0..<40 {
        let time = Double(sample) * 0.1
        stopping.add(time: time, verticalAcceleration: time < 2.5 ? 0.2 * sin(2 * Double.pi * 1.7 * time) : 0)
    }
    expect(stopping.speed(at: 3.9) == 0, "walking speed: standing reads zero soon after the last step")

    let noise = WalkingSpeedEstimator()
    for sample in 0..<50 {
        noise.add(time: Double(sample) * 0.1, verticalAcceleration: sample % 2 == 0 ? -0.03 : 0.03)
    }
    expect(noise.speed(at: 5.0) == 0, "walking speed: sensor noise alone is no walking")

    let bus = WalkingSpeedEstimator()
    var busTime = 0.0
    for gap in [0.4, 0.9, 0.35, 0.8, 0.4, 0.9] {
        for value in [0.2, -0.1] {
            bus.add(time: busTime, verticalAcceleration: value)
            busTime += gap / 2
        }
    }
    expect(bus.speed(at: busTime) == nil, "walking speed: an uneven rhythm is unknown, got \(String(describing: bus.speed(at: busTime)))")

    let upright = WalkingSpeedEstimator()
    for sample in 0..<26 {
        let time = Double(sample) * 0.1
        upright.add(time: time, userAcceleration: (x: 0, y: 0.2 * sin(2 * Double.pi * 1.7 * time), z: 0), gravity: (x: 0, y: -1, z: 0))
    }
    expect(upright.speed(at: 2.5).map { abs($0 - 0.55 * 1.7) < 0.05 } == true, "walking speed: vertical acceleration comes from gravity")
}

private func runAnalyzerEgoTests() {
    // The analyzer takes the walking out only with speed, focal length and gravity together.
    let frame = CGSize(width: width, height: height)
    let parked = parkedCar(6.0, closing: 1.1)
    func run(walkingSpeed: Double?, gravity: (x: Double, y: Double, z: Double)?) -> [Bool] {
        let analyzer = SceneAnalyzer()
        return parked.enumerated().map { index, box in
            let raw = RawDetection(label: "car", confidence: 0.9, bbox: box)
            let result = analyzer.analyze([raw], frameSize: frame, now: 100 + 0.2 * Double(index), gravity: gravity, walkingSpeed: walkingSpeed, focalLength: focal)
            return result.detections.first?.approaching ?? false
        }
    }
    let level = (x: 0.0, y: -1.0, z: 0.0)
    let plain = run(walkingSpeed: nil, gravity: level)
    expect(plain.contains(true), "analyzer ego: without walking speed the parked car is flagged as today")
    expect(run(walkingSpeed: 1.1, gravity: nil) == plain, "analyzer ego: without gravity nothing changes")
    expect(!run(walkingSpeed: 1.1, gravity: level).contains(true), "analyzer ego: walking past the parked car it is not approaching")
}

private func runSidePersonWordingTests() {
    for approaching in [true, false] {
        var detection = SceneDetection(
            label: "person", koreanLabel: "사람", confidence: 0.9,
            bbox: BoundingBox(x1: 100, y1: 700, x2: 240, y2: 1300), frameWidth: width,
            position: .left, areaRatio: 0.040509, verticalRatio: 0.6771
        )
        detection.approaching = approaching
        let prioritized = GuidanceRules.enrichAndPrioritize([detection])[0]
        let context = GuidanceRules.messageContext(for: prioritized, eventType: approaching ? .approaching : .newObject)
        let texts = GuidanceRules.weightedTemplates(for: context).map(\.text)
        let passing = texts.filter { $0.contains("지나가고") || $0.contains("살짝 주의") }
        if approaching {
            expect(passing.isEmpty && texts.contains { $0.contains("다가오고") }, "wording: someone coming from the side is said to be coming, got \(texts)")
        } else {
            expect(!passing.isEmpty, "wording: someone beside the path keeps the side wording")
        }
    }
}

private struct StreetObject {
    let label: String
    let lateral: Double
    let ahead: Double
    let lateralSpeed: Double
}

private let streetSizes: [String: (width: Double, length: Double, height: Double)] = [
    "person": (0.5, 0.3, 1.7), "pole": (0.25, 0.25, 2.8), "car": (1.8, 4.5, 1.5), "bicycle": (0.6, 1.7, 1.1),
]

/// The user walks along a street; the camera is turned `viewYaw(t)` from the walking direction and
/// the gyro reports `cameraYaw(t)`. Port of street_walk in backend/tests/test_ego_motion.py.
private func streetWalk(
    _ objects: [StreetObject], cameraYaw: (Double) -> Double?, viewYaw: (Double) -> Double, frames: Int = 90, speed: Double = 1.1
) -> (walk: [(walked: Double, indexes: [Int], results: [TrackedBox], heading: Double?)], tracker: ApproachTracker) {
    let tracker = ApproachTracker(minGrowthRatio: 1.28)
    var walk: [(walked: Double, indexes: [Int], results: [TrackedBox], heading: Double?)] = []
    for frame in 0..<frames {
        let t = 0.2 * Double(frame)
        let walked = speed * t
        var boxes: [(label: String, bbox: BoundingBox)] = []
        var indexes: [Int] = []
        for (index, object) in objects.enumerated() {
            let size = streetSizes[object.label]!
            guard object.ahead - walked > 1.0 else { continue }
            let box = turnedBox(object.lateral + object.lateralSpeed * t, object.ahead - walked, size.width, size.length, size.height, yaw: viewYaw(t))
            guard box.x2 - box.x1 > 10, box.x2 > 0, box.x1 < width else { continue }
            boxes.append((object.label, BoundingBox(x1: max(0, box.x1), y1: box.y1, x2: min(width, box.x2), y2: box.y2)))
            indexes.append(index)
        }
        let ego = EgoMotion(speed: speed, focalLength: focal, pitch: 0, cameraYaw: cameraYaw(t))
        let results = tracker.update(boxes, frameWidth: width, frameHeight: height, now: 1.0 + t, ego: ego)
        walk.append((walked, indexes, results, tracker.currentHeading))
    }
    return (walk, tracker)
}

private func firstFlag(_ walk: [(walked: Double, indexes: [Int], results: [TrackedBox], heading: Double?)], index: Int, ahead: Double, length: Double) -> Double? {
    for step in walk {
        if let position = step.indexes.firstIndex(of: index), step.results[position].growthRatio != nil {
            return ahead - step.walked - length / 2
        }
    }
    return nil
}

private func runWalkingDirectionRobustnessTests() {
    let crossing = streetWalk(
        [StreetObject(label: "pole", lateral: 0, ahead: 16, lateralSpeed: 0), StreetObject(label: "person", lateral: 3, ahead: 14, lateralSpeed: -0.3)],
        cameraYaw: { _ in 0 }, viewYaw: { _ in 0 }
    )
    let pole = firstFlag(crossing.walk, index: 0, ahead: 16, length: 0.25)
    expect(pole.map { $0 >= 6.0 } == true, "walking direction: someone crossing slowly does not skew the walking line, got \(String(describing: pole))")

    let bend = streetWalk([StreetObject(label: "person", lateral: 0, ahead: 12, lateralSpeed: 0)],
                          cameraYaw: { 20 * Double.pi / 180 * min(1, max(0, $0 - 4)) }, viewYaw: { _ in 0 })
    let afterBend = firstFlag(bend.walk, index: 0, ahead: 12, length: 0.3)
    expect(afterBend.map { $0 >= 6.3 } == true, "walking direction: after a bend the old direction is not used, got \(String(describing: afterBend))")

    let street = (0..<4).map { StreetObject(label: "car", lateral: 2.6, ahead: 8 + 6 * Double($0), lateralSpeed: 0) }
        + [StreetObject(label: "pole", lateral: -1.3, ahead: 10, lateralSpeed: 0), StreetObject(label: "person", lateral: 0, ahead: 26, lateralSpeed: 0)]
    let corner = streetWalk(street, cameraYaw: { 10 * Double.pi / 180 + 90 * Double.pi / 180 * min(1, max(0, $0 - 6)) },
                            viewYaw: { _ in 10 * Double.pi / 180 }, frames: 120)
    let found = corner.walk.enumerated().filter { Double($0.offset) * 0.2 > 10 }.compactMap(\.element.heading)
    expect(found.last.map { abs($0 - 90 * Double.pi / 180) <= 1.5 * Double.pi / 180 } == true,
           "walking direction: found again after a street corner, got \(String(describing: found.last))")
    let person = firstFlag(corner.walk, index: 5, ahead: 26, length: 0.3)
    expect(person.map { $0 >= 6.0 } == true, "walking direction: the person on the new street is flagged in time, got \(String(describing: person))")

    let parked = (0..<4).map { StreetObject(label: "car", lateral: 2.6, ahead: 8 + 6 * Double($0), lateralSpeed: 0) }
    let turned = { (_: Double) in 10 * Double.pi / 180 }
    let held = streetWalk(parked, cameraYaw: turned, viewYaw: turned, frames: 40)
    expect(held.walk.last?.heading != nil, "walking direction: found from parked cars")
    let ego = EgoMotion(speed: 1.1, focalLength: focal, pitch: 0, cameraYaw: 10 * Double.pi / 180)
    _ = held.tracker.update([], frameWidth: width, frameHeight: height, now: 1.0 + 8.0 + 8.5, ego: ego)
    expect(held.tracker.currentHeading == nil, "walking direction: held at most 8 s after the last estimate")
    let reset = streetWalk(parked, cameraYaw: turned, viewYaw: turned, frames: 40)
    reset.tracker.reset()
    _ = reset.tracker.update([], frameWidth: width, frameHeight: height, now: 9.2, ego: ego)
    expect(reset.tracker.currentHeading == nil, "walking direction: reset clears it")
}

/// A slow mover on a collision course from the side (review item R2). Ports CrossingMoverTest in
/// backend/tests/test_ego_motion.py.
private func runCrossingMoverTests() {
    let bicycle = [StreetObject(label: "bicycle", lateral: 2.4, ahead: 8, lateralSpeed: -0.3)]
    func times(_ walk: [(walked: Double, indexes: [Int], results: [TrackedBox], heading: Double?)]) -> (flagged: Double?, entered: Double?) {
        var flagged: Double?
        var entered: Double?
        for (frame, step) in walk.enumerated() {
            let t = 0.2 * Double(frame)
            if entered == nil, abs(2.4 - 0.3 * t) - 0.3 <= 0.5 { entered = t }
            if flagged == nil, let position = step.indexes.firstIndex(of: 0), step.results[position].crossing { flagged = t }
        }
        return (flagged, entered)
    }
    let seen = times(streetWalk(bicycle, cameraYaw: { _ in 0 }, viewYaw: { _ in 0 }, frames: 60).walk)
    expect(
        seen.flagged != nil && seen.entered != nil && seen.flagged! <= seen.entered! - 1.0,
        "crossing: a bicycle closing in from the side is flagged at least 1 s before the walking line, got \(seen)"
    )
    for step in streetWalk(bicycle, cameraYaw: { _ in nil }, viewYaw: { _ in 0 }, frames: 60).walk {
        expect(!step.results.contains(where: \.crossing), "crossing: without the camera yaw nothing is flagged as crossing")
    }
    for degrees in [0.0, 10.0] {
        let yaw = degrees * Double.pi / 180
        let parked = (0..<4).map { StreetObject(label: "car", lateral: 3.1, ahead: 8 + 6 * Double($0), lateralSpeed: 0) }
        let flagged = streetWalk(parked, cameraYaw: { _ in yaw }, viewYaw: { _ in yaw }).walk.flatMap(\.results).filter(\.crossing).count
        expect(flagged == 0, "crossing: parked cars beside the path are never flagged (phone turned \(degrees)), got \(flagged)")
    }
    // Turned 30 degrees, beyond headingMaxOffset: no walking direction, and the person's bearing
    // drifts toward the middle of the view as the user walks.
    for (lateral, degrees) in [(1.0, 30.0), (-1.0, -30.0)] {
        let yaw = degrees * Double.pi / 180
        let walk = streetWalk([StreetObject(label: "person", lateral: lateral, ahead: 9, lateralSpeed: 0)], cameraYaw: { _ in yaw }, viewYaw: { _ in yaw }, frames: 40).walk
        let results = walk.flatMap(\.results)
        expect(results.contains(where: { $0.growthRatio != nil }), "crossing: the person beside the path (\(lateral) m, phone \(degrees)) is still approached")
        let flagged = results.filter(\.crossing).count
        expect(flagged == 0, "crossing: a person standing \(lateral) m beside the path is not crossing with the phone held turned \(degrees), got \(flagged)")
    }
    // A bicycle along the path 1.0 m to the side (inner edge 0.7 m) and a person 0.8 m to the side
    // (inner edge 0.55 m), the phone held 26-30 degrees off or turning 5 degrees per second. The
    // image edge nearer the middle then shows the bicycle's far end and the person's far side.
    let nearCases: [(label: String, lateral: Double, degrees: Double?, speed: Double, rate: Double?)] = [
        ("bicycle", 1.0, 26, 0.8, nil), ("bicycle", 1.0, 26, 1.1, nil), ("bicycle", -1.0, -26, 1.1, nil), ("bicycle", 1.0, nil, 1.1, 5),
        ("person", 0.8, 30, 1.1, nil), ("person", 0.8, 26, 1.1, nil), ("person", -0.8, -30, 0.8, nil), ("person", 0.8, nil, 1.1, 5),
    ]
    for c in nearCases {
        let view: (Double) -> Double = { t in
            if let rate = c.rate { return min(40, rate * t) * Double.pi / 180 }
            return c.degrees! * Double.pi / 180
        }
        let ahead = c.rate == nil ? 9.0 : 10.0
        let walk = streetWalk([StreetObject(label: c.label, lateral: c.lateral, ahead: ahead, lateralSpeed: 0)], cameraYaw: view, viewYaw: view,
                              frames: Int((ahead - 1.0) / c.speed / 0.2), speed: c.speed).walk
        let results = walk.flatMap(\.results)
        let name = "\(c.label) \(c.lateral) m beside the path, phone \(c.degrees.map { "\($0) degrees" } ?? "turning \(c.rate!) deg/s") at \(c.speed) m/s"
        expect(results.contains(where: { $0.growthRatio != nil }), "crossing: the \(name) is still approached")
        let flagged = results.filter(\.crossing).count
        expect(flagged == 0, "crossing: the \(name) is not crossing, got \(flagged)")
    }
}
