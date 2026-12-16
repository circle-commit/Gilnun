import Foundation

/// The track one detection was matched to, and how fast its box is growing when it is
/// approaching (nil otherwise).
nonisolated struct TrackedBox: Equatable {
    let trackID: Int
    let growthRatio: Double?
    /// Approaching only because it closes in on the walking line from the side (needs the
    /// camera yaw): a slow walker, stroller or wheelchair on a collision course, or a car
    /// reversing out across the path.
    var crossing = false
}

/// The user's own motion and the camera geometry, for telling an object that comes at the user
/// from one the user walks toward. Without it the tracker flags every steadily growing box, and
/// walking at 1.2 m/s makes every standing thing within about 7 m grow that fast.
nonisolated struct EgoMotion: Equatable {
    /// Walking speed in m/s along the camera's view (0 standing), from `WalkingSpeedEstimator`.
    let speed: Double
    /// Focal length in upright frame pixels; the principal point is the frame center.
    let focalLength: Double
    /// How far the camera looks below the horizon, in radians (from gravity).
    let pitch: Double
    /// Assumed phone height above the ground: held at chest height.
    var cameraHeight: Double = 1.25
    /// The camera's heading about the vertical in radians, positive turning right, from an
    /// arbitrary zero (integrated device-motion rotation about gravity). With it the tracker
    /// finds the walking direction from how standing things spread out in the picture, instead
    /// of assuming it is the frame's middle column.
    var cameraYaw: Double? = nil

    /// Camera pitch below the horizon from CoreMotion gravity (device coordinates, x right,
    /// y up, z out of the screen in portrait; it points down). The back camera looks along -z.
    static func pitch(gravity: (x: Double, y: Double, z: Double)) -> Double? {
        let length = (gravity.x * gravity.x + gravity.y * gravity.y + gravity.z * gravity.z).squareRoot()
        guard length > 0.1 else { return nil }
        return asin(max(-1, min(1, -gravity.z / length)))
    }
}

/// Lightweight approach tracking for monocular camera detections.
///
/// Port of `vision/tracker_logic.py`. Each detection is matched to at most one track, and each
/// track to at most one detection, so every object keeps one id across frames; the live
/// guidance keys what it has told the user by that id. A track whose box keeps growing over
/// recent frames is likely getting closer.
nonisolated final class ApproachTracker {
    private struct HeadingSample {
        let time: TimeInterval
        let yaw: Double
        let box: BoundingBox
        let distance: Double?
    }

    private nonisolated final class Track {
        let id: Int
        let label: String
        var bbox: BoundingBox
        var lastSeen: TimeInterval
        var boxHistory: [BoundingBox] = []
        var timeHistory: [TimeInterval] = []
        /// Lateral offsets (m) of the box's left and right edges from the walking line, per box of
        /// `boxHistory`; nil where the user's motion or the distance was unknown.
        var offsetHistory: [(left: Double, right: Double)?] = []
        /// Per box of `boxHistory`, its distance and the camera yaw, so the offsets can be taken
        /// again from the walking line found later; nil without the camera yaw or a distance.
        var lineHistory: [(box: BoundingBox, distance: Double, yaw: Double)?] = []
        /// The last `headingWindow` seconds of sightings, for finding the walking direction.
        var headingSamples: [HeadingSample] = []
        /// The last `crossWindow` seconds of box edges, distance and camera yaw, for the sideways
        /// trend; only frames with a camera yaw and a distance.
        var crossHistory: [(time: TimeInterval, x1: Double, x2: Double, distance: Double, yaw: Double)] = []

        init(id: Int, label: String, bbox: BoundingBox, lastSeen: TimeInterval) {
            self.id = id
            self.label = label
            self.bbox = bbox
            self.lastSeen = lastSeen
        }
    }

    private let minIoU: Double
    /// A track seen within this time continues its history; one seen earlier is lost, and is
    /// picked up again (same id, fresh history) only by a box overlapping where it was.
    private let maxTrackAge: TimeInterval
    /// The live guidance remembers an object for 12 s; a lost track is kept as long, so a parked
    /// car hidden by passers-by for a few seconds keeps its id and is not announced again.
    private let forgetAfter: TimeInterval
    private let historySize: Int
    private let minGrowthRatio: Double
    /// With the user's motion known, a growing box is flagged only when the object itself
    /// comes at the user this fast (closing speed minus walking speed) ...
    private let minOwnSpeed: Double
    /// ... or when it stands across the user's walking corridor, this wide each side of the
    /// walking line, where walking on means walking into it.
    private let corridorHalfWidth: Double
    /// Far away the growth over 0.8 s is noisier, so an object must come faster to count.
    private let ownSpeedPerMeter = 0.12
    /// On flat ground at walking speed a standing box passes the growth test only within about
    /// 7 m; the margin covers distances overestimated on an uphill grade or with the phone held
    /// low, where a cut at 8 m dropped a person standing in the walking line.
    private let maxCorridorDistance = 12.0
    /// Below this walking speed (standing, or the estimator not yet sure the user walks) the box
    /// growth is the object's own, and the growth test alone decides, as without motion data.
    private let minEgoSpeed = 0.3
    /// The walking direction (in `cameraYaw` terms) is fitted to the sightings of this long.
    private let headingWindow = 4.0
    /// A track gives a heading estimate when its box grew this much over at least this time.
    private let headingMinGrowth = 1.15
    private let headingMinSpan = 1.0
    /// The fitted heading is used when at least this many estimates agree in the window ...
    private let headingMinEstimates = 3
    /// ... it is kept this long after the last estimate, while the gyro follows the phone ...
    private let headingHold = 8.0
    /// ... unless the camera turned this much since (a turn of the body or a pan).
    private let headingMaxTurn = 12 * Double.pi / 180
    /// ... and only within this angle of the camera's view.
    private let headingMaxOffset = 25 * Double.pi / 180
    /// An estimate whose sightings span this much camera turn is not used (a turn inside the
    /// fit), one fitted at a camera yaw this far from now is dropped (a turn since), and the
    /// heading is dropped when a track's estimates disagree with it by this much (a mover set them).
    private let headingMaxFitTurn = 10 * Double.pi / 180
    private let headingMaxDrift = 8 * Double.pi / 180
    private let headingMaxDisagreement = 8 * Double.pi / 180
    /// Sideways trend (needs the camera yaw): a track that passed the growth test but neither
    /// comes at the user fast enough nor stands in the corridor is still flagged when, over the
    /// last `crossWindow` seconds (at least `minCrossSpan`, `minCrossSamples` frames), its inner
    /// edge moved at least `minCrossDrift` toward the walking line along a straight line (the
    /// drift at least `crossResidualFactor` times the scatter around it, which rejects sway the
    /// yaw did not take out), it is within `maxCrossOffset` of the line, the user reaches it
    /// within `maxCrossTime`, and at that rate its box overlaps the corridor by then. The
    /// bearings are taken against the walking direction when it is known, else against the
    /// window's mean camera yaw (the sway averages out).
    private static let crossWindow = 2.0
    private static let minCrossSpan = 1.5
    private static let minCrossSamples = 6
    private static let minCrossDrift = 0.5
    private static let crossResidualFactor = 6.0
    private static let maxCrossOffset = 2.0
    private static let maxCrossTime = 8.0
    /// The fitted distance never goes below this (the line through noisy distances).
    private static let minCrossDistance = 0.5
    /// The last `comesAtUser` said yes by the sideways trend.
    private var crossingDecided = false
    private var headingEstimates: [(time: TimeInterval, heading: Double, weight: Double, trackID: Int, fitYaw: Double)] = []
    private var heading: (value: Double, time: TimeInterval, yaw: Double)?
    private var tracks: [Track] = []
    /// The walking direction used in the last update (camera-yaw terms), nil when the walking
    /// line was the frame's middle column.
    private(set) var currentHeading: Double?
    private var nextTrackID = 1

    init(
        minIoU: Double = 0.25,
        maxTrackAge: TimeInterval = 1.0,
        forgetAfter: TimeInterval = 12.0,
        historySize: Int = 5,
        minGrowthRatio: Double = 1.35,
        minOwnSpeed: Double = 0.7,
        corridorHalfWidth: Double = 0.5
    ) {
        self.minOwnSpeed = minOwnSpeed
        self.corridorHalfWidth = corridorHalfWidth
        self.minIoU = minIoU
        self.maxTrackAge = maxTrackAge
        self.forgetAfter = max(forgetAfter, maxTrackAge)
        self.historySize = historySize
        self.minGrowthRatio = minGrowthRatio
    }

    /// One result per detection, in the same order.
    func update(
        _ detections: [(label: String, bbox: BoundingBox)],
        frameWidth: Double,
        frameHeight: Double,
        now: TimeInterval,
        ego: EgoMotion? = nil,
        distances: [Double?] = []
    ) -> [TrackedBox] {
        tracks.removeAll { now - $0.lastSeen > forgetAfter }
        // Without a focal length the walking cannot be taken out: plain growth test.
        let ego = ego.flatMap { $0.focalLength > 0 ? $0 : nil }

        let active = tracks.filter { now - $0.lastSeen <= maxTrackAge }
        let lost = tracks.filter { now - $0.lastSeen > maxTrackAge }
        var assigned: [Int: Track] = [:]

        // Tracks seen just now: overlap with where each was, or where it would be by now if it
        // kept moving the same way (a walker passing in front of another keeps their own ids).
        var pairs: [(score: Double, detection: Int, track: Track)] = []
        for (index, detection) in detections.enumerated() {
            for track in active where track.label == detection.label {
                var score = track.bbox.intersectionOverUnion(with: detection.bbox)
                if let predicted = Self.predictedBox(of: track, at: now) {
                    score = max(score, predicted.intersectionOverUnion(with: detection.bbox))
                }
                if score >= minIoU {
                    pairs.append((score, index, track))
                }
            }
        }
        for (index, track) in Self.greedyOneToOne(pairs) {
            assigned[index] = track
        }

        // Back after a gap, in the same place: the same object, with a fresh history.
        pairs = []
        for (index, detection) in detections.enumerated() where assigned[index] == nil {
            for track in lost where track.label == detection.label {
                let score = track.bbox.intersectionOverUnion(with: detection.bbox)
                if score >= minIoU {
                    pairs.append((score, index, track))
                }
            }
        }
        for (index, track) in Self.greedyOneToOne(pairs) {
            track.boxHistory.removeAll()
            track.timeHistory.removeAll()
            track.offsetHistory.removeAll()
            track.lineHistory.removeAll()
            track.headingSamples.removeAll()
            track.crossHistory.removeAll()
            assigned[index] = track
        }

        let matchedTracks: [Track] = detections.enumerated().map { index, detection in
            let track: Track
            if let matched = assigned[index] {
                track = matched
            } else {
                track = Track(id: nextTrackID, label: detection.label, bbox: detection.bbox, lastSeen: now)
                nextTrackID += 1
                tracks.append(track)
            }
            return track
        }
        let currentHeading = updateHeading(matchedTracks, detections: detections, frameWidth: frameWidth, frameHeight: frameHeight,
                                        now: now, ego: ego, distances: distances)

        self.currentHeading = currentHeading
        return detections.enumerated().map { index, detection in
            let track = matchedTracks[index]
            track.bbox = detection.bbox
            track.lastSeen = now
            track.boxHistory.append(detection.bbox)
            track.timeHistory.append(now)
            let distance = index < distances.count ? distances[index] : nil
            track.lineHistory.append(ego.flatMap { e in
                e.cameraYaw.flatMap { yaw in
                    (distance ?? Self.groundDistance(of: detection.bbox, frameHeight: frameHeight, ego: e)).map { (detection.bbox, $0, yaw) }
                }
            })
            track.offsetHistory.append(ego.flatMap {
                Self.lateralOffsets(of: detection.bbox, label: detection.label, frameWidth: frameWidth, frameHeight: frameHeight, ego: $0, lidarDistance: distance)
            })
            if let ego, let yaw = ego.cameraYaw {
                if let crossDistance = distance ?? Self.groundDistance(of: detection.bbox, frameHeight: frameHeight, ego: ego) {
                    track.crossHistory.append((now, detection.bbox.x1, detection.bbox.x2, crossDistance, yaw))
                }
            } else {
                track.crossHistory.removeAll()
            }
            track.crossHistory.removeAll { now - $0.time > Self.crossWindow + 1e-6 }
            if track.boxHistory.count > historySize {
                track.boxHistory.removeFirst(track.boxHistory.count - historySize)
                track.timeHistory.removeFirst(track.timeHistory.count - historySize)
                track.offsetHistory.removeFirst(track.offsetHistory.count - historySize)
                track.lineHistory.removeFirst(track.lineHistory.count - historySize)
            }
            var growthRatio = approachGrowthRatio(of: track, frameWidth: frameWidth, frameHeight: frameHeight)
            var crossing = false
            if growthRatio != nil, let ego, ego.speed >= minEgoSpeed {
                if !comesAtUser(track, frameWidth: frameWidth, frameHeight: frameHeight, ego: ego,
                                lidarDistance: index < distances.count ? distances[index] : nil, heading: currentHeading) {
                    growthRatio = nil
                } else {
                    crossing = crossingDecided
                }
            }
            return TrackedBox(trackID: track.id, growthRatio: growthRatio, crossing: crossing)
        }
    }

    func reset() {
        tracks.removeAll()
        nextTrackID = 1
        headingEstimates.removeAll()
        heading = nil
        currentHeading = nil
    }

    /// The walking direction for this frame in camera-yaw terms, nil to use the frame's middle
    /// column (no camera yaw, too few standing things seen yet, or the camera turned since):
    /// the focus of expansion of standing things.
    ///
    /// Walking straight, a standing point's bearing from the walking direction `h` keeps
    /// `tan(bearing - h) * distance` constant while its box grows as 1 / distance, so with `k`
    /// the growth of the box height since a sighting 1-2 s ago, `tan(b1 - h) = k tan(b0 - h)`.
    /// Bearings are taken in the gyro's frame (image angle plus camera yaw), which removes the
    /// phone's sway and turns. Each track gives one estimate per frame, from the box edge away
    /// from the walking line (a parked vehicle's near end, at the depth its box height shows);
    /// tracks that come at the user on their own are left out. The weighted median of the last
    /// 4 s of estimates is the heading. Each estimate is the intercept of a Deming fit of
    /// u = tan(bearing - reference) on s (proportional to 1 / depth along the reference) over
    /// the track's sightings of the last 4 s.
    private func updateHeading(
        _ matched: [Track], detections: [(label: String, bbox: BoundingBox)], frameWidth: Double, frameHeight: Double,
        now: TimeInterval, ego: EgoMotion?, distances: [Double?]
    ) -> Double? {
        guard let ego, let yaw = ego.cameraYaw else { return nil }
        let f = ego.focalLength
        let centerX = frameWidth / 2
        // The heading found so far, while it still holds; after a corner the fit starts afresh.
        let reference = headingUsable(now: now, yaw: yaw) ? heading!.value : yaw
        for (index, track) in matched.enumerated() {
            let box = detections[index].bbox
            track.headingSamples.removeAll { now - $0.time > headingWindow + 1e-6 }
            let sampleDistance = (index < distances.count ? distances[index] : nil) ?? Self.groundDistance(of: box, frameHeight: frameHeight, ego: ego)
            track.headingSamples.append(HeadingSample(time: now, yaw: yaw, box: box, distance: sampleDistance))
            guard ego.speed >= minEgoSpeed,
                  let old = track.headingSamples.first, now - old.time >= headingMinSpan - 1e-6 else { continue }
            let cut: (BoundingBox) -> Bool = { $0.y1 <= 0.01 * frameHeight || $0.y2 >= 0.99 * frameHeight }
            guard !cut(old.box), !cut(box), old.box.y2 > old.box.y1 else { continue }
            let distance = index < distances.count ? distances[index] : nil
            guard let z = distance ?? Self.groundDistance(of: box, frameHeight: frameHeight, ego: ego) else { continue }
            // The outer edge, judged by the box centre's bearing against the current heading.
            let centre = yaw + atan(((box.x1 + box.x2) / 2 - centerX) / f)
            let useRight = centre >= reference
            // Per sighting: u = tan(bearing - reference) of the edge, and s, proportional to
            // 1 / depth along the reference (box height times cos of the image angle, over cos
            // of the bearing from the reference). A standing point gives u = uFoE + c * s.
            var n = 0.0, sumS = 0.0, sumU = 0.0, sumSS = 0.0, sumSU = 0.0, sumUU = 0.0, sumWidth = 0.0
            var firstS: Double?
            var lastS = 0.0
            var usable = true
            for sample in track.headingSamples {
                let b = sample.box
                let edge = useRight ? b.x2 : b.x1
                guard !cut(b), b.y2 > b.y1, edge > 0.01 * frameWidth, edge < 0.99 * frameWidth else { usable = false; break }
                let angle = atan((edge - centerX) / f)
                let bearing = sample.yaw + angle - reference
                // The box height comes from the object's nearest corner. With the camera turned
                // toward the object's side, that is the inner one, nearer than the outer edge by
                // the object's width times sin(turn); scale the height to the outer edge's depth.
                let turn = sample.yaw - reference
                let nearer = max(0, (useRight ? 1.0 : -1.0) * (Self.widthAcross[track.label] ?? 0) * sin(turn))
                let depthScale = sample.distance.map { $0 / ($0 + nearer) } ?? 1
                let size = (b.y2 - b.y1) * depthScale * cos(angle) / cos(bearing)
                let scale = size / (firstS ?? size)
                if firstS == nil { firstS = size }
                let u = tan(bearing)
                n += 1; sumS += scale; sumU += u; sumSS += scale * scale; sumSU += scale * u; sumUU += u * u
                sumWidth += b.x2 - b.x1
                lastS = scale
            }
            guard usable, n >= 4 else { continue }
            let growth = lastS
            guard growth >= headingMinGrowth else { continue }
            let closingSpeed = z * (growth - 1) / (now - old.time)
            guard closingSpeed - ego.speed < max(minOwnSpeed, ownSpeedPerMeter * z) else { continue }
            // Deming regression: the box height (s) is noisier than the edge's bearing (u), and an
            // ordinary fit of u on s would pull the focus of expansion toward the object. The noise
            // ratio: an edge jitters by about 2.5 % of the box width, the height by about 2 %.
            let sxx = sumSS / n - (sumS / n) * (sumS / n)
            let syy = sumUU / n - (sumU / n) * (sumU / n)
            let sxy = sumSU / n - (sumS / n) * (sumU / n)
            guard sxx > 0 else { continue }
            let widthRatio = 1.25 * (sumWidth / n) / f
            let lambda = widthRatio * widthRatio
            var slope = 0.0
            if abs(sxy) > 1e-12 {
                let d = syy - lambda * sxx
                slope = (d + (d * d + 4 * lambda * sxy * sxy).squareRoot()) / (2 * sxy)
            }
            let estimate = reference + atan((sumU - slope * sumS) / n)
            // The camera turned during the fit (a bend in the walk, a pan): no estimate.
            let sampleYaws = track.headingSamples.map(\.yaw)
            guard let lowest = sampleYaws.min(), let highest = sampleYaws.max(), highest - lowest <= headingMaxFitTurn else { continue }
            var yawTotal = 0.0
            for sampleYaw in sampleYaws {
                yawTotal += sampleYaw
            }
            headingEstimates.append((now, estimate, growth - 1, track.id, yawTotal / Double(sampleYaws.count)))
        }
        headingEstimates.removeAll { now - $0.time > headingWindow + 1e-6 }
        // Estimates fitted before the camera turned more than `headingMaxDrift` no longer say
        // where the user walks now.
        let before = headingEstimates.count
        headingEstimates.removeAll { abs(yaw - $0.fitYaw) > headingMaxDrift }
        if headingEstimates.count < before && headingEstimates.count < headingMinEstimates {
            heading = nil
        }
        if headingEstimates.count >= headingMinEstimates {
            let ordered = headingEstimates.sorted { lhs, rhs in
                if lhs.heading != rhs.heading { return lhs.heading < rhs.heading }
                if lhs.time != rhs.time { return lhs.time < rhs.time }
                return lhs.trackID < rhs.trackID
            }
            let total = ordered.reduce(0) { $0 + $1.weight }
            var sum = 0.0
            for entry in ordered {
                sum += entry.weight
                if sum >= total / 2 {
                    // The turn check measures from the camera yaw of the evidence, not from now.
                    heading = (entry.heading, now, entry.fitYaw)
                    break
                }
            }
            // Every standing thing should point at the same walking direction; one that does not
            // (someone crossing slowly, seen as standing) makes the fit untrustworthy.
            if let chosen = heading?.value {
                var perTrack: [Int: [Double]] = [:]
                for entry in headingEstimates {
                    perTrack[entry.trackID, default: []].append(entry.heading)
                }
                for estimates in perTrack.values {
                    let ordered = estimates.sorted()
                    if abs(ordered[ordered.count / 2] - chosen) > headingMaxDisagreement {
                        heading = nil
                        break
                    }
                }
            }
        }
        guard headingUsable(now: now, yaw: yaw), let heading else { return nil }
        return heading.value
    }

    /// The heading found so far is fresh, the camera has not turned much since its evidence, and
    /// it lies within reach of the camera's view.
    private func headingUsable(now: TimeInterval, yaw: Double) -> Bool {
        guard let heading else { return false }
        return now - heading.time <= headingHold + 1e-6 && abs(yaw - heading.yaw) <= headingMaxTurn
            && abs(heading.value - yaw) <= headingMaxOffset
    }

    /// Best score first; ties go to the earlier detection, then the older track. Each detection
    /// and each track is used once.
    private static func greedyOneToOne(_ pairs: [(score: Double, detection: Int, track: Track)]) -> [(Int, Track)] {
        let ordered = pairs.sorted { lhs, rhs in
            if lhs.score != rhs.score { return lhs.score > rhs.score }
            if lhs.detection != rhs.detection { return lhs.detection < rhs.detection }
            return lhs.track.id < rhs.track.id
        }
        var usedDetections = Set<Int>()
        var usedTracks = Set<Int>()
        var chosen: [(Int, Track)] = []
        for pair in ordered where !usedDetections.contains(pair.detection) && !usedTracks.contains(pair.track.id) {
            usedDetections.insert(pair.detection)
            usedTracks.insert(pair.track.id)
            chosen.append((pair.detection, pair.track))
        }
        return chosen
    }

    /// The last box moved on at the speed of the last two sightings.
    private static func predictedBox(of track: Track, at now: TimeInterval) -> BoundingBox? {
        let count = track.boxHistory.count
        guard count >= 2 else { return nil }
        let previousTime = track.timeHistory[count - 2]
        let lastTime = track.timeHistory[count - 1]
        guard lastTime - previousTime > 0 else { return nil }
        let previous = track.boxHistory[count - 2]
        let last = track.boxHistory[count - 1]
        let shiftX = ((last.x1 + last.x2) / 2 - (previous.x1 + previous.x2) / 2) * (now - lastTime) / (lastTime - previousTime)
        let shiftY = ((last.y1 + last.y2) / 2 - (previous.y1 + previous.y2) / 2) * (now - lastTime) / (lastTime - previousTime)
        let box = track.bbox
        return BoundingBox(x1: box.x1 + shiftX, y1: box.y1 + shiftY, x2: box.x2 + shiftX, y2: box.y2 + shiftY)
    }

    private func approachGrowthRatio(of track: Track, frameWidth: Double, frameHeight: Double) -> Double? {
        guard track.boxHistory.count >= 3 else { return nil }

        // Every measure must show steady growth; the alert reports the smallest.
        var growthRatio: Double?
        for sizes in Self.approachSizeSeries(track.boxHistory, frameWidth: frameWidth, frameHeight: frameHeight) {
            let ratio = sizes[sizes.count - 1] / max(sizes[0], 1.0)
            let isMonotonicEnough = sizes[sizes.count - 1] > sizes[sizes.count - 2]
                && sizes[sizes.count - 2] > sizes[sizes.count - 3]
            guard ratio >= minGrowthRatio, isMonotonicEnough else { return nil }
            growthRatio = min(growthRatio ?? ratio, ratio)
        }
        guard let growthRatio else { return nil }

        // Python's round(x, 2): the decimal nearest to the exact binary value.
        return Double(String(format: "%.2f", growthRatio)) ?? growthRatio
    }

    /// For a track that passed the growth test: whether it comes at the user on its own, stands
    /// in the walking corridor, or closes in on it from the side (then `crossingDecided` is
    /// set), once the user's own walking is taken out.
    ///
    /// Distance ahead `z` of the box bottom: LiDAR when there is a reading, else where the box
    /// bottom meets the ground (pitch from gravity, assumed phone height). Closing speed from the
    /// growth of the box's height (its width when the top or bottom is cut off) over the history:
    /// the box size goes as 1/z, so `v = z * (last / first - 1) / span`. The object's own speed
    /// toward the user is `v - ego.speed`. Without a distance (box bottom cut off, no LiDAR) the
    /// growth test alone decides, as without motion data.
    private func comesAtUser(
        _ track: Track, frameWidth: Double, frameHeight: Double, ego: EgoMotion, lidarDistance: Double?, heading: Double? = nil
    ) -> Bool {
        crossingDecided = false
        let boxes = track.boxHistory
        let first = boxes[0]
        let last = boxes[boxes.count - 1]
        guard let z = lidarDistance ?? Self.groundDistance(of: last, frameHeight: frameHeight, ego: ego) else { return true }

        // The box size goes as 1/z: its smallest growth among the measures the frame does not cut.
        let checked = [first] + boxes.suffix(3)
        let cutTopOrBottom = checked.contains { $0.y1 <= 0.01 * frameHeight || $0.y2 >= 0.99 * frameHeight }
        let cutSide = checked.contains { $0.x1 <= 0.01 * frameWidth || $0.x2 >= 0.99 * frameWidth }
        var ratios: [Double] = []
        if !cutTopOrBottom, first.y2 > first.y1 {
            ratios.append((last.y2 - last.y1) / (first.y2 - first.y1))
        }
        if !cutSide, first.x2 > first.x1 {
            ratios.append((last.x2 - last.x1) / (first.x2 - first.x1))
        }
        if ratios.isEmpty, first.area > 0 {
            ratios.append((last.area / first.area).squareRoot())
        }
        let span = track.timeHistory[track.timeHistory.count - 1] - track.timeHistory[0]
        guard span > 0, let ratio = ratios.min() else { return true }
        let closingSpeed = z * (ratio - 1) / span
        if closingSpeed - ego.speed >= max(minOwnSpeed, ownSpeedPerMeter * z) {
            return true
        }

        // Across the walking corridor, close enough that walking on reaches it within a few
        // seconds. The offsets are averaged over the history: the phone sways from side to side
        // with every step, and that moves the whole picture.
        guard z <= maxCorridorDistance else { return false }
        // With the walking direction known, every box's offsets are taken from it, also those
        // stored while it was not known yet.
        let offsets: [(left: Double, right: Double)]
        // A few degrees off is within what the corridor covers anyway; the fitted direction is
        // noisier than that, so it is used only for a clearly turned phone.
        var useHeading: Double?
        if let heading, let yaw = ego.cameraYaw, abs(heading - yaw) >= Self.minHeadingOffset {
            useHeading = heading
        }
        if let heading = useHeading {
            offsets = track.lineHistory.compactMap { entry in
                entry.flatMap {
                    Self.lateralOffsets(of: $0.box, label: track.label, frameWidth: frameWidth, frameHeight: frameHeight, ego: ego,
                                        lidarDistance: $0.distance, walkingLine: frameWidth / 2 + ego.focalLength * tan(heading - $0.yaw))
                }
            }
        } else {
            offsets = track.offsetHistory.compactMap { $0 }
        }
        guard !offsets.isEmpty else { return false }
        let left = offsets.reduce(0) { $0 + $1.left } / Double(offsets.count)
        let right = offsets.reduce(0) { $0 + $1.right } / Double(offsets.count)
        if left <= corridorHalfWidth && right >= -corridorHalfWidth {
            return true
        }
        crossingDecided = crossesCorridor(track, frameWidth: frameWidth, ego: ego,
                                          timeToReach: z / max(closingSpeed, ego.speed), heading: heading)
        return crossingDecided
    }

    /// Whether the track's inner edge, its bearings taken from the gyro's frame (which removes
    /// the phone's sway), closes in on the walking line steadily enough to overlap the corridor
    /// when the user reaches it (`timeToReach` seconds from now). `heading` is the walking
    /// direction in camera-yaw terms when known.
    private func crossesCorridor(_ track: Track, frameWidth: Double, ego: EgoMotion, timeToReach: Double, heading: Double?) -> Bool {
        let samples = track.crossHistory
        guard samples.count >= Self.minCrossSamples, timeToReach <= Self.maxCrossTime else { return false }
        let lastTime = samples[samples.count - 1].time
        let span = lastTime - samples[0].time
        guard span >= Self.minCrossSpan else { return false }

        var yawTotal = 0.0
        for sample in samples {
            yawTotal += sample.yaw
        }
        let reference = heading ?? yawTotal / Double(samples.count)
        let centerX = frameWidth / 2
        let along = Self.lengthAlongPath[track.label] ?? 0
        let times = samples.map { $0.time - lastTime }
        // The ground-plane distance jumps by 10-15 % from frame to frame (pitch noise, box
        // bottom jitter), and the offsets scale with it: a straight line through the distances
        // stands in for each frame's own.
        let (distanceNow, distanceSlope) = Self.lineFit(times, samples.map(\.distance))
        var lefts: [Double] = []
        var rights: [Double] = []
        for (index, sample) in samples.enumerated() {
            let z = max(Self.minCrossDistance, distanceNow + distanceSlope * times[index])
            let turn = sample.yaw - reference
            let leftAngle = atan((sample.x1 - centerX) / ego.focalLength) + turn
            let rightAngle = atan((sample.x2 - centerX) / ego.focalLength) + turn
            // A vehicle along the path shows its far end on the inner side, as in `lateralOffsets`.
            lefts.append(tan(leftAngle) * (leftAngle > 0 ? z + along : z))
            rights.append(tan(rightAngle) * (rightAngle < 0 ? z + along : z))
        }
        let (leftNow, leftSlope) = Self.lineFit(times, lefts)
        let (rightNow, rightSlope) = Self.lineFit(times, rights)
        let leftThen = leftNow + leftSlope * timeToReach
        let rightThen = rightNow + rightSlope * timeToReach
        if heading == nil {
            // Without the walking direction the bearings are taken from where the camera points on
            // average. With the phone held turned from the walking direction, everything standing
            // drifts toward the middle of the view as the user walks and would pass the tests below.
            // Where each edge's path passes the user does not depend on that turn: the object must
            // cover the corridor there. Each edge is placed on its bearing ray in one frame (each
            // sample's turn from it rotated in, depth and offset alike), so its passing offset is the
            // same for any turn. Which corner an image edge shows, the object's near or far end,
            // depends on the walking direction, not on where the camera points: for something
            // standing, an edge on the right of the path shows the far end on the left of the box,
            // one on the left the far end on its right. Its passing offset tells the side, so the
            // edge is taken at whichever of the two depths keeps it farther out. An edge cut by the
            // frame side moves like the other one (the object is rigid) from where the cut is.
            let leftCut = samples.contains { $0.x1 <= 0.01 * frameWidth }
            let rightCut = samples.contains { $0.x2 >= 0.99 * frameWidth }
            if leftCut && rightCut { return false }
            let extent = Self.lengthAlongPath[track.label] ?? Self.depthAcrossView
            var leftPass = -Double.infinity
            var rightPass = Double.infinity
            for extra in [0.0, extent] {
                let left = Self.edgePath(samples, left: true, times: times, distanceNow: distanceNow, distanceSlope: distanceSlope,
                                         extra: extra, reference: reference, centerX: centerX, focalLength: ego.focalLength)
                let right = Self.edgePath(samples, left: false, times: times, distanceNow: distanceNow, distanceSlope: distanceSlope,
                                          extra: extra, reference: reference, centerX: centerX, focalLength: ego.focalLength)
                let leftMoves = leftCut ? right : left
                let rightMoves = rightCut ? left : right
                leftPass = max(leftPass, Self.passingOffset(left.offset, leftMoves.offsetSlope, left.depth, leftMoves.depthSlope))
                rightPass = min(rightPass, Self.passingOffset(right.offset, rightMoves.offsetSlope, right.depth, rightMoves.depthSlope))
            }
            guard leftPass <= corridorHalfWidth && rightPass >= -corridorHalfWidth else { return false }
        }
        if leftNow + rightNow > 0 {
            // On the right, its left edge closing in.
            let drift = -leftSlope * span
            return drift >= max(Self.minCrossDrift, Self.crossResidualFactor * Self.residual(times, lefts, leftNow, leftSlope))
                && leftNow <= Self.maxCrossOffset && leftThen <= corridorHalfWidth && rightThen >= -corridorHalfWidth
        }
        let drift = rightSlope * span
        return drift >= max(Self.minCrossDrift, Self.crossResidualFactor * Self.residual(times, rights, rightNow, rightSlope))
            && -rightNow <= Self.maxCrossOffset && rightThen >= -corridorHalfWidth && leftThen <= corridorHalfWidth
    }

    /// One box edge's ground point, `extra` m beyond the fitted distance on its bearing ray, in the
    /// frame turned `reference` from the gyro's zero: its offset and distance now and their slopes.
    private static func edgePath(
        _ samples: [(time: TimeInterval, x1: Double, x2: Double, distance: Double, yaw: Double)], left: Bool, times: [Double],
        distanceNow: Double, distanceSlope: Double, extra: Double, reference: Double, centerX: Double, focalLength: Double
    ) -> (offset: Double, offsetSlope: Double, depth: Double, depthSlope: Double) {
        var offsets: [Double] = []
        var depths: [Double] = []
        for (index, sample) in samples.enumerated() {
            let depth = max(Self.minCrossDistance, distanceNow + distanceSlope * times[index]) + extra
            let bearing = ((left ? sample.x1 : sample.x2) - centerX) / focalLength
            let turn = sample.yaw - reference
            let cosine = cos(turn)
            let sine = sin(turn)
            offsets.append(depth * (bearing * cosine + sine))
            depths.append(depth * (cosine - bearing * sine))
        }
        let (offsetNow, offsetSlope) = Self.lineFit(times, offsets)
        let (depthNow, depthSlope) = Self.lineFit(times, depths)
        return (offsetNow, offsetSlope, depthNow, depthSlope)
    }

    /// Signed distance from the user at which a point `offset` m to the side and `distance` m ahead,
    /// moving (offsetSlope, distanceSlope) m/s relative to the user, passes: its straight path's
    /// nearest approach, positive on the right. The same in any frame turned about the user.
    private static func passingOffset(_ offset: Double, _ offsetSlope: Double, _ distance: Double, _ distanceSlope: Double) -> Double {
        let speed = (offsetSlope * offsetSlope + distanceSlope * distanceSlope).squareRoot()
        return speed > 0 ? (distance * offsetSlope - offset * distanceSlope) / speed : offset
    }

    /// Least-squares line through (t, y): its value at t = 0 (the last sample) and its slope.
    private static func lineFit(_ times: [Double], _ values: [Double]) -> (value: Double, slope: Double) {
        let count = Double(times.count)
        var sumT = 0.0
        var sumY = 0.0
        for index in times.indices {
            sumT += times[index]
            sumY += values[index]
        }
        let meanT = sumT / count
        let meanY = sumY / count
        var sxx = 0.0
        var sxy = 0.0
        for index in times.indices {
            sxx += (times[index] - meanT) * (times[index] - meanT)
            sxy += (times[index] - meanT) * (values[index] - meanY)
        }
        let slope = sxx > 0 ? sxy / sxx : 0
        return (meanY - slope * meanT, slope)
    }

    /// Root-mean-square distance of the values from the fitted line.
    private static func residual(_ times: [Double], _ values: [Double], _ value: Double, _ slope: Double) -> Double {
        var sum = 0.0
        for index in times.indices {
            let error = values[index] - (value + slope * times[index])
            sum += error * error
        }
        return (sum / Double(times.count)).squareRoot()
    }

    /// The walking direction found is used only when it is this far off the camera's view.
    static let minHeadingOffset = 5 * Double.pi / 180

    /// Width across the path of an object, in meters (a vehicle parked along it).
    static let widthAcross: [String: Double] = [
        "car": 1.8, "truck": 2.5, "bus": 2.5, "motorcycle": 0.8, "bicycle": 0.6, "scooter": 0.5, "person": 0.5,
    ]

    /// Depth of what stands at about one distance (a person), front to back, in meters, for the
    /// passing check in `crossesCorridor`.
    static let depthAcrossView = 0.3

    /// Length of a vehicle parked along the path, in meters.
    static let lengthAlongPath: [String: Double] = [
        "car": 4.5, "truck": 4.5, "bus": 4.5, "motorcycle": 2.0, "bicycle": 1.7, "scooter": 1.1,
    ]

    /// Lateral offsets in meters of a box's left and right edges from the walking line (the
    /// frame's middle column), at the distance of its bottom. A vehicle parked along the path
    /// shows its far end on the inner side of its box, its length farther than the near end the
    /// box bottom shows; anything else stands at about one depth.
    private static func lateralOffsets(
        of box: BoundingBox, label: String, frameWidth: Double, frameHeight: Double, ego: EgoMotion, lidarDistance: Double?,
        walkingLine: Double? = nil
    ) -> (left: Double, right: Double)? {
        guard let z = lidarDistance ?? groundDistance(of: box, frameHeight: frameHeight, ego: ego) else { return nil }
        let centerX = walkingLine ?? frameWidth / 2
        let innerDepth = z + (lengthAlongPath[label] ?? 0)
        let left = (box.x1 - centerX) * (box.x1 > centerX ? innerDepth : z) / ego.focalLength
        let right = (box.x2 - centerX) * (box.x2 < centerX ? innerDepth : z) / ego.focalLength
        return (left, right)
    }

    /// Horizontal distance to where the box bottom meets the ground; nil when the bottom is cut
    /// off by the frame or sits less than 2 degrees below the horizon.
    private static func groundDistance(of box: BoundingBox, frameHeight: Double, ego: EgoMotion) -> Double? {
        guard box.y2 < 0.99 * frameHeight, ego.focalLength > 0 else { return nil }
        let below = ego.pitch + atan((box.y2 - frameHeight / 2) / ego.focalLength)
        guard below >= 2 * Double.pi / 180 else { return nil }
        return ego.cameraHeight / tan(below)
    }

    /// The sizes whose growth means "coming closer", one series per measure, for a track's
    /// history. The box area, for every box. A box cut off by the left or right frame edge also
    /// grows when more of the object slides into view, and its area shrinks while the object
    /// slides out, so its height must grow as well; one cut off at the top or bottom (a pole, or
    /// a person close enough to lose their feet) must also grow in width. Only the boxes the
    /// approach test reads (the first and the last three) decide whether a box is cut off.
    private static func approachSizeSeries(_ boxes: [BoundingBox], frameWidth: Double, frameHeight: Double) -> [[Double]] {
        var series = [boxes.map(\.area)]
        let checked = [boxes[0]] + boxes.suffix(3)
        let leftEdge = 0.01 * frameWidth
        let rightEdge = 0.99 * frameWidth
        let topEdge = 0.01 * frameHeight
        let bottomEdge = 0.99 * frameHeight
        if checked.contains(where: { $0.x1 <= leftEdge || $0.x2 >= rightEdge }) {
            series.append(boxes.map { max(0, $0.y2 - $0.y1) * max(0, $0.y2 - $0.y1) })
        } else if checked.contains(where: { $0.y1 <= topEdge || $0.y2 >= bottomEdge }) {
            series.append(boxes.map { max(0, $0.x2 - $0.x1) * max(0, $0.x2 - $0.x1) })
        }
        return series
    }
}
