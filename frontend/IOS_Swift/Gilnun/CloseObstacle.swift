import Foundation

/// Pinhole intrinsics of a depth map, in its pixels (sensor orientation).
nonisolated struct DepthIntrinsics: Equatable {
    var fx: Double
    var fy: Double
    var cx: Double
    var cy: Double
}

/// Something solid in the walking path found in LiDAR depth, whatever the detector
/// thinks it is. Catches what the detector misses, such as objects so close they fill
/// the frame, and things a white cane misses, such as signs or branches at head height.
nonisolated struct CloseObstacle: Equatable {
    /// Horizontal distance ahead to its nearest part, in meters.
    let distance: Double
    /// Nothing of it is lower than about a meter above the ground.
    let isHeadHeight: Bool
}

nonisolated enum CloseObstacleDetector {
    /// Half the width of the path checked, a little wider than a person's shoulders.
    static let pathHalfWidth = 0.35
    /// How far ahead to warn, about a second and a half of walking.
    static let range = 1.5
    /// Points closer than this are the user's own hand or arm.
    static let minimumDistance = 0.2
    /// Points this close to the ground are the ground, curbs or low steps.
    static let groundClearance = 0.2
    /// Points this far above the phone are above head height.
    static let maximumHeightAboveCamera = 0.6
    /// Phone height when the ground is not in view: held at chest height.
    static let defaultCameraHeight = 1.2
    /// An obstacle whose lowest point is this high above the ground hangs at head height.
    static let headHeightAboveGround = 1.0
    /// Share of the depth map an obstacle must cover, so a few noisy points do not count.
    static let minimumShare = 0.0025

    /// - Parameters:
    ///   - depth: LiDAR depth with its intrinsics.
    ///   - gravity: CoreMotion gravity in device coordinates (x right, y up, z out of the
    ///     screen in portrait), pointing down.
    static func find(in depth: DepthMap, gravity: (x: Double, y: Double, z: Double)) -> CloseObstacle? {
        guard let intrinsics = depth.intrinsics, intrinsics.fx > 0, intrinsics.fy > 0 else { return nil }
        let gravityLength = (gravity.x * gravity.x + gravity.y * gravity.y + gravity.z * gravity.z).squareRoot()
        guard gravityLength > 0.1 else { return nil }
        let down = (x: gravity.x / gravityLength, y: gravity.y / gravityLength, z: gravity.z / gravityLength)

        // The back camera looks along the device's -z axis.
        let lookDown = -down.z
        // Pointed steeply up or down (more than about 50°), the camera does not see the path ahead.
        guard abs(lookDown) < 0.77 else { return nil }
        let forwardLength = (1 - lookDown * lookDown).squareRoot()
        let forward = (x: -lookDown * down.x / forwardLength, y: -lookDown * down.y / forwardLength, z: (-1 - lookDown * down.z) / forwardLength)
        let side = (
            x: forward.y * down.z - forward.z * down.y,
            y: forward.z * down.x - forward.x * down.z,
            z: forward.x * down.y - forward.y * down.x
        )

        var pathPoints: [(distance: Double, height: Double)] = []
        var nearPoints: [(distance: Double, height: Double)] = []
        for row in 0..<depth.height {
            let rayY = (Double(row) + 0.5 - intrinsics.cy) / intrinsics.fy
            for column in 0..<depth.width {
                let z = Double(depth.meters[row * depth.width + column])
                guard z.isFinite, z > 0 else { continue }

                // Camera coordinates (x along the sensor's width, y down it, z forward) to
                // device coordinates: the sensor's x runs down the portrait screen and its y
                // runs from right to left.
                let rayX = (Double(column) + 0.5 - intrinsics.cx) / intrinsics.fx
                let point = (x: -rayY * z, y: -rayX * z, z: -z)
                let ahead = point.x * forward.x + point.y * forward.y + point.z * forward.z
                let across = point.x * side.x + point.y * side.y + point.z * side.z
                guard ahead > minimumDistance, abs(across) <= pathHalfWidth else { continue }

                let height = -(point.x * down.x + point.y * down.y + point.z * down.z)
                if ahead <= 4.0 {
                    pathPoints.append((ahead, height))
                }
                if ahead <= range {
                    nearPoints.append((ahead, height))
                }
            }
        }

        // The ground is the lowest surface on the user's current walking level. When descending
        // stairs or a sunken street lie ahead, far points drop well below the user's feet, so
        // measure the floor from the closest quarter of visible ground-level points first.
        var cameraHeight = defaultCameraHeight
        let floorCandidates = pathPoints.filter { $0.height < -0.5 && $0.height > -2.0 }
        if floorCandidates.count >= 20 {
            let byDistance = floorCandidates.sorted { $0.distance < $1.distance }
            let nearSliceCount = max(20, byDistance.count / 4)
            let nearHeights = byDistance.prefix(nearSliceCount).map(\.height).sorted()
            let lowest = nearHeights[nearHeights.count / 20]
            cameraHeight = -lowest
        }

        let groundTop = -cameraHeight + groundClearance
        let obstacle = nearPoints.filter { $0.height > groundTop && $0.height < maximumHeightAboveCamera }
        guard Double(obstacle.count) >= minimumShare * Double(depth.width * depth.height) else { return nil }

        // Low percentiles instead of minimums, so a few stray points do not decide.
        let distances = obstacle.map(\.distance).sorted()
        let heights = obstacle.map(\.height).sorted()
        let nearest = distances[distances.count / 20]
        let lowest = heights[heights.count / 20]
        return CloseObstacle(
            distance: (nearest * 100).rounded() / 100,
            isHeadHeight: lowest + cameraHeight > headHeightAboveGround
        )
    }
}

/// Decides when to speak about a close obstacle: once it has been seen in two frames in a
/// row, and again when it is half a meter closer than when it was last announced.
nonisolated final class CloseObstacleTracker {
    /// What an announcement recorded, so `rollback(_:)` can undo it if it is never heard.
    nonisolated struct Commit: Equatable {
        fileprivate let serial: Int
        fileprivate let previousSpokenDistance: Double?
        fileprivate let previousSerial: Int?
    }

    private var consecutiveFrames = 0
    private var lastSeenAt = -Double.infinity
    private var spokenDistance: Double?
    /// Which announcement set `spokenDistance`.
    private var spokenSerial: Int?
    private var serials = 0
    /// Announcements withdrawn after a newer one had replaced them; never restored.
    private var withdrawnSerials: [Int] = []
    /// Recorded by the latest announcement `update` or `named` made.
    private(set) var lastCommit: Commit?

    func reset() {
        consecutiveFrames = 0
        lastSeenAt = -.infinity
        spokenDistance = nil
        spokenSerial = nil
        withdrawnSerials = []
        lastCommit = nil
    }

    /// The announcement was never heard: forget it, so the obstacle is announced again on the
    /// next frame it is seen. Does nothing once a later announcement or a reset replaced it.
    func rollback(_ commit: Commit) {
        guard spokenSerial == commit.serial else {
            withdrawnSerials = Array((withdrawnSerials + [commit.serial]).suffix(8))
            return
        }
        if let previous = commit.previousSerial, withdrawnSerials.contains(previous) {
            // The announcement before it was never heard either.
            spokenDistance = nil
            spokenSerial = nil
        } else {
            spokenDistance = commit.previousSpokenDistance
            spokenSerial = commit.previousSerial
        }
    }

    /// Returns the obstacle to announce now, if any.
    func update(_ obstacle: CloseObstacle?, now: TimeInterval) -> CloseObstacle? {
        guard let obstacle else {
            // Gone for over a second: the next obstacle is a new one.
            if now - lastSeenAt > 1.0 {
                consecutiveFrames = 0
                spokenDistance = nil
                spokenSerial = nil
            }
            return nil
        }

        see(now: now)
        forgetIfFarther(than: obstacle)
        guard consecutiveFrames >= 2, isNews(obstacle) else { return nil }

        record(distance: obstacle.distance)
        return obstacle
    }

    /// The detector's guidance names the obstacle instead of the generic warning. It stays
    /// seen (it has not gone anywhere); and when a sentence chosen now names it, that sentence
    /// counts as its announcement at this distance.
    /// - Returns: what the announcement recorded, to undo if the sentence is never heard, and
    ///   whether a warning would have told the user something new (`isNews`).
    @discardableResult
    func named(_ obstacle: CloseObstacle, now: TimeInterval, announcedNow: Bool) -> (commit: Commit?, isNews: Bool) {
        see(now: now)
        forgetIfFarther(than: obstacle)
        let isNews = isNews(obstacle)
        guard announcedNow else { return (nil, isNews) }
        return (record(distance: obstacle.distance), isNews)
    }

    /// Nothing has been announced, or the obstacle is half a meter closer than when it was.
    private func isNews(_ obstacle: CloseObstacle) -> Bool {
        spokenDistance.map { $0 - obstacle.distance >= 0.5 } ?? true
    }

    /// A reading clearly farther than the announced one is another obstacle: the announced one
    /// moved out of the way, and the user has heard nothing about the one behind it.
    private func forgetIfFarther(than obstacle: CloseObstacle) {
        if let spokenDistance, obstacle.distance - spokenDistance > 0.3 {
            self.spokenDistance = nil
            spokenSerial = nil
        }
    }

    private func see(now: TimeInterval) {
        consecutiveFrames = now - lastSeenAt <= 0.6 ? consecutiveFrames + 1 : 1
        lastSeenAt = now
    }

    @discardableResult
    private func record(distance: Double) -> Commit {
        serials += 1
        let commit = Commit(serial: serials, previousSpokenDistance: spokenDistance, previousSerial: spokenSerial)
        spokenDistance = distance
        spokenSerial = serials
        lastCommit = commit
        return commit
    }

    static func message(for obstacle: CloseObstacle) -> String {
        let place = obstacle.isHeadHeight ? "머리 높이에" : "바로 앞에"
        if obstacle.distance < 1.0 {
            return "멈춰 주세요. \(place) 장애물이 있어요."
        }
        return "\(obstacle.isHeadHeight ? "앞 머리 높이에" : "앞에") 장애물이 있어요. \(GuidanceRules.distancePhrase(meters: obstacle.distance))"
    }
}
