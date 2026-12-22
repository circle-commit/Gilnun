import Foundation

/// A downward step, curb drop, or descending staircase detected in the walking path from LiDAR depth.
///
/// Complements `CloseObstacle` (which finds solid objects rising *above* the ground): white canes
/// and bounding-box detectors easily miss sudden drops until the user is right at the brink, whereas
/// LiDAR rays aimed ahead show the floor falling sharply below the near walking plane.
nonisolated struct GroundDropOff: Equatable {
    nonisolated enum Kind: String, Equatable {
        /// A single curb or step drop (`~14–29 cm`).
        case stepDown
        /// Multi-step descending stairs or a deep ledge (`>= 30 cm`).
        case stairsDown
    }

    /// Estimated horizontal distance ahead to the upper lip / edge of the drop, in meters.
    let distance: Double
    /// Vertical drop below the near walking plane, in meters (positive downward).
    let dropDepth: Double
    let kind: Kind

    var badgeText: String {
        switch kind {
        case .stairsDown: return "▼ 내리막 계단 주의"
        case .stepDown:   return "▼ 전방 단차 주의"
        }
    }

    var heroHeadline: String {
        if distance < 1.2 {
            return kind == .stairsDown ? "내리막 계단 정지" : "전방 단차 정지"
        }
        return kind == .stairsDown ? "앞에 내리막 계단" : "앞에 내려가는 단차"
    }

    var heroSubtitle: String {
        GroundDropOffTracker.message(for: self)
    }

    var displayRisk: Int {
        if distance < 1.2 || (kind == .stairsDown && distance < 1.8) {
            return 95
        }
        return 75
    }
}

nonisolated enum GroundDropOffDetector {
    /// Half-width of the walking corridor inspected (`±0.35 m`, matching `CloseObstacleDetector`).
    static let pathHalfWidth = 0.35
    /// Farthest drop-off edge distance to report (`~2 seconds` of walking).
    static let maximumEdgeDistance = 2.5
    /// Farthest LiDAR points used to observe the lower landing beyond the edge's occlusion shadow.
    static let maximumLookahead = 4.2
    /// Ignore points closer than `0.25 m` (user's hand/clothing).
    static let minimumPointDistance = 0.25
    /// Longitudinal bin size in meters (`10 cm`).
    static let binWidth = 0.10
    /// Minimum vertical drop below the extrapolated near walking surface (`14 cm` = standard curb/step).
    static let minimumDropDepth = 0.14
    /// Drops `>= 30 cm` (two or more stair risers or a deep platform edge) classify as `.stairsDown`.
    static let stairsDropDepth = 0.30
    /// Minimum abruptness (vertical drop divided by horizontal transition span) required to separate
    /// a sudden step/stair edge from a gentle wheelchair/sidewalk downhill ramp (`<= 12–15%` grade).
    static let minimumStepGradient = 0.26
    /// Maximum smooth longitudinal slope (`m/m`) allowed on the near reference walking surface.
    static let maximumReferenceSlope = 0.18
    /// Minimum number of LiDAR points needed to establish the near walking plane reliably.
    static let minimumReferencePoints = 24
    /// Minimum number of LiDAR points landing on the dropped surface to reject isolated sensor holes.
    static let minimumDroppedPoints = 18

    /// Finds the nearest downward step, curb drop, or descending staircase in the walking corridor.
    static func find(in depth: DepthMap, gravity: (x: Double, y: Double, z: Double)) -> GroundDropOff? {
        guard let intrinsics = depth.intrinsics, intrinsics.fx > 0, intrinsics.fy > 0 else { return nil }
        guard depth.width > 0, depth.height > 0, depth.meters.count == depth.width * depth.height else {
            return nil
        }
        let gravityLength = (gravity.x * gravity.x + gravity.y * gravity.y + gravity.z * gravity.z).squareRoot()
        guard gravityLength > 0.1 else { return nil }
        let down = (x: gravity.x / gravityLength, y: gravity.y / gravityLength, z: gravity.z / gravityLength)

        // Back camera points along `-z` in device coordinates.
        let lookDown = -down.z
        guard abs(lookDown) < 0.77 else { return nil }
        let forwardLength = (1 - lookDown * lookDown).squareRoot()
        let forward = (
            x: -lookDown * down.x / forwardLength,
            y: -lookDown * down.y / forwardLength,
            z: (-1 - lookDown * down.z) / forwardLength
        )
        let side = (
            x: forward.y * down.z - forward.z * down.y,
            y: forward.z * down.x - forward.x * down.z,
            z: forward.x * down.y - forward.y * down.x
        )

        let binCount = Int((maximumLookahead / binWidth).rounded(.up))
        var bins = Array(repeating: [Double](), count: binCount)

        for row in 0..<depth.height {
            let rayY = (Double(row) + 0.5 - intrinsics.cy) / intrinsics.fy
            let rowBase = row * depth.width
            for column in 0..<depth.width {
                let z = Double(depth.meters[rowBase + column])
                guard z.isFinite, z > 0 else { continue }

                let rayX = (Double(column) + 0.5 - intrinsics.cx) / intrinsics.fx
                let point = (x: -rayY * z, y: -rayX * z, z: -z)
                let ahead = point.x * forward.x + point.y * forward.y + point.z * forward.z
                guard ahead >= minimumPointDistance, ahead < maximumLookahead else { continue }

                let across = point.x * side.x + point.y * side.y + point.z * side.z
                guard abs(across) <= pathHalfWidth else { continue }

                // Height relative to the phone (`negative` = below the phone).
                let height = -(point.x * down.x + point.y * down.y + point.z * down.z)
                // Ignore ceiling / upper-body points well above waist level so overhanging objects
                // don't mask the floor profile underneath them.
                guard height < -0.25 else { continue }

                let binIndex = min(binCount - 1, max(0, Int((ahead / binWidth).rounded(.down))))
                bins[binIndex].append(height)
            }
        }

        // Summarize each 10 cm longitudinal slice by its floor height (20th percentile resists stray
        // low noise while ignoring small raised bumps on the floor).
        struct BinSummary {
            let index: Int
            let centerAhead: Double
            let floorHeight: Double
            let count: Int
        }

        var summaries: [BinSummary] = []
        summaries.reserveCapacity(binCount)
        for idx in 0..<binCount {
            guard bins[idx].count >= 4 else { continue }
            var sorted = bins[idx]
            sorted.sort()
            let floorH = sorted[sorted.count / 5]
            summaries.append(
                BinSummary(
                    index: idx,
                    centerAhead: (Double(idx) + 0.5) * binWidth,
                    floorHeight: floorH,
                    count: bins[idx].count
                )
            )
        }

        guard let firstBin = summaries.first,
              firstBin.centerAhead <= 2.1,
              firstBin.floorHeight < -0.45,
              firstBin.floorHeight > -2.2 else {
            return nil
        }

        // Collect contiguous near-ground bins starting from `firstBin` that stay consistent with a
        // walkable surface (no single bin-to-bin jump exceeding `0.07 m` per 10 cm + gap).
        var referenceBins: [BinSummary] = [firstBin]
        var refPointCount = firstBin.count
        for candidate in summaries.dropFirst() {
            let prev = referenceBins[referenceBins.count - 1]
            let dx = candidate.centerAhead - prev.centerAhead
            // Stop growing the reference platform once we hit an occlusion gap > 0.35 m or an abrupt drop.
            if dx > 0.35 { break }
            let dh = candidate.floorHeight - prev.floorHeight
            // Stop if the surface drops abruptly (`< -0.065 m` across one step) or rises onto a wall (`> +0.08 m`).
            if dh < -max(0.065, 0.22 * dx) || dh > max(0.08, 0.25 * dx) {
                break
            }
            referenceBins.append(candidate)
            refPointCount += candidate.count
            // 0.70 m of near platform is plenty to anchor the reference plane accurately.
            if candidate.centerAhead - firstBin.centerAhead >= 0.70 {
                break
            }
        }

        guard refPointCount >= minimumReferencePoints,
              let lastRef = referenceBins.last else {
            return nil
        }

        // Estimate the near walking plane `y(x) = baseHeight + slope * (x - refCenter)` so a smooth
        // downhill wheelchair ramp (`slope` down to `-0.15`) is extrapolated along its natural grade
        // rather than mistaken for a sudden step!
        let refMeanX = referenceBins.reduce(0.0) { $0 + $1.centerAhead * Double($1.count) } / Double(refPointCount)
        let refMeanY = referenceBins.reduce(0.0) { $0 + $1.floorHeight * Double($1.count) } / Double(refPointCount)

        var slope = 0.0
        if let firstRef = referenceBins.first, lastRef.centerAhead - firstRef.centerAhead >= 0.25 {
            var num = 0.0
            var den = 0.0
            for b in referenceBins {
                let w = Double(b.count)
                let dx = b.centerAhead - refMeanX
                num += w * dx * (b.floorHeight - refMeanY)
                den += w * dx * dx
            }
            if den > 1e-4 {
                slope = max(-maximumReferenceSlope, min(maximumReferenceSlope, num / den))
            }
        }

        func expectedGroundHeight(at ahead: Double) -> Double {
            // Extrapolate gentle downhill slope at most 1.2 m beyond `lastRef` so noise doesn't drift.
            let clampedAhead = min(ahead, lastRef.centerAhead + 1.2)
            return refMeanY + slope * (clampedAhead - refMeanX)
        }

        // Walk forward from `lastRef` to find where the floor drops cleanly below the reference plane.
        var lastUpperBin = lastRef
        var firstDroppedBin: BinSummary?
        var maxDropDepth = 0.0
        var droppedPointCount = 0

        for bin in summaries where bin.index > lastRef.index {
            let expectedY = expectedGroundHeight(at: bin.centerAhead)
            let drop = expectedY - bin.floorHeight

            if drop < 0.07 {
                // Still on the upper walking surface before any drop-off.
                if firstDroppedBin == nil, bin.centerAhead - lastUpperBin.centerAhead <= 0.35 {
                    lastUpperBin = bin
                }
                continue
            }

            if drop >= minimumDropDepth {
                if firstDroppedBin == nil {
                    // Check transition abruptness from `lastUpperBin` to `bin` so a long, gradual
                    // slope change is never flagged as a sudden step/cliff.
                    let span = max(binWidth, bin.centerAhead - lastUpperBin.centerAhead)
                    let unadjustedDrop = lastUpperBin.floorHeight - bin.floorHeight
                    // Note: across a sharp cliff of height `d` from camera height `H`, the occlusion
                    // shadow itself has length `span ≈ x_edge * (d / H)`, so `d / span ≈ H / x_edge`.
                    // At `x_edge = 2.4 m, H = 1.2 m`, `H / x_edge = 0.50 >= 0.26`!
                    guard unadjustedDrop / span >= minimumStepGradient else { continue }
                    firstDroppedBin = bin
                }
                droppedPointCount += bin.count
                maxDropDepth = max(maxDropDepth, drop)
            }
        }

        guard let firstDropped = firstDroppedBin,
              droppedPointCount >= minimumDroppedPoints,
              maxDropDepth >= minimumDropDepth else {
            return nil
        }

        // Pinpoint the physical cliff lip (`edgeDistance`):
        // A grazing ray from the camera `(0, 0)` that hits the first visible point on the lower floor
        // `(x_hit, y_hit)` crossed the upper platform plane `y_upper` at `x_hit * (y_upper / y_hit)`.
        let upperY = lastUpperBin.floorHeight // negative
        let hitY = firstDropped.floorHeight   // more negative
        let rayCrossAhead: Double
        if upperY < -0.2, hitY < upperY {
            rayCrossAhead = firstDropped.centerAhead * (upperY / hitY)
        } else {
            rayCrossAhead = lastUpperBin.centerAhead + 0.5 * binWidth
        }

        let lowerBoundEdge = lastUpperBin.centerAhead
        let upperBoundEdge = firstDropped.centerAhead
        let estimatedEdge = min(upperBoundEdge, max(lowerBoundEdge, rayCrossAhead))
        let roundedDistance = (estimatedEdge * 100).rounded() / 100
        guard roundedDistance <= maximumEdgeDistance else { return nil }

        let roundedDrop = (maxDropDepth * 100).rounded() / 100
        let kind: GroundDropOff.Kind = roundedDrop >= stairsDropDepth ? .stairsDown : .stepDown
        return GroundDropOff(distance: roundedDistance, dropDepth: roundedDrop, kind: kind)
    }
}

/// Announces confirmed downward steps and stairs (after 2 consecutive frames), re-announcing once
/// the user walks `>= 0.5 m` closer or if a `.stepDown` escalates into `.stairsDown`, with full
/// `SpeechQueue` rollback support.
nonisolated final class GroundDropOffTracker {
    nonisolated struct Commit: Equatable {
        fileprivate let serial: Int
        fileprivate let previousSpokenDistance: Double?
        fileprivate let previousSpokenKind: GroundDropOff.Kind?
        fileprivate let previousSerial: Int?
    }

    private var consecutiveFrames = 0
    private var lastSeenAt: TimeInterval = -.infinity
    private var spokenDistance: Double?
    private var spokenKind: GroundDropOff.Kind?
    private var spokenSerial: Int?
    private var serials = 0
    private var withdrawnSerials: [Int] = []
    private(set) var lastCommit: Commit?

    init() {}

    func reset() {
        consecutiveFrames = 0
        lastSeenAt = -.infinity
        spokenDistance = nil
        spokenKind = nil
        spokenSerial = nil
        withdrawnSerials = []
        lastCommit = nil
    }

    /// Restores tracker state when a queued announcement was cut off or dropped before being heard.
    func rollback(_ commit: Commit) {
        guard spokenSerial == commit.serial else {
            withdrawnSerials = Array((withdrawnSerials + [commit.serial]).suffix(8))
            return
        }
        if let previous = commit.previousSerial, withdrawnSerials.contains(previous) {
            spokenDistance = nil
            spokenKind = nil
            spokenSerial = nil
        } else {
            spokenDistance = commit.previousSpokenDistance
            spokenKind = commit.previousSpokenKind
            spokenSerial = commit.previousSerial
        }
    }

    func update(_ dropOff: GroundDropOff?, now: TimeInterval) -> GroundDropOff? {
        guard let dropOff else {
            if now - lastSeenAt > 1.2 {
                consecutiveFrames = 0
                spokenDistance = nil
                spokenKind = nil
                spokenSerial = nil
            }
            return nil
        }

        consecutiveFrames = now - lastSeenAt <= 0.6 ? consecutiveFrames + 1 : 1
        lastSeenAt = now

        if let prevDist = spokenDistance, dropOff.distance - prevDist > 0.4 {
            // A drop-off noticeably farther away is a new staircase/curb ahead.
            spokenDistance = nil
            spokenKind = nil
            spokenSerial = nil
        }

        let isCloserNews = spokenDistance.map { $0 - dropOff.distance >= 0.5 } ?? true
        let isKindEscalation = (spokenKind == .stepDown && dropOff.kind == .stairsDown)
        guard consecutiveFrames >= 2, isCloserNews || isKindEscalation else { return nil }

        serials += 1
        lastCommit = Commit(
            serial: serials,
            previousSpokenDistance: spokenDistance,
            previousSpokenKind: spokenKind,
            previousSerial: spokenSerial
        )
        spokenDistance = dropOff.distance
        spokenKind = dropOff.kind
        spokenSerial = serials
        return dropOff
    }

    static func message(for dropOff: GroundDropOff) -> String {
        let noun = dropOff.kind == .stairsDown ? "내려가는 계단" : "내려가는 단차"
        if dropOff.distance < 1.2 {
            return "멈춰 주세요. 바로 앞에 \(noun)이 있어요."
        }
        return "앞에 \(noun)이 있어요. 조심해 주세요. \(GuidanceRules.distancePhrase(meters: dropOff.distance))"
    }
}
