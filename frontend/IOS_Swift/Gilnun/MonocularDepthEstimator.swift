import CoreGraphics
import CoreImage
import CoreML
import CoreVideo
import Foundation

/// Recommended horizontal bypass direction derived from dense depth across left/center/right corridors.
nonisolated enum BypassDirection: String, Equatable, Sendable {
    case left
    case right
    case straight
    case blocked

    var badgeText: String? {
        switch self {
        case .left:     return "← 왼쪽 통로 여유"
        case .right:    return "오른쪽 통로 여유 →"
        case .straight: return nil
        case .blocked:  return "■ 전방 통로 막힘"
        }
    }
}

/// An obstacle or barrier detected directly from dense depth (such as a wall, closed glass door,
/// dark unlit nighttime obstacle, shutter, or overhanging structure) even when outside the 31 YOLO classes.
nonisolated struct UnclassifiedBarrier: Equatable, Sendable {
    nonisolated enum Kind: String, Equatable, Sendable {
        case wallOrDoor
        case pathObstacle
        case headHeightBarrier
    }

    let distanceMeters: Double
    let kind: Kind
    let position: HorizontalPosition

    var koreanNoun: String {
        switch kind {
        case .wallOrDoor:        return "벽이나 문 같은 장애물"
        case .pathObstacle:      return "앞쪽 장애물"
        case .headHeightBarrier: return "머리 높이 장애물"
        }
    }

    var shortLabel: String {
        switch kind {
        case .wallOrDoor:        return "전방 벽·문"
        case .pathObstacle:      return "미분류 장애물"
        case .headHeightBarrier: return "상단 장애물"
        }
    }
}

/// Summary of unobstructed depth clearance across the Left, Center, and Right walking corridors.
nonisolated struct DepthCorridorProfile: Equatable, Sendable {
    let leftClearMeters: Double
    let centerClearMeters: Double
    let rightClearMeters: Double
    let safeBypass: BypassDirection
    let unclassifiedBarrier: UnclassifiedBarrier?
}

/// Upright coarse grid (`64 × 96`) of normalized inverse depth (`[0, 1]`, `1` = closest surface)
/// produced by `MonocularDepthEstimator` (`Depth Anything V2 Small`).
nonisolated struct MonocularDepthField: Equatable, Sendable {
    static let defaultGridWidth = 64
    static let defaultGridHeight = 96

    let width: Int
    let height: Int
    /// Row-major upright normalized disparity in `[0, 1]` (origin top-left; `1.0` = nearest).
    let disparity: [Float]

    init(width: Int = defaultGridWidth, height: Int = defaultGridHeight, disparity: [Float]) {
        self.width = width
        self.height = height
        self.disparity = disparity
    }

    func value(col: Int, row: Int) -> Float {
        let c = max(0, min(width - 1, col))
        let r = max(0, min(height - 1, row))
        return disparity[r * width + c]
    }

    /// Median disparity inside a normalized upright rect (`[0, 1] × [0, 1]`, origin top-left).
    func percentileDisparity(
        uRange: ClosedRange<Double>,
        vRange: ClosedRange<Double>,
        percentile: Double = 0.5,
        excluding boxes: [BoundingBox] = [],
        frameSize: CGSize = .zero
    ) -> Float? {
        guard width > 0, height > 0, disparity.count == width * height else { return nil }
        let c0 = max(0, min(width - 1, Int((uRange.lowerBound * Double(width)).rounded(.down))))
        let c1 = max(c0, min(width - 1, Int((uRange.upperBound * Double(width)).rounded(.down))))
        let r0 = max(0, min(height - 1, Int((vRange.lowerBound * Double(height)).rounded(.down))))
        let r1 = max(r0, min(height - 1, Int((vRange.upperBound * Double(height)).rounded(.down))))

        let fw = Double(frameSize.width)
        let fh = Double(frameSize.height)
        let checkBoxes = !boxes.isEmpty && fw > 0 && fh > 0

        var samples: [Float] = []
        samples.reserveCapacity((r1 - r0 + 1) * (c1 - c0 + 1))
        for r in r0...r1 {
            let py = checkBoxes ? ((Double(r) + 0.5) / Double(height) * fh) : 0
            for c in c0...c1 {
                if checkBoxes {
                    let px = (Double(c) + 0.5) / Double(width) * fw
                    if boxes.contains(where: { px >= $0.x1 && px <= $0.x2 && py >= $0.y1 && py <= $0.y2 }) {
                        continue
                    }
                }
                let d = disparity[r * width + c]
                if d.isFinite && d > 0.001 {
                    samples.append(d)
                }
            }
        }
        guard !samples.isEmpty else { return nil }
        samples.sort()
        let idx = max(0, min(samples.count - 1, Int((Double(samples.count - 1) * percentile).rounded())))
        return samples[idx]
    }

    /// Estimates metric distance (`0.3 m ... 8.5 m`) directly for an upright `BoundingBox`,
    /// working reliably even on narrow distant objects (poles, cones, bollards) that span < 4 cells.
    func estimatedDistance(for box: BoundingBox, frameSize: CGSize, scaleFactor: Double) -> Double? {
        let fw = Double(frameSize.width)
        let fh = Double(frameSize.height)
        guard width > 0, height > 0, fw > 0, fh > 0 else { return nil }

        let insetX = (box.x2 - box.x1) * 0.22
        let insetY = (box.y2 - box.y1) * 0.22
        let u0 = max(0.0, min(1.0, (box.x1 + insetX) / fw))
        let u1 = max(u0, min(1.0, (box.x2 - insetX) / fw))
        let v0 = max(0.0, min(1.0, (box.y1 + insetY) / fh))
        let v1 = max(v0, min(1.0, (box.y2 - insetY) / fh))

        guard let disp = percentileDisparity(uRange: u0...u1, vRange: v0...v1, percentile: 0.70),
              disp > 0.05 else {
            return nil
        }
        let meters = max(0.30, Double(Float(max(0.55, scaleFactor)) / disp))
        let rounded = (meters * 10.0).rounded() / 10.0
        return rounded <= 8.5 ? rounded : nil
    }

    /// Calibrates normalized monocular disparity into metric meters (`DepthMap` in sensor orientation),
    /// fusing with hardware LiDAR when available (filling dark/glass/distant LiDAR holes) or anchoring
    /// to the gravity-pitched walking floor plane on non-LiDAR devices.
    func calibratedDepthMap(
        fusing lidar: DepthMap?,
        gravity: (x: Double, y: Double, z: Double)?,
        verticalFOVDegrees: Double = 62.0,
        cameraHeight: Double = 1.25,
        scaleEMA: inout Double
    ) -> (depthMap: DepthMap, scaleFactor: Double) {
        if let lidar, lidar.width > 0, lidar.height > 0, lidar.meters.count == lidar.width * lidar.height {
            let fused = fuseWithLiDAR(lidar: lidar, fallbackScale: scaleEMA)
            scaleEMA = fused.scaleFactor
            return (fused.depthMap, fused.scaleFactor)
        }

        let estimatedScale = estimateGroundAnchorScale(
            gravity: gravity,
            verticalFOVDegrees: verticalFOVDegrees,
            cameraHeight: cameraHeight,
            previousScale: scaleEMA
        )
        scaleEMA = scaleEMA > 0.2 ? (0.72 * scaleEMA + 0.28 * estimatedScale) : estimatedScale

        // Build sensor-oriented DepthMap (`sensorWidth = height = 96`, `sensorHeight = width = 64`):
        // upright `(col, row)` rotates from sensor `(sensorCol = row, sensorRow = width - 1 - col)`.
        let sensorW = height
        let sensorH = width
        var meters = [Float](repeating: 0, count: sensorW * sensorH)
        let k = Float(scaleEMA)

        for uRow in 0..<height {
            let sensorCol = uRow
            for uCol in 0..<width {
                let sensorRow = (width - 1) - uCol
                let d = max(0.045, disparity[uRow * width + uCol])
                let z = min(14.0, max(0.28, k / d))
                meters[sensorRow * sensorW + sensorCol] = z
            }
        }

        let fovRad = max(35.0, min(95.0, verticalFOVDegrees)) * .pi / 180.0
        let focal = Double(sensorW) / (2.0 * tan(fovRad / 2.0))
        let intrinsics = DepthIntrinsics(
            fx: focal,
            fy: focal,
            cx: Double(sensorW) / 2.0,
            cy: Double(sensorH) / 2.0
        )
        return (DepthMap(width: sensorW, height: sensorH, meters: meters, intrinsics: intrinsics), scaleEMA)
    }

    private func fuseWithLiDAR(lidar: DepthMap, fallbackScale: Double) -> (depthMap: DepthMap, scaleFactor: Double) {
        var products: [Double] = []
        products.reserveCapacity(256)

        let stepR = max(1, lidar.height / 16)
        let stepC = max(1, lidar.width / 20)
        for sRow in stride(from: stepR / 2, to: lidar.height, by: stepR) {
            let normSensorY = (Double(sRow) + 0.5) / Double(lidar.height)
            let uCol = max(0, min(width - 1, Int(((1.0 - normSensorY) * Double(width)).rounded(.down))))
            for sCol in stride(from: stepC / 2, to: lidar.width, by: stepC) {
                let z = Double(lidar.meters[sRow * lidar.width + sCol])
                guard z.isFinite, z >= 0.35, z <= 4.8 else { continue }
                let normSensorX = (Double(sCol) + 0.5) / Double(lidar.width)
                let uRow = max(0, min(height - 1, Int((normSensorX * Double(height)).rounded(.down))))
                let d = Double(disparity[uRow * width + uCol])
                guard d.isFinite, d >= 0.05 else { continue }
                products.append(z * d)
            }
        }

        let scale: Double
        if products.count >= 8 {
            products.sort()
            scale = max(0.45, min(2.6, products[products.count / 2]))
        } else {
            scale = fallbackScale > 0.2 ? fallbackScale : 1.10
        }

        var filled = lidar.meters
        var holeCount = 0
        for val in filled where !val.isFinite || val <= 0.05 {
            holeCount += 1
        }
        guard holeCount > 0 else {
            return (lidar, scale)
        }

        let k = Float(scale)
        for sRow in 0..<lidar.height {
            let normSensorY = (Double(sRow) + 0.5) / Double(lidar.height)
            let uCol = max(0, min(width - 1, Int(((1.0 - normSensorY) * Double(width)).rounded(.down))))
            let rowStart = sRow * lidar.width
            for sCol in 0..<lidar.width {
                let existing = filled[rowStart + sCol]
                if existing.isFinite && existing > 0.05 {
                    continue
                }
                let normSensorX = (Double(sCol) + 0.5) / Double(lidar.width)
                let uRow = max(0, min(height - 1, Int((normSensorX * Double(height)).rounded(.down))))
                let d = max(0.045, disparity[uRow * width + uCol])
                filled[rowStart + sCol] = min(14.0, max(0.30, k / d))
            }
        }

        return (DepthMap(width: lidar.width, height: lidar.height, meters: filled, intrinsics: lidar.intrinsics), scale)
    }

    private func estimateGroundAnchorScale(
        gravity: (x: Double, y: Double, z: Double)?,
        verticalFOVDegrees: Double,
        cameraHeight: Double,
        previousScale: Double
    ) -> Double {
        // Check whether a flat vertical wall/door fills the frame (`chestDisparity ≈ floorDisparity`):
        // if so, keep the previous walking scale (or conservative close-wall scale) rather than
        // misinterpreting a 0.9m wall as a 1.3m floor!
        let chestDisp = Double(percentileDisparity(uRange: 0.25...0.75, vRange: 0.28...0.55, percentile: 0.65) ?? 0.3)
        let floorDisp = Double(percentileDisparity(uRange: 0.22...0.78, vRange: 0.84...0.97, percentile: 0.60) ?? 0.85)

        if floorDisp > 0.1, chestDisp / floorDisp >= 0.72, chestDisp >= 0.55 {
            // Flat barrier right in front of the lens: keep prior scale bounded to close range.
            return previousScale > 0.2 ? min(previousScale, 1.05) : 0.95
        }

        // Pitch angle downward from horizontal (in radians); default ~14° handheld walking tilt.
        var pitchDown = 14.0 * .pi / 180.0
        if let g = gravity {
            let len = (g.x * g.x + g.y * g.y + g.z * g.z).squareRoot()
            if len > 0.1 {
                // In portrait handheld pose, `-g.z / len` is sin(pitchDown).
                let sinPitch = max(-0.2, min(0.75, -g.z / len))
                pitchDown = max(5.0 * .pi / 180.0, asin(sinPitch))
            }
        }

        let halfVFOV = (max(40.0, min(85.0, verticalFOVDegrees)) * .pi / 180.0) / 2.0
        // Ray at `v = 0.90` (`+0.80` of half-height below principal axis):
        let bottomOffsetAngle = atan(0.80 * tan(halfVFOV))
        let rayDepression = min(1.30, max(0.24, pitchDown + bottomOffsetAngle))
        let expectedBottomFloorMeters = max(0.85, min(2.40, cameraHeight / sin(rayDepression)))

        let clampedFloorDisp = max(0.35, min(0.98, floorDisp))
        return max(0.65, min(1.85, expectedBottomFloorMeters * clampedFloorDisp))
    }

    /// Evaluates Left, Center, and Right walking corridors to:
    /// 1. Recommend which side is open to walk around an obstacle (`BypassDirection`).
    /// 2. Detect unclassified barriers (walls, glass doors, dark night obstacles, overhanging objects)
    ///    blocking the path ahead even when none of the 31 YOLO classes fired there.
    func analyzeCorridors(
        scaleFactor: Double,
        detections: [SceneDetection],
        frameSize: CGSize
    ) -> DepthCorridorProfile {
        let k = max(0.55, scaleFactor)

        // Walking body-height band (`v = 0.30 .. 0.72`): floor rises at `v > 0.78`, ceiling/sky is `v < 0.22`.
        // Using the 82nd percentile disparity in each corridor catches solid obstacles occupying >= ~20% of the corridor.
        let leftDisp = Double(percentileDisparity(uRange: 0.06...0.33, vRange: 0.30...0.70, percentile: 0.82) ?? 0.25)
        let centerDisp = Double(percentileDisparity(uRange: 0.35...0.65, vRange: 0.30...0.70, percentile: 0.82) ?? 0.25)
        let rightDisp = Double(percentileDisparity(uRange: 0.67...0.94, vRange: 0.30...0.70, percentile: 0.82) ?? 0.25)

        var leftClear = min(10.0, max(0.35, k / max(0.05, leftDisp)))
        var centerClear = min(10.0, max(0.35, k / max(0.05, centerDisp)))
        var rightClear = min(10.0, max(0.35, k / max(0.05, rightDisp)))

        // Also respect known YOLO detections with LiDAR/calibrated distances in each corridor so
        // `safeBypass` never steers the user into a detected car or signboard on the side!
        for det in detections {
            let approxMeters = det.distanceMeters ?? Self.approximateMeters(from: det)
            switch det.position {
            case .left:
                leftClear = min(leftClear, approxMeters)
            case .center:
                centerClear = min(centerClear, approxMeters)
            case .right:
                rightClear = min(rightClear, approxMeters)
            }
            if GuidanceRules.reachesPath(det) {
                centerClear = min(centerClear, approxMeters)
            }
        }

        let safeBypass = Self.chooseBypass(left: leftClear, center: centerClear, right: rightClear)

        // Check for an unclassified barrier in the center walking corridor that is NOT already covered
        // by a center/path-reaching YOLO detection at comparable distance.
        let boxes = detections.map(\.bbox)
        let unmaskedCenterUpper = Double(
            percentileDisparity(uRange: 0.36...0.64, vRange: 0.24...0.52, percentile: 0.80, excluding: boxes, frameSize: frameSize) ?? 0
        )
        let unmaskedCenterMid = Double(
            percentileDisparity(uRange: 0.36...0.64, vRange: 0.36...0.68, percentile: 0.82, excluding: boxes, frameSize: frameSize) ?? 0
        )
        let floorRef = Double(percentileDisparity(uRange: 0.25...0.75, vRange: 0.84...0.96, percentile: 0.65) ?? 0.85)

        let hasCloseCenterYOLO = detections.contains { det in
            (det.position == .center || GuidanceRules.reachesPath(det))
                && ((det.distanceMeters ?? Self.approximateMeters(from: det)) <= 2.4)
        }

        var barrier: UnclassifiedBarrier? = nil
        if !hasCloseCenterYOLO {
            let midMeters = unmaskedCenterMid > 0.05 ? (k / unmaskedCenterMid) : 99.0
            let upperMeters = unmaskedCenterUpper > 0.05 ? (k / unmaskedCenterUpper) : 99.0
            let flatnessRatio = floorRef > 0.1 ? (unmaskedCenterMid / floorRef) : 0.0

            // 1. Flat vertical wall / closed glass or solid door (`flatnessRatio >= 0.66` and `midMeters <= 2.0m`)
            if flatnessRatio >= 0.66 && midMeters <= 2.0 {
                barrier = UnclassifiedBarrier(
                    distanceMeters: (midMeters * 100).rounded() / 100,
                    kind: .wallOrDoor,
                    position: .center
                )
            } else if midMeters <= 1.65 && unmaskedCenterMid >= 0.58 {
                // 2. Unclassified solid obstacle standing in the center walking lane (`<= 1.65m`)
                barrier = UnclassifiedBarrier(
                    distanceMeters: (midMeters * 100).rounded() / 100,
                    kind: .pathObstacle,
                    position: .center
                )
            } else if upperMeters <= 1.55 && midMeters > upperMeters + 0.6 {
                // 3. Overhanging sign, branch, or awning at head height (`upper closer than waist`)
                barrier = UnclassifiedBarrier(
                    distanceMeters: (upperMeters * 100).rounded() / 100,
                    kind: .headHeightBarrier,
                    position: .center
                )
            }
        }

        return DepthCorridorProfile(
            leftClearMeters: (leftClear * 100).rounded() / 100,
            centerClearMeters: (centerClear * 100).rounded() / 100,
            rightClearMeters: (rightClear * 100).rounded() / 100,
            safeBypass: safeBypass,
            unclassifiedBarrier: barrier
        )
    }

    private static func chooseBypass(left: Double, center: Double, right: Double) -> BypassDirection {
        // Center path comfortably clear (`>= 2.6 m`): walk straight.
        if center >= 2.6 && center >= max(left, right) - 0.5 {
            return .straight
        }
        // All three corridors blocked within 1.45 m: stop / dead-end / closed door.
        if left < 1.45 && center < 1.45 && right < 1.45 {
            return .blocked
        }
        let minOpenClearance = 1.85
        if left >= minOpenClearance || right >= minOpenClearance {
            if left >= right + 0.25 {
                return .left
            } else if right >= left + 0.25 {
                return .right
            } else if center >= minOpenClearance + 0.4 {
                return .straight
            }
            return left >= right ? .left : .right
        }
        return center >= max(left, right) ? .straight : (left >= right ? .left : .right)
    }

    private static func approximateMeters(from detection: SceneDetection) -> Double {
        switch GuidanceRules.distanceLevel(of: detection) {
        case .veryClose: return 1.0
        case .close:     return 1.9
        case .near:      return 3.4
        case .far:       return 6.0
        }
    }
}

/// Temporal confirmation & rollback tracker for unclassified monocular-depth barriers so a single
/// motion-blurred frame never causes a false alarm, while a real wall/door/dark obstacle speaks promptly.
nonisolated final class UnclassifiedBarrierTracker {
    nonisolated struct Commit: Equatable {
        fileprivate let serial: Int
        fileprivate let previousSpokenDistance: Double?
        fileprivate let previousSerial: Int?
    }

    private var consecutiveFrames = 0
    private var lastSeenAt: TimeInterval = -.infinity
    private var spokenDistance: Double?
    private var spokenSerial: Int?
    private var serials = 0
    private var withdrawnSerials: [Int] = []
    private(set) var lastCommit: Commit?

    func reset() {
        consecutiveFrames = 0
        lastSeenAt = -.infinity
        spokenDistance = nil
        spokenSerial = nil
        withdrawnSerials = []
        lastCommit = nil
    }

    func rollback(_ commit: Commit) {
        guard spokenSerial == commit.serial else {
            withdrawnSerials = Array((withdrawnSerials + [commit.serial]).suffix(8))
            return
        }
        if let previous = commit.previousSerial, withdrawnSerials.contains(previous) {
            spokenDistance = nil
            spokenSerial = nil
        } else {
            spokenDistance = commit.previousSpokenDistance
            spokenSerial = commit.previousSerial
        }
    }

    func update(_ barrier: UnclassifiedBarrier?, now: TimeInterval) -> UnclassifiedBarrier? {
        guard let barrier else {
            if now - lastSeenAt > 1.0 {
                consecutiveFrames = 0
                spokenDistance = nil
                spokenSerial = nil
            }
            return nil
        }

        consecutiveFrames = (now - lastSeenAt <= 0.85) ? (consecutiveFrames + 1) : 1
        lastSeenAt = now

        if let prev = spokenDistance, barrier.distanceMeters - prev > 0.4 {
            spokenDistance = nil
            spokenSerial = nil
        }

        let isNews = spokenDistance.map { $0 - barrier.distanceMeters >= 0.45 } ?? true
        guard consecutiveFrames >= 2, isNews else { return nil }

        serials += 1
        let commit = Commit(serial: serials, previousSpokenDistance: spokenDistance, previousSerial: spokenSerial)
        spokenDistance = barrier.distanceMeters
        spokenSerial = serials
        lastCommit = commit
        return barrier
    }
}

/// Runs Apple's ANE-optimized `MonocularDepth.mlpackage` (`Depth Anything V2 Small F16INT8`) on
/// upright camera frames and extracts a compact `64 × 96` normalized disparity field.
nonisolated final class MonocularDepthEstimator {
    static let modelName = "MonocularDepth"

    private let model: MLModel
    private let inputWidth: Int
    private let inputHeight: Int
    private let context = CIContext(options: [.cacheIntermediates: false])
    private let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
    private var inputBuffer: CVPixelBuffer?

    convenience init(bundle: Bundle = .main) throws {
        guard let url = bundle.url(forResource: Self.modelName, withExtension: "mlmodelc") else {
            throw ObjectDetector.DetectorError.modelNotFound
        }
        try self.init(compiledModelURL: url)
    }

    init(compiledModelURL: URL) throws {
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .all
        model = try MLModel(contentsOf: compiledModelURL, configuration: configuration)
        guard let constraint = model.modelDescription.inputDescriptionsByName["image"]?.imageConstraint else {
            throw ObjectDetector.DetectorError.unexpectedModel("missing MonocularDepth image input")
        }
        inputWidth = constraint.pixelsWide
        inputHeight = constraint.pixelsHigh
    }

    /// Estimates a normalized upright disparity field (`[0, 1]`, `1` = closest) from an upright `CIImage`.
    func estimate(
        in image: CIImage,
        gridWidth: Int = MonocularDepthField.defaultGridWidth,
        gridHeight: Int = MonocularDepthField.defaultGridHeight
    ) throws -> MonocularDepthField {
        let extent = image.extent
        guard extent.width > 1, extent.height > 1 else {
            return MonocularDepthField(
                width: gridWidth,
                height: gridHeight,
                disparity: Array(repeating: 0, count: gridWidth * gridHeight)
            )
        }

        let buffer = try reusableInputBuffer()
        let scaleX = CGFloat(inputWidth) / extent.width
        let scaleY = CGFloat(inputHeight) / extent.height
        let resized = image
            .transformed(by: CGAffineTransform(translationX: -extent.minX, y: -extent.minY))
            .transformed(by: CGAffineTransform(scaleX: scaleX, y: scaleY))
            .cropped(to: CGRect(x: 0, y: 0, width: inputWidth, height: inputHeight))

        context.render(resized, to: buffer, bounds: CGRect(x: 0, y: 0, width: inputWidth, height: inputHeight), colorSpace: colorSpace)

        let input = try MLDictionaryFeatureProvider(dictionary: [
            "image": MLFeatureValue(pixelBuffer: buffer),
        ])
        let output = try model.prediction(from: input)
        guard let outBuffer = output.featureValue(for: "depth")?.imageBufferValue else {
            throw ObjectDetector.DetectorError.unexpectedModel("missing MonocularDepth output pixelBuffer")
        }

        return Self.downsampleDepthBuffer(outBuffer, targetWidth: gridWidth, targetHeight: gridHeight)
    }

    private func reusableInputBuffer() throws -> CVPixelBuffer {
        if let inputBuffer {
            return inputBuffer
        }
        var buffer: CVPixelBuffer?
        let attributes: [CFString: Any] = [
            kCVPixelBufferCGImageCompatibilityKey: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey: true,
            kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary,
        ]
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            inputWidth,
            inputHeight,
            kCVPixelFormatType_32BGRA,
            attributes as CFDictionary,
            &buffer
        )
        guard status == kCVReturnSuccess, let buffer else {
            throw ObjectDetector.DetectorError.pixelBufferUnavailable
        }
        inputBuffer = buffer
        return buffer
    }

    /// Reads a `GRAYSCALE_FLOAT16` (`OneComponent16Half`) or `OneComponent32Float` / `OneComponent8`
    /// Core ML output `CVPixelBuffer` into a compact `targetWidth × targetHeight` `[Float]` grid.
    static func downsampleDepthBuffer(
        _ pixelBuffer: CVPixelBuffer,
        targetWidth: Int = MonocularDepthField.defaultGridWidth,
        targetHeight: Int = MonocularDepthField.defaultGridHeight
    ) -> MonocularDepthField {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        let srcW = CVPixelBufferGetWidth(pixelBuffer)
        let srcH = CVPixelBufferGetHeight(pixelBuffer)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        let format = CVPixelBufferGetPixelFormatType(pixelBuffer)
        guard srcW > 0, srcH > 0, targetWidth > 0, targetHeight > 0,
              let base = CVPixelBufferGetBaseAddress(pixelBuffer) else {
            return MonocularDepthField(
                width: targetWidth,
                height: targetHeight,
                disparity: Array(repeating: 0, count: targetWidth * targetHeight)
            )
        }

        var grid = [Float](repeating: 0, count: targetWidth * targetHeight)
        var maxVal: Float = 0

        for r in 0..<targetHeight {
            let srcY = min(srcH - 1, Int(((Double(r) + 0.5) / Double(targetHeight) * Double(srcH)).rounded(.down)))
            let rowPtr = base.advanced(by: srcY * bytesPerRow)

            for c in 0..<targetWidth {
                let srcX = min(srcW - 1, Int(((Double(c) + 0.5) / Double(targetWidth) * Double(srcW)).rounded(.down)))
                let rawVal: Float
                switch format {
                case kCVPixelFormatType_OneComponent16Half:
                    let f16Ptr = rowPtr.assumingMemoryBound(to: Float16.self)
                    rawVal = Float(f16Ptr[srcX])
                case kCVPixelFormatType_OneComponent32Float:
                    let f32Ptr = rowPtr.assumingMemoryBound(to: Float32.self)
                    rawVal = f32Ptr[srcX]
                default:
                    let u8Ptr = rowPtr.assumingMemoryBound(to: UInt8.self)
                    rawVal = Float(u8Ptr[srcX]) / 255.0
                }
                let clean = (rawVal.isFinite && rawVal > 0) ? rawVal : 0
                grid[r * targetWidth + c] = clean
                if clean > maxVal {
                    maxVal = clean
                }
            }
        }

        if maxVal > 1.001 {
            let inv = 1.0 / maxVal
            for i in grid.indices {
                grid[i] *= inv
            }
        }

        return MonocularDepthField(width: targetWidth, height: targetHeight, disparity: grid)
    }
}
