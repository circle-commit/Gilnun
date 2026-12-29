import CoreGraphics
import CoreVideo
import Foundation

/// Actionable camera visibility or device-aiming condition that prevents reliable forward guidance.
///
/// When active and no higher-priority physical hazard is detected, `GuidanceDecisionResolver`
/// surfaces `.checkCamera` (warm amber `.caution`) instead of a false-safe `"앞길이 비어 있습니다"`.
nonisolated enum CameraViewIssue: String, Codable, CaseIterable, Equatable, Sendable {
    /// Finger, palm, coat flap, or pocket is covering the rear camera lens.
    case lensCovered = "lens_covered"
    /// Back camera is pitched steeply toward the user's feet (`> 55°` below horizon).
    case aimedTooLow = "aimed_too_low"
    /// Back camera is pitched upward toward the sky or ceiling (`< -20°` above horizon).
    case aimedTooHigh = "aimed_too_high"
    /// Phone is rotated sideways or upside-down (`|roll| > 50°`), invalidating left/right guidance.
    case tiltedSideways = "tilted_sideways"

    var shortSubject: String {
        switch self {
        case .lensCovered:    return "렌즈 가림"
        case .aimedTooLow:    return "카메라 각도 낮음"
        case .aimedTooHigh:   return "카메라 각도 높음"
        case .tiltedSideways: return "카메라 기울어짐"
        }
    }

    var spokenCoaching: String {
        switch self {
        case .lensCovered:
            return "카메라가 가려져 있어요. 렌즈 앞을 확인해 주세요."
        case .aimedTooLow:
            return "카메라가 바닥을 보고 있어요. 휴대폰을 조금 들어 주세요."
        case .aimedTooHigh:
            return "카메라가 너무 위를 보고 있어요. 휴대폰을 조금 내려 주세요."
        case .tiltedSideways:
            return "휴대폰이 옆으로 기울어졌어요. 세로로 세워 주세요."
        }
    }
}

/// Device pitch and portrait-roll angles derived from CoreMotion gravity (`x` right, `y` up, `z` out of screen).
nonisolated struct CameraPoseAngles: Equatable, Sendable {
    /// Degrees below the horizon (`+` looking down at ground, `-` looking up at sky).
    let pitchDegrees: Double
    /// Degrees rolled away from upright portrait (`0°` upright, `±90°` landscape, `180°` upside-down).
    /// `nil` when the device is nearly flat horizontal (`|pitch| > ~74°`) where screen-plane roll is undefined.
    let rollDegrees: Double?

    static func from(gravity: (x: Double, y: Double, z: Double)?) -> CameraPoseAngles? {
        guard let gravity,
              let pitchRad = EgoMotion.pitch(gravity: gravity) else {
            return nil
        }
        let length = (gravity.x * gravity.x + gravity.y * gravity.y + gravity.z * gravity.z).squareRoot()
        guard length > 0.1 else { return nil }

        let pitchDeg = pitchRad * 180.0 / .pi
        let inPlane = hypot(gravity.x, gravity.y) / length
        let rollDeg: Double?
        if inPlane >= 0.28 {
            rollDeg = atan2(gravity.x, -gravity.y) * 180.0 / .pi
        } else {
            rollDeg = nil
        }
        return CameraPoseAngles(pitchDegrees: pitchDeg, rollDegrees: rollDeg)
    }
}

/// Ultra-lightweight (`16 × 24` point grid, `< 0.05 ms`) luminance & spatial-edge statistics sampled
/// directly from a `CVPixelBuffer` without GPU or `CIContext` allocations.
///
/// Separates true close-contact lens occlusion (near-zero local gradient, low variance, and narrow
/// `p95 - p05` dynamic span) from dark outdoor night streets (low mean luminance with preserved
/// streetlight / storefront / horizon contrast).
nonisolated struct CameraFrameQualityMetrics: Equatable, Sendable {
    static let gridColumns = 16
    static let gridRows = 24

    /// Mean luma in `0...255`.
    let meanLuma: Double
    /// Population standard deviation of grid luma samples.
    let lumaStdDev: Double
    /// Mean absolute neighbor difference across horizontal and vertical grid edges.
    let meanAbsGradient: Double
    /// `95th - 5th` percentile luma span across the interior grid.
    let contrastSpan: Double

    /// True when ambient light is dark (`meanLuma < 24`) yet real spatial structure / light sources remain.
    var isLowLightWithStructure: Bool {
        meanLuma < 24.0 && (contrastSpan >= 24.0 || meanAbsGradient >= 2.8 || lumaStdDev >= 7.2)
    }

    /// True when frame statistics match a covered lens (pocket, palm, coat, or skin pressed against glass)
    /// and neither YOLO nor mid/far hardware LiDAR sees an open scene ahead.
    func isLikelyLensCovered(hasDetections: Bool, hasOpenLiDAR: Bool) -> Bool {
        guard !hasDetections, !hasOpenLiDAR else { return false }

        // Case 1: Dark occlusion (pocket, coat, palm blocking light).
        // Night alleys with even a faint streetlight or horizon edge exceed `contrastSpan >= 22`
        // or `meanAbsGradient >= 2.8`.
        let isDarkCover = meanLuma < 22.0
            && lumaStdDev < 7.0
            && meanAbsGradient < 2.8
            && contrastSpan < 22.0

        // Case 2: Lit close-contact blur (finger pressed on lens in daylight / indoor light).
        // At 0 mm focus distance, sharp spatial gradients cannot form on the sensor.
        let isBlurredContactCover = meanLuma < 155.0
            && lumaStdDev < 9.5
            && meanAbsGradient < 2.0
            && contrastSpan < 28.0

        return isDarkCover || isBlurredContactCover
    }

    /// Samples an interior `16 × 24` luminance grid from `420f`/`420v` bi-planar YUV or `32BGRA`/`32ARGB` buffers.
    static func sample(pixelBuffer: CVPixelBuffer) -> CameraFrameQualityMetrics? {
        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        guard width >= 4, height >= 4 else { return nil }

        guard CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly) == kCVReturnSuccess else {
            return nil
        }
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        let format = CVPixelBufferGetPixelFormatType(pixelBuffer)
        let cols = min(gridColumns, width)
        let rows = min(gridRows, height)
        var samples = [Double](repeating: 0, count: rows * cols)

        // 5% border inset avoids lens vignette corners and synthetic padding edges.
        let xStart = Double(width) * 0.05
        let xSpan = Double(width) * 0.90
        let yStart = Double(height) * 0.05
        let ySpan = Double(height) * 0.90

        if CVPixelBufferIsPlanar(pixelBuffer), CVPixelBufferGetPlaneCount(pixelBuffer) >= 1 {
            let planeWidth = CVPixelBufferGetWidthOfPlane(pixelBuffer, 0)
            let planeHeight = CVPixelBufferGetHeightOfPlane(pixelBuffer, 0)
            let bytesPerRow = CVPixelBufferGetBytesPerRowOfPlane(pixelBuffer, 0)
            guard planeWidth >= 4, planeHeight >= 4,
                  let base = CVPixelBufferGetBaseAddressOfPlane(pixelBuffer, 0) else {
                return nil
            }
            let ptr = base.assumingMemoryBound(to: UInt8.self)
            let pxStart = Double(planeWidth) * 0.05
            let pxSpan = Double(planeWidth) * 0.90
            let pyStart = Double(planeHeight) * 0.05
            let pySpan = Double(planeHeight) * 0.90

            for r in 0..<rows {
                let fy = rows > 1 ? Double(r) / Double(rows - 1) : 0.5
                let py = max(0, min(planeHeight - 1, Int((pyStart + fy * pySpan).rounded())))
                let rowOffset = py * bytesPerRow
                for c in 0..<cols {
                    let fx = cols > 1 ? Double(c) / Double(cols - 1) : 0.5
                    let px = max(0, min(planeWidth - 1, Int((pxStart + fx * pxSpan).rounded())))
                    samples[r * cols + c] = Double(ptr[rowOffset + px])
                }
            }
        } else {
            let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
            guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return nil }
            let ptr = base.assumingMemoryBound(to: UInt8.self)
            let isARGB = (format == kCVPixelFormatType_32ARGB)

            for r in 0..<rows {
                let fy = rows > 1 ? Double(r) / Double(rows - 1) : 0.5
                let py = max(0, min(height - 1, Int((yStart + fy * ySpan).rounded())))
                let rowOffset = py * bytesPerRow
                for c in 0..<cols {
                    let fx = cols > 1 ? Double(c) / Double(cols - 1) : 0.5
                    let px = max(0, min(width - 1, Int((xStart + fx * xSpan).rounded())))
                    let offset = rowOffset + px * 4
                    let red: Double
                    let green: Double
                    let blue: Double
                    if isARGB {
                        red = Double(ptr[offset + 1])
                        green = Double(ptr[offset + 2])
                        blue = Double(ptr[offset + 3])
                    } else {
                        // Default 32-bit non-planar camera / video path (`kCVPixelFormatType_32BGRA`).
                        blue = Double(ptr[offset])
                        green = Double(ptr[offset + 1])
                        red = Double(ptr[offset + 2])
                    }
                    samples[r * cols + c] = 0.299 * red + 0.587 * green + 0.114 * blue
                }
            }
        }

        return fromGrid(samples: samples, rows: rows, cols: cols)
    }

    /// Computes metrics from a row-major luminance grid (`0...255`), exposed for deterministic unit tests.
    static func fromGrid(samples: [Double], rows: Int, cols: Int) -> CameraFrameQualityMetrics? {
        let count = rows * cols
        guard rows > 0, cols > 0, samples.count == count else { return nil }

        let sum = samples.reduce(0, +)
        let mean = sum / Double(count)

        var varianceSum = 0.0
        for value in samples {
            let diff = value - mean
            varianceSum += diff * diff
        }
        let stdDev = (varianceSum / Double(count)).squareRoot()

        var gradSum = 0.0
        var gradCount = 0
        for r in 0..<rows {
            for c in 0..<cols {
                let current = samples[r * cols + c]
                if c + 1 < cols {
                    gradSum += abs(current - samples[r * cols + (c + 1)])
                    gradCount += 1
                }
                if r + 1 < rows {
                    gradSum += abs(current - samples[(r + 1) * cols + c])
                    gradCount += 1
                }
            }
        }
        let meanGrad = gradCount > 0 ? gradSum / Double(gradCount) : 0.0

        let sorted = samples.sorted()
        let p05 = sorted[max(0, min(count - 1, Int((Double(count - 1) * 0.05).rounded())))]
        let p95 = sorted[max(0, min(count - 1, Int((Double(count - 1) * 0.95).rounded())))]
        let span = max(0, p95 - p05)

        return CameraFrameQualityMetrics(
            meanLuma: mean,
            lumaStdDev: stdDev,
            meanAbsGradient: meanGrad,
            contrastSpan: span
        )
    }

    /// Returns true when hardware LiDAR reports unobstructed mid/far depth (`0.45...5.0 m`) across
    /// at least 25% of central sensor samples—preventing false lens-occlusion alerts in 0-lux dark rooms.
    static func hasOpenHardwareLiDARView(_ depthMap: DepthMap?) -> Bool {
        guard let depthMap,
              depthMap.width >= 4,
              depthMap.height >= 4,
              depthMap.meters.count == depthMap.width * depthMap.height else {
            return false
        }

        let rMin = depthMap.height / 5
        let rMax = max(rMin + 1, (depthMap.height * 4) / 5)
        let cMin = depthMap.width / 5
        let cMax = max(cMin + 1, (depthMap.width * 4) / 5)
        let rStep = max(1, (rMax - rMin) / 8)
        let cStep = max(1, (cMax - cMin) / 8)

        var totalSampled = 0
        var openCount = 0
        var r = rMin
        while r < rMax {
            var c = cMin
            while c < cMax {
                totalSampled += 1
                let d = depthMap.meters[r * depthMap.width + c]
                if d.isFinite && d >= 0.45 && d <= Float(DepthMap.maximumRange) {
                    openCount += 1
                }
                c += cStep
            }
            r += rStep
        }
        return totalSampled > 0 && openCount * 4 >= totalSampled
    }
}

/// Per-frame output from `CameraViewHealthMonitor`.
nonisolated struct CameraViewHealthUpdate: Equatable, Sendable {
    let activeIssue: CameraViewIssue?
    let spokenCoaching: String?
    let isLowLightScene: Bool
    let commit: CameraViewHealthMonitor.Commit?
}

/// Stateful hysteresis & spoken-coaching cooldown tracker for camera occlusion and aiming posture.
///
/// - **Activation hysteresis**: `1.2s` sustained for `.lensCovered`, `1.5s` sustained for angle deviations
///   so brief downward glances at curbs or momentary finger passes never cause false alarms.
/// - **Fast recovery**: clears in `0.30s` (`< 0.4s`) once normal view returns so users receive immediate
///   confirmation that their camera posture is restored.
/// - **Cooldown-gated coaching**: repeats spoken coaching at most once every `10.0s` per issue, with full
///   `SpeechQueue` drop-rollback support.
nonisolated final class CameraViewHealthMonitor {
    nonisolated struct Commit: Equatable, Sendable {
        fileprivate let generation: Int
        fileprivate let issue: CameraViewIssue
        fileprivate let previousSpokenAt: TimeInterval?
    }

    var maxDownwardPitchDegrees: Double = 55.0
    var minUpwardPitchDegrees: Double = -20.0
    var maxSidewaysRollDegrees: Double = 50.0

    var lensCoveredSustainDuration: TimeInterval = 1.2
    var postureSustainDuration: TimeInterval = 1.5
    var recoveryDuration: TimeInterval = 0.30
    var spokenRepeatCooldown: TimeInterval = 10.0

    private(set) var activeIssue: CameraViewIssue?
    private var candidateIssue: CameraViewIssue?
    private var candidateSince: TimeInterval = -.infinity
    private var healthySince: TimeInterval?
    private var lastSpokenAtByIssue: [CameraViewIssue: TimeInterval] = [:]
    private var generation: Int = 0

    init() {}

    func reset() {
        generation &+= 1
        activeIssue = nil
        candidateIssue = nil
        candidateSince = -.infinity
        healthySince = nil
        lastSpokenAtByIssue.removeAll()
    }

    func rollback(_ commit: Commit) {
        guard commit.generation == generation else { return }
        if let previous = commit.previousSpokenAt {
            lastSpokenAtByIssue[commit.issue] = previous
        } else {
            lastSpokenAtByIssue.removeValue(forKey: commit.issue)
        }
    }

    /// Evaluates one frame's pixel statistics, device pose, and active scene context.
    func update(
        metrics: CameraFrameQualityMetrics?,
        gravity: (x: Double, y: Double, z: Double)?,
        rawDetections: [RawDetection],
        hasOpenLiDAR: Bool,
        hasBraille: Bool,
        hasDropOff: Bool,
        hasActiveSignal: Bool,
        canSpeak: Bool,
        now: TimeInterval
    ) -> CameraViewHealthUpdate {
        let isLowLight = metrics?.isLowLightWithStructure ?? false
        let instantaneous = detectInstantaneousIssue(
            metrics: metrics,
            gravity: gravity,
            rawDetections: rawDetections,
            hasOpenLiDAR: hasOpenLiDAR,
            hasBraille: hasBraille,
            hasDropOff: hasDropOff,
            hasActiveSignal: hasActiveSignal
        )

        if let issue = instantaneous {
            healthySince = nil
            if activeIssue == issue {
                candidateIssue = issue
                candidateSince = now
            } else {
                if candidateIssue != issue {
                    candidateIssue = issue
                    candidateSince = now
                }
                let requiredSustain = (issue == .lensCovered) ? lensCoveredSustainDuration : postureSustainDuration
                if now - candidateSince >= requiredSustain {
                    activeIssue = issue
                }
            }
        } else {
            candidateIssue = nil
            candidateSince = -.infinity
            if activeIssue != nil {
                if let since = healthySince {
                    if now - since >= recoveryDuration {
                        activeIssue = nil
                        healthySince = nil
                    }
                } else {
                    healthySince = now
                }
            }
        }

        var spoken: String?
        var commit: Commit?
        if let active = activeIssue, canSpeak,
           let consumed = consumeSpokenCoaching(for: active, now: now) {
            spoken = consumed.message
            commit = consumed.commit
        }

        return CameraViewHealthUpdate(
            activeIssue: activeIssue,
            spokenCoaching: spoken,
            isLowLightScene: isLowLight,
            commit: commit
        )
    }

    /// Claims cooldown-gated spoken coaching for `issue` once higher-priority obstacle/signal
    /// arbitration confirms that `.checkCamera` is the active frame decision.
    func consumeSpokenCoaching(
        for issue: CameraViewIssue,
        now: TimeInterval
    ) -> (message: String, commit: Commit)? {
        guard activeIssue == issue else { return nil }
        let previous = lastSpokenAtByIssue[issue]
        guard previous == nil || now - (previous ?? -.infinity) >= spokenRepeatCooldown else {
            return nil
        }
        lastSpokenAtByIssue[issue] = now
        return (
            message: issue.spokenCoaching,
            commit: Commit(generation: generation, issue: issue, previousSpokenAt: previous)
        )
    }

    /// Convenience overload reading directly from a live `CVPixelBuffer` and optional hardware `DepthMap`.
    func update(
        pixelBuffer: CVPixelBuffer,
        gravity: (x: Double, y: Double, z: Double)?,
        rawDetections: [RawDetection],
        rawLiDAR: DepthMap?,
        hasBraille: Bool,
        hasDropOff: Bool,
        hasActiveSignal: Bool,
        canSpeak: Bool,
        now: TimeInterval
    ) -> CameraViewHealthUpdate {
        let metrics = CameraFrameQualityMetrics.sample(pixelBuffer: pixelBuffer)
        let hasOpenLiDAR = CameraFrameQualityMetrics.hasOpenHardwareLiDARView(rawLiDAR)
        return update(
            metrics: metrics,
            gravity: gravity,
            rawDetections: rawDetections,
            hasOpenLiDAR: hasOpenLiDAR,
            hasBraille: hasBraille,
            hasDropOff: hasDropOff,
            hasActiveSignal: hasActiveSignal,
            canSpeak: canSpeak,
            now: now
        )
    }

    private func detectInstantaneousIssue(
        metrics: CameraFrameQualityMetrics?,
        gravity: (x: Double, y: Double, z: Double)?,
        rawDetections: [RawDetection],
        hasOpenLiDAR: Bool,
        hasBraille: Bool,
        hasDropOff: Bool,
        hasActiveSignal: Bool
    ) -> CameraViewIssue? {
        // 1. Physical lens occlusion takes top precedence among view-health checks.
        if let metrics,
           metrics.isLikelyLensCovered(hasDetections: !rawDetections.isEmpty, hasOpenLiDAR: hasOpenLiDAR) {
            return .lensCovered
        }

        guard let pose = CameraPoseAngles.from(gravity: gravity) else {
            return nil
        }

        // 2. Steep downward pitch at shoes/floor (suppressed while actively inspecting braille blocks or a curb/stair drop-off).
        if pose.pitchDegrees > maxDownwardPitchDegrees {
            if !hasBraille && !hasDropOff {
                return .aimedTooLow
            }
            return nil
        }

        // 3. Extreme upward pitch (e.g. phone lying face-down pointing straight at sky/ceiling).
        let seesOverheadSignalOrSign = hasActiveSignal || rawDetections.contains {
            $0.label == "traffic_light" || $0.label == "traffic_sign"
        }
        if pose.pitchDegrees < -55.0 {
            return seesOverheadSignalOrSign ? nil : .aimedTooHigh
        }

        // 4. Sideways landscape or upside-down roll (invalidates left/right spatial audio & bypass directions).
        if let roll = pose.rollDegrees, abs(roll) > maxSidewaysRollDegrees {
            return .tiltedSideways
        }

        // 5. Moderate upward pitch toward sky/ceiling (`< -20°`), suppressed while checking an overhead signal or sign.
        if pose.pitchDegrees < minUpwardPitchDegrees, !seesOverheadSignalOrSign {
            return .aimedTooHigh
        }

        return nil
    }
}
