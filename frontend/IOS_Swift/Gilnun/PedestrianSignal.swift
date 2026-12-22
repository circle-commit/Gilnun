import CoreGraphics
import CoreImage
import Foundation

/// Which lamp of a vertical Korean pedestrian signal is lit.
nonisolated enum SignalLamp: String, Equatable {
    case red
    case green
    /// Neither lamp is lit, as between green flashes before turning red.
    case dark
    case unknown
}

/// Confirmed pedestrian-signal state shown on the high-contrast assistive UI and announced by speech.
///
/// Always paired with distinct shape stamps and Korean action copy so low-vision or color-blind
/// pedestrians never rely on red/green color alone.
nonisolated enum PedestrianSignalVisualState: Equatable {
    /// Standing red lamp confirmed: do not cross.
    case red
    /// Seen turning from confirmed red to green: check for car sounds before crossing.
    case freshGreen
    /// First seen already green (remaining crossing time unknown): waiting for next cycle is safer.
    case midPhaseGreen
    /// Green lamp flashing on/off: do not start crossing.
    case flashingGreen

    var badgeText: String {
        switch self {
        case .red:           return "■ 신호 빨간불"
        case .flashingGreen: return "▲ 초록불 점멸"
        case .freshGreen:    return "● 신호 초록불"
        case .midPhaseGreen: return "▲ 초록불 주의"
        }
    }

    var heroHeadline: String {
        switch self {
        case .red:           return "빨간불 대기"
        case .flashingGreen: return "초록불 점멸 대기"
        case .freshGreen:    return "초록불 · 차 소리 확인"
        case .midPhaseGreen: return "초록불 · 다음 신호 권장"
        }
    }

    var heroSubtitle: String {
        switch self {
        case .red:
            return "보행 신호가 빨간불이에요. 기다려 주세요."
        case .flashingGreen:
            return "초록불이 깜빡여요. 다음 신호를 기다려 주세요."
        case .freshGreen:
            return "초록불로 바뀌었어요. 차 소리를 확인하고 건너세요."
        case .midPhaseGreen:
            return "언제 켜졌는지 몰라요. 다음 신호가 더 안전해요."
        }
    }

    /// Minimum display risk floor so a red or flashing crosswalk never shows as "직진 안전 (CLEAR)".
    var minimumDisplayRisk: Int {
        switch self {
        case .red, .flashingGreen:
            return 85
        case .midPhaseGreen:
            return 60
        case .freshGreen:
            return 0
        }
    }
}

/// Active pedestrian signal snapshot published to the UI.
nonisolated struct ActivePedestrianSignal: Equatable {
    let state: PedestrianSignalVisualState
    /// Normalized (0...1) bounding box in upright portrait frame coordinates.
    let rect: CGRect
}

/// Reads the pedestrian traffic signal across the street from `traffic_light` detections.
///
/// iOS counterpart of Android `PedestrianSignalReader` (`PedestrianSignal.kt`). Korean pedestrian
/// signals are vertical housings with a red standing figure on top and a green/cyan walking figure
/// below, whereas vehicle signals are horizontal, so only tall boxes ahead of the user are read.
nonisolated enum PedestrianSignalReader {
    /// Pedestrian signal boxes are roughly twice as tall as wide; vehicle signals are wide.
    static let minimumAspect = 1.6
    static let minimumConfidence = 0.35
    /// Smaller boxes have too few pixels to read the lit lamp reliably.
    static let minimumHeightRatio = 0.025
    /// Signals across a wide crosswalk often sit somewhat left or right of center.
    static let maximumCenterOffset = 0.4
    /// Minimum fraction of a half-housing's pixels that must glow in the lamp's color.
    static let litShare = 0.06
    /// How much brighter in its color the lit half must be than the opposite half (rejects night halo).
    static let dominance = 3.0

    /// Picks the primary pedestrian signal the user is facing: tall, confident, reasonably centered,
    /// and largest by area when more than one is visible.
    static func mainSignal(in detections: [RawDetection], frameWidth: Double, frameHeight: Double) -> RawDetection? {
        guard frameWidth > 0, frameHeight > 0 else { return nil }
        return detections
            .filter { $0.label == "traffic_light" && $0.confidence >= minimumConfidence }
            .filter { detection in
                let box = detection.bbox
                let width = box.x2 - box.x1
                let height = box.y2 - box.y1
                return width > 0
                    && height / width >= minimumAspect
                    && height >= frameHeight * minimumHeightRatio
                    && abs(box.centerX / frameWidth - 0.5) <= maximumCenterOffset
            }
            .max { $0.bbox.area < $1.bbox.area }
    }

    /// Renders only the cropped `box` region of an upright `CIImage` into a tiny RGBA8 buffer and
    /// determines which lamp is lit. Avoids copying the full 1080x1920 camera frame to CPU memory.
    static func read(
        in frame: CIImage,
        box: BoundingBox,
        context: CIContext,
        colorSpace: CGColorSpace
    ) -> SignalLamp {
        let extent = frame.extent
        let frameWidth = Int(extent.width.rounded())
        let frameHeight = Int(extent.height.rounded())
        guard frameWidth > 0, frameHeight > 0 else { return .unknown }

        let left = max(0, Int(box.x1.rounded(.down)))
        let right = min(frameWidth, Int(box.x2.rounded(.down)))
        let top = max(0, Int(box.y1.rounded(.down)))
        let bottom = min(frameHeight, Int(box.y2.rounded(.down)))
        let cropWidth = right - left
        let cropHeight = bottom - top
        if cropWidth < 3 || cropHeight < 6 {
            return .unknown
        }

        // `box` uses top-left pixel coordinates; Core Image's extent uses bottom-left coordinates.
        // `CIContext.render(toBitmap:)` writes row 0 as the top edge of `ciBounds`.
        let ciBounds = CGRect(
            x: extent.minX + CGFloat(left),
            y: extent.maxY - CGFloat(bottom),
            width: CGFloat(cropWidth),
            height: CGFloat(cropHeight)
        )
        let rowBytes = cropWidth * 4
        var rgba = [UInt8](repeating: 0, count: rowBytes * cropHeight)
        context.render(
            frame,
            toBitmap: &rgba,
            rowBytes: rowBytes,
            bounds: ciBounds,
            format: .RGBA8,
            colorSpace: colorSpace
        )

        let localBox = BoundingBox(x1: 0, y1: 0, x2: Double(cropWidth), y2: Double(cropHeight))
        return read(rgba: rgba, width: cropWidth, height: cropHeight, box: localBox)
    }

    /// Reads which lamp is lit inside `box` from a top-left RGBA8 pixel buffer (`4 * width * height` bytes).
    static func read(rgba: [UInt8], width frameWidth: Int, height frameHeight: Int, box: BoundingBox) -> SignalLamp {
        guard frameWidth > 0, frameHeight > 0, rgba.count >= frameWidth * frameHeight * 4 else {
            return .unknown
        }
        let left = max(0, Int(box.x1.rounded(.down)))
        let right = min(frameWidth, Int(box.x2.rounded(.down)))
        let top = max(0, Int(box.y1.rounded(.down)))
        let bottom = min(frameHeight, Int(box.y2.rounded(.down)))
        if right - left < 3 || bottom - top < 6 {
            return .unknown
        }

        let middle = (top + bottom) / 2
        let redOnTop = glowShare(rgba: rgba, frameWidth: frameWidth, left: left, right: right, top: top, bottom: middle, predicate: isRedGlow)
        let greenBelow = glowShare(rgba: rgba, frameWidth: frameWidth, left: left, right: right, top: middle, bottom: bottom, predicate: isGreenGlow)
        let redBelow = glowShare(rgba: rgba, frameWidth: frameWidth, left: left, right: right, top: middle, bottom: bottom, predicate: isRedGlow)
        let greenOnTop = glowShare(rgba: rgba, frameWidth: frameWidth, left: left, right: right, top: top, bottom: middle, predicate: isGreenGlow)

        let red = redOnTop >= litShare && redOnTop >= redBelow * dominance
        let green = greenBelow >= litShare && greenBelow >= greenOnTop * dominance
        let misplaced = (redBelow >= litShare && !red) || (greenOnTop >= litShare && !green)

        if misplaced {
            return .unknown
        }
        if red && !green {
            return .red
        }
        if green && !red {
            return .green
        }
        if !red && !green && max(redOnTop, redBelow) < litShare / 3 && max(greenBelow, greenOnTop) < litShare / 3 {
            return .dark
        }
        return .unknown
    }

    private static func glowShare(
        rgba: [UInt8],
        frameWidth: Int,
        left: Int,
        right: Int,
        top: Int,
        bottom: Int,
        predicate: (UInt8, UInt8, UInt8) -> Bool
    ) -> Double {
        var lit = 0
        var total = 0
        for y in top..<bottom {
            let rowBase = y * frameWidth
            for x in left..<right {
                total += 1
                let offset = (rowBase + x) * 4
                if predicate(rgba[offset], rgba[offset + 1], rgba[offset + 2]) {
                    lit += 1
                }
            }
        }
        return total == 0 ? 0.0 : Double(lit) / Double(total)
    }

    /// Bright, saturated red lamp or its night halo.
    static func isRedGlow(r: UInt8, g: UInt8, b: UInt8) -> Bool {
        let rd = Double(r)
        let gd = Double(g)
        let bd = Double(b)
        return rd >= 150 && rd >= gd * 1.7 && rd >= bd * 1.5
    }

    /// Bright green to cyan-green: Korean pedestrian walk lamps lean toward blue-green.
    static func isGreenGlow(r: UInt8, g: UInt8, b: UInt8) -> Bool {
        let rd = Double(r)
        let gd = Double(g)
        let bd = Double(b)
        return gd >= 130 && gd >= rd * 1.5 && gd >= bd * 0.8
    }
}

/// Spoken change of a pedestrian signal, paired with rollback state for `GuidanceSpeechQueue`.
nonisolated struct SignalAnnouncement: Equatable {
    let message: String
    let state: PedestrianSignalVisualState
}

/// Turns noisy per-frame lamp readings into rare, safety-gated spoken announcements.
///
/// Safety rules (a false "safe to cross" is the worst error the app can make):
/// - A state is spoken only after multiple agreeing frames across `>= 0.4s`, and only on change.
/// - Green never says "go": even after seeing red turn to green, it tells the user to check car sounds.
/// - A green first seen mid-phase or flashing tells the user to wait for the next signal cycle.
/// - If `SpeechQueue` drops or cuts off the sentence (`rollback`), the announcement state is restored
///   so the next frame announces it again without losing whether green was seen turning from red.
nonisolated final class PedestrianSignalTracker {
    nonisolated struct Commit: Equatable {
        fileprivate let id: Int
        fileprivate let previousAnnounced: SignalLamp?
        fileprivate let previousAnnouncedFlashing: Bool
        fileprivate let previousLastConfirmed: SignalLamp?
        fileprivate let previousVisualState: PedestrianSignalVisualState?
    }

    private struct Reading {
        let time: TimeInterval
        let lamp: SignalLamp
    }

    static let window: TimeInterval = 3.0
    static let confirmWindow: TimeInterval = 1.2
    static let confirmCount = 3
    static let minimumSpan: TimeInterval = 0.4
    /// Green-dark-green-dark: 3 transitions = 2 flashes.
    static let flashSwitches = 3
    static let forgetAfter: TimeInterval = 5.0

    private var readings: [Reading] = []
    private var announced: SignalLamp?
    private var announcedFlashing = false
    /// Last confirmed state before the pending announcement, used to distinguish a fresh green
    /// (seen turning from red) from one first encountered mid-phase.
    private var lastConfirmed: SignalLamp?
    private var lastSeenAt: TimeInterval = -.infinity
    private var nextCommitID = 1
    private(set) var lastCommit: Commit?
    private(set) var visualState: PedestrianSignalVisualState?

    init() {}

    func reset() {
        readings.removeAll()
        announced = nil
        announcedFlashing = false
        lastConfirmed = nil
        lastSeenAt = -.infinity
        lastCommit = nil
        visualState = nil
    }

    /// Undoes an announcement that was dropped or preempted before being heard.
    /// Does nothing if a newer announcement or `reset()` has already superseded `commit`.
    func rollback(_ commit: Commit) {
        guard lastCommit?.id == commit.id else { return }
        announced = commit.previousAnnounced
        announcedFlashing = commit.previousAnnouncedFlashing
        lastConfirmed = commit.previousLastConfirmed
        visualState = commit.previousVisualState
        lastCommit = nil
    }

    /// Updates the tracker with the current frame's lamp reading (`nil` when no pedestrian signal is in view).
    ///
    /// - Parameter canSpeak: `false` on a frame where an immediate collision/stop warning takes priority;
    ///   readings are still recorded, and any new state change will be announced on the next clear frame.
    func update(lamp: SignalLamp?, now: TimeInterval, canSpeak: Bool = true) -> SignalAnnouncement? {
        guard let lamp else {
            if now - lastSeenAt > Self.forgetAfter {
                reset()
            }
            return nil
        }

        lastSeenAt = now
        readings.append(Reading(time: now, lamp: lamp))
        while let first = readings.first, now - first.time > Self.window {
            readings.removeFirst()
        }

        if isFlashingGreen() {
            visualState = .flashingGreen
            guard !announcedFlashing, canSpeak else { return nil }
            let commit = makeCommit()
            announcedFlashing = true
            announced = .green
            lastConfirmed = .green
            lastCommit = commit
            return SignalAnnouncement(
                message: "보행 신호 초록불이 깜빡여요. 건너지 말고 다음 신호를 기다려 주세요.",
                state: .flashingGreen
            )
        }

        guard let confirmed = confirmedLamp(now: now) else { return nil }
        if confirmed == announced {
            if lastConfirmed == nil {
                lastConfirmed = confirmed
            }
            return nil
        }

        let previous = lastConfirmed
        if confirmed == .red {
            // Remember confirmed red immediately even if speech is deferred by a collision warning,
            // so a red -> green change right afterwards is still recognized as a fresh green.
            lastConfirmed = .red
        }

        let nextVisual: PedestrianSignalVisualState
        let message: String
        switch confirmed {
        case .red:
            nextVisual = .red
            message = "보행 신호가 빨간불이에요. 기다려 주세요."
        case .green:
            if previous == .red {
                nextVisual = .freshGreen
                message = "보행 신호가 초록불로 바뀌었어요. 차 소리를 확인하고 건너세요."
            } else {
                nextVisual = .midPhaseGreen
                message = "보행 신호가 초록불이에요. 언제 켜졌는지 몰라요. 다음 신호를 기다리면 더 안전해요."
            }
        case .dark, .unknown:
            return nil
        }

        visualState = nextVisual
        guard canSpeak else { return nil }

        let commit = Commit(
            id: nextCommitID,
            previousAnnounced: announced,
            previousAnnouncedFlashing: announcedFlashing,
            previousLastConfirmed: previous,
            previousVisualState: lastCommit?.previousVisualState
        )
        nextCommitID += 1
        lastConfirmed = confirmed
        announced = confirmed
        announcedFlashing = false
        lastCommit = commit
        return SignalAnnouncement(message: message, state: nextVisual)
    }

    private func makeCommit() -> Commit {
        defer { nextCommitID += 1 }
        return Commit(
            id: nextCommitID,
            previousAnnounced: announced,
            previousAnnouncedFlashing: announcedFlashing,
            previousLastConfirmed: lastConfirmed,
            previousVisualState: visualState
        )
    }

    private func confirmedLamp(now: TimeInterval) -> SignalLamp? {
        let recent = readings.filter { now - $0.time <= Self.confirmWindow }
        guard recent.count >= Self.confirmCount, let lamp = recent.last?.lamp else { return nil }
        guard lamp == .red || lamp == .green else { return nil }

        let agreeing = recent.filter { $0.lamp == lamp }
        guard let first = agreeing.first, let last = agreeing.last else { return nil }
        let span = last.time - first.time
        if agreeing.count >= recent.count - 1 && agreeing.count >= Self.confirmCount && span >= Self.minimumSpan {
            return lamp
        }
        return nil
    }

    private func isFlashingGreen() -> Bool {
        var switches = 0
        var previous: SignalLamp?
        for reading in readings where reading.lamp == .green || reading.lamp == .dark {
            if let previous, reading.lamp != previous {
                switches += 1
            }
            previous = reading.lamp
        }
        return switches >= Self.flashSwitches && readings.contains { $0.lamp == .green }
    }
}
