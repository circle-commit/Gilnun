//
//  GuidanceDecision.swift
//  Gilnun
//
//  One structured walking decision per live frame. The screen color, the big headline,
//  the haptic pattern, and the guard on generated sentences all follow this value, so
//  voice, vibration, and screen can never disagree because of how a sentence was worded.
//

import Foundation

nonisolated struct GuidanceDecision: Equatable, Sendable {
    enum Action: String, Equatable, Sendable {
        /// Stop walking now: obstacle within a meter, drop-off, or a mover coming at the user.
        case stop
        /// Do not start crossing: red, flashing, or green of unknown age.
        case waitSignal
        /// Something is in the way; the left side of the path is open.
        case bypassLeft
        /// Something is in the way; the right side of the path is open.
        case bypassRight
        /// Something is in the way with no clearly open side.
        case slowDown
        /// Camera lens is covered or device posture cannot see the walking path ahead.
        case checkCamera
        /// The pedestrian light just turned green.
        case crossWithCare
        /// Nothing in the way.
        case proceed
    }

    enum Reason: String, Equatable, Sendable {
        case closeObstacle
        case dropOff
        case barrier
        case approachingMover
        case redSignal
        case flashingSignal
        case uncertainGreen
        case freshGreen
        case hazard
        case viewIssue
        case clear
        case starting
    }

    /// Visual / tactile weight of the decision.
    enum Tone: Int, Comparable, Sendable {
        case calm = 0
        case go = 1
        case caution = 2
        case stop = 3

        static func < (lhs: Tone, rhs: Tone) -> Bool { lhs.rawValue < rhs.rawValue }
    }

    let action: Action
    let reason: Reason
    /// Korean noun of what the decision is about ("차량", "기둥", "내리막 계단").
    var subject: String?
    var position: HorizontalPosition?
    var distance: Double?
    /// Clear distance straight ahead, from the depth corridor, when known.
    var centerClearMeters: Double?
    /// Active camera occlusion or posture issue when `action == .checkCamera`.
    var viewIssue: CameraViewIssue? = nil

    var tone: Tone {
        switch action {
        case .stop:
            return .stop
        case .waitSignal:
            return reason == .uncertainGreen ? .caution : .stop
        case .bypassLeft, .bypassRight, .slowDown, .checkCamera:
            return .caution
        case .crossWithCare:
            return .go
        case .proceed:
            return .calm
        }
    }

    /// Generated (LLM) phrasing is never used for stop or camera-posture coaching decisions.
    var allowsGenerativeRephrase: Bool { tone != .stop && action != .checkCamera }

    static let starting = GuidanceDecision(action: .proceed, reason: .starting)
    static let clear = GuidanceDecision(action: .proceed, reason: .clear)
}

/// Everything the decision is made from, for one analyzed frame.
nonisolated struct GuidanceDecisionInput {
    /// Detections sorted by guidance priority (riskiest first).
    var detections: [SceneDetection] = []
    var closeObstacle: CloseObstacle?
    var dropOff: GroundDropOff?
    var corridor: DepthCorridorProfile?
    var signal: PedestrianSignalVisualState?
    /// The sentence spoken this frame starts with a stop warning (depth obstacle, barrier, or drop-off).
    var isStopWarning = false
    /// The sentence spoken this frame warns of a mover coming at the user (in line or crossing in).
    var isApproachWarning = false
    var voiceUrgency: RiskLevel = .low
    /// Sustained camera lens occlusion or severe aiming tilt (`CameraViewHealthMonitor`).
    var viewIssue: CameraViewIssue? = nil
    /// Visual staircase hazard detected by `NavigationLandmarkTracker` (`stairs`, active on non-LiDAR iPhones too).
    var visualStairs: VisualStairsHazard? = nil
}

nonisolated extension GuidanceDecisionInput {
    /// The decision input for one analyzed live frame plus the tracked crosswalk signal.
    init(
        result: LiveSceneResult,
        signal: PedestrianSignalVisualState?,
        viewIssue: CameraViewIssue? = nil,
        visualStairs: VisualStairsHazard? = nil
    ) {
        self.init(
            detections: result.detections,
            closeObstacle: result.closeObstacle,
            dropOff: result.groundDropOff,
            corridor: result.corridorProfile,
            signal: signal,
            isStopWarning: result.isStopWarning,
            isApproachWarning: result.isInLineApproach || result.withoutCrossing != nil,
            voiceUrgency: result.voiceGuide.isEmpty ? .low : result.voiceUrgency,
            viewIssue: viewIssue,
            visualStairs: visualStairs
        )
    }
}

nonisolated enum GuidanceDecisionResolver {
    /// Display risk at which a detected object counts as being in the way.
    static let hazardDisplayRisk = 55
    /// Display risk at which a moving object coming at the user means stop.
    static let moverStopDisplayRisk = 85

    /// The decision for this frame alone, in strict safety priority order.
    static func resolve(_ input: GuidanceDecisionInput) -> GuidanceDecision {
        let center = input.corridor?.centerClearMeters
        let top = input.detections.first
        let topRisk = top.map(GuidanceRules.displayRisk) ?? 0

        // 1. Drop-off or visual staircase close ahead.
        if let drop = input.dropOff, drop.distance < 1.2 || (drop.kind == .stairsDown && drop.distance < 1.8) {
            return GuidanceDecision(
                action: .stop, reason: .dropOff,
                subject: drop.kind == .stairsDown ? "내리막 계단" : "단차",
                position: .center, distance: drop.distance, centerClearMeters: center
            )
        }
        if let stairs = input.visualStairs, stairs.isImmediateStop {
            return GuidanceDecision(
                action: .stop, reason: .dropOff,
                subject: "계단",
                position: stairs.position, distance: stairs.distanceMeters, centerClearMeters: center
            )
        }

        // 2. Something solid within a meter (LiDAR or fused depth), or a spoken stop warning.
        if let obstacle = input.closeObstacle, obstacle.distance < 1.0 {
            return GuidanceDecision(
                action: .stop, reason: .closeObstacle,
                subject: matchingLabel(for: obstacle, in: input.detections)
                    ?? (obstacle.isHeadHeight ? "머리 높이 장애물" : "장애물"),
                position: .center, distance: obstacle.distance, centerClearMeters: center
            )
        }
        if let barrier = input.corridor?.unclassifiedBarrier, barrier.distanceMeters < 1.10 {
            return GuidanceDecision(
                action: .stop, reason: .barrier,
                subject: barrier.shortLabel, position: barrier.position,
                distance: barrier.distanceMeters, centerClearMeters: center
            )
        }
        if input.isStopWarning {
            return GuidanceDecision(
                action: .stop, reason: .closeObstacle,
                subject: top?.koreanLabel ?? "장애물", position: top?.position ?? .center,
                distance: input.closeObstacle?.distance ?? top?.distanceMeters, centerClearMeters: center
            )
        }

        // 3. A mover coming at the user.
        if let top {
            let isMover = !GuidanceRules.isFixed(top.label)
            let isComing = top.approaching || top.crossing
            let spokenCriticalApproach = input.isApproachWarning && input.voiceUrgency == .critical
            if isMover && ((isComing && topRisk >= moverStopDisplayRisk) || spokenCriticalApproach) {
                return GuidanceDecision(
                    action: .stop, reason: .approachingMover,
                    subject: top.koreanLabel, position: top.position,
                    distance: top.distanceMeters, centerClearMeters: center
                )
            }
        }

        // 4. Crosswalk signal that says do not start crossing.
        switch input.signal {
        case .red?:
            return GuidanceDecision(action: .waitSignal, reason: .redSignal, subject: "보행 신호", centerClearMeters: center)
        case .flashingGreen?:
            return GuidanceDecision(action: .waitSignal, reason: .flashingSignal, subject: "보행 신호", centerClearMeters: center)
        case .midPhaseGreen?:
            return GuidanceDecision(action: .waitSignal, reason: .uncertainGreen, subject: "보행 신호", centerClearMeters: center)
        case .freshGreen?, nil:
            break
        }

        // 5. Something in the way: steer toward the open side when the depth corridor shows one.
        if let hazard = hazardSubject(input: input, top: top, topRisk: topRisk) {
            let action: GuidanceDecision.Action
            if hazard.reason == .dropOff {
                action = .slowDown
            } else {
                let bypass = input.corridor?.safeBypass ?? .straight
                switch bypass {
                case .left:  action = .bypassLeft
                case .right: action = .bypassRight
                case .blocked:
                    action = topRisk >= moverStopDisplayRisk ? .stop : .slowDown
                case .straight:
                    action = .slowDown
                }
            }
            return GuidanceDecision(
                action: action, reason: hazard.reason,
                subject: hazard.subject, position: hazard.position,
                distance: hazard.distance, centerClearMeters: center
            )
        }

        // 6. Fresh green with nothing in the way.
        if input.signal == .freshGreen {
            return GuidanceDecision(action: .crossWithCare, reason: .freshGreen, subject: "보행 신호", centerClearMeters: center)
        }

        // 7. Camera view blocked or aimed away from the walking path (prevents false-safe "앞길이 비어 있습니다").
        if let issue = input.viewIssue {
            return GuidanceDecision(
                action: .checkCamera,
                reason: .viewIssue,
                subject: issue.shortSubject,
                viewIssue: issue
            )
        }

        var clear = GuidanceDecision.clear
        clear.centerClearMeters = center
        return clear
    }

    private static func hazardSubject(
        input: GuidanceDecisionInput,
        top: SceneDetection?,
        topRisk: Int
    ) -> (reason: GuidanceDecision.Reason, subject: String, position: HorizontalPosition, distance: Double?)? {
        if let top, topRisk >= hazardDisplayRisk {
            return (.hazard, top.koreanLabel, top.position, top.distanceMeters)
        }
        if let barrier = input.corridor?.unclassifiedBarrier {
            return (.barrier, barrier.shortLabel, barrier.position, barrier.distanceMeters)
        }
        if let obstacle = input.closeObstacle {
            return (.closeObstacle, obstacle.isHeadHeight ? "머리 높이 장애물" : "장애물", .center, obstacle.distance)
        }
        if let drop = input.dropOff {
            return (.dropOff, drop.kind == .stairsDown ? "내리막 계단" : "단차", .center, drop.distance)
        }
        if let stairs = input.visualStairs {
            return (.dropOff, "계단", stairs.position, stairs.distanceMeters)
        }
        return nil
    }

    /// A detection across the middle of the frame at about the obstacle's distance names it.
    private static func matchingLabel(for obstacle: CloseObstacle, in detections: [SceneDetection]) -> String? {
        detections.first { detection in
            guard let meters = detection.distanceMeters, abs(meters - obstacle.distance) <= 0.4 else { return false }
            return detection.position == .center || GuidanceRules.reachesPath(detection)
        }?.koreanLabel
    }
}

/// Keeps the decision from flickering: escalation is instant, a lower decision only takes over
/// once the higher one has not been seen for its hold time.
nonisolated struct GuidanceDecisionStabilizer {
    var stopHold: TimeInterval = 1.5
    var cautionHold: TimeInterval = 1.0

    private(set) var current: GuidanceDecision = .starting
    private var lastSeenAtCurrentTone: TimeInterval = -.infinity

    init(stopHold: TimeInterval = 1.5, cautionHold: TimeInterval = 1.0) {
        self.stopHold = stopHold
        self.cautionHold = cautionHold
    }

    mutating func reset() {
        current = .starting
        lastSeenAtCurrentTone = -.infinity
    }

    @discardableResult
    mutating func update(_ raw: GuidanceDecision, now: TimeInterval) -> GuidanceDecision {
        if current.reason == .starting || raw.tone >= current.tone {
            current = raw
            lastSeenAtCurrentTone = now
            return current
        }
        let hold: TimeInterval
        switch current.tone {
        case .stop:
            hold = stopHold
        case .caution:
            // `CameraViewHealthMonitor` already applies a 0.30s clear window before releasing `.checkCamera`,
            // so drop immediately here to deliver `< 0.4s` posture-recovery feedback.
            hold = (current.action == .checkCamera) ? 0 : cautionHold
        case .go, .calm:
            hold = 0
        }
        if now - lastSeenAtCurrentTone >= hold {
            current = raw
            lastSeenAtCurrentTone = now
        }
        return current
    }
}

/// Fixed on-screen wording for each decision: the same situation always reads the same way.
nonisolated enum GuidanceDecisionCopy {
    static func badge(for d: GuidanceDecision) -> String? {
        switch d.reason {
        case .dropOff where d.action == .stop:
            if d.subject == "내리막 계단" { return "내리막 계단" }
            if d.subject == "계단" { return "계단 정지" }
            return "단차 정지"
        case .dropOff:
            return (d.subject == "계단" || d.subject == "내리막 계단") ? "계단 주의" : "단차 주의"
        case .redSignal:      return "정지 신호"
        case .flashingSignal: return "점멸 신호"
        case .uncertainGreen: return "신호 주의"
        case .freshGreen:     return "초록 신호"
        case .viewIssue:      return "시야 확인"
        default: break
        }
        if d.action == .checkCamera {
            return "시야 확인"
        }
        switch d.tone {
        case .stop:    return "정지"
        case .caution: return "주의"
        case .go:      return "초록 신호"
        case .calm:    return nil
        }
    }

    static func headline(for d: GuidanceDecision) -> String {
        switch d.action {
        case .stop:
            return "멈춰 주세요"
        case .waitSignal:
            return d.reason == .redSignal ? "기다려 주세요" : "다음 신호를 기다려 주세요"
        case .bypassLeft:
            return "왼편으로 비켜 가세요"
        case .bypassRight:
            return "오른편으로 비켜 가세요"
        case .slowDown:
            return "천천히 걸어 주세요"
        case .checkCamera:
            switch d.viewIssue {
            case .lensCovered:
                return "카메라가 가려져 있어요"
            case .aimedTooLow:
                return "휴대폰을 조금 들어 주세요"
            case .aimedTooHigh:
                return "휴대폰을 조금 내려 주세요"
            case .tiltedSideways:
                return "휴대폰을 세로로 세워 주세요"
            case nil:
                return "카메라 방향을 확인해 주세요"
            }
        case .crossWithCare:
            return "좌우 확인 후 건너세요"
        case .proceed:
            return d.reason == .starting ? "주변 안내를 준비하고 있습니다" : "앞길이 비어 있습니다"
        }
    }

    static func metadata(for d: GuidanceDecision) -> String {
        switch d.reason {
        case .redSignal:      return "횡단보도 적색 신호"
        case .flashingSignal: return "횡단보도 녹색 점멸"
        case .uncertainGreen: return "켜진 시점을 모르는 초록불"
        case .freshGreen:     return "방금 초록불로 바뀜 · 차 소리 확인"
        case .viewIssue:
            switch d.viewIssue {
            case .lensCovered:    return "렌즈 가림 감지"
            case .aimedTooLow:    return "카메라 각도 낮음"
            case .aimedTooHigh:   return "카메라 각도 높음"
            case .tiltedSideways: return "카메라 가로 기울어짐"
            case nil:             return d.subject ?? "카메라 시야 확인"
            }
        case .starting:       return "카메라 준비 중"
        case .clear:
            if let m = d.centerClearMeters, m >= 2.6 {
                return String(format: "전방 %.1fm 열림", min(5.0, m))
            }
            return "전방 보행로 열림"
        default:
            break
        }
        var parts: [String] = []
        if let subject = d.subject {
            if let position = d.position {
                parts.append("\(position.koreanName) \(subject)")
            } else {
                parts.append(subject)
            }
        }
        if let meters = d.distance {
            parts.append(String(format: "%.1fm", meters))
        }
        switch d.action {
        case .bypassLeft:  parts.append("좌측 여유")
        case .bypassRight: parts.append("우측 여유")
        default: break
        }
        return parts.isEmpty ? "전방 확인 중" : parts.joined(separator: " · ")
    }

    /// Quiet fallback subtitle when a non-calm decision is held on screen after the spoken sentence clears.
    static func steadyDetail(for d: GuidanceDecision) -> String {
        switch d.reason {
        case .redSignal:
            return "보행 신호가 빨간불이에요. 기다려 주세요."
        case .flashingSignal:
            return "초록불이 깜빡여요. 다음 신호를 기다려 주세요."
        case .uncertainGreen:
            return "언제 켜졌는지 몰라요. 다음 신호가 더 안전해요."
        case .freshGreen:
            return "초록불로 바뀌었어요. 차 소리를 확인하고 건너세요."
        case .viewIssue:
            switch d.viewIssue {
            case .lensCovered:
                return "렌즈 앞을 손이나 옷이 가리고 있는지 확인해 주세요."
            case .aimedTooLow:
                return "카메라가 발밑 바닥만 비추고 있어요."
            case .aimedTooHigh:
                return "카메라가 하늘이나 천장 쪽을 향하고 있어요."
            case .tiltedSideways:
                return "기기가 옆으로 기울어져 좌우 방향 안내가 어긋날 수 있어요."
            case nil:
                return "앞길이 보이도록 카메라 방향을 맞춰 주세요."
            }
        case .dropOff:
            let noun = d.subject ?? "단차"
            let josa = subjectJosa(for: noun)
            if let m = d.distance {
                return String(format: "전방 약 %.1f미터 앞에 %@%@ 있어요.", m, noun, josa)
            }
            return "바로 앞에 \(noun)\(josa) 있어요."
        default:
            if let subject = d.subject {
                let josa = subjectJosa(for: subject)
                let pos = d.position.map { "\($0.koreanName)에 " } ?? "앞쪽에 "
                if let m = d.distance {
                    return String(format: "%@약 %.1f미터 %@%@ 감지돼요.", pos, m, subject, josa)
                }
                return "\(pos)\(subject)\(josa) 감지돼요."
            }
            return ""
        }
    }

    private static func subjectJosa(for word: String) -> String {
        guard let last = word.unicodeScalars.last else { return "이" }
        let v = last.value
        guard v >= 0xAC00, v <= 0xD7A3 else { return "이" }
        return ((v - 0xAC00) % 28 == 0) ? "가" : "이"
    }

    /// Spoken summary when the user single-taps the screen and no recent spoken guide is active.
    static func spokenSummary(for d: GuidanceDecision) -> String {
        switch d.reason {
        case .starting:
            return "카메라와 비전 모델을 준비하고 있어요."
        case .clear:
            return "전방 보행로가 깨끗해요."
        default:
            let head = headline(for: d)
            let detail = steadyDetail(for: d)
            if detail.isEmpty || detail.contains(head) {
                return detail.isEmpty ? "\(head)." : detail
            }
            return "\(head). \(detail)"
        }
    }

    /// A generated sentence that tells the user to move toward the side the decision did not choose,
    /// or claims the way is clear during an alert, is replaced by the template sentence.
    static func conflicts(_ sentence: String, with d: GuidanceDecision) -> Bool {
        let towardLeft = ["왼쪽으로 피", "왼쪽으로 돌", "왼쪽으로 비켜", "왼편으로 이동", "왼편으로 비켜", "왼쪽으로 이동"]
        let towardRight = ["오른쪽으로 피", "오른쪽으로 돌", "오른쪽으로 비켜", "오른편으로 이동", "오른편으로 비켜", "오른쪽으로 이동"]
        let allClear = ["장애물이 없", "깨끗해요", "아무것도 없", "그대로 직진"]
        switch d.action {
        case .bypassLeft:
            return towardRight.contains(where: sentence.contains)
        case .bypassRight:
            return towardLeft.contains(where: sentence.contains)
        case .stop, .waitSignal, .slowDown, .checkCamera:
            return allClear.contains(where: sentence.contains)
        case .crossWithCare, .proceed:
            return false
        }
    }
}
