import Foundation

/// User-selectable Korean TTS speaking speed presets (`AVSpeechUtterance.rate`).
nonisolated enum VoiceSpeechRatePreset: String, CaseIterable, Codable, Equatable, Sendable {
    case slow = "slow"
    case normal = "normal"
    case fast = "fast"
    case veryFast = "very_fast"

    var koreanTitle: String {
        switch self {
        case .slow:     return "느리게"
        case .normal:   return "보통"
        case .fast:     return "빠르게"
        case .veryFast: return "매우 빠르게"
        }
    }

    /// `AVSpeechUtterance.rate` calibrated for iOS Korean neural voices (`AVSpeechUtteranceDefaultSpeechRate == 0.50`).
    var utteranceRate: Float {
        switch self {
        case .slow:     return 0.44
        case .normal:   return 0.50
        case .fast:     return 0.57
        case .veryFast: return 0.64
        }
    }

    /// Relative speaking-time scale factor (`1.0` at `.normal`), used for simulator silent-speech pacing.
    var durationScale: Double {
        Double(0.50 / utteranceRate)
    }
}

/// User-selectable spoken guidance verbosity for live walking alerts.
nonisolated enum VoiceBriefingStyle: String, CaseIterable, Codable, Equatable, Sendable {
    /// Warm, conversational 1–2 sentence guidance with varied Korean phrasing.
    case natural = "natural"
    /// High-density keyword briefing (`"오른쪽 입간판 1.8미터, 왼쪽 열림."`) for brisk / experienced walkers.
    case concise = "concise"

    var koreanTitle: String {
        switch self {
        case .natural: return "자연어 상세"
        case .concise: return "짧은 키워드"
        }
    }

    var koreanExample: String {
        switch self {
        case .natural:
            return "예: 오른편 두세 걸음 앞에 입간판이 놓여 있어요. 왼쪽 통로로 비켜 걸으세요."
        case .concise:
            return "예: 오른쪽 입간판 1.8미터, 왼쪽 열림."
        }
    }

    func previewUtterance(rate: VoiceSpeechRatePreset) -> String {
        switch self {
        case .natural:
            return "\(rate.koreanTitle) 속도로 자연스럽게 길 안내를 들려 드립니다."
        case .concise:
            return "\(rate.koreanTitle), 오른쪽 입간판 1.8미터, 왼쪽 열림."
        }
    }
}

/// Immutable snapshot of active voice speed and briefing-style preferences.
nonisolated struct VoiceGuidancePreferences: Equatable, Sendable {
    var speechRate: VoiceSpeechRatePreset
    var briefingStyle: VoiceBriefingStyle
    /// True once the user explicitly chooses a rate inside Gilnun Settings (so iOS VoiceOver's global
    /// speaking rate does not silently override the user's explicit Gilnun speed choice).
    var hasExplicitSpeechRate: Bool

    static let `default` = VoiceGuidancePreferences(
        speechRate: .normal,
        briefingStyle: .natural,
        hasExplicitSpeechRate: false
    )
}

/// Lock-cached, zero-I/O-per-frame store for voice speed and concise briefing preferences.
nonisolated enum VoiceGuidanceSettingsStore {
    static let speechRateKey = "GilnunVoiceSpeechRatePreset"
    static let briefingStyleKey = "GilnunVoiceBriefingStyle"

    private static let lock = NSLock()
    private nonisolated(unsafe) static var cached: VoiceGuidancePreferences?

    static func current() -> VoiceGuidancePreferences {
        lock.withLock {
            if let cached {
                return cached
            }
            let loaded = load(from: .standard)
            cached = loaded
            return loaded
        }
    }

    static func setSpeechRate(_ rate: VoiceSpeechRatePreset, defaults: UserDefaults = .standard) {
        defaults.set(rate.rawValue, forKey: speechRateKey)
        if defaults === UserDefaults.standard {
            lock.withLock {
                var next = cached ?? load(from: defaults)
                next.speechRate = rate
                next.hasExplicitSpeechRate = true
                cached = next
            }
        }
    }

    static func setBriefingStyle(_ style: VoiceBriefingStyle, defaults: UserDefaults = .standard) {
        defaults.set(style.rawValue, forKey: briefingStyleKey)
        if defaults === UserDefaults.standard {
            lock.withLock {
                var next = cached ?? load(from: defaults)
                next.briefingStyle = style
                cached = next
            }
        }
    }

    static func load(from defaults: UserDefaults) -> VoiceGuidancePreferences {
        let rawRate = defaults.string(forKey: speechRateKey)
        let parsedRate = rawRate.flatMap(VoiceSpeechRatePreset.init(rawValue:))
        let rawStyle = defaults.string(forKey: briefingStyleKey)
        let parsedStyle = rawStyle.flatMap(VoiceBriefingStyle.init(rawValue:)) ?? .natural
        return VoiceGuidancePreferences(
            speechRate: parsedRate ?? .normal,
            briefingStyle: parsedStyle,
            hasExplicitSpeechRate: parsedRate != nil
        )
    }

    static func reloadFromStandardDefaults() {
        lock.withLock {
            cached = load(from: .standard)
        }
    }
}

/// Ultra-compact tactical Korean keyword formatter for `VoiceBriefingStyle.concise`.
///
/// Cuts average spoken guidance duration by ~65% (~1.0s vs ~3.4s) so experienced blind/low-vision
/// pedestrians walking briskly through busy streets receive instant `[방향 + 대상 + 거리 + 열린 통로]` cues.
nonisolated enum ConciseBriefingFormatter {
    static func compose(_ ctx: NarrationContext) -> String {
        let noun = primaryKeyword(from: ctx.primaryNoun)
        let bypass = resolvedBypass(for: ctx)
        let distPart = ctx.distanceMeters.flatMap(compactMeters).map { " \($0)" } ?? ""

        // 1. Immediate `< 1.05m` stop alert
        if ctx.isStopUrgent {
            switch bypass {
            case .left:
                return "정지, \(noun). 왼쪽 열림."
            case .right:
                return "정지, \(noun). 오른쪽 열림."
            case .blocked, .straight:
                return "정지, 바로 앞 \(noun)."
            }
        }

        // 2. Approaching / crossing moving object
        if ctx.isApproaching && !ctx.isFixedObject {
            let bypassTail: String
            switch bypass {
            case .left:
                bypassTail = ", 왼쪽 열림"
            case .right:
                bypassTail = ", 오른쪽 열림"
            case .blocked, .straight:
                bypassTail = ctx.riskLevel >= .critical ? ", 정지 주의" : ", 주의"
            }
            return "\(ctx.position.koreanName) \(noun) 접근\(distPart)\(bypassTail)."
        }

        // 3. Stationary / general obstacle
        var clauses: [String] = ["\(ctx.position.koreanName) \(noun)\(distPart)"]
        if let secRaw = ctx.secondaryNoun,
           let secPos = ctx.secondaryPosition,
           secPos != ctx.position || secRaw != ctx.primaryNoun {
            let secNoun = primaryKeyword(from: secRaw)
            clauses.append("\(secPos.koreanName) \(secNoun)")
        }

        switch bypass {
        case .left:
            if ctx.position == .center || ctx.riskLevel >= .high {
                clauses.append("왼쪽 열림")
            }
        case .right:
            if ctx.position == .center || ctx.riskLevel >= .high {
                clauses.append("오른쪽 열림")
            }
        case .blocked:
            clauses.append("통로 좁음")
        case .straight:
            if ctx.position == .center && ctx.riskLevel >= .high {
                clauses.append("서행")
            }
        }

        return "\(clauses.joined(separator: ", "))."
    }

    static func signal(_ state: PedestrianSignalVisualState) -> String {
        switch state {
        case .red:
            return "적색 신호, 대기."
        case .flashingGreen:
            return "녹색 점멸, 다음 신호 대기."
        case .midPhaseGreen:
            return "초록불 잔여 시간 불명, 대기 권장."
        case .freshGreen:
            return "초록불 전환, 차 소리 확인."
        }
    }

    static func dropOff(_ dropOff: GroundDropOff) -> String {
        let noun = dropOff.kind == .stairsDown ? "내리막 계단" : "내리막 단차"
        if dropOff.distance < 1.2 {
            return "정지, 바로 앞 \(noun)."
        }
        if let meters = compactMeters(dropOff.distance) {
            return "전방 \(noun) \(meters), 주의."
        }
        return "전방 \(noun), 주의."
    }

    static func braille(_ position: HorizontalPosition, trend: BraillePathTrend = .straight) -> String {
        switch trend {
        case .curvingLeft:
            return "점자블록 왼쪽 꺾임."
        case .curvingRight:
            return "점자블록 오른쪽 꺾임."
        case .straight:
            return "\(position.koreanName) 점자블록."
        }
    }

    static func cameraIssue(_ issue: CameraViewIssue) -> String {
        switch issue {
        case .lensCovered:
            return "렌즈 가림, 확인."
        case .aimedTooLow:
            return "카메라 낮음, 들어 주세요."
        case .aimedTooHigh:
            return "카메라 높음, 내려 주세요."
        case .tiltedSideways:
            return "가로 기울어짐, 세로로 세워 주세요."
        }
    }

    static func decisionSummary(_ decision: GuidanceDecision) -> String {
        switch decision.reason {
        case .starting:
            return "안내 준비 중."
        case .clear:
            if let m = decision.centerClearMeters, m >= 2.6 {
                return String(format: "전방 %.1f미터 열림.", min(5.0, m))
            }
            return "전방 열림."
        case .viewIssue:
            if let issue = decision.viewIssue {
                return cameraIssue(issue)
            }
            return "카메라 방향 확인."
        case .redSignal:
            return "적색 신호, 대기."
        case .flashingSignal:
            return "녹색 점멸, 대기."
        case .uncertainGreen:
            return "초록불 잔여 불명, 대기 권장."
        case .freshGreen:
            return "초록불, 차 소리 확인."
        default:
            var parts: [String] = []
            if let pos = decision.position, let subj = decision.subject {
                parts.append("\(pos.koreanName) \(primaryKeyword(from: subj))")
            } else if let subj = decision.subject {
                parts.append(primaryKeyword(from: subj))
            }
            if let dist = decision.distance.flatMap(compactMeters) {
                parts.append(dist)
            }
            switch decision.action {
            case .stop:        parts.insert("정지", at: 0)
            case .bypassLeft:  parts.append("왼쪽 열림")
            case .bypassRight: parts.append("오른쪽 열림")
            case .slowDown:    parts.append("서행")
            default: break
            }
            return parts.isEmpty ? "\(GuidanceDecisionCopy.headline(for: decision))." : "\(parts.joined(separator: ", "))."
        }
    }

    static func primaryKeyword(from raw: String) -> String {
        if let first = raw.split(separator: "/").first {
            return first.trimmingCharacters(in: .whitespaces)
        }
        return raw.trimmingCharacters(in: .whitespaces)
    }

    static func compactMeters(_ meters: Double) -> String? {
        guard meters > 0.25, meters < 10.0 else { return nil }
        let roundedTenth = (meters * 10.0).rounded() / 10.0
        if abs(roundedTenth - roundedTenth.rounded()) < 0.05 {
            return "\(Int(roundedTenth.rounded()))미터"
        }
        return String(format: "%.1f미터", roundedTenth)
    }

    private static func resolvedBypass(for ctx: NarrationContext) -> BypassDirection {
        if let safe = ctx.corridor?.safeBypass {
            if safe == .left && ctx.position == .left {
                return (ctx.corridor?.rightClearMeters ?? 2.5) >= 1.7 ? .right : .straight
            }
            if safe == .right && ctx.position == .right {
                return (ctx.corridor?.leftClearMeters ?? 2.5) >= 1.7 ? .left : .straight
            }
            return safe
        }
        switch ctx.position {
        case .left:   return .right
        case .right:  return .left
        case .center: return .straight
        }
    }
}
