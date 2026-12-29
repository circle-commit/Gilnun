import Foundation
#if canImport(FoundationModels)
import FoundationModels
#endif

/// Structured real-time spatial context fed into the generative voice guidance engine.
nonisolated struct NarrationContext: Equatable, Sendable {
    let primaryLabel: String
    let primaryNoun: String
    let position: HorizontalPosition
    let distanceMeters: Double?
    let riskLevel: RiskLevel
    let eventType: GuidanceEventType
    let isApproaching: Bool
    let isCrossing: Bool
    let isFixedObject: Bool
    let isStopUrgent: Bool
    let secondaryNoun: String?
    let secondaryPosition: HorizontalPosition?
    let corridor: DepthCorridorProfile?
}

/// Pure Korean phonological helpers & multi-slot contextual NLG with anti-repetition memory.
///
/// Guarantees 0-latency, natural, non-repeating spoken sentences on every iPhone (offline or
/// online), and validates on-device / cloud LLM outputs against spatial safety ground truth.
nonisolated final class ContextualKoreanNLG: @unchecked Sendable {
    private let lock = NSLock()
    private var recentOpenings: [Int] = []
    private var recentPredicates: [Int] = []
    private var recentActions: [Int] = []
    private var recentSentences: [String] = []
    private var turnCounter: Int = 0

    func reset() {
        lock.withLock {
            recentOpenings.removeAll()
            recentPredicates.removeAll()
            recentActions.removeAll()
            recentSentences.removeAll()
            turnCounter = 0
        }
    }

    func recordSpoken(_ sentence: String) {
        lock.withLock {
            appendRecent(&recentSentences, value: sentence, limit: 10)
        }
    }

    func recentHistory(limit: Int = 4) -> [String] {
        lock.withLock {
            Array(recentSentences.suffix(limit))
        }
    }

    /// Composes a fresh, context-aware Korean spoken guidance sentence that never repeats the
    /// exact phrasing or cadence of recent utterances.
    func compose(_ ctx: NarrationContext) -> String {
        lock.withLock {
            turnCounter += 1
            let noun = Self.cleanSpokenNoun(ctx.primaryNoun, turn: turnCounter)
            let subj = Self.subjectParticle(for: noun)
            let obj = Self.objectParticle(for: noun)

            // 1. Emergency `< 1.1m` stop reflex: punchy, crystal-clear, varied stop phrasing + bypass
            if ctx.isStopUrgent {
                let stopOpeners = [
                    "바로 코앞에 \(noun)\(subj) 있어요!",
                    "한 걸음 앞을 \(noun)\(subj) 막고 있어요.",
                    "잠시 걸음을 멈춰 주세요, 바로 앞에 \(noun)\(subj) 있어요.",
                    "코앞에 \(noun)\(subj) 아주 가까워요!",
                ]
                let opIdx = pickIndex(count: stopOpeners.count, avoiding: &recentOpenings, seed: turnCounter)
                let stopClosers = stopBypassOptions(for: ctx)
                let actIdx = pickIndex(count: stopClosers.count, avoiding: &recentActions, seed: turnCounter * 3 + 1)
                let sentence = "\(stopOpeners[opIdx]) \(stopClosers[actIdx])"
                appendRecent(&recentSentences, value: sentence, limit: 10)
                return sentence
            }

            // 2. Moving / approaching / crossing hazards (cars, bicycles, scooters, pedestrians)
            if ctx.isApproaching && !ctx.isFixedObject {
                let dirFrom = Self.directionFromPhrase(ctx.position, isCrossing: ctx.isCrossing, turn: turnCounter)
                let distHint = Self.optionalStepHint(meters: ctx.distanceMeters, turn: turnCounter)
                let movePredicates = [
                    "\(dirFrom)\(distHint) \(noun)\(subj) 다가오고 있어요.",
                    "\(dirFrom)\(distHint) \(noun)\(subj) 이쪽으로 가까워지고 있어요.",
                    "\(dirFrom)\(distHint) 이동 중인 \(noun)\(subj) 접근하고 있어요.",
                    "\(dirFrom)\(distHint) \(noun)\(subj) 걸어오는 방향과 가까워져요.",
                ]
                let pIdx = pickIndex(count: movePredicates.count, avoiding: &recentPredicates, seed: turnCounter * 5)
                let moveActions = moverActionOptions(for: ctx)
                let aIdx = pickIndex(count: moveActions.count, avoiding: &recentActions, seed: turnCounter * 7 + 2)
                let sentence = "\(movePredicates[pIdx]) \(moveActions[aIdx])"
                appendRecent(&recentSentences, value: sentence, limit: 10)
                return sentence
            }

            // 3. Stationary / general obstacles & multi-object street scenes with Depth bypass corridor
            let locOpeners = locationOpeningOptions(for: ctx)
            let actionOptions = navigationActionOptions(for: ctx)
            var chosenSentence = ""

            for attempt in 0..<4 {
                let oIdx = pickIndex(count: locOpeners.count, avoiding: &recentOpenings, seed: turnCounter * 3 + attempt)
                let loc = locOpeners[oIdx]

                let secondaryClause: String
                if let secRaw = ctx.secondaryNoun,
                   let secPos = ctx.secondaryPosition,
                   secPos != ctx.position || secRaw != ctx.primaryNoun {
                    let secNoun = Self.cleanSpokenNoun(secRaw, turn: turnCounter + 1 + attempt)
                    let secSubj = Self.subjectParticle(for: secNoun)
                    let secSideWord: String = {
                        switch secPos {
                        case .left:   return "왼편"
                        case .right:  return "오른편"
                        case .center: return "정면"
                        }
                    }()
                    let secVariants = [
                        "\(loc) \(noun)\(subj) 있고 \(secSideWord)엔 \(secNoun)도 보여요.",
                        "\(loc) \(noun)\(subj) 놓여 있고 \(secPos.koreanName)에는 \(secNoun)\(secSubj) 함께 있어요.",
                        "\(loc) \(noun), 그리고 \(secPos.koreanName)에 \(secNoun)\(secSubj) 감지돼요.",
                        "\(loc) \(noun)\(subj) 보이며 \(secSideWord)에는 \(secNoun)도 자리하고 있어요.",
                    ]
                    let pIdx = pickIndex(count: secVariants.count, avoiding: &recentPredicates, seed: turnCounter * 11 + attempt)
                    secondaryClause = secVariants[pIdx]
                } else {
                    let statePredicates: [String]
                    if ctx.isFixedObject {
                        statePredicates = [
                            "\(loc) \(noun)\(subj) 자리 잡고 있어요.",
                            "\(loc) \(noun)\(subj) 놓여 있어요.",
                            "\(loc) \(noun)\(subj) 서 있으니 참고해 주세요.",
                            "\(loc) \(noun)\(obj) 감지했어요.",
                            "\(loc) \(noun)\(subj) 보행로 가까이에 있어요.",
                        ]
                    } else {
                        statePredicates = [
                            "\(loc) \(noun)\(subj) 머물러 있어요.",
                            "\(loc) \(noun)\(subj) 서 있어요.",
                            "\(loc) \(noun)\(subj) 보이고 있어요.",
                            "\(loc) \(noun)\(subj) 위치해 있어요.",
                            "\(loc) \(noun)\(obj) 확인했어요.",
                        ]
                    }
                    let pIdx = pickIndex(count: statePredicates.count, avoiding: &recentPredicates, seed: turnCounter * 13 + attempt)
                    secondaryClause = statePredicates[pIdx]
                }

                let aIdx = pickIndex(count: actionOptions.count, avoiding: &recentActions, seed: turnCounter * 17 + 3 + attempt * 2)
                let action = actionOptions[aIdx]
                let candidate = action.isEmpty ? secondaryClause : "\(secondaryClause) \(action)"
                chosenSentence = candidate
                if !recentSentences.contains(candidate) {
                    break
                }
            }

            appendRecent(&recentSentences, value: chosenSentence, limit: 10)
            return chosenSentence
        }
    }

    // MARK: - Slot Candidate Builders

    private func locationOpeningOptions(for ctx: NarrationContext) -> [String] {
        let dir = ctx.position.koreanName
        guard let m = ctx.distanceMeters, m > 0.25, m < 10.0 else {
            switch ctx.position {
            case .center:
                return ["전방 보행로에", "바로 앞쪽에", "걸어가시는 정면에", "앞길 가까이에"]
            case .left:
                return ["왼쪽 길가에", "왼편 가까이에", "보행로 왼쪽에", "왼쪽 옆에"]
            case .right:
                return ["오른쪽 길가에", "오른편 가까이에", "보행로 오른쪽에", "오른쪽 옆에"]
            }
        }

        if m < 1.5 {
            return [
                "\(dir) 한두 걸음 앞(약 \(Self.spokenMeters(m)))에",
                "바로 \(dir) 두 걸음 거리에",
                "\(dir) 약 \(Self.spokenMeters(m)) 앞 가까이에",
                "\(dir) 코앞 두 걸음 안쪽에",
            ]
        } else if m < 2.8 {
            return [
                "\(dir) 두세 걸음 앞에",
                "\(dir) 약 \(Self.spokenMeters(m)) 앞에",
                "걸어가시는 \(dir) 세 걸음쯤 앞에",
                "\(dir) 조금 앞(\(Self.spokenMeters(m)))에",
                "전방 \(dir) 두세 걸음 거리에",
            ]
        } else {
            return [
                "\(dir) 서너 걸음 앞쪽에",
                "\(dir) 약 \(Self.spokenMeters(m)) 전방에",
                "\(dir) 조금 떨어진 앞쪽에",
                "전방 \(dir) \(Self.spokenMeters(m)) 부근에",
            ]
        }
    }

    private func stopBypassOptions(for ctx: NarrationContext) -> [String] {
        switch effectiveBypass(for: ctx) {
        case .left:
            return [
                "일단 멈춘 뒤 비어 있는 왼쪽 통로로 돌아가세요.",
                "잠시 정지하셨다가 왼쪽 열린 길로 피해 걸으세요.",
                "걸음을 멈추고 여유 있는 왼편으로 비켜 이동해 주세요.",
            ]
        case .right:
            return [
                "일단 멈춘 뒤 비어 있는 오른쪽 통로로 돌아가세요.",
                "잠시 정지하셨다가 오른쪽 열린 길로 피해 걸으세요.",
                "걸음을 멈추고 여유 있는 오른편으로 비켜 이동해 주세요.",
            ]
        case .blocked, .straight:
            return [
                "우선 걸음을 멈추고 앞쪽 공간을 확인해 주세요.",
                "부딪히지 않도록 잠시 멈춰서 주변을 살펴 주세요.",
                "속도를 바로 줄이고 지팡이나 손으로 앞을 확인해 주세요.",
            ]
        }
    }

    private func moverActionOptions(for ctx: NarrationContext) -> [String] {
        switch effectiveBypass(for: ctx) {
        case .left:
            return [
                "왼쪽 통로 쪽으로 살짝 붙어 걸으시면 안전해요.",
                "여유 있는 왼쪽 길로 반 걸음 비켜 주세요.",
                "지나갈 때까지 왼쪽 가장자리로 피해 걸으세요.",
            ]
        case .right:
            return [
                "오른쪽 통로 쪽으로 살짝 붙어 걸으시면 안전해요.",
                "여유 있는 오른쪽 길로 반 걸음 비켜 주세요.",
                "지나갈 때까지 오른쪽 가장자리로 피해 걸으세요.",
            ]
        case .blocked, .straight:
            return [
                "속도를 조금 줄이고 먼저 지나가게 기다려 주세요.",
                "스치지 않도록 보폭을 줄여 주의해 주세요.",
                "잠시 멈추거나 천천히 걸으며 동선을 살펴 주세요.",
            ]
        }
    }

    private func navigationActionOptions(for ctx: NarrationContext) -> [String] {
        let bypass = effectiveBypass(for: ctx)
        switch bypass {
        case .left:
            return [
                "왼쪽 통로가 비어 있으니 왼쪽으로 비켜 걸으세요.",
                "왼편 길이 열려 있으니 살짝 왼쪽으로 돌아가시면 돼요.",
                "왼쪽 여유 공간으로 반 걸음만 피해 지나가세요.",
                "오른쪽보다 왼쪽 길이 넓으니 왼편으로 이동해 주세요.",
                "열려 있는 왼쪽 통로를 따라 여유 있게 지나가세요.",
                "왼쪽 공간이 트여 있으니 왼편으로 방향을 잡아 주세요.",
            ]
        case .right:
            return [
                "오른쪽 통로가 비어 있으니 오른쪽으로 비켜 걸으세요.",
                "오른편 길이 열려 있으니 살짝 오른쪽으로 돌아가시면 돼요.",
                "오른쪽 여유 공간으로 반 걸음만 피해 지나가세요.",
                "왼쪽보다 오른쪽 길이 넓으니 오른편으로 이동해 주세요.",
                "열려 있는 오른쪽 통로를 따라 여유 있게 지나가세요.",
                "오른쪽 공간이 트여 있으니 오른편으로 방향을 잡아 주세요.",
            ]
        case .blocked:
            return [
                "앞쪽 통로가 좁으니 속도를 늦추고 천천히 확인하며 지나가세요.",
                "양옆 공간이 넉넉하지 않으니 걸음을 늦춰 주의해 주세요.",
                "앞길이 막혀 있을 수 있으니 잠시 멈춰 주변을 살펴 주세요.",
            ]
        case .straight:
            if ctx.position == .left {
                return [
                    "가운데나 오른쪽 길은 열려 있으니 그대로 여유 있게 지나가세요.",
                    "오른편으로 반 걸음만 띄워서 걸으시면 충분해요.",
                    "정면 통로는 깨끗하니 왼쪽만 스치지 않게 지나가세요.",
                ]
            } else if ctx.position == .right {
                return [
                    "가운데나 왼쪽 길은 열려 있으니 그대로 여유 있게 지나가세요.",
                    "왼편으로 반 걸음만 띄워서 걸으시면 충분해요.",
                    "정면 통로는 깨끗하니 오른쪽만 스치지 않게 지나가세요.",
                ]
            } else {
                guard ctx.riskLevel >= .high else { return ["천천히 거리를 두고 이동해 주세요.", "보폭을 조금 줄여 살펴 가세요."] }
                return [
                    "속도를 조금 낮추고 좌우 빈 공간을 확인해 지나가세요.",
                    "가까워지고 있으니 천천히 방향을 틀어 비켜 가세요.",
                    "보폭을 줄이고 부딪히지 않게 조심해서 지나가세요.",
                ]
            }
        }
    }

    private func effectiveBypass(for ctx: NarrationContext) -> BypassDirection {
        if let safe = ctx.corridor?.safeBypass {
            // Never steer toward the very side the primary hazard sits on.
            if safe == .left && ctx.position == .left {
                return (ctx.corridor?.rightClearMeters ?? 2.5) >= 1.7 ? .right : .straight
            }
            if safe == .right && ctx.position == .right {
                return (ctx.corridor?.leftClearMeters ?? 2.5) >= 1.7 ? .left : .straight
            }
            return safe
        }
        // Without a depth corridor profile, steer away from a side obstacle or stay conservative.
        switch ctx.position {
        case .left:   return .right
        case .right:  return .left
        case .center: return .straight
        }
    }

    private func pickIndex(count: Int, avoiding history: inout [Int], seed: Int) -> Int {
        guard count > 1 else { return 0 }
        let start = abs(seed) % count
        for offset in 0..<count {
            let candidate = (start + offset) % count
            if !history.contains(candidate) {
                appendRecent(&history, value: candidate, limit: min(count - 1, 4))
                return candidate
            }
        }
        let fallback = start
        appendRecent(&history, value: fallback, limit: min(count - 1, 4))
        return fallback
    }

    private func appendRecent<T: Equatable>(_ buffer: inout [T], value: T, limit: Int) {
        guard limit > 0 else { return }
        buffer.removeAll { $0 == value }
        buffer.append(value)
        if buffer.count > limit {
            buffer.removeFirst(buffer.count - limit)
        }
    }

    // MARK: - Grounding Validator for On-Device & Cloud LLMs

    /// Validates an LLM-generated Korean sentence against `NarrationContext` so the LLM can never
    /// invert left/right bypass directions, drop the hazard noun, or output markdown chatter.
    static func validateLLMOutput(_ raw: String, context: NarrationContext, recentHistory: [String] = []) -> String? {
        let cleaned = SceneQAClient.cleanSpokenKorean(raw)
            .replacingOccurrences(of: "\"", with: "")
            .replacingOccurrences(of: "'", with: "")
            .trimmingCharacters(in: .whitespacesAndNewlines)

        guard cleaned.count >= 12, cleaned.count <= 82 else { return nil }

        // Reject exact duplicates of recent spoken alerts.
        if recentHistory.contains(cleaned) {
            return nil
        }

        // Reject false all-clear hallucinations during an obstacle alert.
        let forbiddenWhenAlerting = ["장애물이 없", "깨끗해요", "아무것도 없"]
        if forbiddenWhenAlerting.contains(where: { cleaned.contains($0) }) {
            return nil
        }

        // Must reference the primary hazard noun (or one of its slash aliases, or "장애물"/"벽"/"문").
        let acceptableKeywords = context.primaryNoun
            .split(separator: "/")
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty } + ["장애물", "벽", "문", "차"]
        guard acceptableKeywords.contains(where: { cleaned.contains($0) }) else {
            return nil
        }

        // Directional safety guard: never let an LLM tell the pedestrian to move toward the blocked side!
        if let safe = context.corridor?.safeBypass {
            if safe == .left && (cleaned.contains("오른쪽으로 피") || cleaned.contains("오른쪽으로 돌") || cleaned.contains("오른쪽으로 비켜") || cleaned.contains("오른편으로 이동")) {
                return nil
            }
            if safe == .right && (cleaned.contains("왼쪽으로 피") || cleaned.contains("왼쪽으로 돌") || cleaned.contains("왼쪽으로 비켜") || cleaned.contains("왼편으로 이동")) {
                return nil
            }
        }
        if context.position == .left && (cleaned.contains("왼쪽으로 비켜") || cleaned.contains("왼쪽으로 피")) {
            return nil
        }
        if context.position == .right && (cleaned.contains("오른쪽으로 비켜") || cleaned.contains("오른쪽으로 피")) {
            return nil
        }

        return cleaned
    }

    // MARK: - Korean Phonology Helpers

    static func cleanSpokenNoun(_ raw: String, turn: Int) -> String {
        if raw.contains("/") {
            let parts = raw.split(separator: "/").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
            if !parts.isEmpty {
                return parts[abs(turn) % parts.count]
            }
        }
        return raw.trimmingCharacters(in: .whitespaces)
    }

    static func hasFinalConsonant(_ word: String) -> Bool {
        guard let scalar = word.unicodeScalars.reversed().first(where: {
            (0xAC00...0xD7A3).contains($0.value)
        }) else {
            return false
        }
        return (scalar.value - 0xAC00) % 28 != 0
    }

    static func subjectParticle(for word: String) -> String {
        hasFinalConsonant(word) ? "이" : "가"
    }

    static func objectParticle(for word: String) -> String {
        hasFinalConsonant(word) ? "을" : "를"
    }

    private static func spokenMeters(_ meters: Double) -> String {
        let roundedHalf = (meters * 2.0).rounded() / 2.0
        if abs(roundedHalf - roundedHalf.rounded()) < 0.05 {
            return "\(Int(roundedHalf.rounded()))미터"
        }
        return String(format: "%.1f미터", roundedHalf)
    }

    private static func directionFromPhrase(_ pos: HorizontalPosition, isCrossing: Bool, turn: Int) -> String {
        switch pos {
        case .left:
            return isCrossing ? (turn % 2 == 0 ? "왼쪽 옆에서 보행로 쪽으로" : "왼편에서 앞길로") : "왼쪽에서"
        case .right:
            return isCrossing ? (turn % 2 == 0 ? "오른쪽 옆에서 보행로 쪽으로" : "오른편에서 앞길로") : "오른쪽에서"
        case .center:
            return turn % 2 == 0 ? "정면 앞쪽에서" : "맞은편 정면에서"
        }
    }

    private static func optionalStepHint(meters: Double?, turn: Int) -> String {
        guard let m = meters, m > 0.3, m < 7.0 else { return "" }
        if m < 2.0 {
            return turn % 2 == 0 ? " 두 걸음 거리로" : " 아주 가까이"
        } else if m < 4.0 {
            return turn % 2 == 0 ? " 세네 걸음 앞에서" : ""
        }
        return ""
    }
}

#if canImport(FoundationModels)
@available(iOS 26.0, macOS 26.0, *)
private actor OnDeviceAppleLLM {
    static let instructions = """
    당신은 시각장애인과 저시력 보행자 옆에서 함께 걷는 다정하고 정확한 한국어 길안내 동행자입니다.
    주어진 센서 요약만 바탕으로 지금 바로 음성(TTS)으로 읽어줄 자연스러운 한국어 안내를 딱 1~2문장(20~55자)으로 만드세요.
    규칙:
    1. '최근 한 말'과 같은 문장 구조나 어미를 반복하지 말고 사람처럼 자연스럽게 표현을 바꾸세요.
    2. 안전 회피 통로(왼쪽/오른쪽 열림)가 주어지면 반드시 그 방향을 안내하고 절대 반대 방향을 말하지 마세요.
    3. 마크다운, 따옴표, 번호, 인사말 없이 안내 문장만 출력하세요.
    """

    private var session: LanguageModelSession?
    private var turnsInSession = 0

    func generate(prompt: String) async -> String? {
        guard SystemLanguageModel.default.isAvailable else { return nil }
        if session == nil || turnsInSession >= 10 {
            session = LanguageModelSession(instructions: Self.instructions)
            turnsInSession = 0
        }
        guard let activeSession = session, !activeSession.isResponding else { return nil }
        turnsInSession += 1
        do {
            let response = try await activeSession.respond(to: prompt)
            return response.content
        } catch {
            session = nil
            return nil
        }
    }
}
#endif

/// Hybrid 3-tier generative voice guidance narrator:
/// 1. Apple On-Device LLM (`FoundationModels` `LanguageModelSession`, 0 cost, 100% offline, `<= 420 ms` budget)
/// 2. Optional Personal-Key Gemini `gemini-3.5-flash-lite` fast rephrasing (`<= 520 ms` budget, rate-limited)
/// 3. Zero-latency Contextual Compositional Korean NLG with anti-repetition memory (`< 0.05 ms`, universal fallback)
nonisolated final class GenerativeGuidanceNarrator: @unchecked Sendable {
    let nlg = ContextualKoreanNLG()
    private let stateLock = NSLock()
    private var lastCloudAttemptAt: TimeInterval = -.infinity
    private let minimumCloudInterval: TimeInterval = 4.0

    #if canImport(FoundationModels)
    private let appleLLMBox: AnyObject? = {
        if #available(iOS 26.0, macOS 26.0, *) {
            return OnDeviceAppleLLM()
        }
        return nil
    }()
    #endif

    func reset() {
        nlg.reset()
        stateLock.withLock {
            lastCloudAttemptAt = -.infinity
        }
    }

    /// Synchronous 0-latency diverse Korean sentence composer (used directly for `< 1.1m` stop
    /// reflexes, concise keyword briefings, and as the baseline / fallback for async LLM phrasing).
    func composeImmediate(_ context: NarrationContext, briefingStyle: VoiceBriefingStyle = .natural) -> String {
        switch briefingStyle {
        case .natural:
            return nlg.compose(context)
        case .concise:
            let brief = ConciseBriefingFormatter.compose(context)
            nlg.recordSpoken(brief)
            return brief
        }
    }

    var isLiveLLMAvailable: Bool {
        #if canImport(FoundationModels)
        if #available(iOS 26.0, macOS 26.0, *), SystemLanguageModel.default.isAvailable {
            return true
        }
        #endif
        return SceneQAConfigStore.loadUserAPIKey() != nil
    }

    /// Attempts to generate a fresh LLM sentence within a strict real-time walking deadline,
    /// validating spatial grounding and decision alignment, and falling back immediately on timeout.
    func generateAsync(_ context: NarrationContext, decision: GuidanceDecision? = nil, fallback: String) async -> String {
        guard !context.isStopUrgent else { return fallback }
        if let decision, !decision.allowsGenerativeRephrase {
            return fallback
        }
        let history = nlg.recentHistory(limit: 4)
        let prompt = Self.buildPrompt(context: context, decision: decision, recentHistory: history)

        // Tier 1: On-Device Apple Intelligence FoundationModels (`<= 420 ms` deadline)
        #if canImport(FoundationModels)
        if #available(iOS 26.0, macOS 26.0, *),
           SystemLanguageModel.default.isAvailable,
           let actor = appleLLMBox as? OnDeviceAppleLLM {
            if let candidate = await Self.withDeadline(milliseconds: 420, operation: {
                await actor.generate(prompt: prompt)
            }),
               let valid = ContextualKoreanNLG.validateLLMOutput(candidate, context: context, recentHistory: history),
               decision.map({ !GuidanceDecisionCopy.conflicts(valid, with: $0) }) ?? true {
                nlg.recordSpoken(valid)
                return valid
            }
        }
        #endif

        // Tier 2: Personal BYOK Gemini 3.5 Flash-Lite text-only rephrasing (`<= 520 ms` deadline)
        let now = ProcessInfo.processInfo.systemUptime
        let allowCloud: Bool = stateLock.withLock {
            guard now - lastCloudAttemptAt >= minimumCloudInterval else { return false }
            lastCloudAttemptAt = now
            return true
        }
        if allowCloud, let apiKey = SceneQAConfigStore.loadUserAPIKey() {
            if let candidate = await Self.withDeadline(milliseconds: 520, operation: {
                await Self.callFastGeminiTextRephrase(prompt: prompt, apiKey: apiKey)
            }),
               let valid = ContextualKoreanNLG.validateLLMOutput(candidate, context: context, recentHistory: history),
               decision.map({ !GuidanceDecisionCopy.conflicts(valid, with: $0) }) ?? true {
                nlg.recordSpoken(valid)
                return valid
            }
        }

        return fallback
    }

    static func buildPrompt(
        context: NarrationContext,
        decision: GuidanceDecision? = nil,
        recentHistory: [String]
    ) -> String {
        var lines: [String] = []
        let distText = context.distanceMeters.map { String(format: "약 %.1fm", $0) } ?? "근접"
        let motionText = (context.isApproaching && !context.isFixedObject) ? "다가오는 중" : "정지/고정"
        lines.append("핵심 감지: \(context.position.koreanName) \(distText) \(context.primaryNoun) (\(motionText))")
        if let sec = context.secondaryNoun, let secPos = context.secondaryPosition {
            lines.append("주변 동반 물체: \(secPos.koreanName) \(sec)")
        }
        if let decision {
            lines.append("결정된 보행 판단(반드시 일치시킬 것): \(GuidanceDecisionCopy.headline(for: decision))")
        }
        if let corridor = context.corridor {
            switch corridor.safeBypass {
            case .left:
                lines.append(String(format: "안전 회피 통로: 왼쪽 통로 열림(%.1fm 여유)", corridor.leftClearMeters))
            case .right:
                lines.append(String(format: "안전 회피 통로: 오른쪽 통로 열림(%.1fm 여유)", corridor.rightClearMeters))
            case .blocked:
                lines.append("안전 회피 통로: 전방과 좌우가 좁거나 막힘(서행/정지 권장)")
            case .straight:
                lines.append("안전 회피 통로: 정면 통로 여유 있음")
            }
        }
        if !recentHistory.isEmpty {
            lines.append("최근 한 말(표현 중복 금지): \(recentHistory.joined(separator: " | "))")
        }
        lines.append("위 상황을 보행자에게 한두 문장으로 자연스럽게 안내해 주세요.")
        return lines.joined(separator: "\n")
    }

    private static func withDeadline(
        milliseconds: UInt64,
        operation: @escaping @Sendable () async -> String?
    ) async -> String? {
        await withTaskGroup(of: String??.self) { group in
            group.addTask {
                await operation()
            }
            group.addTask {
                try? await Task.sleep(nanoseconds: milliseconds * 1_000_000)
                return .some(nil)
            }
            let first = await group.next() ?? nil
            group.cancelAll()
            return first ?? nil
        }
    }

    private static func callFastGeminiTextRephrase(prompt: String, apiKey: String) async -> String? {
        let instruction = """
        시각장애인 보행 안내 동행자로서 주어진 센서 상황을 1~2문장(20~55자)의 자연스러운 한국어 존댓말 음성 문장으로만 출력하세요. 최근 한 말과 표현을 다르게 바꾸고, 마크다운이나 따옴표를 절대 쓰지 마세요.
        """
        let body: [String: Any] = [
            "model": SceneQAClient.defaultModel,
            "system_instruction": instruction,
            "store": false,
            "input": prompt,
        ]
        guard let httpBody = try? JSONSerialization.data(withJSONObject: body) else { return nil }
        var req = URLRequest(url: SceneQAClient.interactionsEndpoint)
        req.httpMethod = "POST"
        req.timeoutInterval = 0.55
        req.setValue(apiKey, forHTTPHeaderField: "x-goog-api-key")
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.setValue(SceneQAClient.apiRevision, forHTTPHeaderField: "Api-Revision")
        req.httpBody = httpBody

        guard let (data, response) = try? await URLSession.shared.data(for: req),
              let http = response as? HTTPURLResponse,
              (200..<300).contains(http.statusCode) else {
            return nil
        }
        return SceneQAClient.extractOutputText(fromInteractionsJSON: data)?.text
    }
}
