import CoreGraphics
import Foundation

/// The walking decision drives screen color, headline, and haptics. These checks pin the safety
/// priority order and prove the decision no longer depends on how a sentence was worded.
func runGuidanceDecisionTests() {
    func detection(
        _ label: String,
        korean: String,
        position: HorizontalPosition = .center,
        meters: Double? = nil,
        risk: Int,
        approaching: Bool = false,
        crossing: Bool = false,
        inPath: Bool = true
    ) -> SceneDetection {
        var d = SceneDetection(
            label: label, koreanLabel: korean, confidence: 0.8,
            bbox: inPath ? BoundingBox(x1: 400, y1: 700, x2: 700, y2: 1400) : BoundingBox(x1: 900, y1: 700, x2: 1060, y2: 1100),
            frameWidth: 1080, position: position, areaRatio: 0.12, verticalRatio: 0.85
        )
        d.distanceMeters = meters
        d.riskScore = risk
        d.riskLevel = RiskLevel(score: risk)
        d.approaching = approaching
        d.crossing = crossing
        d.frontDangerZone = inPath
        return d
    }
    func corridor(_ bypass: BypassDirection, center: Double = 2.0, barrier: UnclassifiedBarrier? = nil) -> DepthCorridorProfile {
        DepthCorridorProfile(leftClearMeters: 3.0, centerClearMeters: center, rightClearMeters: 3.0, safeBypass: bypass, unclassifiedBarrier: barrier)
    }

    // 1. Priority order
    var input = GuidanceDecisionInput()
    expect(GuidanceDecisionResolver.resolve(input).action == .proceed, "decision: empty scene proceeds")

    input = GuidanceDecisionInput(signal: .red)
    input.detections = [detection("car", korean: "차량", meters: 6.0, risk: 50, inPath: false)]
    let red = GuidanceDecisionResolver.resolve(input)
    expect(red.action == .waitSignal && red.reason == .redSignal && red.tone == .stop, "decision: red signal + far car waits (stop tone), got \(red)")

    input = GuidanceDecisionInput(closeObstacle: CloseObstacle(distance: 0.8, isHeadHeight: false), signal: .freshGreen)
    input.detections = [detection("pole", korean: "기둥", meters: 0.9, risk: 92)]
    let pole = GuidanceDecisionResolver.resolve(input)
    expect(pole.action == .stop && pole.reason == .closeObstacle && pole.subject == "기둥", "decision: 0.8 m pole stops and names the pole, got \(pole)")

    input = GuidanceDecisionInput(dropOff: GroundDropOff(distance: 1.5, dropDepth: 0.45, kind: .stairsDown), signal: .red)
    let stairs = GuidanceDecisionResolver.resolve(input)
    expect(stairs.action == .stop && stairs.reason == .dropOff, "decision: stairs at 1.5 m outrank a red signal, got \(stairs)")

    input = GuidanceDecisionInput(corridor: corridor(.right))
    input.detections = [detection("barricade", korean: "바리케이드", meters: 2.1, risk: 75)]
    let bypass = GuidanceDecisionResolver.resolve(input)
    expect(bypass.action == .bypassRight && bypass.tone == .caution, "decision: hazard + open right side bypasses right, got \(bypass)")

    input = GuidanceDecisionInput(corridor: corridor(.straight))
    input.detections = [detection("tree_trunk", korean: "나무", position: .left, meters: 3.0, risk: 60)]
    expect(GuidanceDecisionResolver.resolve(input).action == .slowDown, "decision: hazard with no open side slows down")

    input = GuidanceDecisionInput()
    input.detections = [detection("car", korean: "차량", meters: 3.0, risk: 95, approaching: true)]
    let mover = GuidanceDecisionResolver.resolve(input)
    expect(mover.action == .stop && mover.reason == .approachingMover, "decision: car coming at the user stops, got \(mover)")

    input = GuidanceDecisionInput()
    input.detections = [detection("pole", korean: "기둥", meters: 3.0, risk: 95, approaching: true)]
    expect(GuidanceDecisionResolver.resolve(input).reason != .approachingMover, "decision: a fixed pole never counts as an approaching mover")

    input = GuidanceDecisionInput(signal: .midPhaseGreen)
    let unknownGreen = GuidanceDecisionResolver.resolve(input)
    expect(unknownGreen.action == .waitSignal && unknownGreen.tone == .caution, "decision: green of unknown age waits with caution tone")

    input = GuidanceDecisionInput(signal: .freshGreen)
    expect(GuidanceDecisionResolver.resolve(input).action == .crossWithCare, "decision: fresh green with nothing in the way crosses with care")

    input = GuidanceDecisionInput(corridor: corridor(.left, barrier: UnclassifiedBarrier(distanceMeters: 1.0, kind: .wallOrDoor, position: .center)))
    let wall = GuidanceDecisionResolver.resolve(input)
    expect(wall.action == .stop && wall.reason == .barrier, "decision: wall within 1.1 m stops even with 0 detections, got \(wall)")

    // 2. The decision never reads sentences: wording cannot change it.
    input = GuidanceDecisionInput(corridor: corridor(.right))
    input.detections = [detection("barricade", korean: "바리케이드", meters: 2.1, risk: 75)]
    let before = GuidanceDecisionResolver.resolve(input)
    input.voiceUrgency = .high
    let after = GuidanceDecisionResolver.resolve(input)
    expect(before == after && after.action == .bypassRight, "decision: spoken wording / urgency alone does not flip a bypass into a stop")

    // 3. Stabilizer: escalate instantly, hold stop 1.5 s, hold caution 1.0 s.
    var stabilizer = GuidanceDecisionStabilizer()
    let stop = GuidanceDecision(action: .stop, reason: .closeObstacle, subject: "기둥")
    let caution = GuidanceDecision(action: .bypassLeft, reason: .hazard, subject: "나무")
    expect(stabilizer.update(.clear, now: 0.0).action == .proceed, "stabilizer: first frame replaces starting state")
    expect(stabilizer.update(stop, now: 0.2).action == .stop, "stabilizer: escalation is instant")
    expect(stabilizer.update(.clear, now: 1.0).action == .stop, "stabilizer: stop holds for 1.5 s")
    expect(stabilizer.update(.clear, now: 1.8).action == .proceed, "stabilizer: stop releases after 1.5 s without stop")
    expect(stabilizer.update(caution, now: 2.0).action == .bypassLeft, "stabilizer: caution shows instantly")
    expect(stabilizer.update(.clear, now: 2.6).action == .bypassLeft, "stabilizer: caution holds for 1.0 s")
    expect(stabilizer.update(.clear, now: 3.1).action == .proceed, "stabilizer: caution releases after 1.0 s")

    // 4. Fixed copy: same situation, same words.
    expect(GuidanceDecisionCopy.headline(for: stop) == "멈춰 주세요", "copy: every stop reads 멈춰 주세요")
    expect(GuidanceDecisionCopy.headline(for: GuidanceDecision(action: .stop, reason: .approachingMover)) == "멈춰 주세요", "copy: approaching mover also reads 멈춰 주세요")
    expect(GuidanceDecisionCopy.badge(for: red) == "정지 신호" && GuidanceDecisionCopy.headline(for: red) == "기다려 주세요", "copy: red signal badge and headline")
    expect(GuidanceDecisionCopy.badge(for: .clear) == nil, "copy: clear path shows no badge")
    expect(GuidanceDecisionCopy.metadata(for: bypass) == "정면 바리케이드 · 2.1m · 우측 여유", "copy: bypass metadata, got \(GuidanceDecisionCopy.metadata(for: bypass))")

    // 5. Generated sentences that contradict the decision are rejected, and LLM prompts anchor to the decision.
    expect(GuidanceDecisionCopy.conflicts("왼쪽으로 비켜 지나가세요.", with: bypass), "guard: bypass right rejects a move-left sentence")
    expect(!GuidanceDecisionCopy.conflicts("오른편으로 이동해 주세요.", with: bypass), "guard: bypass right keeps a move-right sentence")
    expect(GuidanceDecisionCopy.conflicts("앞에 장애물이 없어요.", with: stop), "guard: stop rejects an all-clear sentence")
    expect(!stop.allowsGenerativeRephrase && bypass.allowsGenerativeRephrase, "guard: stop decisions never use generated phrasing")
    expect(GuidanceDecisionCopy.spokenSummary(for: .clear) == "전방 보행로가 깨끗해요.", "copy: clear spoken summary")
    expect(GuidanceDecisionCopy.spokenSummary(for: bypass).contains("오른편으로 비켜 가세요"), "copy: bypass spoken summary includes headline")
    expect(
        GuidanceDecisionCopy.steadyDetail(for: caution) == "앞쪽에 나무가 감지돼요."
            && GuidanceDecisionCopy.steadyDetail(for: stop) == "앞쪽에 기둥이 감지돼요.",
        "copy: Hangul batchim subject particle (가 vs 이)"
    )

    let promptCtx = NarrationContext(
        primaryLabel: "barricade",
        primaryNoun: "바리케이드",
        position: .center,
        distanceMeters: 2.1,
        riskLevel: .high,
        eventType: .newObject,
        isApproaching: false,
        isCrossing: false,
        isFixedObject: true,
        isStopUrgent: false,
        secondaryNoun: nil,
        secondaryPosition: nil,
        corridor: corridor(.right)
    )
    let prompt = GenerativeGuidanceNarrator.buildPrompt(context: promptCtx, decision: bypass, recentHistory: [])
    expect(prompt.contains("오른편으로 비켜 가세요"), "narrator prompt: anchors LLM to structured decision headline, got:\n\(prompt)")
}
