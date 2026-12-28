import CoreGraphics
import Foundation

/// Single consolidated value for the Live Walking UI so each analyzed frame triggers at most
/// one `ObservableObject` change notification instead of mutating a dozen `@Published` properties.
nonisolated struct LiveUIState: Equatable {
    var isRunning: Bool
    var guideText: String
    var direction: String
    var riskScore: Int
    var imageSize: CGSize
    var boxes: [LiveGuidanceBox]
    var brailleMask: BrailleMask
    var pedestrianSignal: ActivePedestrianSignal?
    var dropOff: GroundDropOff?
    var corridorProfile: DepthCorridorProfile?
    var decision: GuidanceDecision

    var bypassDirection: BypassDirection {
        corridorProfile?.safeBypass ?? .straight
    }

    var unclassifiedBarrier: UnclassifiedBarrier? {
        corridorProfile?.unclassifiedBarrier
    }

    static let initial = LiveUIState(
        isRunning: false,
        guideText: "실시간 안내 모드가 준비되었습니다.",
        direction: "center",
        riskScore: 0,
        imageSize: .zero,
        boxes: [],
        brailleMask: .empty,
        pedestrianSignal: nil,
        dropOff: nil,
        corridorProfile: nil,
        decision: .starting
    )

    /// Clears transient perception overlays on mode switch or camera stall while preserving `guideText`
    /// unless overridden by the caller.
    mutating func clearPerceptionOverlays(resetDecisionToStarting: Bool = true) {
        isRunning = false
        direction = "center"
        riskScore = 0
        boxes = []
        brailleMask = .empty
        pedestrianSignal = nil
        dropOff = nil
        corridorProfile = nil
        if resetDecisionToStarting {
            decision = .starting
        }
    }
}

/// Consolidated value for Text Reading (OCR) UI state.
nonisolated struct TextUIState: Equatable, Sendable {
    var detectedText: String?
    var status: LiveOCRStatus

    static let initial = TextUIState(
        detectedText: nil,
        status: .searching
    )
}

/// Consolidated value for On-Demand AI Scene Description & Push-to-Talk Voice Question UI state.
nonisolated struct SceneQAUIState: Equatable, Sendable {
    var isLoading: Bool
    var isListening: Bool
    var liveTranscript: String
    var lastAskedQuestion: String?
    var latestAnswer: String?
    var connectionBadge: String
    var isSetupRecommended: Bool

    static func initial(mode: SceneQAConnectionMode = SceneQAClient.currentMode()) -> SceneQAUIState {
        SceneQAUIState(
            isLoading: false,
            isListening: false,
            liveTranscript: "",
            lastAskedQuestion: nil,
            latestAnswer: nil,
            connectionBadge: mode.badgeText,
            isSetupRecommended: (mode == .needsSetup)
        )
    }
}
