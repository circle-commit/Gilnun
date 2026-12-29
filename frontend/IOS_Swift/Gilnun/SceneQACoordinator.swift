import CoreImage
import Foundation

/// Coordinates on-demand AI scene description and spoken Push-to-Talk scene Q&A (`질문` button),
/// seamlessly answering both via Gemini (`BYOK` / proxy) and 100% offline question-aware sensors.
@MainActor
final class SceneQACoordinator {
    enum FeedbackKind {
        case tapAcknowledge
        case success
        case failure
        case cameraUnavailable
    }

    private let client = SceneQAClient()
    private let imageContext = CIContext(options: [.cacheIntermediates: false])
    private var hasAnnouncedSetupTip = false

    func refreshConnection(into state: inout SceneQAUIState) {
        let mode = SceneQAClient.currentMode()
        state.connectionBadge = mode.badgeText
        state.isSetupRecommended = (mode == .needsSetup)
    }

    func requestDescription(
        question: String?,
        state: inout SceneQAUIState,
        isCameraDenied: Bool,
        cameraAccessMessage: String,
        cameraStopMessage: String?,
        snapshot: CIImage?,
        cachedDetections: [SceneDetection],
        liveState: LiveUIState,
        preambleNotice: String? = nil,
        detectOnDemand: @escaping @Sendable (CIImage, @escaping @Sendable ([SceneDetection]) -> Void) -> Void,
        onStateUpdate: @escaping @MainActor (SceneQAUIState, _ openSettings: Bool) -> Void,
        onFeedback: @escaping @MainActor (_ kind: FeedbackKind, _ speech: String) -> Void
    ) {
        let cleanedQuestion = question.flatMap(VoiceQuestionNormalizer.clean)

        if state.isLoading {
            onFeedback(.tapAcknowledge, "지금 앞 장면을 분석하고 있어요. 잠시만 기다려 주세요.")
            return
        }
        state.isListening = false
        state.liveTranscript = ""
        state.lastAskedQuestion = cleanedQuestion

        if isCameraDenied {
            state.latestAnswer = cameraAccessMessage
            onFeedback(.cameraUnavailable, cameraAccessMessage)
            return
        }
        if let stopMessage = cameraStopMessage {
            state.latestAnswer = stopMessage
            onFeedback(.cameraUnavailable, stopMessage)
            return
        }

        let mode = SceneQAClient.currentMode()
        state.connectionBadge = mode.badgeText
        state.isSetupRecommended = (mode == .needsSetup)

        guard let snapshot else {
            let unavailable = SceneQAClientError.frameUnavailable.koreanMessage
            state.latestAnswer = unavailable
            onFeedback(.failure, unavailable)
            return
        }

        let signalState = liveState.pedestrianSignal?.state
        let dropOff = liveState.dropOff
        let corridorProfile = liveState.corridorProfile
        let hasBraille = liveState.brailleMask.cells.contains(true)
        let viewIssue = liveState.decision.viewIssue
        let baseHint = Self.sensorHint(from: liveState)
        let ocrMaxItems = OnDeviceSceneSummarizer.classifyIntent(for: cleanedQuestion) == .textOrSign ? 6 : 3

        state.isLoading = true
        let activeState = state
        let ciContext = imageContext

        if mode == .needsSetup {
            let shouldIncludeTip = !hasAnnouncedSetupTip && cleanedQuestion == nil
            if shouldIncludeTip {
                hasAnnouncedSetupTip = true
            }
            if let preambleNotice, !preambleNotice.isEmpty {
                onFeedback(.tapAcknowledge, preambleNotice)
            } else if cleanedQuestion == nil {
                onFeedback(.tapAcknowledge, "앞 장면을 확인하고 있어요.")
            }

            let finishWithDetections: @Sendable ([SceneDetection]) -> Void = { detections in
                Task.detached(priority: .userInitiated) {
                    let signTexts = OnDeviceSceneSummarizer.recognizeSignTexts(
                        in: snapshot,
                        context: ciContext,
                        maxItems: ocrMaxItems
                    )
                    let answer = await OnDeviceSceneSummarizer.answerOfflineAsync(
                        question: cleanedQuestion,
                        detections: detections,
                        signalState: signalState,
                        dropOff: dropOff,
                        corridorProfile: corridorProfile,
                        hasBraille: hasBraille,
                        signTexts: signTexts,
                        viewIssue: viewIssue,
                        includeSetupTip: shouldIncludeTip
                    )
                    await MainActor.run {
                        var next = activeState
                        next.isLoading = false
                        next.latestAnswer = answer
                        next.connectionBadge = "온디바이스 답변 · AI 키 미연결"
                        next.isSetupRecommended = true
                        onStateUpdate(next, false)
                        let spoken = (preambleNotice != nil) ? "\(preambleNotice!) \(answer)" : answer
                        onFeedback(.success, spoken)
                    }
                }
            }

            if !cachedDetections.isEmpty {
                finishWithDetections(cachedDetections)
            } else {
                detectOnDemand(snapshot, finishWithDetections)
            }
            return
        }

        let onlineAck: String = {
            if let preambleNotice, !preambleNotice.isEmpty {
                return preambleNotice
            }
            return cleanedQuestion != nil ? "질문하신 내용을 확인하고 있어요." : "앞 장면을 AI로 분석하고 있어요."
        }()
        onFeedback(.tapAcknowledge, onlineAck)

        let qaClient = client
        Task.detached(priority: .userInitiated) {
            let signTexts = OnDeviceSceneSummarizer.recognizeSignTexts(
                in: snapshot,
                context: ciContext,
                maxItems: ocrMaxItems
            )
            let enrichedHint: String? = {
                var parts: [String] = []
                if let baseHint, !baseHint.isEmpty {
                    parts.append(baseHint)
                }
                if !signTexts.isEmpty {
                    parts.append("화면 인식 글자: \(signTexts.joined(separator: ", "))")
                }
                return parts.isEmpty ? nil : parts.joined(separator: " / ")
            }()

            guard let jpeg = SceneQAImageEncoder.encodeJPEG(frame: snapshot, context: ciContext) else {
                await MainActor.run {
                    var next = activeState
                    next.isLoading = false
                    let msg = SceneQAClientError.frameUnavailable.koreanMessage
                    next.latestAnswer = msg
                    onStateUpdate(next, false)
                    onFeedback(.failure, msg)
                }
                return
            }

            do {
                let result = try await qaClient.describeScene(
                    jpegData: jpeg,
                    question: cleanedQuestion,
                    detectorHint: enrichedHint
                )
                await MainActor.run {
                    var next = activeState
                    next.isLoading = false
                    next.latestAnswer = result.answer
                    next.connectionBadge = result.quotaSummaryBadge
                    next.isSetupRecommended = false
                    onStateUpdate(next, false)
                    onFeedback(.success, result.answer)
                }
            } catch let error as SceneQAClientError {
                let offlineFallback = OnDeviceSceneSummarizer.answerQuestion(
                    question: cleanedQuestion,
                    detections: cachedDetections,
                    signalState: signalState,
                    dropOff: dropOff,
                    corridorProfile: corridorProfile,
                    hasBraille: hasBraille,
                    signTexts: signTexts,
                    viewIssue: viewIssue,
                    includeSetupTip: false
                )
                await MainActor.run {
                    var next = activeState
                    next.isLoading = false
                    if error == .notConfigured {
                        next.isSetupRecommended = true
                        next.latestAnswer = error.koreanMessage
                        onStateUpdate(next, true)
                        onFeedback(.failure, error.koreanMessage)
                    } else {
                        let combined = "\(error.koreanMessage) 온디바이스 답변: \(offlineFallback)"
                        next.latestAnswer = combined
                        onStateUpdate(next, false)
                        onFeedback(.failure, combined)
                    }
                }
            } catch {
                let offlineFallback = OnDeviceSceneSummarizer.answerQuestion(
                    question: cleanedQuestion,
                    detections: cachedDetections,
                    signalState: signalState,
                    dropOff: dropOff,
                    corridorProfile: corridorProfile,
                    hasBraille: hasBraille,
                    signTexts: signTexts,
                    viewIssue: viewIssue,
                    includeSetupTip: false
                )
                let fallback = "네트워크가 불안정해 온디바이스 답변으로 안내할게요. \(offlineFallback)"
                await MainActor.run {
                    var next = activeState
                    next.isLoading = false
                    next.latestAnswer = fallback
                    onStateUpdate(next, false)
                    onFeedback(.failure, fallback)
                }
            }
        }
    }

    static func sensorHint(from liveState: LiveUIState) -> String? {
        var parts: [String] = []
        if let issue = liveState.decision.viewIssue {
            parts.append("카메라 상태 주의: \(issue.shortSubject)")
        }
        if let dropOff = liveState.dropOff {
            parts.append(String(format: "%@ 약 %.1fm", dropOff.heroHeadline, dropOff.distance))
        }
        if let signal = liveState.pedestrianSignal {
            parts.append("보행 신호: \(signal.state.heroHeadline)")
        }
        if let corridor = liveState.corridorProfile {
            parts.append(
                String(
                    format: "통로 여유(좌 %.1fm / 정면 %.1fm / 우 %.1fm)",
                    corridor.leftClearMeters,
                    corridor.centerClearMeters,
                    corridor.rightClearMeters
                )
            )
        }
        if let box = liveState.boxes.first {
            let info = [box.positionLabel, box.label, box.distanceText].compactMap { $0 }.joined(separator: " ")
            if !info.isEmpty {
                parts.append("온디바이스 주요 감지: \(info)")
            }
        }
        return parts.isEmpty ? nil : parts.joined(separator: ", ")
    }
}
