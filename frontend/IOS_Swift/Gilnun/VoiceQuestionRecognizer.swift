import AVFoundation
import Foundation
import Speech

nonisolated enum VoicePermissionError: Error, Equatable, Sendable {
    case microphoneDenied
    case speechRecognitionDenied
    case recognizerUnavailable
    case audioEngineFailed

    var koreanFallbackNotice: String {
        switch self {
        case .microphoneDenied:
            return "마이크 권한이 꺼져 있어 앞 장면 요약으로 안내할게요. 설정 앱의 길눈에서 마이크를 켤 수 있어요."
        case .speechRecognitionDenied:
            return "음성 인식 권한이 꺼져 있어 앞 장면 요약으로 안내할게요."
        case .recognizerUnavailable, .audioEngineFailed:
            return "지금 음성 인식을 시작할 수 없어 앞 장면 요약으로 안내할게요."
        }
    }
}

/// Cleans raw Korean speech-to-text output and rejects single-syllable hesitation fillers.
nonisolated enum VoiceQuestionNormalizer {
    private static let hesitationFillers: Set<String> = [
        "어", "음", "아", "그", "저", "흠", "에", "응",
    ]

    static func clean(_ raw: String) -> String? {
        let collapsed = raw
            .components(separatedBy: .whitespacesAndNewlines)
            .filter { !$0.isEmpty }
            .joined(separator: " ")
            .trimmingCharacters(in: CharacterSet(charactersIn: ".,!~·- "))

        guard !collapsed.isEmpty else { return nil }
        let stripped = collapsed.trimmingCharacters(in: CharacterSet(charactersIn: "?？. "))
        guard !stripped.isEmpty, !hesitationFillers.contains(stripped) else {
            return nil
        }
        return collapsed
    }
}

/// Pure timing state machine for Push-to-Talk & hands-free voice endpointing.
nonisolated struct VoiceEndpointDetector: Sendable {
    enum Action: Equatable, Sendable {
        case keepListening
        case finalizeWithQuestion(String)
        case finishWithoutQuestion
    }

    var silenceFinalizeDuration: TimeInterval = 1.25
    var noSpeechTimeout: TimeInterval = 5.0
    var maxRecordingDuration: TimeInterval = 9.0

    private(set) var startedAt: TimeInterval = 0
    private(set) var lastTranscriptChangeAt: TimeInterval = 0
    private(set) var latestCleanedQuestion: String?
    private(set) var sawFinalResult = false

    mutating func start(at now: TimeInterval) {
        startedAt = now
        lastTranscriptChangeAt = now
        latestCleanedQuestion = nil
        sawFinalResult = false
    }

    mutating func observeTranscript(_ rawText: String, isFinal: Bool, at now: TimeInterval) {
        let cleaned = VoiceQuestionNormalizer.clean(rawText)
        if cleaned != latestCleanedQuestion, cleaned != nil {
            latestCleanedQuestion = cleaned
            lastTranscriptChangeAt = now
        }
        if isFinal {
            sawFinalResult = true
        }
    }

    func evaluate(at now: TimeInterval, isHoldingButton: Bool) -> Action {
        let elapsed = max(0, now - startedAt)

        if sawFinalResult {
            if let question = latestCleanedQuestion {
                return .finalizeWithQuestion(question)
            }
            return .finishWithoutQuestion
        }

        if elapsed >= maxRecordingDuration {
            if let question = latestCleanedQuestion {
                return .finalizeWithQuestion(question)
            }
            return .finishWithoutQuestion
        }

        // While the user keeps their finger pressed on the PTT button, wait until release (up to maxRecordingDuration).
        guard !isHoldingButton else {
            return .keepListening
        }

        if let question = latestCleanedQuestion {
            if now - lastTranscriptChangeAt >= silenceFinalizeDuration {
                return .finalizeWithQuestion(question)
            }
            return .keepListening
        }

        if elapsed >= noSpeechTimeout {
            return .finishWithoutQuestion
        }
        return .keepListening
    }
}

/// Real-time Korean (`ko-KR`) speech recognizer powering Push-to-Talk and hands-free scene questions.
///
/// Audio tap installation and recognition task callbacks are created in `nonisolated` static helpers
/// so CoreAudio's realtime tap thread never inherits `@MainActor` isolation under Swift 6.
@MainActor
final class VoiceQuestionRecognizer {
    enum CompletionOutcome: Equatable, Sendable {
        case recognizedQuestion(String)
        case emptySpeechFallback
        case permissionFallback(VoicePermissionError)
        case cancelled
    }

    private let speechRecognizer = SFSpeechRecognizer(locale: Locale(identifier: "ko-KR"))
    private var audioEngine: AVAudioEngine?
    private var recognitionRequest: SFSpeechAudioBufferRecognitionRequest?
    private var recognitionTask: SFSpeechRecognitionTask?
    private var endpointTimer: Timer?
    private var endpointDetector = VoiceEndpointDetector()

    private(set) var isListening = false
    private(set) var isHoldingButton = false
    private var pressStartedAt: TimeInterval = 0
    private var sessionToken: UInt64 = 0
    private var hasInstalledTap = false

    private var onTranscriptUpdate: ((String) -> Void)?
    private var onCompletion: ((CompletionOutcome) -> Void)?

    deinit {
        endpointTimer?.invalidate()
    }

    /// Starts listening from the microphone (requesting permissions lazily on first use).
    func startListening(
        isHoldingButton: Bool,
        onListeningStarted: @escaping @MainActor () -> Void,
        onTranscriptUpdate: @escaping @MainActor (String) -> Void,
        onCompletion: @escaping @MainActor (CompletionOutcome) -> Void
    ) {
        stopAudioHardware()
        sessionToken &+= 1
        let activeToken = sessionToken
        self.isHoldingButton = isHoldingButton
        self.pressStartedAt = Self.uptime
        self.onTranscriptUpdate = onTranscriptUpdate
        self.onCompletion = onCompletion

        Task { @MainActor [weak self] in
            guard let self, self.sessionToken == activeToken else { return }

            let micGranted = await Self.requestMicrophonePermission()
            guard self.sessionToken == activeToken else { return }
            guard micGranted else {
                self.finish(with: .permissionFallback(.microphoneDenied))
                return
            }

            let speechStatus = await Self.requestSpeechAuthorization()
            guard self.sessionToken == activeToken else { return }
            guard speechStatus == .authorized else {
                self.finish(with: .permissionFallback(.speechRecognitionDenied))
                return
            }

            guard let recognizer = self.speechRecognizer, recognizer.isAvailable else {
                self.finish(with: .permissionFallback(.recognizerUnavailable))
                return
            }

            do {
                try self.beginAudioAndRecognition(recognizer: recognizer, token: activeToken)
                onListeningStarted()
            } catch {
                self.finish(with: .permissionFallback(.audioEngineFailed))
            }
        }
    }

    /// Called when the user lifts their finger from the `질문` button.
    ///
    /// - If they held and spoke (`>= 0.75s` with valid speech, or held `>= 1.3s`), submits immediately.
    /// - If they only long-pressed briefly (`< 0.75s`) to trigger voice mode before speaking, keeps
    ///   listening hands-free and auto-submits `1.25s` after they finish speaking.
    func handleButtonReleased() {
        isHoldingButton = false
        guard isListening else { return }

        let heldDuration = Self.uptime - pressStartedAt
        if let question = endpointDetector.latestCleanedQuestion, heldDuration >= 0.70 {
            finish(with: .recognizedQuestion(question))
        } else if heldDuration >= 1.60, endpointDetector.latestCleanedQuestion == nil {
            finish(with: .emptySpeechFallback)
        }
    }

    /// Explicitly finalizes whatever has been spoken so far (e.g., tapping the `● 듣는 중` button).
    func finishNow() {
        guard isListening else { return }
        if let question = endpointDetector.latestCleanedQuestion {
            finish(with: .recognizedQuestion(question))
        } else {
            finish(with: .emptySpeechFallback)
        }
    }

    /// Immediately aborts recording without submitting a scene question (user cancel or `< 1m` stop emergency).
    func cancel() {
        sessionToken &+= 1
        let callback = onCompletion
        stopAudioHardware()
        isListening = false
        isHoldingButton = false
        onTranscriptUpdate = nil
        onCompletion = nil
        callback?(.cancelled)
    }

    // MARK: - Internal Audio & SFSpeechRecognizer Wiring

    private func beginAudioAndRecognition(recognizer: SFSpeechRecognizer, token: UInt64) throws {
        #if os(iOS)
        let audioSession = AVAudioSession.sharedInstance()
        try audioSession.setCategory(
            .playAndRecord,
            mode: .measurement,
            options: [.duckOthers, .defaultToSpeaker, .allowBluetoothHFP]
        )
        try audioSession.setActive(true, options: .notifyOthersOnDeactivation)
        #endif

        let request = SFSpeechAudioBufferRecognitionRequest()
        request.shouldReportPartialResults = true
        if #available(iOS 16.0, macOS 13.0, *) {
            request.addsPunctuation = true
        }
        // Prefer fast private on-device Korean recognition whenever downloaded on the device.
        if recognizer.supportsOnDeviceRecognition {
            request.requiresOnDeviceRecognition = true
        }

        let engine = AVAudioEngine()
        let inputNode = engine.inputNode
        let format = inputNode.outputFormat(forBus: 0)
        guard format.sampleRate > 0, format.channelCount > 0 else {
            throw VoicePermissionError.audioEngineFailed
        }

        Self.installAudioTap(on: inputNode, format: format, request: request)
        hasInstalledTap = true

        engine.prepare()
        try engine.start()

        self.audioEngine = engine
        self.recognitionRequest = request
        self.isListening = true
        self.endpointDetector.start(at: Self.uptime)

        self.recognitionTask = Self.startRecognitionTask(
            recognizer: recognizer,
            request: request
        ) { [weak self] transcript, isFinal, hasError in
            Task { @MainActor [weak self] in
                guard let self, self.sessionToken == token, self.isListening else { return }
                if let transcript {
                    let now = Self.uptime
                    self.endpointDetector.observeTranscript(transcript, isFinal: isFinal, at: now)
                    if let cleaned = self.endpointDetector.latestCleanedQuestion {
                        self.onTranscriptUpdate?(cleaned)
                    }
                    if isFinal {
                        self.evaluateEndpoint(now: now)
                        return
                    }
                }
                if hasError {
                    if let question = self.endpointDetector.latestCleanedQuestion {
                        self.finish(with: .recognizedQuestion(question))
                    } else {
                        self.finish(with: .emptySpeechFallback)
                    }
                }
            }
        }

        startEndpointTimer(token: token)
    }

    private func startEndpointTimer(token: UInt64) {
        endpointTimer?.invalidate()
        let timer = Timer(timeInterval: 0.20, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated {
                guard let self, self.sessionToken == token, self.isListening else { return }
                self.evaluateEndpoint(now: Self.uptime)
            }
        }
        RunLoop.main.add(timer, forMode: .common)
        endpointTimer = timer
    }

    private func evaluateEndpoint(now: TimeInterval) {
        switch endpointDetector.evaluate(at: now, isHoldingButton: isHoldingButton) {
        case .keepListening:
            break
        case .finalizeWithQuestion(let question):
            finish(with: .recognizedQuestion(question))
        case .finishWithoutQuestion:
            finish(with: .emptySpeechFallback)
        }
    }

    private func finish(with outcome: CompletionOutcome) {
        sessionToken &+= 1
        let callback = onCompletion
        stopAudioHardware()
        isListening = false
        isHoldingButton = false
        onTranscriptUpdate = nil
        onCompletion = nil
        callback?(outcome)
    }

    private func stopAudioHardware() {
        endpointTimer?.invalidate()
        endpointTimer = nil

        recognitionRequest?.endAudio()
        recognitionRequest = nil

        recognitionTask?.cancel()
        recognitionTask = nil

        if let engine = audioEngine {
            if hasInstalledTap {
                engine.inputNode.removeTap(onBus: 0)
                hasInstalledTap = false
            }
            if engine.isRunning {
                engine.stop()
            }
        }
        audioEngine = nil
    }

    private static var uptime: TimeInterval {
        ProcessInfo.processInfo.systemUptime
    }

    // MARK: - Nonisolated Audio Tap & Authorization Helpers (Swift 6 Realtime Thread Safe)

    private nonisolated static func installAudioTap(
        on inputNode: AVAudioInputNode,
        format: AVAudioFormat,
        request: SFSpeechAudioBufferRecognitionRequest
    ) {
        inputNode.removeTap(onBus: 0)
        inputNode.installTap(onBus: 0, bufferSize: 1024, format: format) { buffer, _ in
            request.append(buffer)
        }
    }

    private nonisolated static func startRecognitionTask(
        recognizer: SFSpeechRecognizer,
        request: SFSpeechAudioBufferRecognitionRequest,
        handler: @escaping @Sendable (_ transcript: String?, _ isFinal: Bool, _ hasError: Bool) -> Void
    ) -> SFSpeechRecognitionTask {
        recognizer.recognitionTask(with: request) { result, error in
            let text = result?.bestTranscription.formattedString
            let isFinal = result?.isFinal ?? false
            handler(text, isFinal, error != nil)
        }
    }

    private nonisolated static func requestMicrophonePermission() async -> Bool {
        switch AVAudioApplication.shared.recordPermission {
        case .granted:
            return true
        case .denied:
            return false
        case .undetermined:
            return await AVAudioApplication.requestRecordPermission()
        @unknown default:
            return false
        }
    }

    private nonisolated static func requestSpeechAuthorization() async -> SFSpeechRecognizerAuthorizationStatus {
        let current = SFSpeechRecognizer.authorizationStatus()
        if current != .notDetermined {
            return current
        }
        return await withCheckedContinuation { continuation in
            SFSpeechRecognizer.requestAuthorization { status in
                continuation.resume(returning: status)
            }
        }
    }
}
