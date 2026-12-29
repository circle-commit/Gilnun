import AVFoundation
#if canImport(UIKit)
import UIKit
#endif

final class SpeechManager: NSObject, AVSpeechSynthesizerDelegate {
    /// Live guidance sentences (each with its stereo pan metadata) and what to call if never heard.
    private struct Guidance {
        let sentences: [SpokenSentence]
        let onDropped: (() -> Void)?
    }

    private let synthesizer = AVSpeechSynthesizer()
    private var activeUtterance: AVSpeechUtterance?
    private var playbackGeneration: UInt64 = 0
    private var speechWatchdogWorkItem: DispatchWorkItem?
    private var sessionDeactivateWorkItem: DispatchWorkItem?

    private var silentSpeechWorkItem: DispatchWorkItem?
    private var isSilentSpeaking = false
    /// True while the microphone is actively recording a user's spoken scene question.
    private(set) var isRecordingVoiceInput = false

    private static var isMutedInSimulator: Bool {
        #if targetEnvironment(simulator)
        if ProcessInfo.processInfo.environment["GILNUN_ENABLE_SIM_AUDIO"] == "1"
            || UserDefaults.standard.bool(forKey: "GilnunEnableSimAudio") {
            return false
        }
        return true
        #else
        return ProcessInfo.processInfo.environment["GILNUN_MUTE_SPEECH"] == "1"
            || UserDefaults.standard.bool(forKey: "GilnunMuteSpeech")
        #endif
    }

    private var isCurrentlySpeaking: Bool {
        if Self.isMutedInSimulator {
            return isSilentSpeaking
        }
        return activeUtterance != nil
    }

    /// Run when a sentence ends, finished or cut off.
    private var finishHandlers: [ObjectIdentifier: () -> Void] = [:]
    /// Run only when a sentence was spoken to its end.
    private var heardHandlers: [ObjectIdentifier: () -> Void] = [:]
    /// Priority of what is being spoken now; `nil` when idle.
    private var currentPriority: SpeechPriority?
    /// Live guidance waiting for the current sentence to finish.
    private var guidanceQueue = GuidanceSpeechQueue<Guidance>()
    /// A status notice waiting for more urgent speech to finish; it does not expire.
    private var pendingNotice: (text: String, priority: SpeechPriority, onFinish: (() -> Void)?)?
    /// Live guidance being spoken now, reported as dropped if something cuts it off.
    private var speakingGuidance: (utterance: AVSpeechUtterance, onDropped: () -> Void)?
    /// The status notice being spoken now, so it can be taken back once it no longer holds.
    private var speakingNotice: AVSpeechUtterance?
    /// Chosen voice per language (identifiers), cleared when the user downloads new voices.
    private var voiceIdentifiers: [String: String] = [:]

    override init() {
        super.init()
        synthesizer.delegate = self
        configureAudioSession()
        let center = NotificationCenter.default
        center.addObserver(
            self,
            selector: #selector(availableVoicesChanged),
            name: AVSpeechSynthesizer.availableVoicesDidChangeNotification,
            object: nil
        )
        center.addObserver(
            self,
            selector: #selector(audioSessionInterrupted(_:)),
            name: AVAudioSession.interruptionNotification,
            object: AVAudioSession.sharedInstance()
        )
        center.addObserver(
            self,
            selector: #selector(mediaServicesWereReset),
            name: AVAudioSession.mediaServicesWereResetNotification,
            object: AVAudioSession.sharedInstance()
        )
    }

    deinit {
        speechWatchdogWorkItem?.cancel()
        sessionDeactivateWorkItem?.cancel()
        silentSpeechWorkItem?.cancel()
        NotificationCenter.default.removeObserver(self)
    }

    /// Speaks right away, cutting off anything in progress: what the user asked for, such as
    /// mode announcements, AI scene descriptions, and OCR results. Live warnings of high urgency
    /// or more may cut it off in turn.
    func speak(_ text: String, onFinish: (() -> Void)? = nil, onHeard: (() -> Void)? = nil) {
        guard !text.isEmpty else { return }

        DispatchQueue.main.async {
            if self.isRecordingVoiceInput {
                self.isRecordingVoiceInput = false
                self.configureAudioSession()
            }
            self.pendingNotice = nil
            self.reportDropped(self.guidanceQueue.clear())
            self.startSpeaking(
                [SpokenSentence(text: text, pan: 0)],
                priority: SpeechPriority(urgency: .medium),
                onFinish: onFinish,
                onHeard: onHeard,
                onDropped: nil
            )
        }
    }

    /// Speaks a status notice, such as the camera stopping or coming back. It never cuts off
    /// more urgent speech: it waits for that sentence and plays right after it.
    func speakNotice(_ text: String, priority: SpeechPriority, onFinish: (() -> Void)? = nil) {
        guard !text.isEmpty else { return }

        DispatchQueue.main.async {
            if self.isCurrentlySpeaking, let current = self.currentPriority,
               current > priority || (current == priority && self.speakingNotice == nil) {
                self.pendingNotice = (text, priority, onFinish)
                return
            }
            self.pendingNotice = nil
            self.startSpeaking(
                [SpokenSentence(text: text, pan: 0)],
                priority: priority,
                onFinish: onFinish,
                onHeard: nil,
                onDropped: nil,
                isNotice: true
            )
        }
    }

    /// Takes back status notices that no longer hold (the camera is working again).
    func withdrawNotices() {
        DispatchQueue.main.async {
            self.pendingNotice = nil
            if let cancelled = self.speakingNotice, self.isCurrentlySpeaking {
                self.speakingNotice = nil
                self.playbackGeneration &+= 1
                self.speechWatchdogWorkItem?.cancel()
                self.speechWatchdogWorkItem = nil

                if Self.isMutedInSimulator {
                    self.silentSpeechWorkItem?.cancel()
                    self.silentSpeechWorkItem = nil
                    self.isSilentSpeaking = false
                } else {
                    if self.activeUtterance === cancelled {
                        self.activeUtterance = nil
                    }
                    self.synthesizer.stopSpeaking(at: .immediate)
                }
                self.currentPriority = nil
                self.settleHandlers(for: cancelled, heard: false)
                self.speakWaiting()
                self.scheduleAudioSessionDeactivationIfIdle()
            }
        }
    }

    /// Silences any active TTS utterance immediately and holds non-emergency background speech
    /// while `VoiceQuestionRecognizer` records from the microphone.
    func pauseForVoiceInput() {
        let work = {
            self.isRecordingVoiceInput = true
            self.pendingNotice = nil
            self.reportDropped(self.guidanceQueue.clear())
            self.playbackGeneration &+= 1
            self.speechWatchdogWorkItem?.cancel()
            self.speechWatchdogWorkItem = nil
            self.sessionDeactivateWorkItem?.cancel()
            self.sessionDeactivateWorkItem = nil

            let previousActive = self.activeUtterance
            self.activeUtterance = nil
            self.currentPriority = nil

            if Self.isMutedInSimulator {
                self.silentSpeechWorkItem?.cancel()
                self.silentSpeechWorkItem = nil
                self.isSilentSpeaking = false
            } else {
                if previousActive != nil || self.synthesizer.isSpeaking {
                    self.synthesizer.stopSpeaking(at: .immediate)
                }
            }

            if let previousActive {
                self.settleHandlers(for: previousActive, heard: false)
            }
        }
        if Thread.isMainThread {
            work()
        } else {
            DispatchQueue.main.async(execute: work)
        }
    }

    /// Releases the microphone hold and restores the navigation `.playback` / `.voicePrompt` session.
    func resumeAfterVoiceInput() {
        let work = {
            guard self.isRecordingVoiceInput else { return }
            self.isRecordingVoiceInput = false
            self.configureAudioSession()
        }
        if Thread.isMainThread {
            work()
        } else {
            DispatchQueue.main.async(execute: work)
        }
    }

    /// Speaks live guidance sentences reliably through `AVSpeechSynthesizer.speak`.
    func speakGuidance(
        sentences: [SpokenSentence],
        priority: SpeechPriority,
        onDropped: (() -> Void)? = nil
    ) {
        let valid = sentences.filter { !$0.text.isEmpty }
        guard !valid.isEmpty else { return }

        DispatchQueue.main.async {
            // While the user is speaking a voice question, suppress non-emergency background
            // chatter so TTS does not bleed into the open microphone; critical/stop emergencies
            // cancel recording upstream and always break through.
            if self.isRecordingVoiceInput, !priority.isStopWarning, priority.urgency < .critical {
                onDropped?()
                return
            }
            if self.isRecordingVoiceInput {
                self.isRecordingVoiceInput = false
                self.configureAudioSession()
            }
            let playing = self.isCurrentlySpeaking ? self.currentPriority : nil
            let decision = self.guidanceQueue.offer(
                Guidance(sentences: valid, onDropped: onDropped),
                priority: priority,
                now: Self.now,
                playing: playing
            )
            self.reportDropped(decision.dropped)
            if decision.speakNow {
                self.startSpeaking(valid, priority: priority, onFinish: nil, onHeard: nil, onDropped: onDropped)
            }
        }
    }

    /// Convenience overload for centered single-string live guidance.
    func speakGuidance(_ text: String, priority: SpeechPriority, onDropped: (() -> Void)? = nil) {
        guard !text.isEmpty else { return }
        speakGuidance(sentences: [SpokenSentence(text: text, pan: 0)], priority: priority, onDropped: onDropped)
    }

    func speakGuidance(_ text: String, urgency: RiskLevel) {
        speakGuidance(text, priority: SpeechPriority(urgency: urgency))
    }

    /// Drops live guidance that is still waiting to be spoken (e.g. after a mode switch).
    func clearPendingGuidance() {
        DispatchQueue.main.async {
            self.reportDropped(self.guidanceQueue.clear())
        }
    }

    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
        DispatchQueue.main.async {
            self.handleSynthesizerCompletion(for: utterance, heard: true)
        }
    }

    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didCancel utterance: AVSpeechUtterance) {
        DispatchQueue.main.async {
            self.handleSynthesizerCompletion(for: utterance, heard: false)
        }
    }

    private func handleSynthesizerCompletion(for utterance: AVSpeechUtterance, heard: Bool) {
        // Settle any leftover handlers for an older utterance, but never let an asynchronous
        // `didCancel` from a preempted utterance clear `activeUtterance` or deactivate the
        // audio session underneath a newly started utterance.
        guard activeUtterance === utterance else {
            settleHandlers(for: utterance, heard: heard)
            return
        }

        speechWatchdogWorkItem?.cancel()
        speechWatchdogWorkItem = nil
        activeUtterance = nil
        currentPriority = nil
        settleHandlers(for: utterance, heard: heard)
        speakWaiting()
        scheduleAudioSessionDeactivationIfIdle()
    }

    /// Behaves like a navigation app: speaks even when the iPhone Ring/Silent switch is set to
    /// Silent, lowers music while speaking, and pauses podcasts or audiobooks.
    private func configureAudioSession() {
        guard !Self.isMutedInSimulator else { return }
        do {
            try AVAudioSession.sharedInstance().setCategory(
                .playback,
                mode: .voicePrompt,
                options: [.duckOthers, .interruptSpokenAudioAndMixWithOthers]
            )
        } catch {
            print("Audio session setup failed: \(error)")
        }
    }

    private func activateAudioSessionForSpeech() {
        guard !Self.isMutedInSimulator else { return }
        sessionDeactivateWorkItem?.cancel()
        sessionDeactivateWorkItem = nil
        let session = AVAudioSession.sharedInstance()
        if session.category != .playback || session.mode != .voicePrompt {
            configureAudioSession()
        }
        try? session.setActive(true)
    }

    /// Debounces audio-session deactivation so back-to-back guidance warnings do not thrash
    /// Bluetooth/speaker hardware or fight with ReplayKit screen recording.
    private func scheduleAudioSessionDeactivationIfIdle() {
        guard !Self.isMutedInSimulator, !isCurrentlySpeaking else { return }
        sessionDeactivateWorkItem?.cancel()
        let work = DispatchWorkItem { [weak self] in
            guard let self, !self.isCurrentlySpeaking else { return }
            try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
        }
        sessionDeactivateWorkItem = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 2.5, execute: work)
    }

    private func startSpeaking(
        _ sentences: [SpokenSentence],
        priority: SpeechPriority,
        onFinish: (() -> Void)?,
        onHeard: (() -> Void)?,
        onDropped: (() -> Void)?,
        isNotice: Bool = false
    ) {
        let joinedText = sentences.map(\.text).joined(separator: " ")
        guard !joinedText.isEmpty else { return }

        let wasSpeaking = isCurrentlySpeaking
        playbackGeneration &+= 1
        let generation = playbackGeneration

        speechWatchdogWorkItem?.cancel()
        speechWatchdogWorkItem = nil
        sessionDeactivateWorkItem?.cancel()
        sessionDeactivateWorkItem = nil

        let previousActive = activeUtterance
        activeUtterance = nil

        if Self.isMutedInSimulator {
            silentSpeechWorkItem?.cancel()
            silentSpeechWorkItem = nil
            isSilentSpeaking = false
        } else if previousActive != nil || synthesizer.isSpeaking {
            synthesizer.stopSpeaking(at: .immediate)
        }

        if let cutOff = speakingGuidance {
            speakingGuidance = nil
            if wasSpeaking {
                cutOff.onDropped()
            }
        }
        if let previousActive {
            if speakingNotice === previousActive {
                speakingNotice = nil
            }
            let prevID = ObjectIdentifier(previousActive)
            heardHandlers.removeValue(forKey: prevID)
            finishHandlers.removeValue(forKey: prevID)?()
        }

        let tokenUtterance = AVSpeechUtterance(string: joinedText)
        if let onFinish {
            finishHandlers[ObjectIdentifier(tokenUtterance)] = onFinish
        }
        if let onHeard {
            heardHandlers[ObjectIdentifier(tokenUtterance)] = onHeard
        }
        if let onDropped {
            speakingGuidance = (tokenUtterance, onDropped)
        }
        speakingNotice = isNotice ? tokenUtterance : nil
        currentPriority = priority

        if Self.isMutedInSimulator {
            isSilentSpeaking = true
            let rateScale = VoiceGuidanceSettingsStore.current().speechRate.durationScale
            let duration = max(0.75, Double(joinedText.count) * 0.11 * rateScale)
            let work = DispatchWorkItem { [weak self] in
                guard let self, self.playbackGeneration == generation else { return }
                self.silentSpeechWorkItem = nil
                self.isSilentSpeaking = false
                self.currentPriority = nil
                self.settleHandlers(for: tokenUtterance, heard: true)
                self.speakWaiting()
            }
            silentSpeechWorkItem = work
            DispatchQueue.main.asyncAfter(deadline: .now() + duration, execute: work)
            return
        }

        activateAudioSessionForSpeech()
        configureUtterance(tokenUtterance, for: joinedText)
        activeUtterance = tokenUtterance
        armSpeechWatchdog(for: tokenUtterance, textLength: joinedText.count, generation: generation)
        synthesizer.speak(tokenUtterance)
    }

    /// Ensures `activeUtterance` never wedges the guidance queue if iOS drops a TTS delegate
    /// callback across an audio route switch, Siri invocation, or screen-recording glitch.
    private func armSpeechWatchdog(for utterance: AVSpeechUtterance, textLength: Int, generation: UInt64) {
        let timeout = max(4.5, Double(textLength) * 0.24 + 2.5)
        let watchdog = DispatchWorkItem { [weak self] in
            guard let self,
                  self.playbackGeneration == generation,
                  self.activeUtterance === utterance else { return }
            self.speechWatchdogWorkItem = nil
            self.activeUtterance = nil
            self.currentPriority = nil
            self.synthesizer.stopSpeaking(at: .immediate)
            self.settleHandlers(for: utterance, heard: false)
            self.speakWaiting()
            self.scheduleAudioSessionDeactivationIfIdle()
        }
        speechWatchdogWorkItem = watchdog
        DispatchQueue.main.asyncAfter(deadline: .now() + timeout, execute: watchdog)
    }

    private func configureUtterance(_ utterance: AVSpeechUtterance, for text: String) {
        let prefs = VoiceGuidanceSettingsStore.current()
        utterance.volume = 1.0
        utterance.rate = prefs.speechRate.utteranceRate
        utterance.voice = bestVoice(for: voiceLanguage(for: text))
        #if canImport(UIKit)
        utterance.prefersAssistiveTechnologySettings = UIAccessibility.isVoiceOverRunning && !prefs.hasExplicitSpeechRate
        #endif
    }

    private func settleHandlers(for utterance: AVSpeechUtterance, heard: Bool) {
        if let speaking = speakingGuidance, speaking.utterance === utterance {
            speakingGuidance = nil
            if !heard {
                speaking.onDropped()
            }
        }
        if speakingNotice === utterance {
            speakingNotice = nil
        }
        let id = ObjectIdentifier(utterance)
        finishHandlers.removeValue(forKey: id)?()
        let onHeard = heardHandlers.removeValue(forKey: id)
        if heard {
            onHeard?()
        }
    }

    private func speakWaiting() {
        guard !isCurrentlySpeaking else { return }

        if let notice = pendingNotice {
            let guidanceFirst = guidanceQueue.waiting.map {
                $0.priority > notice.priority && Self.now - $0.createdAt <= guidanceQueue.lifetime
            } ?? false
            if !guidanceFirst {
                pendingNotice = nil
                startSpeaking(
                    [SpokenSentence(text: notice.text, pan: 0)],
                    priority: notice.priority,
                    onFinish: notice.onFinish,
                    onHeard: nil,
                    onDropped: nil,
                    isNotice: true
                )
                return
            }
        }

        let next = guidanceQueue.next(now: Self.now)
        reportDropped(next.dropped)
        if let entry = next.speak {
            startSpeaking(
                entry.item.sentences,
                priority: entry.priority,
                onFinish: nil,
                onHeard: nil,
                onDropped: entry.item.onDropped
            )
        }
    }

    private func reportDropped(_ dropped: [Guidance]) {
        for guidance in dropped {
            guidance.onDropped?()
        }
    }

    private static var now: TimeInterval {
        ProcessInfo.processInfo.systemUptime
    }

    private func bestVoice(for language: String) -> AVSpeechSynthesisVoice? {
        if let identifier = voiceIdentifiers[language], let voice = AVSpeechSynthesisVoice(identifier: identifier) {
            return voice
        }

        let voice = AVSpeechSynthesisVoice.speechVoices()
            .filter { $0.language == language && $0.quality != .default }
            .max { $0.quality.rawValue < $1.quality.rawValue }
            ?? AVSpeechSynthesisVoice(language: language)
        voiceIdentifiers[language] = voice?.identifier
        return voice
    }

    @objc private func availableVoicesChanged() {
        DispatchQueue.main.async {
            self.voiceIdentifiers.removeAll()
        }
    }

    @objc private func audioSessionInterrupted(_ notification: Notification) {
        let typeValue = notification.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt
        let type = typeValue.flatMap(AVAudioSession.InterruptionType.init(rawValue:))
        DispatchQueue.main.async {
            guard type == .began, let active = self.activeUtterance else {
                if type == .ended {
                    self.configureAudioSession()
                    self.speakWaiting()
                }
                return
            }
            self.speechWatchdogWorkItem?.cancel()
            self.speechWatchdogWorkItem = nil
            self.activeUtterance = nil
            self.currentPriority = nil
            self.synthesizer.stopSpeaking(at: .immediate)
            self.settleHandlers(for: active, heard: false)
        }
    }

    @objc private func mediaServicesWereReset() {
        DispatchQueue.main.async {
            self.voiceIdentifiers.removeAll()
            self.speechWatchdogWorkItem?.cancel()
            self.speechWatchdogWorkItem = nil
            if let active = self.activeUtterance {
                self.activeUtterance = nil
                self.settleHandlers(for: active, heard: false)
            }
            self.currentPriority = nil
            self.configureAudioSession()
            self.speakWaiting()
        }
    }

    private func voiceLanguage(for text: String) -> String {
        text.unicodeScalars.contains { scalar in
            (0xAC00...0xD7AF).contains(Int(scalar.value))
        } ? "ko-KR" : "en-US"
    }
}
