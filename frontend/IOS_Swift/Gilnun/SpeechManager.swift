import AVFoundation

final class SpeechManager: NSObject, AVSpeechSynthesizerDelegate {
    /// Live guidance and what to call if it is never heard.
    private struct Guidance {
        let text: String
        let onDropped: (() -> Void)?
    }

    private let synthesizer = AVSpeechSynthesizer()
    private var silentSpeechWorkItem: DispatchWorkItem?
    private var isSilentSpeaking = false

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
        Self.isMutedInSimulator ? isSilentSpeaking : synthesizer.isSpeaking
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
        NotificationCenter.default.addObserver(
            self,
            selector: #selector(availableVoicesChanged),
            name: AVSpeechSynthesizer.availableVoicesDidChangeNotification,
            object: nil
        )
    }

    /// Speaks right away, cutting off anything in progress: what the user asked for, such as
    /// mode announcements and OCR results. Live warnings of high urgency or more may cut it
    /// off in turn.
    /// - Parameters:
    ///   - onFinish: run when the sentence ends, finished or cut off.
    ///   - onHeard: run only when it was spoken to its end.
    func speak(_ text: String, onFinish: (() -> Void)? = nil, onHeard: (() -> Void)? = nil) {
        guard !text.isEmpty else { return }

        DispatchQueue.main.async {
            self.pendingNotice = nil
            self.reportDropped(self.guidanceQueue.clear())
            self.startSpeaking(
                text, priority: SpeechPriority(urgency: .medium), onFinish: onFinish, onHeard: onHeard, onDropped: nil
            )
        }
    }

    /// Speaks a status notice, such as the camera stopping or coming back. It never cuts off
    /// more urgent speech: it waits for that sentence and plays right after it, however long
    /// that takes. Live guidance more urgent than `priority` can cut it off; less urgent waits.
    func speakNotice(_ text: String, priority: SpeechPriority, onFinish: (() -> Void)? = nil) {
        guard !text.isEmpty else { return }

        DispatchQueue.main.async {
            if self.isCurrentlySpeaking, let current = self.currentPriority,
               current > priority || (current == priority && self.speakingNotice == nil) {
                self.pendingNotice = (text, priority, onFinish)
                return
            }
            self.pendingNotice = nil
            self.startSpeaking(text, priority: priority, onFinish: onFinish, onHeard: nil, onDropped: nil, isNotice: true)
        }
    }

    /// Takes back status notices that no longer hold (the camera is working again): a waiting
    /// one is dropped and one being spoken is cut off, so waiting guidance comes next.
    func withdrawNotices() {
        DispatchQueue.main.async {
            self.pendingNotice = nil
            if self.speakingNotice != nil, self.isCurrentlySpeaking {
                let cancelled = self.speakingNotice
                self.speakingNotice = nil
                if Self.isMutedInSimulator {
                    self.silentSpeechWorkItem?.cancel()
                    self.silentSpeechWorkItem = nil
                    self.isSilentSpeaking = false
                    if let cancelled {
                        self.utteranceEnded(cancelled, heard: false)
                    }
                    self.speakWaiting()
                } else {
                    self.synthesizer.stopSpeaking(at: .immediate)
                }
            }
        }
    }

    /// Speaks live guidance without cutting off a sentence of equal or higher priority; less
    /// urgent guidance waits for the current sentence (see `GuidanceSpeechQueue`).
    ///
    /// Guidance that is never heard, because it lost its place in the queue, waited too long
    /// or was cut off, is reported through `onDropped`, on the main thread, so whatever chose
    /// it can choose it again.
    func speakGuidance(_ text: String, priority: SpeechPriority, onDropped: (() -> Void)? = nil) {
        guard !text.isEmpty else { return }

        DispatchQueue.main.async {
            let playing = self.isCurrentlySpeaking ? self.currentPriority : nil
            let decision = self.guidanceQueue.offer(
                Guidance(text: text, onDropped: onDropped),
                priority: priority,
                now: Self.now,
                playing: playing
            )
            self.reportDropped(decision.dropped)
            if decision.speakNow {
                self.startSpeaking(text, priority: priority, onFinish: nil, onHeard: nil, onDropped: onDropped)
            }
        }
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
            self.utteranceEnded(utterance, heard: true)
            self.speakWaiting()
            self.deactivateAudioSessionIfIdle()
        }
    }

    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didCancel utterance: AVSpeechUtterance) {
        DispatchQueue.main.async {
            self.utteranceEnded(utterance, heard: false)
            // Usually another sentence has already started; if the synthesizer stopped by
            // itself, what waits must not stay stuck.
            self.speakWaiting()
            self.deactivateAudioSessionIfIdle()
        }
    }

    /// Behaves like a navigation app: speaks even when the ring/silent switch is set to
    /// silent, lowers music while speaking and pauses podcasts or audiobooks.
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

    /// Lets other apps' audio return to normal volume between prompts.
    private func deactivateAudioSessionIfIdle() {
        guard !Self.isMutedInSimulator, !synthesizer.isSpeaking else { return }
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    }

    private func startSpeaking(
        _ text: String,
        priority: SpeechPriority,
        onFinish: (() -> Void)?,
        onHeard: (() -> Void)?,
        onDropped: (() -> Void)?,
        isNotice: Bool = false
    ) {
        let wasSpeaking = isCurrentlySpeaking
        if Self.isMutedInSimulator {
            silentSpeechWorkItem?.cancel()
            silentSpeechWorkItem = nil
            isSilentSpeaking = false
        } else {
            synthesizer.stopSpeaking(at: .immediate)
        }
        // Guidance cut off before its end was not heard. One that already finished has its
        // didFinish callback on the way and is left to it.
        if let cutOff = speakingGuidance {
            speakingGuidance = nil
            if wasSpeaking {
                cutOff.onDropped()
            }
        }

        let utterance = AVSpeechUtterance(string: text)
        if let onFinish {
            finishHandlers[ObjectIdentifier(utterance)] = onFinish
        }
        if let onHeard {
            heardHandlers[ObjectIdentifier(utterance)] = onHeard
        }
        if let onDropped {
            speakingGuidance = (utterance, onDropped)
        }
        speakingNotice = isNotice ? utterance : nil
        currentPriority = priority

        if Self.isMutedInSimulator {
            isSilentSpeaking = true
            let duration = max(1.0, Double(text.count) * 0.11)
            let work = DispatchWorkItem { [weak self] in
                guard let self else { return }
                self.silentSpeechWorkItem = nil
                self.isSilentSpeaking = false
                self.utteranceEnded(utterance, heard: true)
                self.speakWaiting()
            }
            silentSpeechWorkItem = work
            DispatchQueue.main.asyncAfter(deadline: .now() + duration, execute: work)
            return
        }

        try? AVAudioSession.sharedInstance().setActive(true)
        utterance.rate = 0.48
        utterance.voice = bestVoice(for: voiceLanguage(for: text))
        // With VoiceOver on, speak in the voice, speed and pitch the user chose there.
        utterance.prefersAssistiveTechnologySettings = true
        synthesizer.speak(utterance)
    }

    private func utteranceEnded(_ utterance: AVSpeechUtterance, heard: Bool) {
        if let speaking = speakingGuidance, speaking.utterance === utterance {
            speakingGuidance = nil
            if !heard {
                speaking.onDropped()
            }
        }
        if speakingNotice === utterance {
            speakingNotice = nil
        }
        if !isCurrentlySpeaking {
            currentPriority = nil
        }
        let id = ObjectIdentifier(utterance)
        finishHandlers.removeValue(forKey: id)?()
        let onHeard = heardHandlers.removeValue(forKey: id)
        if heard {
            onHeard?()
        }
    }

    /// Nothing is playing any more: a waiting notice goes first, unless the waiting guidance is
    /// more urgent than it; the notice then waits for that guidance too.
    private func speakWaiting() {
        guard !isCurrentlySpeaking else { return }

        if let notice = pendingNotice {
            let guidanceFirst = guidanceQueue.waiting.map {
                $0.priority > notice.priority && Self.now - $0.createdAt <= guidanceQueue.lifetime
            } ?? false
            if !guidanceFirst {
                pendingNotice = nil
                startSpeaking(notice.text, priority: notice.priority, onFinish: notice.onFinish, onHeard: nil, onDropped: nil, isNotice: true)
                return
            }
        }

        let next = guidanceQueue.next(now: Self.now)
        reportDropped(next.dropped)
        if let entry = next.speak {
            startSpeaking(entry.item.text, priority: entry.priority, onFinish: nil, onHeard: nil, onDropped: entry.item.onDropped)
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

    /// Prefers premium, then enhanced voices downloaded in Settings > Accessibility >
    /// Spoken Content > Voices; the built-in compact voice sounds noticeably robotic.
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

    private func voiceLanguage(for text: String) -> String {
        text.unicodeScalars.contains { scalar in
            (0xAC00...0xD7AF).contains(Int(scalar.value))
        } ? "ko-KR" : "en-US"
    }
}
