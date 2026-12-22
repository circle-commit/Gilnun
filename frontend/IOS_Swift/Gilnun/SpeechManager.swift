import AVFoundation

final class SpeechManager: NSObject, AVSpeechSynthesizerDelegate {
    /// Live guidance sentences (each with its stereo pan) and what to call if never heard.
    private struct Guidance {
        let sentences: [SpokenSentence]
        let onDropped: (() -> Void)?
    }

    private let synthesizer = AVSpeechSynthesizer()
    private let audioEngine = AVAudioEngine()
    private let playerNode = AVAudioPlayerNode()
    private var connectedSampleRate: Double = 0
    private var isSpatialPlaying = false
    private var playbackGeneration: UInt64 = 0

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
        if Self.isMutedInSimulator {
            return isSilentSpeaking
        }
        return isSpatialPlaying || synthesizer.isSpeaking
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
        if !Self.isMutedInSimulator {
            audioEngine.attach(playerNode)
        }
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
    func speak(_ text: String, onFinish: (() -> Void)? = nil, onHeard: (() -> Void)? = nil) {
        guard !text.isEmpty else { return }

        DispatchQueue.main.async {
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
            if self.speakingNotice != nil, self.isCurrentlySpeaking {
                let cancelled = self.speakingNotice
                self.speakingNotice = nil
                self.playbackGeneration &+= 1
                if Self.isMutedInSimulator {
                    self.silentSpeechWorkItem?.cancel()
                    self.silentSpeechWorkItem = nil
                    self.isSilentSpeaking = false
                    if let cancelled {
                        self.utteranceEnded(cancelled, heard: false)
                    }
                    self.speakWaiting()
                } else {
                    self.stopActiveAudio()
                    if let cancelled {
                        self.utteranceEnded(cancelled, heard: false)
                    }
                    self.speakWaiting()
                    self.deactivateAudioSessionIfIdle()
                }
            }
        }
    }

    /// Speaks live guidance with stereo panning per sentence (see `SpatialAudio`).
    func speakGuidance(
        sentences: [SpokenSentence],
        priority: SpeechPriority,
        onDropped: (() -> Void)? = nil
    ) {
        let valid = sentences.filter { !$0.text.isEmpty }
        guard !valid.isEmpty else { return }

        DispatchQueue.main.async {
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
            guard !self.isSpatialPlaying else { return }
            self.utteranceEnded(utterance, heard: true)
            self.speakWaiting()
            self.deactivateAudioSessionIfIdle()
        }
    }

    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didCancel utterance: AVSpeechUtterance) {
        DispatchQueue.main.async {
            guard !self.isSpatialPlaying else { return }
            self.utteranceEnded(utterance, heard: false)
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
        guard !Self.isMutedInSimulator, !isCurrentlySpeaking else { return }
        if audioEngine.isRunning {
            audioEngine.pause()
        }
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    }

    private func stopActiveAudio() {
        isSpatialPlaying = false
        playerNode.stop()
        synthesizer.stopSpeaking(at: .immediate)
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

        if Self.isMutedInSimulator {
            silentSpeechWorkItem?.cancel()
            silentSpeechWorkItem = nil
            isSilentSpeaking = false
        } else {
            stopActiveAudio()
        }

        if let cutOff = speakingGuidance {
            speakingGuidance = nil
            if wasSpeaking {
                cutOff.onDropped()
            }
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
            let duration = max(1.0, Double(joinedText.count) * 0.11)
            let work = DispatchWorkItem { [weak self] in
                guard let self, self.playbackGeneration == generation else { return }
                self.silentSpeechWorkItem = nil
                self.isSilentSpeaking = false
                self.utteranceEnded(tokenUtterance, heard: true)
                self.speakWaiting()
            }
            silentSpeechWorkItem = work
            DispatchQueue.main.asyncAfter(deadline: .now() + duration, execute: work)
            return
        }

        try? AVAudioSession.sharedInstance().setActive(true)

        let needsSpatialPan = sentences.contains { abs($0.pan) >= 0.03 }
        if needsSpatialPan, startSpatialPlayback(sentences: sentences, tokenUtterance: tokenUtterance, generation: generation) {
            return
        }

        // Centered speech (or fallback if audio engine could not start): use direct AVSpeechSynthesizer.
        configureUtterance(tokenUtterance, for: joinedText)
        synthesizer.speak(tokenUtterance)
    }

    private func configureUtterance(_ utterance: AVSpeechUtterance, for text: String) {
        utterance.rate = 0.48
        utterance.voice = bestVoice(for: voiceLanguage(for: text))
        utterance.prefersAssistiveTechnologySettings = true
    }

    /// Synthesizes each `SpokenSentence` via `AVSpeechSynthesizer.write` and schedules stereo-panned
    /// Float32 PCM buffers onto `AVAudioPlayerNode` so left/right hazards sound from their direction.
    private func startSpatialPlayback(
        sentences: [SpokenSentence],
        tokenUtterance: AVSpeechUtterance,
        generation: UInt64
    ) -> Bool {
        isSpatialPlaying = true
        synthesizeSpatialSentence(at: 0, sentences: sentences, tokenUtterance: tokenUtterance, generation: generation)
        return isSpatialPlaying
    }

    private func synthesizeSpatialSentence(
        at index: Int,
        sentences: [SpokenSentence],
        tokenUtterance: AVSpeechUtterance,
        generation: UInt64
    ) {
        guard playbackGeneration == generation else { return }
        guard index < sentences.count else {
            isSpatialPlaying = false
            utteranceEnded(tokenUtterance, heard: true)
            speakWaiting()
            deactivateAudioSessionIfIdle()
            return
        }

        let sentence = sentences[index]
        let partUtterance = AVSpeechUtterance(string: sentence.text)
        configureUtterance(partUtterance, for: sentence.text)

        var scheduledBuffers = 0
        var completedBuffers = 0
        var finishedWriting = false

        func checkSentenceComplete() {
            guard playbackGeneration == generation, finishedWriting, completedBuffers >= scheduledBuffers else { return }
            synthesizeSpatialSentence(at: index + 1, sentences: sentences, tokenUtterance: tokenUtterance, generation: generation)
        }

        synthesizer.write(partUtterance) { [weak self] audioBuffer in
            guard let self else { return }
            guard let pcm = audioBuffer as? AVAudioPCMBuffer else { return }

            if pcm.frameLength == 0 {
                DispatchQueue.main.async {
                    guard self.playbackGeneration == generation else { return }
                    finishedWriting = true
                    checkSentenceComplete()
                }
                return
            }

            guard let stereo = SpatialAudio.makePannedStereoBuffer(from: pcm, pan: sentence.pan) else { return }
            let sr = stereo.format.sampleRate

            DispatchQueue.main.async {
                guard self.playbackGeneration == generation else { return }
                guard self.ensurePlayerConnected(sampleRate: sr) else {
                    // Graceful fallback to centered system speech if audio engine refuses to start.
                    self.stopActiveAudio()
                    self.configureUtterance(tokenUtterance, for: tokenUtterance.speechString)
                    self.synthesizer.speak(tokenUtterance)
                    return
                }
                scheduledBuffers += 1
                self.playerNode.scheduleBuffer(stereo) { [weak self] in
                    DispatchQueue.main.async {
                        guard let self, self.playbackGeneration == generation else { return }
                        completedBuffers += 1
                        checkSentenceComplete()
                    }
                }
                if !self.playerNode.isPlaying {
                    self.playerNode.play()
                }
            }
        }
    }

    private func ensurePlayerConnected(sampleRate: Double) -> Bool {
        guard sampleRate > 0 else { return false }
        if connectedSampleRate != sampleRate {
            guard let stereoFormat = AVAudioFormat(standardFormatWithSampleRate: sampleRate, channels: 2) else {
                return false
            }
            playerNode.stop()
            if audioEngine.isRunning {
                audioEngine.stop()
            }
            audioEngine.disconnectNodeOutput(playerNode)
            audioEngine.connect(playerNode, to: audioEngine.mainMixerNode, format: stereoFormat)
            connectedSampleRate = sampleRate
        }
        if !audioEngine.isRunning {
            do {
                try audioEngine.start()
            } catch {
                return false
            }
        }
        return true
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

    private func voiceLanguage(for text: String) -> String {
        text.unicodeScalars.contains { scalar in
            (0xAC00...0xD7AF).contains(Int(scalar.value))
        } ? "ko-KR" : "en-US"
    }
}
