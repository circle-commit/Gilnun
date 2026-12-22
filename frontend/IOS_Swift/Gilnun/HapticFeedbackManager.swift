import UIKit

enum HapticEvent {
    case readableTextConfirmed
    case ocrFailed
    case modeChanged
    /// The camera stopped or cannot be used, so no guidance comes.
    case cameraStopped
    /// Urgent collision / `< 1 m` stop / red crosswalk warning during live walking.
    case liveStopDanger
    /// High-urgency obstacle or crosswalk signal change during live walking.
    case liveCaution
}

enum OCRHapticPulseState {
    case searching
    case detected
    case stabilizing
}

struct OCRHapticConfiguration {
    let searchingInterval: TimeInterval
    let candidateInterval: TimeInterval
    let timeoutInterval: TimeInterval
    let timeoutIntervalAfterNoText: TimeInterval

    static let standard = OCRHapticConfiguration(
        searchingInterval: 0.9,
        candidateInterval: 0.45,
        timeoutInterval: 12.0,
        timeoutIntervalAfterNoText: 1.5
    )
}

final class HapticFeedbackManager: NSObject {
    private let configuration: OCRHapticConfiguration
    private var pulseTimer: Timer?
    private var pulseState: OCRHapticPulseState?
    private var pulseStartedAt: Date?
    private let searchingGenerator = UIImpactFeedbackGenerator(style: .heavy)
    private let candidateGenerator = UIImpactFeedbackGenerator(style: .heavy)
    private let confirmationGenerator = UIImpactFeedbackGenerator(style: .heavy)
    private let notificationGenerator = UINotificationFeedbackGenerator()
    /// A sharp tap that feels different from the heavy OCR search pulses.
    private let modeChangeGenerator = UIImpactFeedbackGenerator(style: .rigid)
    private let mediumCautionGenerator = UIImpactFeedbackGenerator(style: .medium)

    init(configuration: OCRHapticConfiguration = .standard) {
        self.configuration = configuration
        super.init()
        prepareGenerators()
        NotificationCenter.default.addObserver(
            self,
            selector: #selector(stopRepeatingPulses),
            name: UIApplication.didEnterBackgroundNotification,
            object: nil
        )
    }

    deinit {
        NotificationCenter.default.removeObserver(self)
        pulseTimer?.invalidate()
    }

    func updateOCRPulseState(_ state: OCRHapticPulseState) {
        DispatchQueue.main.async {
            guard self.pulseState != state else { return }

            self.pulseState = state
            self.pulseStartedAt = Date()
            self.emitPulse(for: state)
            self.scheduleNextPulse(after: self.interval(for: state))
        }
    }

    @objc func stopRepeatingPulses() {
        guard Thread.isMainThread else {
            DispatchQueue.main.async {
                self.stopRepeatingPulses()
            }
            return
        }

        pulseTimer?.invalidate()
        pulseTimer = nil
        pulseState = nil
        pulseStartedAt = nil
    }

    func play(_ event: HapticEvent) {
        DispatchQueue.main.async {
            switch event {
            case .readableTextConfirmed:
                self.emitStrongDoublePulse()
                self.notificationGenerator.notificationOccurred(.success)
                self.prepareGenerators()
            case .ocrFailed, .cameraStopped:
                self.notificationGenerator.notificationOccurred(.error)
            case .modeChanged:
                self.modeChangeGenerator.impactOccurred(intensity: 1.0)
                self.modeChangeGenerator.prepare()
            case .liveStopDanger:
                self.emitUrgentTripleStopBurst()
            case .liveCaution:
                self.emitCautionTwoStepTap()
            }
        }
    }

    private func scheduleNextPulse(after interval: TimeInterval) {
        pulseTimer?.invalidate()
        let timer = Timer(timeInterval: interval, repeats: false) { [weak self] _ in
            self?.emitPulseAndReschedule()
        }
        RunLoop.main.add(timer, forMode: .common)
        pulseTimer = timer
    }

    private func emitPulseAndReschedule() {
        guard let pulseState else { return }

        emitPulse(for: pulseState)
        scheduleNextPulse(after: interval(for: pulseState))
    }

    private func emitPulse(for state: OCRHapticPulseState) {
        switch state {
        case .searching:
            searchingGenerator.impactOccurred(intensity: 1.0)
            searchingGenerator.prepare()
        case .detected:
            emitStrongDoublePulse()
            notificationGenerator.notificationOccurred(.warning)
            prepareGenerators()
        case .stabilizing:
            emitStrongDoublePulse()
            prepareGenerators()
        }
    }

    private func prepareGenerators() {
        searchingGenerator.prepare()
        candidateGenerator.prepare()
        confirmationGenerator.prepare()
        notificationGenerator.prepare()
        modeChangeGenerator.prepare()
        mediumCautionGenerator.prepare()
    }

    /// Rapid triple heavy-rigid-heavy burst + error thump for immediate stop / collision danger.
    private func emitUrgentTripleStopBurst() {
        confirmationGenerator.impactOccurred(intensity: 1.0)
        notificationGenerator.notificationOccurred(.error)
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.09) { [weak self] in
            self?.modeChangeGenerator.impactOccurred(intensity: 1.0)
        }
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.18) { [weak self] in
            self?.confirmationGenerator.impactOccurred(intensity: 1.0)
            self?.prepareGenerators()
        }
    }

    /// Medium -> sharp rigid two-step tap for high-priority live obstacle or signal alerts.
    private func emitCautionTwoStepTap() {
        mediumCautionGenerator.impactOccurred(intensity: 0.78)
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.11) { [weak self] in
            self?.modeChangeGenerator.impactOccurred(intensity: 1.0)
            self?.prepareGenerators()
        }
    }

    private func emitStrongDoublePulse() {
        candidateGenerator.impactOccurred(intensity: 1.0)
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.08) { [weak self] in
            self?.confirmationGenerator.impactOccurred(intensity: 1.0)
            self?.confirmationGenerator.prepare()
        }
    }

    private func interval(for state: OCRHapticPulseState) -> TimeInterval {
        if let pulseStartedAt,
           Date().timeIntervalSince(pulseStartedAt) >= configuration.timeoutInterval {
            return configuration.timeoutIntervalAfterNoText
        }

        switch state {
        case .searching:
            return configuration.searchingInterval
        case .detected, .stabilizing:
            return configuration.candidateInterval
        }
    }
}
