import AVFoundation
import Foundation

/// Encapsulates Vision OCR frame pacing, stability tracking, number confirmation, auto-torch
/// dark-frame counting, and duplicate suppression for Text Reading mode.
nonisolated final class TextReadingCoordinator: @unchecked Sendable {
    /// Frames this dark mean auto exposure has run out, so text mode lights the page.
    static let darkBrightness = 45.0
    let fullOCRCooldown: TimeInterval = 3.0

    private let frameAnalyzer = OCRFrameAnalyzer()
    private let stabilityTracker = TextStabilityTracker()
    private let duplicateSuppressor = DuplicateTextSuppressor()

    private var lastFullOCRRequestDate: Date = .distantPast
    private var darkFrameCount = 0
    private var pendingDetail: (read: DetailRead, date: Date)?

    func reset() {
        stabilityTracker.reset()
        frameAnalyzer.reset { [weak self] in
            self?.darkFrameCount = 0
            self?.pendingDetail = nil
        }
    }

    func setMinimumFrameInterval(_ interval: TimeInterval) {
        frameAnalyzer.setMinimumFrameInterval(interval)
    }

    /// Evaluates duplicate suppression at the moment the text is actually ready to be spoken on MainActor.
    func shouldSpeakConfirmedText(_ detectedText: String, notes: String) -> Bool {
        detectedText.isEmpty ? !notes.isEmpty : duplicateSuppressor.shouldSpeak(detectedText)
    }

    static func formatSpokenGuide(detectedText: String, notes: String = "") -> String {
        detectedText.isEmpty && notes.isEmpty
            ? "현재 화면에서 읽을 수 있는 문자를 찾지 못했습니다."
            : [detectedText, notes].filter { !$0.isEmpty }.joined(separator: " ")
    }

    static func formatDetailRead(_ read: DetailRead) -> (text: String, notes: String) {
        var notes: [String] = []
        if read.droppedNumberLines > 0 {
            notes.append(read.lines.isEmpty
                ? "숫자가 있는 글자를 확실히 읽지 못했습니다. 휴대폰을 움직이지 말고 다시 비춰 주세요."
                : "숫자가 확실하지 않은 줄은 빼고 읽었습니다.")
        }
        if read.missedLines > 0 {
            notes.append("일부 글자는 읽지 못했습니다.")
        }
        return (read.lines.joined(separator: " "), notes.joined(separator: " "))
    }

    func analyze(
        sampleBuffer: CMSampleBuffer,
        isTextModeActive: @escaping @Sendable () -> Bool,
        allowAutoTorch: @escaping @Sendable () -> Bool,
        onStatusChanged: @escaping @Sendable (LiveOCRStatus) -> Void,
        onSpeakHint: @escaping @Sendable (String) -> Void,
        onRequestTorchOn: @escaping @Sendable () -> Bool,
        onStopSearchPulses: @escaping @Sendable () -> Void,
        onReadReady: @escaping @Sendable (_ detectedText: String, _ notes: String) -> Void
    ) {
        frameAnalyzer.analyze(sampleBuffer: sampleBuffer) { [weak self] analysis in
            guard let self else { return }

            if let first = self.pendingDetail {
                self.pendingDetail = nil
                if isTextModeActive(), analysis.timestamp.timeIntervalSince(first.date) < 1 {
                    let second = self.frameAnalyzer.readDetail(analysis)
                        ?? DetailRead(lines: [], missedLines: 0, droppedNumberLines: 0)
                    let confirmed = first.read.confirmed(by: second)
                    let formatted = Self.formatDetailRead(confirmed)
                    onReadReady(formatted.text, formatted.notes)
                    return
                }
            }

            let decision = self.stabilityTracker.update(with: analysis)
            onStatusChanged(decision.status)
            if let hint = decision.hint {
                onSpeakHint(hint.rawValue)
            }

            if allowAutoTorch() {
                self.darkFrameCount = analysis.brightness < Self.darkBrightness ? self.darkFrameCount + 1 : 0
                if self.darkFrameCount >= 5, isTextModeActive(), onRequestTorchOn() {
                    onSpeakHint("어두워서 불을 켰어요.")
                }
            } else {
                self.darkFrameCount = 0
            }

            guard decision.shouldRunFullOCR, isTextModeActive() else { return }
            guard Date().timeIntervalSince(self.lastFullOCRRequestDate) >= self.fullOCRCooldown else {
                onStatusChanged(.coolingDown)
                return
            }

            self.lastFullOCRRequestDate = Date()
            onStopSearchPulses()
            if let detail = self.frameAnalyzer.readDetail(analysis),
               !detail.lines.isEmpty || detail.droppedNumberLines > 0 {
                self.pendingDetail = (detail, analysis.timestamp)
            } else {
                onReadReady(analysis.readableText, "")
            }
        }
    }
}
