import CoreGraphics
import CoreImage
import Foundation
import Vision

/// Salient text spotted inside a specific live object bounding box (`bus`, `stop`, `traffic_sign`, `kiosk`, `door`).
nonisolated struct LiveSpotTextMatch: Equatable, Sendable {
    let label: String
    /// Short display badge for the live reticle (e.g., `"7016번 버스"`, `"표지판 · 보행자 우회"`, `"출입문 · 약국"`).
    let displayBadge: String
    /// Natural spoken phrase (`"7016번 버스예요."`, `"표지판 안내, 보행자 우회."`).
    let naturalSpeech: String
    /// Concise keyword phrase (`"7016번 버스."`, `"표지판, 보행자 우회."`).
    let conciseSpeech: String
    let position: HorizontalPosition
    let bbox: BoundingBox
}

/// Pure, deterministic Korean bus-number & pedestrian-sign parser (100% unit-testable without Vision runtime).
nonisolated enum LiveSpotTextParser {
    static let eligibleLabels: Set<String> = ["bus", "stop", "traffic_sign", "kiosk", "door"]

    private static let seoulDistrictPrefixes: [String] = [
        "마을", "종로", "중구", "용산", "성동", "광진", "동대문", "중랑", "성북",
        "강북", "도봉", "노원", "은평", "서대문", "마포", "양천", "강서", "구로",
        "금천", "영등포", "동작", "관악", "서초", "강남", "송파", "강동",
    ]

    private static let ignoredBusNoise: Set<String> = [
        "HYUNDAI", "KIA", "DAEWOO", "EDISON", "BUS", "STOP", "저상", "전기", "수소", "시내", "광역",
    ]

    private static let prioritySignKeywords: [String] = [
        "보행자", "우회", "공사", "통행금지", "진입금지", "위험", "천천히", "서행",
        "횡단보도", "계단", "경사로", "엘리베이터", "정류장", "지하철",
    ]

    private static let priorityDoorKeywords: [String] = [
        "자동문", "당기", "미시", "출입구", "출입문", "입구", "출구", "비상구",
        "화장실", "약국", "편의점", "병원", "의원", "은행", "우체국", "카페",
    ]

    /// Rejects Korean vehicle license plates (e.g., `"서울 74사 1234"`, `"70자 5812"`, `"경기71바9012"`)
    /// so a bus's rear/front number plate is never misread as its route number.
    static func isKoreanLicensePlate(_ raw: String) -> Bool {
        let compact = raw.replacingOccurrences(of: " ", with: "")
            .replacingOccurrences(of: "-", with: "")
        guard let regex = try? NSRegularExpression(
            pattern: #"^(?:[가-힣]{2})?\d{2,3}[가-힣]\d{4}$"#
        ) else {
            return false
        }
        let range = NSRange(compact.startIndex..., in: compact)
        return regex.firstMatch(in: compact, range: range) != nil
    }

    /// Extracts a clean Korean transit bus route number (`"7016"`, `"M6410"`, `"N13"`, `"종로09"`) from OCR lines.
    static func extractBusRouteNumber(from lines: [String]) -> String? {
        for rawLine in lines {
            let trimmed = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, !isKoreanLicensePlate(trimmed) else { continue }

            // Strip trailing `번` or `버스` around route tokens while checking for embedded license plates.
            let tokens = trimmed
                .components(separatedBy: CharacterSet.whitespacesAndNewlines.union(CharacterSet(charactersIn: "·|/()[]")))
                .map { $0.trimmingCharacters(in: .punctuationCharacters) }
                .filter { !$0.isEmpty }

            let joinedCompact = tokens.joined()
            if isKoreanLicensePlate(joinedCompact) {
                continue
            }

            // 1. District / village bus (`종로09`, `강남02`, `마을03`, `종로 09`)
            for prefix in seoulDistrictPrefixes {
                if let regex = try? NSRegularExpression(pattern: "\(prefix)\\s*(\\d{1,2})(?:번)?"),
                   let match = regex.firstMatch(in: trimmed, range: NSRange(trimmed.startIndex..., in: trimmed)),
                   let numRange = Range(match.range(at: 1), in: trimmed) {
                    let digits = String(trimmed[numRange])
                    let padded = digits.count == 1 ? "0\(digits)" : digits
                    return "\(prefix)\(padded)"
                }
            }

            // 2. Metropolitan / night / express letter-prefixed routes (`M6410`, `G6000`, `N13`, `A01`)
            if let regex = try? NSRegularExpression(pattern: #"(?:^|\b)([MNGA]\d{2,4}[A-B]?)(?:번)?(?:\b|$)"#),
               let match = regex.firstMatch(in: trimmed.uppercased(), range: NSRange(trimmed.uppercased().startIndex..., in: trimmed.uppercased())),
               let r = Range(match.range(at: 1), in: trimmed.uppercased()) {
                return String(trimmed.uppercased()[r])
            }

            // 3. Standard 2..4 digit city/feeder routes (`7016`, `272`, `143`, `9401B`, `02`, `6-2`)
            for tok in tokens {
                var candidate = tok.uppercased()
                if candidate.hasSuffix("번") {
                    candidate.removeLast()
                }
                if ignoredBusNoise.contains(candidate) || isKoreanLicensePlate(candidate) {
                    continue
                }
                if let regex = try? NSRegularExpression(pattern: #"^(\d{2,4}(?:-\d{1,2})?[A-B]?)$"#),
                   regex.firstMatch(in: candidate, range: NSRange(candidate.startIndex..., in: candidate)) != nil {
                    // Reject bare phone-area / year fragments like 2024..2030 when standalone 4-digit year
                    if let val = Int(candidate), (2020...2035).contains(val), trimmed.contains("년") {
                        continue
                    }
                    return candidate
                }
            }
        }
        return nil
    }

    /// Extracts a concise, meaningful Korean/English phrase (`2...15` chars) from a sign, bus stop, kiosk, or door ROI.
    static func extractConciseLabel(for objectLabel: String, from lines: [String]) -> String? {
        var cleanedCandidates: [String] = []
        for raw in lines {
            let singleLine = raw
                .replacingOccurrences(of: "\n", with: " ")
                .components(separatedBy: .whitespacesAndNewlines)
                .filter { !$0.isEmpty }
                .joined(separator: " ")
                .trimmingCharacters(in: CharacterSet.punctuationCharacters.union(.symbols))
            guard singleLine.count >= 2, singleLine.count <= 16, !isKoreanLicensePlate(singleLine) else {
                continue
            }

            let hangulCount = singleLine.unicodeScalars.filter { (0xAC00...0xD7A3).contains($0.value) }.count
            let upper = singleLine.uppercased()
            let allowedEnglish = ["EXIT", "OPEN", "PUSH", "PULL", "STOP", "BUS", "SUBWAY", "WC", "ATM"].contains {
                upper == $0 || upper.contains($0)
            }
            guard hangulCount >= 2 || allowedEnglish else { continue }
            cleanedCandidates.append(singleLine)
        }

        guard !cleanedCandidates.isEmpty else { return nil }
        let priorityList = (objectLabel == "door") ? (priorityDoorKeywords + prioritySignKeywords) : prioritySignKeywords
        if let prioritized = cleanedCandidates.first(where: { cand in
            priorityList.contains(where: { cand.contains($0) })
        }) {
            return prioritized
        }
        return cleanedCandidates.first
    }

    static func parse(objectLabel: String, position: HorizontalPosition, bbox: BoundingBox, rawLines: [String]) -> LiveSpotTextMatch? {
        guard !rawLines.isEmpty else { return nil }

        switch objectLabel {
        case "bus":
            guard let route = extractBusRouteNumber(from: rawLines) else { return nil }
            let badge = "\(route)번 버스"
            return LiveSpotTextMatch(
                label: objectLabel,
                displayBadge: badge,
                naturalSpeech: "\(position.koreanName) 버스는 \(route)번이에요.",
                conciseSpeech: "\(position.koreanName) \(route)번 버스.",
                position: position,
                bbox: bbox
            )

        case "stop":
            if let text = extractConciseLabel(for: objectLabel, from: rawLines) {
                return LiveSpotTextMatch(
                    label: objectLabel,
                    displayBadge: "정류장 · \(text)",
                    naturalSpeech: "정류장 표시에 \(text) 글자가 보여요.",
                    conciseSpeech: "정류장, \(text).",
                    position: position,
                    bbox: bbox
                )
            }
            return nil

        case "traffic_sign":
            guard let text = extractConciseLabel(for: objectLabel, from: rawLines) else { return nil }
            return LiveSpotTextMatch(
                label: objectLabel,
                displayBadge: "표지판 · \(text)",
                naturalSpeech: "표지판 안내, \(text).",
                conciseSpeech: "표지판, \(text).",
                position: position,
                bbox: bbox
            )

        case "door":
            guard let text = extractConciseLabel(for: objectLabel, from: rawLines) else { return nil }
            return LiveSpotTextMatch(
                label: objectLabel,
                displayBadge: "출입문 · \(text)",
                naturalSpeech: "\(position.koreanName) 출입문에 \(text) 표시가 있어요.",
                conciseSpeech: "출입문, \(text).",
                position: position,
                bbox: bbox
            )

        case "kiosk":
            guard let text = extractConciseLabel(for: objectLabel, from: rawLines) else { return nil }
            return LiveSpotTextMatch(
                label: objectLabel,
                displayBadge: "안내기 · \(text)",
                naturalSpeech: "무인 안내기, \(text).",
                conciseSpeech: "안내기, \(text).",
                position: position,
                bbox: bbox
            )

        default:
            return nil
        }
    }
}

/// Paced ROI spot-OCR reader for Live Walking mode (`+0 MB` bundle size, runs only when an eligible
/// `bus`, `stop`, `traffic_sign`, `kiosk`, or `door` box is stably visible and thermal budget allows).
nonisolated final class LiveSpotTextReader {
    nonisolated struct Commit: Equatable, Sendable {
        fileprivate let generation: Int
        fileprivate let dedupKey: String
        fileprivate let previousSpokenAt: TimeInterval?
    }

    var minimumOCRInterval: TimeInterval = 1.6
    var spokenRepeatCooldown: TimeInterval = 22.0
    var badgeHoldDuration: TimeInterval = 3.5
    var minimumConfidence: Double = 0.42
    var minimumAreaRatio: Double = 0.014

    private var lastOCRRunAt: TimeInterval = -.infinity
    private var lastSpokenAtByKey: [String: TimeInterval] = [:]
    private var cachedMatch: (match: LiveSpotTextMatch, seenAt: TimeInterval)?
    private var generation: Int = 0

    init() {}

    func reset() {
        generation &+= 1
        lastOCRRunAt = -.infinity
        lastSpokenAtByKey.removeAll()
        cachedMatch = nil
    }

    func rollback(_ commit: Commit) {
        guard commit.generation == generation else { return }
        if let prev = commit.previousSpokenAt {
            lastSpokenAtByKey[commit.dedupKey] = prev
        } else {
            lastSpokenAtByKey.removeValue(forKey: commit.dedupKey)
        }
    }

    /// Selects the highest-priority eligible detection for ROI spot reading, if any.
    func selectCandidate(from detections: [SceneDetection]) -> SceneDetection? {
        detections.first { det in
            LiveSpotTextParser.eligibleLabels.contains(det.label)
                && det.confidence >= minimumConfidence
                && det.areaRatio >= minimumAreaRatio
        }
    }

    /// Evaluates pre-extracted OCR lines (used directly by unit tests and internally after Vision ROI OCR).
    func recordRecognizedLines(
        _ lines: [String],
        for target: SceneDetection,
        canSpeak: Bool,
        now: TimeInterval
    ) -> (match: LiveSpotTextMatch?, shouldSpeak: Bool, commit: Commit?) {
        guard let match = LiveSpotTextParser.parse(
            objectLabel: target.label,
            position: target.position,
            bbox: target.bbox,
            rawLines: lines
        ) else {
            if let cached = cachedMatch, now - cached.seenAt <= badgeHoldDuration, cached.match.label == target.label {
                return (cached.match, false, nil)
            }
            return (nil, false, nil)
        }

        cachedMatch = (match, now)
        let key = "\(match.label):\(match.displayBadge.lowercased())"
        let prev = lastSpokenAtByKey[key]
        if canSpeak, prev == nil || now - (prev ?? -.infinity) >= spokenRepeatCooldown {
            lastSpokenAtByKey[key] = now
            let commit = Commit(generation: generation, dedupKey: key, previousSpokenAt: prev)
            return (match, true, commit)
        }
        return (match, false, nil)
    }

    /// Runs paced ROI Vision OCR on `frame` when an eligible target is visible and thermal budget allows.
    func evaluate(
        frame: CIImage,
        detections: [SceneDetection],
        context: CIContext,
        colorSpace: CGColorSpace,
        allowSpotOCR: Bool,
        canSpeak: Bool,
        now: TimeInterval
    ) -> (activeMatch: LiveSpotTextMatch?, spokenMatch: LiveSpotTextMatch?, commit: Commit?) {
        if let cached = cachedMatch, now - cached.seenAt > badgeHoldDuration {
            cachedMatch = nil
        }

        guard allowSpotOCR, let target = selectCandidate(from: detections) else {
            return (cachedMatch?.match, nil, nil)
        }

        guard now - lastOCRRunAt >= minimumOCRInterval else {
            let held = (cachedMatch?.match.label == target.label) ? cachedMatch?.match : nil
            return (held, nil, nil)
        }
        lastOCRRunAt = now

        let lines = Self.recognizeROIText(
            in: frame,
            bbox: target.bbox,
            context: context,
            colorSpace: colorSpace
        )
        let recorded = recordRecognizedLines(lines, for: target, canSpeak: canSpeak, now: now)
        return (recorded.match, recorded.shouldSpeak ? recorded.match : nil, recorded.commit)
    }

    static func recognizeROIText(
        in frame: CIImage,
        bbox: BoundingBox,
        context: CIContext,
        colorSpace: CGColorSpace,
        maxLongSide: CGFloat = 420
    ) -> [String] {
        let extent = frame.extent
        let fw = Double(extent.width)
        let fh = Double(extent.height)
        guard fw > 32, fh > 32 else { return [] }

        let padX = (bbox.x2 - bbox.x1) * 0.08
        let padY = (bbox.y2 - bbox.y1) * 0.08
        let x1 = max(0.0, bbox.x1 - padX)
        let y1 = max(0.0, bbox.y1 - padY)
        let x2 = min(fw, bbox.x2 + padX)
        let y2 = min(fh, bbox.y2 + padY)
        let cropW = x2 - x1
        let cropH = y2 - y1
        guard cropW >= 20, cropH >= 16 else { return [] }

        // Convert top-left `BoundingBox` coordinates to `CIImage` bottom-left coordinates.
        let ciRect = CGRect(
            x: Double(extent.minX) + x1,
            y: Double(extent.minY) + (fh - y2),
            width: cropW,
            height: cropH
        )
        var cropped = frame
            .cropped(to: ciRect)
            .transformed(by: CGAffineTransform(translationX: -ciRect.minX, y: -ciRect.minY))

        let longSide = max(cropW, cropH)
        if longSide > Double(maxLongSide) {
            let scale = Double(maxLongSide) / longSide
            cropped = cropped.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        }

        guard let cgImage = context.createCGImage(cropped, from: cropped.extent.integral, format: .RGBA8, colorSpace: colorSpace) else {
            return []
        }

        let request = VNRecognizeTextRequest()
        request.recognitionLevel = .accurate
        request.usesLanguageCorrection = false
        if let supported = try? request.supportedRecognitionLanguages() {
            let langs = ["ko-KR", "en-US"].filter { supported.contains($0) }
            if !langs.isEmpty {
                request.recognitionLanguages = langs
            }
        }

        let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
        guard (try? handler.perform([request])) != nil,
              let results = request.results else {
            return []
        }

        return results.compactMap { obs in
            guard let top = obs.topCandidates(1).first, top.confidence >= 0.45 else { return nil }
            return top.string
        }
    }
}
