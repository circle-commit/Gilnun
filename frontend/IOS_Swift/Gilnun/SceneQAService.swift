import CoreGraphics
import CoreImage
import Foundation
import ImageIO
import Security
import UniformTypeIdentifiers
import Vision
#if canImport(FoundationModels)
import FoundationModels
#endif

/// Secure Keychain + UserDefaults configuration store for on-demand Gemini scene descriptions.
///
/// Supports two complementary modes:
/// 1. **Personal Gemini API Key (`BYOK`)**: Stored in the encrypted iOS Keychain (never
///    `UserDefaults`). Calls the Gemini Interactions v1 endpoint directly with zero server
///    dependency and unlimited personal usage.
/// 2. **Default Free Proxy Server**: Calls `POST <backendURL>/ask-scene` with a stable
///    anonymized `X-Device-ID` so users can ask about scenes up to N times/day with zero setup.
nonisolated enum SceneQAConfigStore {
    private static let keychainService = "com.minhui.Gilnun.SceneQA"
    private static let apiKeyAccount = "gemini_user_api_key"
    private static let deviceIDAccount = "anonymous_device_id"
    private static let backendURLDefaultsKey = "GilnunSceneQABackendURL"

    static func saveUserAPIKey(_ rawKey: String) -> Bool {
        let trimmed = rawKey.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, let data = trimmed.data(using: .utf8) else {
            deleteUserAPIKey()
            return false
        }
        deleteKeychainItem(account: apiKeyAccount)
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: keychainService,
            kSecAttrAccount as String: apiKeyAccount,
            kSecAttrAccessible as String: kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly,
            kSecValueData as String: data,
        ]
        return SecItemAdd(query as CFDictionary, nil) == errSecSuccess
    }

    static func loadUserAPIKey() -> String? {
        if let key = loadKeychainString(account: apiKeyAccount)?.trimmingCharacters(in: .whitespacesAndNewlines),
           !key.isEmpty {
            return key
        }
        return nil
    }

    static func deleteUserAPIKey() {
        deleteKeychainItem(account: apiKeyAccount)
    }

    static func maskedUserAPIKey() -> String? {
        guard let key = loadUserAPIKey() else { return nil }
        if key.count <= 8 {
            return String(repeating: "•", count: key.count)
        }
        return "\(key.prefix(4))••••••\(key.suffix(4))"
    }

    static func loadOrCreateDeviceID() -> String {
        if let existing = loadKeychainString(account: deviceIDAccount), !existing.isEmpty {
            return existing
        }
        let generated = UUID().uuidString.lowercased()
        if let data = generated.data(using: .utf8) {
            let query: [String: Any] = [
                kSecClass as String: kSecClassGenericPassword,
                kSecAttrService as String: keychainService,
                kSecAttrAccount as String: deviceIDAccount,
                kSecAttrAccessible as String: kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly,
                kSecValueData as String: data,
            ]
            _ = SecItemAdd(query as CFDictionary, nil)
        }
        return generated
    }

    static func saveBackendURL(_ rawURL: String) {
        let trimmed = rawURL.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty {
            UserDefaults.standard.removeObject(forKey: backendURLDefaultsKey)
        } else {
            UserDefaults.standard.set(trimmed, forKey: backendURLDefaultsKey)
        }
    }

    static func loadBackendURL(bundle: Bundle = .main, environment: [String: String] = ProcessInfo.processInfo.environment) -> URL? {
        let candidates: [String?] = [
            UserDefaults.standard.string(forKey: backendURLDefaultsKey),
            bundle.object(forInfoDictionaryKey: "GilnunBackendURL") as? String,
            environment["GILNUN_BACKEND_URL"],
        ]
        for candidate in candidates {
            guard let raw = candidate?.trimmingCharacters(in: .whitespacesAndNewlines),
                  !raw.isEmpty,
                  let url = URL(string: raw),
                  let scheme = url.scheme?.lowercased(),
                  scheme == "https" || scheme == "http" else {
                continue
            }
            return url
        }
        return nil
    }

    private static func loadKeychainString(account: String) -> String? {
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: keychainService,
            kSecAttrAccount as String: account,
            kSecReturnData as String: true,
            kSecMatchLimit as String: kSecMatchLimitOne,
        ]
        var item: CFTypeRef?
        let status = SecItemCopyMatching(query as CFDictionary, &item)
        guard status == errSecSuccess, let data = item as? Data else { return nil }
        return String(data: data, encoding: .utf8)
    }

    private static func deleteKeychainItem(account: String) {
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: keychainService,
            kSecAttrAccount as String: account,
        ]
        SecItemDelete(query as CFDictionary)
    }
}

/// Active connection mode for AI scene description.
nonisolated enum SceneQAConnectionMode: Equatable {
    case personalAPIKey(masked: String)
    case freeProxyServer(baseURL: URL)
    case needsSetup

    var badgeText: String {
        switch self {
        case .personalAPIKey:
            return "개인 API 키 · 무제한"
        case .freeProxyServer:
            return "기본 무료 서버"
        case .needsSetup:
            return "AI 설정 필요"
        }
    }
}

nonisolated struct SceneQAResult: Equatable {
    let answer: String
    let model: String
    let usedPersonalKey: Bool
    let remainingDailyQuota: Int?
    let dailyLimit: Int?

    var quotaSummaryBadge: String {
        if usedPersonalKey {
            return "개인 API 키 · 무제한"
        }
        if let remaining = remainingDailyQuota, let limit = dailyLimit {
            return "오늘 무료 \(remaining)/\(limit)회 남음"
        }
        return "기본 무료 모드"
    }
}

nonisolated enum SceneQAClientError: Error, Equatable {
    case notConfigured
    case frameUnavailable
    case message(String)

    var koreanMessage: String {
        switch self {
        case .notConfigured:
            return "AI 장면 설명을 사용하려면 AI 설정에서 무료 Gemini API 키나 서버 주소를 연결해 주세요."
        case .frameUnavailable:
            return "아직 카메라 화면을 준비하고 있어요. 잠시 뒤 다시 길게 눌러 주세요."
        case .message(let msg):
            return msg
        }
    }
}

/// Resizes and encodes upright `CIImage` camera snapshots to compact JPEG bytes via `ImageIO`.
nonisolated enum SceneQAImageEncoder {
    static func encodeJPEG(
        frame: CIImage,
        context: CIContext = CIContext(options: [.cacheIntermediates: false]),
        maxLongSide: CGFloat = 1024,
        compressionQuality: CGFloat = 0.76
    ) -> Data? {
        let extent = frame.extent
        guard extent.width > 1, extent.height > 1 else { return nil }

        var working = frame.transformed(by: CGAffineTransform(translationX: -extent.minX, y: -extent.minY))
        let longSide = max(extent.width, extent.height)
        if longSide > maxLongSide {
            let scale = maxLongSide / longSide
            working = working.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        }

        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        guard let cgImage = context.createCGImage(working, from: working.extent.integral, format: .RGBA8, colorSpace: colorSpace) else {
            return nil
        }

        let mutableData = NSMutableData()
        guard let destination = CGImageDestinationCreateWithData(
            mutableData,
            UTType.jpeg.identifier as CFString,
            1,
            nil
        ) else {
            return nil
        }
        let options: [CFString: Any] = [
            kCGImageDestinationLossyCompressionQuality: compressionQuality,
        ]
        CGImageDestinationAddImage(destination, cgImage, options as CFDictionary)
        guard CGImageDestinationFinalize(destination) else { return nil }
        return mutableData as Data
    }
}

/// Instant offline scene & storefront/sign text summarizer so tapping `✨ AI 장면 설명` always works
/// immediately — even before a Gemini API key is configured or when cellular connectivity drops.
nonisolated enum OnDeviceSceneSummarizer {
    static func recognizeSignTexts(
        in frame: CIImage,
        context: CIContext = CIContext(options: [.cacheIntermediates: false]),
        maxLongSide: CGFloat = 1280,
        maxItems: Int = 3
    ) -> [String] {
        let extent = frame.extent
        guard extent.width > 16, extent.height > 16 else { return [] }

        var working = frame.transformed(by: CGAffineTransform(translationX: -extent.minX, y: -extent.minY))
        let longSide = max(extent.width, extent.height)
        if longSide > maxLongSide {
            let scale = maxLongSide / longSide
            working = working.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        }

        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        guard let cgImage = context.createCGImage(working, from: working.extent.integral, format: .RGBA8, colorSpace: colorSpace) else {
            return []
        }

        let request = VNRecognizeTextRequest()
        request.recognitionLevel = .accurate
        request.usesLanguageCorrection = true
        if let supported = try? request.supportedRecognitionLanguages() {
            let preferred = ["ko-KR", "en-US"].filter { supported.contains($0) }
            if !preferred.isEmpty {
                request.recognitionLanguages = preferred
            }
        }

        let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
        guard (try? handler.perform([request])) != nil,
              let observations = request.results else {
            return []
        }

        var seen = Set<String>()
        var picked: [String] = []
        for obs in observations {
            guard let top = obs.topCandidates(1).first, top.confidence >= 0.5 else { continue }
            let cleaned = SceneQAClient.cleanSpokenKorean(top.string)
            guard cleaned.count >= 2 else { continue }
            let key = cleaned.filter { !$0.isWhitespace }.lowercased()
            guard !key.isEmpty, !seen.contains(key) else { continue }
            seen.insert(key)
            picked.append(cleaned)
            if picked.count >= maxItems {
                break
            }
        }
        return picked
    }

    static func summarize(
        detections: [SceneDetection],
        signalState: PedestrianSignalVisualState? = nil,
        dropOff: GroundDropOff? = nil,
        hasBraille: Bool = false,
        signTexts: [String] = [],
        viewIssue: CameraViewIssue? = nil,
        includeSetupTip: Bool = false
    ) -> String {
        var sentences: [String] = []

        if detections.isEmpty, dropOff == nil, signalState == nil, signTexts.isEmpty, let viewIssue {
            sentences.append(offlineViewIssueGuidance(for: viewIssue))
            if includeSetupTip {
                sentences.append("더 자세한 Gemini AI 장면 설명을 쓰려면 우측 상단 설정 버튼에서 무료 API 키를 연결해 주세요.")
            }
            return sentences.joined(separator: " ")
        }

        if let dropOff {
            sentences.append(String(format: "전방 약 %.1f미터 앞에 %@ 구간이 있어요.", dropOff.distance, dropOff.heroHeadline))
        }

        if let signalState {
            switch signalState {
            case .red:
                sentences.append("전방 보행 신호등은 빨간불이에요.")
            case .flashingGreen:
                sentences.append("전방 보행 신호등 초록불이 깜빡이고 있어요.")
            case .freshGreen, .midPhaseGreen:
                sentences.append("전방 보행 신호등은 초록불이에요.")
            }
        }

        var seenPairs = Set<String>()
        var grouped: [HorizontalPosition: [String]] = [:]
        var uniqueCount = 0
        for det in detections {
            guard det.label != "traffic_light" || signalState == nil else { continue }
            let pairKey = "\(det.position.rawValue):\(det.label)"
            guard !seenPairs.contains(pairKey) else { continue }
            seenPairs.insert(pairKey)

            let itemText: String
            if let meters = det.distanceMeters, meters > 0.2, meters < 12.0 {
                itemText = String(format: "%@(약 %.1fm)", det.koreanLabel, meters)
            } else {
                itemText = det.koreanLabel
            }
            grouped[det.position, default: []].append(itemText)
            uniqueCount += 1
            if uniqueCount >= 4 {
                break
            }
        }

        var directionPhrases: [String] = []
        for pos in [HorizontalPosition.center, .left, .right] {
            if let items = grouped[pos], !items.isEmpty {
                directionPhrases.append("\(pos.koreanName)에 \(items.joined(separator: ", "))")
            }
        }

        if !directionPhrases.isEmpty {
            sentences.append("\(directionPhrases.joined(separator: " · "))이 감지되었어요.")
        } else if dropOff == nil && signalState == nil {
            sentences.append("현재 전방에 감지된 주요 장애물이 없어요.")
        }

        if hasBraille {
            sentences.append("바닥에 점자블록이 보여요.")
        }

        let cleanSigns = signTexts
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
            .prefix(3)
        if !cleanSigns.isEmpty {
            sentences.append("화면에 '\(cleanSigns.joined(separator: ", "))' 글자가 읽혀요.")
        }

        if includeSetupTip {
            sentences.append("더 자세한 Gemini AI 장면 설명을 쓰려면 우측 상단 설정 버튼에서 무료 API 키를 연결해 주세요.")
        }

        return sentences.joined(separator: " ")
    }

    // MARK: - Question-Aware On-Device Answering (Works 100% Offline Without API Key)

    nonisolated enum QuestionIntent: Equatable, Sendable {
        case signal
        case textOrSign
        case clearPathOrDirection
        case braille
        case dropOffOrStairs
        case specificObject(targetKorean: String, labels: [String])
        case general
    }

    private static let targetSynonyms: [(keywords: [String], koreanName: String, labels: [String])] = [
        (["의자", "벤치", "앉을"], "벤치나 의자", ["bench", "chair"]),
        (["테이블", "책상", "식탁"], "테이블", ["table"]),
        (["볼라드", "차단봉", "말뚝"], "볼라드", ["bollard"]),
        (["바리케이드", "펜스", "공사"], "바리케이드", ["barricade", "traffic_cone"]),
        (["라바콘", "고깔", "삼각뿔"], "라바콘", ["traffic_cone"]),
        (["쓰레기통", "휴지통"], "쓰레기통", ["trash_bin"]),
        (["쓰레기"], "쓰레기", ["trash"]),
        (["입간판"], "입간판", ["movable_signage"]),
        (["화분"], "화분", ["potted_plant"]),
        (["기둥", "전봇대", "가로등"], "기둥", ["pole"]),
        (["나무", "가로수"], "나무", ["tree_trunk"]),
        (["자전거"], "자전거", ["bicycle"]),
        (["오토바이", "배달"], "오토바이", ["motorcycle"]),
        (["킥보드"], "전동 킥보드", ["scooter"]),
        (["휠체어"], "휠체어", ["wheelchair"]),
        (["유모차"], "유모차", ["stroller"]),
        (["강아지", "개"], "강아지", ["dog"]),
        (["버스", "정류장"], "버스나 정류장", ["bus", "stop"]),
        (["트럭"], "트럭", ["truck"]),
        (["차량", "자동차", "차가", "차 있"], "차량", ["car", "truck", "bus"]),
        (["사람", "보행자"], "사람", ["person"]),
        (["출입문", "유리문", "입구", "출구", "문 어디", "문이", "문 있"], "출입문", ["door"]),
        (["횡단보도"], "횡단보도", ["crosswalk"]),
    ]

    static func classifyIntent(for rawQuestion: String?) -> QuestionIntent {
        guard let rawQuestion else { return .general }
        let q = rawQuestion.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !q.isEmpty else { return .general }

        if ["신호등", "신호", "무슨 불", "초록불", "빨간불", "파란불", "횡단보도", "건너도"].contains(where: { q.contains($0) }) {
            return .signal
        }
        if ["점자", "유도블록", "노란 블록"].contains(where: { q.contains($0) }) {
            return .braille
        }
        if ["계단", "단차", "내리막", "턱"].contains(where: { q.contains($0) }) {
            return .dropOffOrStairs
        }
        if ["글자", "글씨", "적혀", "적힌", "써 있", "써있", "쓰여", "읽어", "간판", "표지판", "메뉴", "가게", "상호", "이름", "약봉지", "몇 번"].contains(where: { q.contains($0) }) {
            return .textOrSign
        }
        for entry in targetSynonyms {
            if entry.keywords.contains(where: { q.contains($0) }) {
                return .specificObject(targetKorean: entry.koreanName, labels: entry.labels)
            }
        }
        if ["어느 쪽", "어디로", "비어", "열려", "지나갈", "통로", "비켜", "몇 미터", "거리", "갈 수 있", "막혀", "앞길"].contains(where: { q.contains($0) }) {
            return .clearPathOrDirection
        }
        return .general
    }

    static func answerQuestion(
        question: String?,
        detections: [SceneDetection],
        signalState: PedestrianSignalVisualState? = nil,
        dropOff: GroundDropOff? = nil,
        corridorProfile: DepthCorridorProfile? = nil,
        hasBraille: Bool = false,
        signTexts: [String] = [],
        viewIssue: CameraViewIssue? = nil,
        includeSetupTip: Bool = false
    ) -> String {
        let intent = classifyIntent(for: question)
        if viewIssue == .lensCovered, detections.isEmpty, dropOff == nil, signalState == nil, signTexts.isEmpty {
            return offlineViewIssueGuidance(for: .lensCovered)
        }
        switch intent {
        case .signal:
            if let signalState {
                switch signalState {
                case .red:
                    return "전방 보행 신호등은 지금 빨간불이에요. 건너지 말고 기다려 주세요."
                case .flashingGreen:
                    return "보행 신호등 초록불이 깜빡이고 있어요. 무리해서 건너지 말고 다음 신호를 기다려 주세요."
                case .freshGreen:
                    return "보행 신호등이 초록불로 켜져 있어요. 좌우 차 소리를 확인하고 건너세요."
                case .midPhaseGreen:
                    return "지금 초록불이지만 언제 켜졌는지 알 수 없어요. 다음 초록불에 건너는 것이 더 안전해요."
                }
            }
            if detections.contains(where: { $0.label == "traffic_light" }) {
                return "전방에 신호등은 보이지만 보행자 신호 불빛이 뚜렷하지 않아요. 정면으로 조금만 더 비춰 주세요."
            }
            if let cw = detections.first(where: { $0.label == "crosswalk" }) {
                return "\(cw.position.koreanName)에 횡단보도가 감지되지만 보행 신호등은 보이지 않아요. 좌우 차 소리를 꼭 확인해 주세요."
            }
            return "현재 카메라 화면에서는 보행 신호등이 감지되지 않았어요. 횡단보도 맞은편 쪽으로 카메라를 들어 주세요."

        case .textOrSign:
            let cleanSigns = signTexts
                .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                .filter { !$0.isEmpty }
                .prefix(6)
            if !cleanSigns.isEmpty {
                return "화면에서 읽힌 글자는 '\(cleanSigns.joined(separator: ", "))' 입니다."
            }
            return "현재 화면에서 뚜렷하게 읽히는 글자를 찾지 못했어요. 간판이나 글씨 쪽으로 카메라를 조금 더 가까이 맞춰 주세요."

        case .braille:
            if hasBraille {
                return "네, 현재 전방 바닥에 점자 유도블록이 감지되고 있어요."
            }
            return "현재 카메라 화면에서는 바닥 점자블록이 보이지 않아요. 카메라를 바닥 쪽으로 살짝만 내려 확인해 보세요."

        case .dropOffOrStairs:
            if let dropOff {
                let noun = dropOff.kind == .stairsDown ? "내려가는 계단" : "단차"
                return String(format: "전방 약 %.1f미터 앞에 %@ 구간이 감지돼요. 발밑을 꼭 주의해 주세요.", dropOff.distance, noun)
            }
            if let stairs = detections.first(where: { $0.label == "stairs" }) {
                if let meters = stairs.distanceMeters, meters > 0.2, meters < 12.0 {
                    return String(format: "%@ 약 %.1f미터 앞에 계단이 감지돼요. 발밑을 꼭 주의해 주세요.", stairs.position.koreanName, meters)
                }
                return "\(stairs.position.koreanName)에 계단이 감지돼요. 발밑 단차를 꼭 주의해 주세요."
            }
            return "현재 전방에서는 뚜렷한 내리막 계단이나 단차가 감지되지 않았어요. 그래도 지팡이나 발끝으로 함께 확인해 주세요."

        case .specificObject(let targetKorean, let labels):
            let labelSet = Set(labels)
            let matches = detections.filter { labelSet.contains($0.label) }
            let josa = subjectParticle(for: targetKorean)
            if let top = matches.first {
                let distPart: String
                if let meters = top.distanceMeters, meters > 0.2, meters < 12.0 {
                    distPart = String(format: " 약 %.1f미터 부근에", meters)
                } else {
                    distPart = "에"
                }
                let extraCount = matches.count - 1
                let countNote = extraCount > 0 ? " 외 \(extraCount)개 더" : ""
                return "\(top.position.koreanName)\(distPart) \(top.koreanLabel)\(countNote)\(subjectParticle(for: extraCount > 0 ? "개" : top.koreanLabel)) 감지돼요."
            }
            return "현재 카메라 화면에서는 \(targetKorean)\(josa) 감지되지 않았어요."

        case .clearPathOrDirection:
            var parts: [String] = []
            if let dropOff {
                parts.append(String(format: "전방 약 %.1f미터 앞에 %@ 구간이 있어요.", dropOff.distance, dropOff.heroHeadline))
            }
            if let top = detections.first {
                if let meters = top.distanceMeters, meters > 0.2, meters < 12.0 {
                    parts.append(String(format: "%@ 약 %.1f미터에 %@%@", top.position.koreanName, meters, top.koreanLabel, subjectParticle(for: top.koreanLabel)) + " 있어요.")
                } else {
                    parts.append("\(top.position.koreanName)에 \(top.koreanLabel)\(subjectParticle(for: top.koreanLabel)) 있어요.")
                }
            }
            if let profile = corridorProfile {
                switch profile.safeBypass {
                case .left:
                    parts.append(String(format: "왼쪽 통로가 약 %.1f미터 열려 있으니 왼편으로 비켜 걸으시면 돼요.", profile.leftClearMeters))
                case .right:
                    parts.append(String(format: "오른쪽 통로가 약 %.1f미터 열려 있으니 오른편으로 비켜 걸으시면 돼요.", profile.rightClearMeters))
                case .blocked:
                    parts.append(String(format: "전방 여유 거리가 약 %.1f미터로 좁으니 잠시 멈추거나 천천히 확인해 주세요.", profile.centerClearMeters))
                case .straight:
                    parts.append(String(format: "정면 통로가 약 %.1f미터 이상 열려 있어 그대로 이동하실 수 있어요.", profile.centerClearMeters))
                }
            } else if parts.isEmpty {
                if let viewIssue {
                    parts.append(offlineViewIssueGuidance(for: viewIssue))
                } else {
                    parts.append("현재 전방에 감지된 장애물이 없어 앞길이 비어 있는 것으로 보여요.")
                }
            }
            return parts.joined(separator: " ")

        case .general:
            return summarize(
                detections: detections,
                signalState: signalState,
                dropOff: dropOff,
                hasBraille: hasBraille,
                signTexts: signTexts,
                viewIssue: viewIssue,
                includeSetupTip: includeSetupTip
            )
        }
    }

    private static func offlineViewIssueGuidance(for issue: CameraViewIssue) -> String {
        switch issue {
        case .lensCovered:
            return "현재 카메라가 가려져 있어 앞길을 확인할 수 없어요. 렌즈 앞을 확인한 뒤 다시 질문해 주세요."
        case .aimedTooLow:
            return "현재 카메라가 발밑 바닥만 비추고 있어 앞길을 다 볼 수 없어요. 휴대폰을 조금 들어 정면을 비춰 주세요."
        case .aimedTooHigh:
            return "현재 카메라가 위쪽을 향하고 있어 바닥 장애물을 확인할 수 없어요. 휴대폰을 조금 내려 앞길을 비춰 주세요."
        case .tiltedSideways:
            return "현재 휴대폰이 옆으로 기울어져 있어요. 세로로 바로 세운 뒤 다시 확인해 주세요."
        }
    }

    /// Answers a user's spoken or default scene query offline, leveraging Apple On-Device
    /// `FoundationModels` (`iOS 26+`) for open-ended questions when available and deterministic
    /// sensor-grounded answers for specific safety/OCR intents.
    static func answerOfflineAsync(
        question: String?,
        detections: [SceneDetection],
        signalState: PedestrianSignalVisualState? = nil,
        dropOff: GroundDropOff? = nil,
        corridorProfile: DepthCorridorProfile? = nil,
        hasBraille: Bool = false,
        signTexts: [String] = [],
        viewIssue: CameraViewIssue? = nil,
        includeSetupTip: Bool = false
    ) async -> String {
        let deterministic = answerQuestion(
            question: question,
            detections: detections,
            signalState: signalState,
            dropOff: dropOff,
            corridorProfile: corridorProfile,
            hasBraille: hasBraille,
            signTexts: signTexts,
            viewIssue: viewIssue,
            includeSetupTip: includeSetupTip
        )

        // Specific safety/OCR/signal intents already have exact, hallucination-free sensor answers;
        // for open-ended spoken questions on iOS 26+ devices, synthesize a concise answer via Apple LLM.
        guard let trimmedQ = question?.trimmingCharacters(in: .whitespacesAndNewlines),
              !trimmedQ.isEmpty,
              classifyIntent(for: trimmedQ) == .general else {
            return deterministic
        }

        #if canImport(FoundationModels)
        if #available(iOS 26.0, macOS 26.0, *), SystemLanguageModel.default.isAvailable {
            let instructions = """
            당신은 시각장애인 보행 보조 앱 '길눈'입니다. 주어진 기기 센서 데이터(감지 물체, 신호등, 단차, 통로 여유 거리, 화면 인식 글자)에 있는 사실만 사용해서 사용자의 질문에 1~2문장의 자연스러운 한국어 존댓말로 답하세요. 센서 데이터에 없는 내용은 추측하지 말고 보이지 않는다고 솔직히 안내하세요. 마크다운 기호는 절대 쓰지 마세요.
            """
            let prompt = """
            센서 요약: \(deterministic)
            사용자 질문: \(trimmedQ)
            """
            let generated: String? = await withTaskGroup(of: String??.self) { group in
                group.addTask {
                    let session = LanguageModelSession(instructions: instructions)
                    return try? await session.respond(to: prompt).content
                }
                group.addTask {
                    try? await Task.sleep(nanoseconds: 2_200_000_000)
                    return .some(nil)
                }
                let first = await group.next() ?? nil
                group.cancelAll()
                return first ?? nil
            }
            if let generated {
                let cleaned = SceneQAClient.cleanSpokenKorean(generated)
                if cleaned.count >= 8 {
                    return includeSetupTip
                        ? "\(cleaned) 더 자세한 Gemini AI 장면 설명을 쓰려면 우측 상단 설정 버튼에서 무료 API 키를 연결해 주세요."
                        : cleaned
                }
            }
        }
        #endif

        return deterministic
    }

    private static func subjectParticle(for word: String) -> String {
        guard let scalar = word.trimmingCharacters(in: .whitespacesAndNewlines).unicodeScalars.last else {
            return "이"
        }
        let v = scalar.value
        guard v >= 0xAC00 && v <= 0xD7A3 else { return "가" }
        return ((v - 0xAC00) % 28 == 0) ? "가" : "이"
    }
}

/// Calls either the Gemini Interactions v1 API (`BYOK`) or Gilnun's `/ask-scene` free-quota server.
nonisolated final class SceneQAClient: Sendable {
    typealias Transport = @Sendable (URLRequest) async throws -> (Data, HTTPURLResponse)

    static let defaultModel = "gemini-3.5-flash-lite"
    static let fallbackModel = "gemini-helium"
    static let apiRevision = "2026-05-20"
    static let interactionsEndpoint = URL(string: "https://generativelanguage.googleapis.com/v1/interactions")!
    static let interactionsV1BetaEndpoint = URL(string: "https://generativelanguage.googleapis.com/v1beta/interactions")!

    static let systemInstruction = """
    당신은 시각장애인과 저시력 보행자를 돕는 한국어 시각 보조 AI '길눈'입니다. 사용자가 스마트폰 카메라로 비춘 전방 사진을 보고 다음 원칙에 따라 안내하세요:
    1. 보행 안전과 이동에 가장 중요한 정보(정면·왼쪽·오른쪽 방향, 대략적인 거리, 출입문·손잡이·계단·횡단보도·버스 번호·표지판/간판 핵심 글자·장애물)부터 말하세요.
    2. 음성(TTS)으로 즉시 듣기 좋게 2~3문장 이내의 짧고 자연스러운 한국어 존댓말(~있어요, ~보여요, ~주의해 주세요)로만 답하세요.
    3. 마크다운 기호(*, #, -, 번호 목록)나 '사진을 보니', '안녕하세요' 같은 불필요한 서두를 절대 쓰지 마세요.
    """

    static let defaultQuestion = "지금 내 앞에 무엇이 있고 어디로 가거나 무엇을 조심하면 좋을지 핵심만 알려줘."

    private let transport: Transport

    init(transport: Transport? = nil) {
        if let transport {
            self.transport = transport
        } else {
            self.transport = { request in
                let config = URLSessionConfiguration.ephemeral
                config.timeoutIntervalForRequest = 18
                config.timeoutIntervalForResource = 22
                let session = URLSession(configuration: config)
                let (data, response) = try await session.data(for: request)
                guard let http = response as? HTTPURLResponse else {
                    throw URLError(.badServerResponse)
                }
                return (data, http)
            }
        }
    }

    static func currentMode(
        userAPIKey: String? = SceneQAConfigStore.loadUserAPIKey(),
        backendURL: URL? = SceneQAConfigStore.loadBackendURL()
    ) -> SceneQAConnectionMode {
        if let key = userAPIKey?.trimmingCharacters(in: .whitespacesAndNewlines), !key.isEmpty {
            let masked = key.count <= 8
                ? String(repeating: "•", count: key.count)
                : "\(key.prefix(4))••••••\(key.suffix(4))"
            return .personalAPIKey(masked: masked)
        }
        if let backendURL {
            return .freeProxyServer(baseURL: backendURL)
        }
        return .needsSetup
    }

    func describeScene(
        jpegData: Data,
        question: String? = nil,
        detectorHint: String? = nil,
        userAPIKey: String? = SceneQAConfigStore.loadUserAPIKey(),
        backendURL: URL? = SceneQAConfigStore.loadBackendURL(),
        deviceID: String = SceneQAConfigStore.loadOrCreateDeviceID(),
        model: String = SceneQAClient.defaultModel
    ) async throws -> SceneQAResult {
        guard !jpegData.isEmpty else {
            throw SceneQAClientError.frameUnavailable
        }

        if let personalKey = userAPIKey?.trimmingCharacters(in: .whitespacesAndNewlines), !personalKey.isEmpty {
            return try await callDirectGeminiInteractions(
                jpegData: jpegData,
                apiKey: personalKey,
                question: question,
                detectorHint: detectorHint,
                model: model
            )
        }

        if let backendURL {
            return try await callProxyBackend(
                jpegData: jpegData,
                baseURL: backendURL,
                deviceID: deviceID,
                question: question,
                detectorHint: detectorHint
            )
        }

        throw SceneQAClientError.notConfigured
    }

    // MARK: - Direct Gemini Interactions v1 (`BYOK`)

    static func buildDirectInteractionsRequest(
        jpegData: Data,
        apiKey: String,
        question: String?,
        detectorHint: String?,
        model: String = defaultModel,
        endpoint: URL = interactionsEndpoint
    ) throws -> URLRequest {
        var promptLines: [String] = []
        if let hint = detectorHint?.trimmingCharacters(in: .whitespacesAndNewlines), !hint.isEmpty {
            promptLines.append("[온디바이스 센서 참고 정보: \(hint)]")
        }
        let cleanQuestion = question?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        promptLines.append(cleanQuestion.isEmpty ? defaultQuestion : cleanQuestion)

        let body: [String: Any] = [
            "model": model,
            "system_instruction": systemInstruction,
            "store": false,
            "input": [
                [
                    "type": "image",
                    "data": jpegData.base64EncodedString(),
                    "mime_type": "image/jpeg",
                ],
                [
                    "type": "text",
                    "text": promptLines.joined(separator: "\n"),
                ],
            ],
        ]

        var request = URLRequest(url: endpoint)
        request.httpMethod = "POST"
        request.timeoutInterval = 18
        request.setValue(apiKey, forHTTPHeaderField: "x-goog-api-key")
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue(apiRevision, forHTTPHeaderField: "Api-Revision")
        request.httpBody = try JSONSerialization.data(withJSONObject: body)
        return request
    }

    static func extractOutputText(fromInteractionsJSON data: Data) -> (text: String, model: String?)? {
        guard let root = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else {
            return nil
        }
        let returnedModel = root["model"] as? String
        if let direct = root["output_text"] as? String {
            let cleaned = cleanSpokenKorean(direct)
            if !cleaned.isEmpty {
                return (cleaned, returnedModel)
            }
        }
        var latestStepChunks: [String] = []
        if let steps = root["steps"] as? [[String: Any]] {
            for step in steps where (step["type"] as? String) == "model_output" {
                guard let content = step["content"] as? [[String: Any]] else { continue }
                let texts = content.compactMap { item -> String? in
                    guard (item["type"] as? String) == "text",
                          let txt = item["text"] as? String,
                          !txt.isEmpty else { return nil }
                    return txt
                }
                if !texts.isEmpty {
                    latestStepChunks = texts
                }
            }
        }
        if latestStepChunks.isEmpty, let outputs = root["outputs"] as? [[String: Any]] {
            latestStepChunks = outputs.compactMap { item -> String? in
                guard (item["type"] as? String) == "text",
                      let txt = item["text"] as? String,
                      !txt.isEmpty else { return nil }
                return txt
            }
        }
        let cleaned = cleanSpokenKorean(latestStepChunks.joined(separator: " "))
        guard !cleaned.isEmpty else { return nil }
        return (cleaned, returnedModel)
    }

    static func cleanSpokenKorean(_ raw: String) -> String {
        var text = raw.replacingOccurrences(
            of: "[*#`_~>]+",
            with: "",
            options: .regularExpression
        )
        text = text.replacingOccurrences(
            of: "(?m)^\\s*[-•\\d]+\\.?\\s*",
            with: "",
            options: .regularExpression
        )
        text = text.replacingOccurrences(
            of: "\\s+",
            with: " ",
            options: .regularExpression
        )
        return text.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private func callDirectGeminiInteractions(
        jpegData: Data,
        apiKey: String,
        question: String?,
        detectorHint: String?,
        model: String
    ) async throws -> SceneQAResult {
        let request = try Self.buildDirectInteractionsRequest(
            jpegData: jpegData,
            apiKey: apiKey,
            question: question,
            detectorHint: detectorHint,
            model: model
        )
        var data: Data
        var response: HTTPURLResponse
        do {
            (data, response) = try await transport(request)
        } catch {
            throw SceneQAClientError.message("네트워크 연결이 불안정해 AI 장면 설명을 가져오지 못했어요.")
        }

        // Automatic fallback to `gemini-helium` on `v1beta/interactions` if the requested model/version
        // is unavailable on a given user API key tier or region.
        if (response.statusCode == 400 || response.statusCode == 404), model != Self.fallbackModel {
            if let fallbackReq = try? Self.buildDirectInteractionsRequest(
                jpegData: jpegData,
                apiKey: apiKey,
                question: question,
                detectorHint: detectorHint,
                model: Self.fallbackModel,
                endpoint: Self.interactionsV1BetaEndpoint
            ),
               let retry = try? await transport(fallbackReq) {
                (data, response) = retry
            }
        }

        switch response.statusCode {
        case 200..<300:
            guard let parsed = Self.extractOutputText(fromInteractionsJSON: data) else {
                throw SceneQAClientError.message("AI가 장면 설명을 생성하지 못했어요. 다시 한 번 길게 눌러 주세요.")
            }
            return SceneQAResult(
                answer: parsed.text,
                model: parsed.model ?? model,
                usedPersonalKey: true,
                remainingDailyQuota: nil,
                dailyLimit: nil
            )
        case 400:
            throw SceneQAClientError.message("요청 형식을 확인하지 못했어요. API 키와 네트워크를 확인해 주세요.")
        case 401, 403:
            throw SceneQAClientError.message("입력된 개인 Gemini API 키가 올바르지 않아요. AI 설정에서 키를 다시 확인해 주세요.")
        case 429:
            throw SceneQAClientError.message("Gemini 무료 호출 한도에 잠시 도달했어요. 잠시 뒤 다시 시도해 주세요.")
        default:
            throw SceneQAClientError.message("AI 응답 오류가 발생했어요 (\(response.statusCode)). 잠시 뒤 다시 시도해 주세요.")
        }
    }

    // MARK: - Free Proxy Backend (`POST /ask-scene`)

    private func callProxyBackend(
        jpegData: Data,
        baseURL: URL,
        deviceID: String,
        question: String?,
        detectorHint: String?
    ) async throws -> SceneQAResult {
        var endpoint = baseURL
        if endpoint.path.isEmpty || endpoint.path == "/" {
            endpoint = endpoint.appendingPathComponent("ask-scene")
        } else if !endpoint.path.hasSuffix("/ask-scene") {
            endpoint = endpoint.appendingPathComponent("ask-scene")
        }

        let boundary = "GilnunSceneQA-\(UUID().uuidString)"
        var body = Data()
        func appendField(_ name: String, _ value: String) {
            body.append("--\(boundary)\r\n".data(using: .utf8)!)
            body.append("Content-Disposition: form-data; name=\"\(name)\"\r\n\r\n".data(using: .utf8)!)
            body.append("\(value)\r\n".data(using: .utf8)!)
        }

        if let q = question?.trimmingCharacters(in: .whitespacesAndNewlines), !q.isEmpty {
            appendField("question", q)
        }
        if let hint = detectorHint?.trimmingCharacters(in: .whitespacesAndNewlines), !hint.isEmpty {
            appendField("detector_hint", hint)
        }
        body.append("--\(boundary)\r\n".data(using: .utf8)!)
        body.append("Content-Disposition: form-data; name=\"image\"; filename=\"scene.jpg\"\r\n".data(using: .utf8)!)
        body.append("Content-Type: image/jpeg\r\n\r\n".data(using: .utf8)!)
        body.append(jpegData)
        body.append("\r\n--\(boundary)--\r\n".data(using: .utf8)!)

        var request = URLRequest(url: endpoint)
        request.httpMethod = "POST"
        request.timeoutInterval = 20
        request.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
        request.setValue(deviceID, forHTTPHeaderField: "X-Device-ID")
        request.httpBody = body

        let data: Data
        let response: HTTPURLResponse
        do {
            (data, response) = try await transport(request)
        } catch {
            throw SceneQAClientError.message("장면 설명 서버에 연결하지 못했어요. 네트워크나 서버 주소를 확인해 주세요.")
        }

        let json = ((try? JSONSerialization.jsonObject(with: data)) as? [String: Any]) ?? [:]
        if (200..<300).contains(response.statusCode),
           let rawAnswer = json["answer"] as? String {
            let cleaned = Self.cleanSpokenKorean(rawAnswer)
            guard !cleaned.isEmpty else {
                throw SceneQAClientError.message("AI가 장면 설명을 생성하지 못했어요.")
            }
            return SceneQAResult(
                answer: cleaned,
                model: (json["model"] as? String) ?? Self.defaultModel,
                usedPersonalKey: (json["source"] as? String) == "user_api_key",
                remainingDailyQuota: json["remaining_daily_quota"] as? Int,
                dailyLimit: json["daily_limit"] as? Int
            )
        }

        if let detail = json["detail"] as? String, !detail.isEmpty {
            throw SceneQAClientError.message(detail)
        }
        throw SceneQAClientError.message("AI 장면 설명 요청에 실패했어요 (\(response.statusCode)).")
    }
}
