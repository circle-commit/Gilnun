import AppIntents
import Foundation

/// Opens Gilnun directly in real-time sidewalk obstacle & crosswalk guidance mode.
struct StartLiveGuidanceIntent: AppIntent {
    static let title: LocalizedStringResource = "실시간 보행 안내 시작"
    static let description = IntentDescription("길눈을 열고 전방 장애물·점자블록·보행 신호등 실시간 안내를 바로 시작합니다.")
    static let openAppWhenRun: Bool = true

    @MainActor
    func perform() async throws -> some IntentResult {
        ShortcutRouter.shared.trigger(.startLive)
        return .result()
    }
}

/// Opens Gilnun directly in high-contrast OCR text-reading mode.
struct StartTextReadingIntent: AppIntent {
    static let title: LocalizedStringResource = "문자 읽기 모드 시작"
    static let description = IntentDescription("길눈을 열고 표지판·안내문·메뉴 글자를 읽어 주는 문자 읽기 모드를 바로 시작합니다.")
    static let openAppWhenRun: Bool = true

    @MainActor
    func perform() async throws -> some IntentResult {
        ShortcutRouter.shared.trigger(.startOCR)
        return .result()
    }
}

/// Toggles between Live Walking Guidance and Text Reading — ideal for the iPhone Action Button or Back Tap.
struct ToggleGilnunModeIntent: AppIntent {
    static let title: LocalizedStringResource = "보행 안내·문자 읽기 모드 전환"
    static let description = IntentDescription("실시간 보행 안내와 문자 읽기 모드를 즉시 전환합니다. 아이폰 측면 동작 버튼이나 뒷면 탭에 연결하기 좋습니다.")
    static let openAppWhenRun: Bool = true

    @MainActor
    func perform() async throws -> some IntentResult {
        ShortcutRouter.shared.trigger(.toggleMode)
        return .result()
    }
}

/// Repeats the most recently recognized OCR text aloud.
struct RepeatLastReadTextIntent: AppIntent {
    static let title: LocalizedStringResource = "마지막으로 읽은 문자 다시 듣기"
    static let description = IntentDescription("길눈 문자 읽기 모드에서 방금 인식한 문자를 음성으로 다시 들려줍니다.")
    static let openAppWhenRun: Bool = true

    @MainActor
    func perform() async throws -> some IntentResult {
        ShortcutRouter.shared.trigger(.repeatLastText)
        return .result()
    }
}

/// Captures the current camera frame and speaks a concise Korean Gemini AI scene description.
struct DescribeSceneIntent: AppIntent {
    static let title: LocalizedStringResource = "AI 앞 장면 설명 듣기"
    static let description = IntentDescription("현재 카메라 앞 장면을 Gemini AI로 분석해 방향·출입문·표지판·주변 상황을 음성으로 알려줍니다.")
    static let openAppWhenRun: Bool = true

    @MainActor
    func perform() async throws -> some IntentResult {
        ShortcutRouter.shared.trigger(.describeScene)
        return .result()
    }
}

/// Opens Gilnun and starts hands-free Korean voice listening to ask a question about the camera scene.
struct VoiceAskSceneIntent: AppIntent {
    static let title: LocalizedStringResource = "음성으로 앞 장면 질문하기"
    static let description = IntentDescription("길눈 마이크를 켜고 카메라 앞 장면에 대해 궁금한 점을 말로 물어봅니다.")
    static let openAppWhenRun: Bool = true

    @MainActor
    func perform() async throws -> some IntentResult {
        ShortcutRouter.shared.trigger(.voiceAskScene)
        return .result()
    }
}

/// Snapshots the rolling 3-second field-test window (keyframes + YOLO detections + decision) on device.
struct CaptureFieldReportIntent: AppIntent {
    static let title: LocalizedStringResource = "현장 오탐·미탐 장면 기록"
    static let description = IntentDescription("직전 3초간의 보행 장면과 판단 기록을 기기에 저장해 모델 개선용 리포트로 남깁니다.")
    static let openAppWhenRun: Bool = true

    @MainActor
    func perform() async throws -> some IntentResult {
        ShortcutRouter.shared.trigger(.captureFieldReport)
        return .result()
    }
}

/// Registers zero-setup Siri phrases, Action Button shortcuts, and Spotlight actions for Gilnun ("길눈").
struct GilnunShortcutsProvider: AppShortcutsProvider {
    static var shortcutTileColor: ShortcutTileColor { .orange }

    static var appShortcuts: [AppShortcut] {
        AppShortcut(
            intent: StartLiveGuidanceIntent(),
            phrases: [
                "\(.applicationName) 보행 안내 켜줘",
                "\(.applicationName)으로 앞을 봐줘",
                "\(.applicationName) 실시간 보행 시작",
            ],
            shortTitle: "실시간 보행 안내",
            systemImageName: "figure.walk.motion"
        )
        AppShortcut(
            intent: StartTextReadingIntent(),
            phrases: [
                "\(.applicationName) 문자 읽기 켜줘",
                "\(.applicationName)으로 글자 읽어줘",
                "\(.applicationName) 글씨 읽기 시작",
            ],
            shortTitle: "문자 읽기 시작",
            systemImageName: "text.viewfinder"
        )
        AppShortcut(
            intent: ToggleGilnunModeIntent(),
            phrases: [
                "\(.applicationName) 모드 바꿔줘",
                "\(.applicationName) 모드 전환",
            ],
            shortTitle: "모드 전환",
            systemImageName: "arrow.left.arrow.right.circle.fill"
        )
        AppShortcut(
            intent: RepeatLastReadTextIntent(),
            phrases: [
                "\(.applicationName) 다시 듣기",
                "\(.applicationName) 읽은 글자 다시 읽어줘",
            ],
            shortTitle: "읽은 문자 다시 듣기",
            systemImageName: "speaker.wave.3.fill"
        )
        AppShortcut(
            intent: DescribeSceneIntent(),
            phrases: [
                "\(.applicationName)으로 앞 장면 설명해줘",
                "\(.applicationName) 앞에 뭐 있는지 알려줘",
                "\(.applicationName) AI 장면 설명",
            ],
            shortTitle: "AI 장면 설명",
            systemImageName: "sparkles"
        )
        AppShortcut(
            intent: VoiceAskSceneIntent(),
            phrases: [
                "\(.applicationName)한테 물어보기",
                "\(.applicationName) 음성 질문",
            ],
            shortTitle: "음성 장면 질문",
            systemImageName: "mic.fill"
        )
        AppShortcut(
            intent: CaptureFieldReportIntent(),
            phrases: [
                "\(.applicationName) 오탐 기록해줘",
                "\(.applicationName) 장면 캡처해줘",
            ],
            shortTitle: "오탐·미탐 기록",
            systemImageName: "flag"
        )
    }
}
