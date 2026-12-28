import Combine
import Foundation

/// Commands triggered from iPhone Action Button, Siri App Shortcuts, Back Tap, `gilnun://` URLs,
/// or `-GilnunShortcut` launch arguments.
nonisolated enum ShortcutCommand: Equatable, Sendable {
    case startLive
    case startOCR
    case toggleMode
    case repeatLastText
    case describeScene
    case voiceAskScene
    case askSceneQuestion(String)
    case captureFieldReport

    /// Parses `-GilnunShortcut <live|ocr|toggle|repeat|describe|voice|report>` from process launch arguments.
    static func fromLaunchArguments(_ arguments: [String]) -> ShortcutCommand? {
        guard let flagIndex = arguments.firstIndex(of: "-GilnunShortcut"),
              flagIndex + 1 < arguments.count else {
            return nil
        }
        return parse(token: arguments[flagIndex + 1], queryQuestion: nil)
    }

    /// Parses `gilnun://live`, `gilnun://ocr`, `gilnun://toggle`, `gilnun://repeat`,
    /// `gilnun://describe`, `gilnun://voice`, `gilnun://ask?q=...`, or `gilnun://report`.
    static func fromURL(_ url: URL) -> ShortcutCommand? {
        guard url.scheme?.lowercased() == "gilnun" else { return nil }
        let raw = (url.host ?? url.path.trimmingCharacters(in: CharacterSet(charactersIn: "/")))
        let queryQuestion = URLComponents(url: url, resolvingAgainstBaseURL: false)?
            .queryItems?
            .first(where: { $0.name == "q" || $0.name == "question" })?
            .value?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return parse(token: raw, queryQuestion: queryQuestion)
    }

    private static func parse(token: String, queryQuestion: String?) -> ShortcutCommand? {
        switch token.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "live", "walk", "guidance":
            return .startLive
        case "ocr", "text", "read":
            return .startOCR
        case "toggle", "switch":
            return .toggleMode
        case "repeat", "replay":
            return .repeatLastText
        case "voice", "voice-ask", "ptt", "mic":
            return .voiceAskScene
        case "ask":
            if let q = queryQuestion, !q.isEmpty {
                return .askSceneQuestion(q)
            }
            return .describeScene
        case "describe", "scene", "ai":
            if let q = queryQuestion, !q.isEmpty {
                return .askSceneQuestion(q)
            }
            return .describeScene
        case "report", "feedback", "capture", "bug":
            return .captureFieldReport
        default:
            return nil
        }
    }
}

/// Bridges `AppIntents` / URL deep links / launch arguments to `ContentView` across both cold
/// launches (queued before the root SwiftUI view mounts) and warm foreground activations.
final class ShortcutRouter: ObservableObject {
    static let shared = ShortcutRouter(arguments: ProcessInfo.processInfo.arguments)

    @Published private(set) var pendingCommand: ShortcutCommand?
    @Published private(set) var sequence: Int = 0

    init(arguments: [String] = []) {
        if let initial = ShortcutCommand.fromLaunchArguments(arguments) {
            pendingCommand = initial
            sequence = 1
        }
    }

    /// Enqueues `command` and bumps `sequence` so active SwiftUI observers react even when the
    /// same command (such as `.toggleMode` or `.repeatLastText`) is triggered twice in a row.
    func trigger(_ command: ShortcutCommand) {
        pendingCommand = command
        sequence &+= 1
    }

    @discardableResult
    func trigger(url: URL) -> Bool {
        guard let command = ShortcutCommand.fromURL(url) else { return false }
        trigger(command)
        return true
    }

    /// Atomically returns and clears the queued command so it executes at most once.
    func consumePending() -> ShortcutCommand? {
        defer { pendingCommand = nil }
        return pendingCommand
    }
}
