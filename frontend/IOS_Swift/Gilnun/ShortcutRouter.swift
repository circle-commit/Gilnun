import Combine
import Foundation

/// Commands triggered from iPhone Action Button, Siri App Shortcuts, Back Tap, `gilnun://` URLs,
/// or `-GilnunShortcut` launch arguments.
nonisolated enum ShortcutCommand: String, Equatable {
    case startLive = "live"
    case startOCR = "ocr"
    case toggleMode = "toggle"
    case repeatLastText = "repeat"
    case describeScene = "describe"

    /// Parses `-GilnunShortcut <live|ocr|toggle|repeat>` from process launch arguments.
    static func fromLaunchArguments(_ arguments: [String]) -> ShortcutCommand? {
        guard let flagIndex = arguments.firstIndex(of: "-GilnunShortcut"),
              flagIndex + 1 < arguments.count else {
            return nil
        }
        return parse(token: arguments[flagIndex + 1])
    }

    /// Parses `gilnun://live`, `gilnun://ocr`, `gilnun://toggle`, or `gilnun://repeat`.
    static func fromURL(_ url: URL) -> ShortcutCommand? {
        guard url.scheme?.lowercased() == "gilnun" else { return nil }
        let raw = (url.host ?? url.path.trimmingCharacters(in: CharacterSet(charactersIn: "/")))
        return parse(token: raw)
    }

    private static func parse(token: String) -> ShortcutCommand? {
        switch token.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "live", "walk", "guidance":
            return .startLive
        case "ocr", "text", "read":
            return .startOCR
        case "toggle", "switch":
            return .toggleMode
        case "repeat", "replay":
            return .repeatLastText
        case "describe", "scene", "ask", "ai":
            return .describeScene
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
