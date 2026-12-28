import Foundation

/// Tests cold-launch argument parsing, `gilnun://` URL parsing, atomic consumption, and repeated
/// Action Button toggle sequence incrementing on `ShortcutRouter`.
func runShortcutRouterTests() {
    // 1. Launch argument parsing (`-GilnunShortcut`)
    expect(ShortcutCommand.fromLaunchArguments(["Gilnun", "-GilnunShortcut", "ocr"]) == .startOCR, "shortcut args: ocr")
    expect(ShortcutCommand.fromLaunchArguments(["Gilnun", "-GilnunShortcut", "live"]) == .startLive, "shortcut args: live")
    expect(ShortcutCommand.fromLaunchArguments(["Gilnun", "-GilnunShortcut", "toggle"]) == .toggleMode, "shortcut args: toggle")
    expect(ShortcutCommand.fromLaunchArguments(["Gilnun", "-GilnunShortcut", "repeat"]) == .repeatLastText, "shortcut args: repeat")
    expect(ShortcutCommand.fromLaunchArguments(["Gilnun", "-GilnunShortcut", "describe"]) == .describeScene, "shortcut args: describe")
    expect(ShortcutCommand.fromLaunchArguments(["Gilnun", "-GilnunShortcut", "voice"]) == .voiceAskScene, "shortcut args: voice")
    expect(ShortcutCommand.fromLaunchArguments(["Gilnun", "-GilnunShortcut", "report"]) == .captureFieldReport, "shortcut args: report")
    expect(ShortcutCommand.fromLaunchArguments(["Gilnun", "-GilnunShortcut"]) == nil, "shortcut args: missing value returns nil")
    expect(ShortcutCommand.fromLaunchArguments(["Gilnun"]) == nil, "shortcut args: absent flag returns nil")

    // 2. Deep-link URL parsing (`gilnun://...`)
    expect(URL(string: "gilnun://ocr").flatMap(ShortcutCommand.fromURL) == .startOCR, "shortcut URL: gilnun://ocr")
    expect(URL(string: "gilnun://walk").flatMap(ShortcutCommand.fromURL) == .startLive, "shortcut URL: gilnun://walk")
    expect(URL(string: "gilnun://toggle").flatMap(ShortcutCommand.fromURL) == .toggleMode, "shortcut URL: gilnun://toggle")
    expect(URL(string: "gilnun://repeat").flatMap(ShortcutCommand.fromURL) == .repeatLastText, "shortcut URL: gilnun://repeat")
    expect(URL(string: "gilnun://describe").flatMap(ShortcutCommand.fromURL) == .describeScene, "shortcut URL: gilnun://describe")
    expect(URL(string: "gilnun://voice").flatMap(ShortcutCommand.fromURL) == .voiceAskScene, "shortcut URL: gilnun://voice")
    expect(
        URL(string: "gilnun://ask?q=%EC%8B%A0%ED%98%B8%EB%93%B1%20%EB%AC%B4%EC%8A%A8%20%EB%B6%88%EC%9D%B4%EC%95%BC")
            .flatMap(ShortcutCommand.fromURL) == .askSceneQuestion("신호등 무슨 불이야"),
        "shortcut URL: gilnun://ask?q=... decodes Korean spoken question"
    )
    expect(URL(string: "gilnun://report").flatMap(ShortcutCommand.fromURL) == .captureFieldReport, "shortcut URL: gilnun://report")
    expect(URL(string: "https://example.com/ocr").flatMap(ShortcutCommand.fromURL) == nil, "shortcut URL: non-gilnun scheme rejected")

    // 3. Cold-launch queuing & single-shot consumption
    let coldRouter = ShortcutRouter(arguments: ["Gilnun", "-GilnunShortcut", "ocr"])
    expect(coldRouter.pendingCommand == .startOCR && coldRouter.sequence == 1, "cold router: queues initial command")
    expect(coldRouter.consumePending() == .startOCR, "cold router: consumes initial command")
    expect(coldRouter.consumePending() == nil, "cold router: second consume returns nil")

    // 4. Warm foreground repeated triggers (e.g. pressing iPhone Action Button twice in a row)
    coldRouter.trigger(.toggleMode)
    let seq1 = coldRouter.sequence
    expect(coldRouter.consumePending() == .toggleMode, "warm router: first toggle consumed")
    coldRouter.trigger(.toggleMode)
    let seq2 = coldRouter.sequence
    expect(seq2 > seq1 && coldRouter.consumePending() == .toggleMode, "warm router: repeated toggle increments sequence")

    if let url = URL(string: "gilnun://repeat") {
        expect(coldRouter.trigger(url: url) && coldRouter.consumePending() == .repeatLastText, "warm router: URL trigger enqueues command")
    }
}
