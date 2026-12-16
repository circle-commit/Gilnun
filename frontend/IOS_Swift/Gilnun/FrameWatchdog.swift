import Foundation

/// Notices when camera frames stop arriving, so silence is never mistaken for a clear path.
///
/// Only bookkeeping on timestamps, so it can be tested; `CameraManager` feeds it.
nonisolated struct FrameWatchdog {
    nonisolated enum Event: Equatable {
        /// Frames have stopped, or never started. Repeats while they stay stopped.
        case stalled
        /// A frame captured after the stall arrived.
        case resumed
    }

    /// Frames arrive many times a second; this long without one means they stopped.
    var stallAfter: TimeInterval = 1.5
    /// The camera takes a moment to start after watching begins.
    var startupGrace: TimeInterval = 5.0
    /// While frames stay stopped, the warning repeats this often.
    var repeatEvery: TimeInterval = 15.0

    private var watchingSince: TimeInterval?
    private var lastFrameAt: TimeInterval?
    private var lastWarnedAt: TimeInterval?
    /// When frames were found to have stopped. Only frames captured later mean they are back.
    private var stalledAt: TimeInterval?
    private(set) var isStalled = false

    var isWatching: Bool { watchingSince != nil }
    /// When the current stall began, while stalled.
    var stalledSince: TimeInterval? { isStalled ? stalledAt : nil }

    /// Starts watching, for example once the camera starts or the app returns to the foreground.
    /// - Parameter stalled: frames had stopped before (and the user was told): the first frame
    ///   from now on is announced as their return, and if none comes within `startupGrace`,
    ///   the warning is repeated.
    mutating func start(now: TimeInterval, stalled: Bool = false) {
        watchingSince = now
        lastFrameAt = nil
        isStalled = stalled
        stalledAt = stalled ? now : nil
        lastWarnedAt = stalled ? now - repeatEvery + startupGrace : nil
    }

    /// Stops watching, for example while the app is in the background.
    mutating func stop() {
        watchingSince = nil
        lastFrameAt = nil
        lastWarnedAt = nil
        stalledAt = nil
        isStalled = false
    }

    /// A frame captured at `time` arrived.
    /// - Returns: `.resumed` when it is the first frame captured after a stall.
    mutating func frameArrived(at time: TimeInterval) -> Event? {
        // A frame from before watching started (say, before the app went to the background)
        // says nothing about now; nor does one from before the stall.
        guard let watchingSince, time >= watchingSince else { return nil }
        if isStalled, let stalledAt, time <= stalledAt {
            return nil
        }

        lastFrameAt = max(lastFrameAt ?? time, time)
        guard isStalled else { return nil }
        isStalled = false
        stalledAt = nil
        lastWarnedAt = nil
        return .resumed
    }

    /// The capture queue is (or was, until `now`) busy loading a model, so no frames arrived,
    /// but nothing was wrong either. Keeps a stall from being declared; never counts as frames
    /// coming back. Ignores timestamps from before the current watch window started.
    mutating func busy(now: TimeInterval) {
        guard let watchingSince, now >= watchingSince, !isStalled else { return }
        lastFrameAt = max(lastFrameAt ?? now, now)
    }

    /// Frames stopped for a known reason, already announced; repeat it from now on.
    mutating func markStalled(now: TimeInterval) {
        guard isWatching else { return }
        if !isStalled {
            stalledAt = now
        }
        isStalled = true
        lastWarnedAt = now
    }

    /// Called regularly.
    /// - Returns: `.stalled` when frames have stopped, and again every `repeatEvery` while
    ///   they stay stopped.
    mutating func check(now: TimeInterval) -> Event? {
        guard let watchingSince else { return nil }

        let quietSince = lastFrameAt ?? watchingSince
        let allowed = lastFrameAt == nil ? startupGrace : stallAfter
        guard now - quietSince > allowed else { return nil }

        if isStalled, let lastWarnedAt, now - lastWarnedAt < repeatEvery {
            return nil
        }
        if !isStalled {
            stalledAt = now
        }
        isStalled = true
        lastWarnedAt = now
        return .stalled
    }
}

/// When the latest camera frame arrived: written on the capture queue, read on the main thread.
nonisolated final class FrameClock: @unchecked Sendable {
    private let lock = NSLock()
    private var lastFrameAt: TimeInterval?
    private var busySince: TimeInterval?
    private var busyEndedAt: TimeInterval?

    func frameArrived(at time: TimeInterval) {
        lock.withLock { lastFrameAt = time }
    }

    /// Loading a model blocks the capture queue for a few seconds the first time; frames are
    /// not missing then, only waiting.
    func setBusy(_ busy: Bool, at time: TimeInterval) {
        lock.withLock {
            busySince = busy ? time : nil
            if !busy {
                busyEndedAt = time
            }
        }
    }

    /// The latest frame's capture time; whether the capture queue has been busy for less than
    /// `maxBusy`; and when it last stopped being busy, which is not a frame.
    func read(now: TimeInterval, maxBusy: TimeInterval = 15.0) -> (lastFrameAt: TimeInterval?, isBusy: Bool, busyEndedAt: TimeInterval?) {
        lock.withLock {
            let isBusy = busySince.map { now - $0 < maxBusy } ?? false
            return (lastFrameAt, isBusy, busyEndedAt)
        }
    }
}
