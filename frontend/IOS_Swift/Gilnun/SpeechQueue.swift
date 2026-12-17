import Foundation

/// How urgent a sentence is. A warning to stop for something within a meter outranks every
/// other sentence of the same urgency: there is no time to wait for them to finish. Next comes
/// a warning that what the sentence just chosen named is now coming at the user in the walking
/// line: a car is critical from its first frame, so its approach would otherwise wait for its
/// own first sentence to finish, by when it may have arrived.
///
/// A mover coming in from the side is raised to critical and cuts in like a follow-up
/// (`GuidanceEvent.isCrossingApproach`), so a sentence about something standing does not hold
/// it back. The raise only counts against such sentences. Against a sentence warning of a mover
/// already coming at the user in the walking line (`isInLineApproach`), or one also telling a
/// crossing approach, a sentence with the raise ranks as it would without it
/// (`withoutCrossing`): two crossing approaches rank as they would unraised, and a crossing
/// approach neither cuts off nor holds back a warning in the walking line. Otherwise alike, the
/// warning in the walking line comes first, as it is the more direct threat: it cuts in on a
/// crossing sentence as urgent as itself and keeps its place in the queue.
///
/// That makes the order not transitive (a head-on car outranks a crossing person, who outranks
/// a parked car's sentence, which is as urgent as the head-on car), so priorities are only ever
/// compared two at a time, never sorted. Without a crossing approach (`withoutCrossing` nil on
/// both sides) it is the plain order above.
nonisolated struct SpeechPriority: Comparable {
    /// A sentence's rank without the raise for a crossing approach.
    nonisolated struct Plain: Equatable {
        var urgency: RiskLevel
        var isApproachFollowUp = false
    }

    var urgency: RiskLevel
    var isStopWarning = false
    var isApproachFollowUp = false
    /// Set when the sentence tells a crossing approach: its rank without that raise.
    var withoutCrossing: Plain? = nil
    /// It warns of a mover (not one crossing from the side) coming at the user in the walking line.
    var isInLineApproach = false

    static func < (lhs: SpeechPriority, rhs: SpeechPriority) -> Bool {
        let left = lhs.rank(against: rhs)
        let right = rhs.rank(against: lhs)
        if left.urgency != right.urgency {
            return left.urgency < right.urgency
        }
        if lhs.isStopWarning != rhs.isStopWarning {
            return rhs.isStopWarning
        }
        if left.isApproachFollowUp != right.isApproachFollowUp {
            return right.isApproachFollowUp
        }
        // Otherwise alike, the warning of a mover in the walking line comes first.
        return lhs.yields(to: rhs)
    }

    /// How it ranks against new guidance while it waits for `playing` to end: a crossing approach
    /// waiting behind a sentence its raise does not count against waits without its raise, so it
    /// does not keep out newer guidance it would not have kept out without the raise. It still
    /// tells a crossing approach, as it ranks against another one.
    func waiting(behind playing: SpeechPriority) -> SpeechPriority {
        guard ranksUnraised(against: playing), let withoutCrossing else { return self }
        return SpeechPriority(
            urgency: withoutCrossing.urgency, isStopWarning: isStopWarning,
            isApproachFollowUp: withoutCrossing.isApproachFollowUp, withoutCrossing: withoutCrossing,
            isInLineApproach: isInLineApproach
        )
    }

    /// It tells a crossing approach and no mover in the walking line, and `other` warns of one.
    private func yields(to other: SpeechPriority) -> Bool {
        withoutCrossing != nil && !isInLineApproach && other.isInLineApproach
    }

    /// It tells a crossing approach, and `other` warns of a mover in the walking line or tells a
    /// crossing approach too: its raise does not count against `other`.
    private func ranksUnraised(against other: SpeechPriority) -> Bool {
        withoutCrossing != nil && (other.withoutCrossing != nil || other.isInLineApproach)
    }

    /// Its urgency and follow-up as they count against `other`.
    private func rank(against other: SpeechPriority) -> Plain {
        if ranksUnraised(against: other), let withoutCrossing {
            return withoutCrossing
        }
        return Plain(urgency: urgency, isApproachFollowUp: isApproachFollowUp)
    }
}

/// Decides when live guidance is spoken while another sentence may be playing, and reports
/// the guidance that will never be heard, so whatever chose it can choose it again.
///
/// Only bookkeeping, without AVFoundation, so the rules can be tested.
nonisolated struct GuidanceSpeechQueue<Item> {
    nonisolated struct Entry {
        let item: Item
        let priority: SpeechPriority
        let createdAt: TimeInterval
    }

    /// Waiting guidance older than this is not spoken when its turn comes; the scene has
    /// likely changed, and the trackers choose again from the current frame instead.
    let lifetime: TimeInterval
    private(set) var waiting: Entry?

    init(lifetime: TimeInterval = 2.0) {
        self.lifetime = lifetime
    }

    /// New guidance arrives. `playing` is the priority of the sentence being spoken, nil when
    /// nothing is.
    /// - Returns: whether to speak it now, cutting off what is playing, and the guidance that
    ///   will not be spoken: what it pushed out of the queue, or itself if it lost its place.
    mutating func offer(
        _ item: Item,
        priority: SpeechPriority,
        now: TimeInterval,
        playing: SpeechPriority?
    ) -> (speakNow: Bool, dropped: [Item]) {
        var dropped: [Item] = []
        // With nothing playing, waiting guidance is about to start (the sentence before it
        // has just ended); if it has waited too long, it never will.
        if playing == nil, let entry = waiting, now - entry.createdAt > lifetime {
            dropped = clear()
        }

        let waitingRank = waiting.map { entry in playing.map { entry.priority.waiting(behind: $0) } ?? entry.priority }
        // A crossing approach more urgent than what is playing still does not push out a
        // waiting sentence its raise does not count against (a warning of an approach in the
        // walking line, or another crossing approach) unless it outranks it (see
        // `SpeechPriority`). Nor does other guidance push out a waiting sentence that outranks
        // it: as the order is not transitive, a sentence that waits behind a crossing approach
        // (a parked car's critical sentence) can outrank newer guidance that cuts in on it (a
        // high warning in the walking line). Without a crossing approach, what waits is less
        // urgent than what plays, unless something calmer started after it.
        let crossingInvolved = priority.withoutCrossing != nil || playing?.withoutCrossing != nil
            || waiting?.priority.withoutCrossing != nil
        let yieldsToWaiting = playing != nil && waitingRank.map { rank in
            priority.withoutCrossing != nil ? !(priority > rank) : crossingInvolved && rank > priority
        } ?? false
        guard let ahead = playing ?? waiting?.priority, priority <= ahead || yieldsToWaiting else {
            // More urgent than anything playing or about to: speak now. Whatever waits is
            // older and less urgent than this, so it goes.
            return (true, dropped + clear())
        }

        // One sentence waits: the most urgent, and at equal priority the newer one, which
        // describes the scene as it is now.
        if let waitingRank, waitingRank > priority {
            return (false, dropped + [item])
        }
        dropped += clear()
        waiting = Entry(item: item, priority: priority, createdAt: now)
        return (false, dropped)
    }

    /// The sentence playing has ended.
    /// - Returns: the waiting guidance to speak now, if it is still fresh, and the guidance
    ///   that waited too long.
    mutating func next(now: TimeInterval) -> (speak: Entry?, dropped: [Item]) {
        guard let entry = waiting else { return (nil, []) }

        waiting = nil
        if now - entry.createdAt <= lifetime {
            return (entry, [])
        }
        return (nil, [entry.item])
    }

    /// Drops what waits, for example when another sentence takes over.
    mutating func clear() -> [Item] {
        defer { waiting = nil }
        return waiting.map { [$0.item] } ?? []
    }
}
