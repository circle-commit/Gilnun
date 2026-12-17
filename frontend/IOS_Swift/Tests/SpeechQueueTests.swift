import Foundation

// MARK: - Speech queue: guidance that is never heard is not lost

func runSpeechQueueTests() {
    let low = SpeechPriority(urgency: .low)
    let medium = SpeechPriority(urgency: .medium)
    let high = SpeechPriority(urgency: .high)
    let critical = SpeechPriority(urgency: .critical)
    let stop = SpeechPriority(urgency: .critical, isStopWarning: true)

    expect(stop > critical && critical > high && high > medium && medium > low, "speech priority: a stop warning first, then by urgency")
    expect(!(critical > critical) && !(stop > stop), "speech priority: equal is not greater")

    var queue = GuidanceSpeechQueue<String>(lifetime: 2.0)
    var decision = queue.offer("a", priority: medium, now: 0, playing: nil)
    expect(decision.speakNow && decision.dropped.isEmpty, "speech queue: nothing playing, spoken at once")

    decision = queue.offer("b", priority: medium, now: 0.1, playing: high)
    expect(!decision.speakNow && decision.dropped.isEmpty && queue.waiting?.item == "b", "speech queue: less urgent waits")

    decision = queue.offer("c", priority: medium, now: 0.2, playing: high)
    expect(decision.dropped == ["b"] && queue.waiting?.item == "c", "speech queue: the newer of equal urgency takes the place")

    decision = queue.offer("d", priority: low, now: 0.3, playing: high)
    expect(!decision.speakNow && decision.dropped == ["d"] && queue.waiting?.item == "c", "speech queue: less urgent never pushes out more urgent")

    decision = queue.offer("e", priority: high, now: 0.4, playing: high)
    expect(!decision.speakNow && decision.dropped == ["c"] && queue.waiting?.item == "e", "speech queue: equal urgency does not cut off what plays")

    // The review's case: a warning waits behind a long critical sentence, then calmer guidance
    // arrives. The warning keeps its place.
    var behindCritical = GuidanceSpeechQueue<String>()
    _ = behindCritical.offer("bicycle", priority: high, now: 1.0, playing: critical)
    decision = behindCritical.offer("person", priority: medium, now: 2.5, playing: critical)
    expect(decision.dropped == ["person"] && behindCritical.waiting?.item == "bicycle", "speech queue: a waiting warning is not replaced by calmer guidance")

    var next = behindCritical.next(now: 2.9)
    expect(next.speak?.item == "bicycle" && next.speak?.priority == high && next.dropped.isEmpty, "speech queue: fresh waiting guidance is spoken next")
    _ = behindCritical.offer("old", priority: medium, now: 3.0, playing: high)
    next = behindCritical.next(now: 5.5)
    expect(next.speak == nil && next.dropped == ["old"], "speech queue: guidance that waited too long is reported dropped")

    decision = behindCritical.offer("first", priority: medium, now: 6.0, playing: high)
    decision = behindCritical.offer("urgent", priority: critical, now: 6.1, playing: high)
    expect(decision.speakNow && decision.dropped == ["first"] && behindCritical.waiting == nil, "speech queue: more urgent speaks now and drops what waited")

    // A stop warning does not wait for another critical sentence, only for another stop warning.
    var stops = GuidanceSpeechQueue<String>()
    expect(stops.offer("멈춰", priority: stop, now: 7.0, playing: critical).speakNow, "speech queue: a stop warning cuts off another critical sentence")
    expect(!stops.offer("멈춰 2", priority: stop, now: 7.1, playing: stop).speakNow, "speech queue: a stop warning waits for a stop warning")

    // Between one sentence ending and the next one starting, what waits keeps its place.
    var gap = GuidanceSpeechQueue<String>()
    _ = gap.offer("stop", priority: critical, now: 8.0, playing: critical)
    decision = gap.offer("hint", priority: low, now: 8.2, playing: nil)
    expect(!decision.speakNow && decision.dropped == ["hint"] && gap.waiting?.item == "stop", "speech queue: right after a sentence ends, what waits still comes first")
    decision = gap.offer("new", priority: low, now: 10.5, playing: nil)
    expect(decision.speakNow && decision.dropped == ["stop"], "speech queue: waiting guidance that never started does not block new guidance")

    var cleared = GuidanceSpeechQueue<String>()
    _ = cleared.offer("x", priority: medium, now: 0, playing: high)
    expect(cleared.clear() == ["x"] && cleared.waiting == nil, "speech queue: clearing reports what waited")

    // What the last sentence named is now coming at the user: at the same urgency it cuts in,
    // after a stop warning.
    let followUp = SpeechPriority(urgency: .critical, isApproachFollowUp: true)
    expect(stop > followUp && followUp > critical && !(followUp > followUp), "speech priority: an approach follow-up after a stop warning, before other sentences of its urgency")
    expect(critical > SpeechPriority(urgency: .high, isApproachFollowUp: true), "speech priority: urgency comes first")
    var car = GuidanceSpeechQueue<String>()
    expect(car.offer("정면 차량이 가까워지고 있어요.", priority: followUp, now: 9.0, playing: critical).speakNow, "speech queue: a car's approach cuts off its own first sentence")
    expect(!car.offer("다가오고 있어요", priority: followUp, now: 9.1, playing: stop).speakNow, "speech queue: it waits for a stop warning")

    // A crossing approach, raised from high: it cuts in on a parked car's critical sentence, but
    // against the approach of a mover in the walking line it counts as high.
    let crossing = SpeechPriority(
        urgency: .critical, isApproachFollowUp: true, withoutCrossing: .init(urgency: .high, isApproachFollowUp: false)
    )
    let headOn = SpeechPriority(urgency: .critical, isInLineApproach: true)
    let headOnFollowUp = SpeechPriority(urgency: .critical, isApproachFollowUp: true, isInLineApproach: true)
    expect(crossing > critical && !(critical > crossing), "speech priority: a crossing approach before a critical sentence about something standing")
    expect(headOn > crossing && !(crossing > headOn) && headOnFollowUp > crossing, "speech priority: an approach in the walking line before a crossing approach")
    expect(stop > crossing && crossing > high, "speech priority: a crossing approach after a stop warning")
    expect(!(headOn > critical) && !(critical > headOn), "speech priority: without a crossing approach the order is unchanged")
    let crossingCar = SpeechPriority(
        urgency: .critical, isApproachFollowUp: true, withoutCrossing: .init(urgency: .critical, isApproachFollowUp: false)
    )
    expect(headOn > crossingCar && !(crossingCar > headOn), "speech priority: a head-on car before a crossing car of the same urgency")
    let both = SpeechPriority(urgency: .critical, withoutCrossing: .init(urgency: .critical), isInLineApproach: true)
    expect(!(both > headOn) && !(headOn > both), "speech priority: a sentence telling both kinds ranks like a head-on car")
    expect(!(crossing > crossing) && !(headOn > headOn), "speech priority: equal is not greater")

    var lateral = GuidanceSpeechQueue<String>()
    expect(lateral.offer("bicycle", priority: crossing, now: 20.0, playing: critical).speakNow, "speech queue: a crossing approach cuts off a parked car's sentence")
    expect(lateral.offer("car", priority: headOn, now: 20.5, playing: crossing).speakNow, "speech queue: a head-on car cuts off a crossing approach")
    expect(!lateral.offer("bicycle 2", priority: crossing, now: 20.6, playing: headOn).speakNow && lateral.waiting?.item == "bicycle 2", "speech queue: a crossing approach waits for a head-on car")
    var waitingCar = GuidanceSpeechQueue<String>()
    _ = waitingCar.offer("car", priority: headOn, now: 21.0, playing: critical)
    decision = waitingCar.offer("bicycle", priority: crossing, now: 21.2, playing: critical)
    expect(!decision.speakNow && decision.dropped == ["bicycle"] && waitingCar.waiting?.item == "car", "speech queue: a crossing approach does not push out a waiting head-on car")
    // The measured case: a head-on car waits behind a critical sentence about a bicycle; the
    // bicycle's crossing approach (critical without the raise too) does not take its place, and
    // the car's next warning cuts in on the bicycle's sentence.
    var sameUrgency = GuidanceSpeechQueue<String>()
    _ = sameUrgency.offer("car", priority: headOn, now: 22.0, playing: critical)
    decision = sameUrgency.offer("bicycle", priority: crossingCar, now: 22.5, playing: critical)
    expect(!decision.speakNow && decision.dropped == ["bicycle"] && sameUrgency.waiting?.item == "car", "speech queue: a crossing car does not take a waiting head-on car's place")
    expect(sameUrgency.offer("car 2", priority: headOn, now: 23.0, playing: crossingCar).speakNow, "speech queue: a head-on car cuts in on a crossing car's sentence")
    // Waiting behind a head-on car, a crossing approach waits without its raise: newer critical
    // guidance (the bicycle now in front) takes its place, as without the raise.
    var behindCar = GuidanceSpeechQueue<String>()
    _ = behindCar.offer("bicycle", priority: crossingCar, now: 24.0, playing: headOn)
    decision = behindCar.offer("bicycle in front", priority: critical, now: 24.4, playing: headOn)
    expect(!decision.speakNow && decision.dropped == ["bicycle"] && behindCar.waiting?.item == "bicycle in front", "speech queue: behind a head-on car, a crossing approach waits without its raise")
    var behindParked = GuidanceSpeechQueue<String>()
    _ = behindParked.offer("bicycle", priority: crossing, now: 25.0, playing: SpeechPriority(urgency: .critical, isStopWarning: true))
    decision = behindParked.offer("parked car", priority: critical, now: 25.2, playing: SpeechPriority(urgency: .critical, isStopWarning: true))
    expect(decision.dropped == ["parked car"] && behindParked.waiting?.item == "bicycle", "speech queue: behind anything else it keeps its raise")
    _ = waitingCar.next(now: 21.5)
    expect(waitingCar.offer("bicycle", priority: crossing, now: 21.6, playing: nil).speakNow, "speech queue: with nothing playing or waiting, a crossing approach is spoken")

    // Two crossing approaches rank as they would without the raise: a critical bicycle cuts in
    // on a high person's sentence, and the person waits for the bicycle.
    let crossingHigh = crossing
    let crossingCritical = SpeechPriority(
        urgency: .critical, isApproachFollowUp: true, withoutCrossing: .init(urgency: .critical, isApproachFollowUp: false)
    )
    expect(crossingCritical > crossingHigh && !(crossingHigh > crossingCritical), "speech priority: between crossing approaches the unraised urgency decides")
    let crossingHighFollowUp = SpeechPriority(
        urgency: .critical, isApproachFollowUp: true, withoutCrossing: .init(urgency: .high, isApproachFollowUp: true)
    )
    expect(crossingHighFollowUp > crossingHigh && !(crossingHigh > crossingHighFollowUp), "speech priority: between crossing approaches the unraised follow-up decides")
    expect(!(crossingCar > crossingCritical) && !(crossingCritical > crossingCar), "speech priority: crossing approaches alike without the raise are equal")
    var twoCrossing = GuidanceSpeechQueue<String>()
    expect(twoCrossing.offer("bicycle", priority: crossingCritical, now: 30.0, playing: crossingHigh).speakNow, "speech queue: a critical crossing bicycle cuts in on a high crossing person")
    expect(!twoCrossing.offer("person", priority: crossingHigh, now: 30.2, playing: crossingCritical).speakNow && twoCrossing.waiting?.item == "person", "speech queue: a high crossing person waits for a critical crossing bicycle")
    // The same risk, high, against an approach in the walking line: the warning in the walking
    // line wins the tie both ways (before the raise the newer sentence waited).
    let headOnHigh = SpeechPriority(urgency: .high, isInLineApproach: true)
    expect(headOnHigh > crossingHigh && !(crossingHigh > headOnHigh), "speech priority: at the same risk an approach in the walking line before a crossing one")
    var sameHigh = GuidanceSpeechQueue<String>()
    expect(sameHigh.offer("person ahead", priority: headOnHigh, now: 31.0, playing: crossingHigh).speakNow, "speech queue: at the same risk an approach in the walking line cuts in on a crossing sentence")
    expect(!sameHigh.offer("person crossing", priority: crossingHigh, now: 31.2, playing: headOnHigh).speakNow && sameHigh.waiting?.item == "person crossing", "speech queue: at the same risk a crossing approach waits for one in the walking line")
    // A sentence telling both kinds counts without its raise against an approach in the walking
    // line or a crossing approach, and with it against anything else.
    let bothHigh = SpeechPriority(urgency: .critical, isApproachFollowUp: true, withoutCrossing: .init(urgency: .high), isInLineApproach: true)
    expect(headOn > bothHigh && !(bothHigh > headOn), "speech priority: a sentence telling both kinds counts unraised against a head-on car")
    expect(crossingCritical > bothHigh && !(bothHigh > crossingCritical), "speech priority: a sentence telling both kinds counts unraised against a crossing approach")
    expect(bothHigh > crossingHigh && !(crossingHigh > bothHigh), "speech priority: alike unraised, a sentence telling both kinds before a crossing approach")
    expect(bothHigh > critical && !(critical > bothHigh), "speech priority: a sentence telling both kinds keeps its raise against a parked car's sentence")
    // Waiting behind another crossing approach, a crossing approach waits without its raise: a
    // newer critical sentence takes its place, and a newer crossing approach is compared unraised.
    var behindCrossing = GuidanceSpeechQueue<String>()
    _ = behindCrossing.offer("person", priority: crossingHigh, now: 32.0, playing: crossingCritical)
    decision = behindCrossing.offer("parked car", priority: critical, now: 32.2, playing: crossingCritical)
    expect(!decision.speakNow && decision.dropped == ["person"] && behindCrossing.waiting?.item == "parked car", "speech queue: behind a crossing approach, a crossing approach waits without its raise")
    var crossingBehindCrossing = GuidanceSpeechQueue<String>()
    _ = crossingBehindCrossing.offer("person", priority: crossingHighFollowUp, now: 33.0, playing: crossingCritical)
    decision = crossingBehindCrossing.offer("person 2", priority: crossingHigh, now: 33.2, playing: crossingCritical)
    expect(!decision.speakNow && decision.dropped == ["person 2"] && crossingBehindCrossing.waiting?.item == "person", "speech queue: a waiting crossing approach is compared unraised with a newer one")
    // The order is not transitive, so newer guidance that cuts in on what plays can still be
    // outranked by what waits: a parked car's critical sentence waits behind a high crossing
    // approach, and a high warning in the walking line, which cuts in on the crossing approach,
    // does not push it out (before the raise the critical sentence cut in at once).
    var behindRaise = GuidanceSpeechQueue<String>()
    _ = behindRaise.offer("parked car", priority: critical, now: 34.0, playing: crossingHigh)
    expect(behindRaise.waiting?.item == "parked car", "speech queue: a critical sentence waits behind a crossing approach")
    decision = behindRaise.offer("person ahead", priority: headOnHigh, now: 34.2, playing: crossingHigh)
    expect(!decision.speakNow && decision.dropped == ["person ahead"] && behindRaise.waiting?.item == "parked car", "speech queue: guidance cutting in on a crossing approach does not push out a waiting sentence that outranks it")
    let headOnHighFollowUp = SpeechPriority(urgency: .high, isApproachFollowUp: true, isInLineApproach: true)
    var behindBoth = GuidanceSpeechQueue<String>()
    _ = behindBoth.offer("parked car", priority: critical, now: 35.0, playing: bothHigh)
    decision = behindBoth.offer("person ahead", priority: headOnHighFollowUp, now: 35.2, playing: bothHigh)
    expect(!decision.speakNow && decision.dropped == ["person ahead"] && behindBoth.waiting?.item == "parked car", "speech queue: nor behind a sentence telling both kinds")
    // What waits does not outrank it: it still cuts in.
    var behindRaiseSame = GuidanceSpeechQueue<String>()
    _ = behindRaiseSame.offer("parked bicycle", priority: high, now: 36.0, playing: crossingHigh)
    decision = behindRaiseSame.offer("person ahead", priority: headOnHigh, now: 36.2, playing: crossingHigh)
    expect(decision.speakNow && decision.dropped == ["parked bicycle"] && behindRaiseSame.waiting == nil, "speech queue: guidance cutting in on a crossing approach drops a waiting sentence as urgent as itself")
    // Stop warnings: a follow-up stop warning waits behind one telling a crossing approach, and a
    // stop warning in the walking line does not push it out.
    let stopFollowUp = SpeechPriority(urgency: .critical, isStopWarning: true, isApproachFollowUp: true)
    let stopCrossing = SpeechPriority(
        urgency: .critical, isStopWarning: true, isApproachFollowUp: true, withoutCrossing: .init(urgency: .critical)
    )
    let stopInLine = SpeechPriority(urgency: .critical, isStopWarning: true, isInLineApproach: true)
    var stopBehindCrossing = GuidanceSpeechQueue<String>()
    _ = stopBehindCrossing.offer("멈춰 (follow-up)", priority: stopFollowUp, now: 37.0, playing: stopCrossing)
    decision = stopBehindCrossing.offer("멈춰 (ahead)", priority: stopInLine, now: 37.2, playing: stopCrossing)
    expect(!decision.speakNow && decision.dropped == ["멈춰 (ahead)"] && stopBehindCrossing.waiting?.item == "멈춰 (follow-up)", "speech queue: a stop warning in the walking line does not push out a waiting follow-up stop warning")
    // Without a crossing approach nothing changes: guidance more urgent than what plays cuts in
    // even if what waits (from behind an earlier sentence) is more urgent still.
    var noCrossing = GuidanceSpeechQueue<String>()
    _ = noCrossing.offer("parked car", priority: high, now: 38.0, playing: critical)
    decision = noCrossing.offer("person", priority: medium, now: 38.2, playing: low)
    expect(decision.speakNow && decision.dropped == ["parked car"] && noCrossing.waiting == nil, "speech queue: without a crossing approach, more urgent than what plays still cuts in")
}

// MARK: - Frame watchdog: a stopped camera is announced

func runFrameWatchdogTests() {
    var watchdog = FrameWatchdog()
    expect(watchdog.check(now: 100) == nil, "watchdog: silent before it starts")

    watchdog.start(now: 0)
    expect(watchdog.check(now: 4.0) == nil, "watchdog: the camera may take a moment to start")
    expect(watchdog.check(now: 5.5) == .stalled, "watchdog: no first frame in time is a stall")
    expect(watchdog.check(now: 6.0) == nil, "watchdog: the warning is not repeated right away")
    expect(watchdog.check(now: 20.6) == .stalled, "watchdog: the warning repeats while frames stay stopped")
    expect(watchdog.frameArrived(at: 21.0) == .resumed, "watchdog: frames coming back are announced")

    for time in stride(from: 21.2, through: 30.0, by: 0.2) {
        expect(watchdog.frameArrived(at: time) == nil, "watchdog: steady frames are not news")
    }
    expect(watchdog.check(now: 31.0) == nil, "watchdog: a second without a frame is fine")
    expect(watchdog.check(now: 31.6) == .stalled && watchdog.isStalled, "watchdog: 1.5 s without a frame is a stall")

    watchdog.stop()
    expect(watchdog.check(now: 100) == nil, "watchdog: silent while stopped (in the background)")
    expect(watchdog.frameArrived(at: 101) == nil, "watchdog: frames while stopped mean nothing")

    watchdog.start(now: 200)
    expect(watchdog.frameArrived(at: 199.9) == nil, "watchdog: a frame from before it started is ignored")
    expect(watchdog.check(now: 203) == nil, "watchdog: that old frame does not count as the first one")

    // An interruption is announced as it happens; the next check does not say it again.
    watchdog.markStalled(now: 210)
    expect(watchdog.check(now: 212) == nil, "watchdog: an announced interruption is not repeated at once")
    expect(watchdog.check(now: 225.5) == .stalled, "watchdog: it is repeated later")
    expect(watchdog.frameArrived(at: 226) == .resumed, "watchdog: frames after an interruption are announced")

    // The review's case: frames flow, the camera is interrupted, and the next poll still sees
    // frames captured just before. They must not count as the camera coming back.
    var interrupted = FrameWatchdog()
    interrupted.start(now: 0)
    for time in stride(from: 0.5, through: 10.2, by: 0.033) {
        _ = interrupted.frameArrived(at: time)
    }
    interrupted.markStalled(now: 10.23)
    expect(interrupted.frameArrived(at: 10.21) == nil, "watchdog: a frame captured before the interruption is not a resume")
    expect(interrupted.isStalled, "watchdog: still stalled after an older frame")
    interrupted.busy(now: 10.6)
    expect(interrupted.isStalled, "watchdog: a busy capture queue is not a resume")
    expect(interrupted.frameArrived(at: 12.0) == .resumed, "watchdog: a frame captured after it is")

    // Busy loading a model keeps a stall from being declared.
    var loading = FrameWatchdog()
    loading.start(now: 0)
    _ = loading.frameArrived(at: 1.0)
    loading.busy(now: 2.0)
    loading.busy(now: 3.0)
    expect(loading.check(now: 3.5) == nil, "watchdog: no stall while a model loads")
    expect(loading.check(now: 4.6) == .stalled, "watchdog: a stall once loading stops reporting")

    // Back from the background after an announced stop: the first new frame is the return,
    // and no frame in time repeats the warning.
    var returning = FrameWatchdog()
    returning.start(now: 50, stalled: true)
    expect(returning.isStalled, "watchdog: a stop announced before the background still holds")
    expect(returning.check(now: 54) == nil, "watchdog: the camera may take a moment after the background")
    expect(returning.check(now: 55.5) == .stalled, "watchdog: no frame in time repeats the warning")
    expect(returning.frameArrived(at: 56) == .resumed, "watchdog: the first frame after it is announced")

    let clock = FrameClock()
    expect(clock.read(now: 1).lastFrameAt == nil && !clock.read(now: 1).isBusy, "frame clock: no frame yet")
    clock.frameArrived(at: 1)
    clock.setBusy(true, at: 2)
    expect(clock.read(now: 5).isBusy && clock.read(now: 5).lastFrameAt == 1, "frame clock: a queue loading a model is busy")
    expect(!clock.read(now: 20).isBusy, "frame clock: busy for too long does not count")
    clock.setBusy(false, at: 21)
    let afterLoading = clock.read(now: 22)
    expect(afterLoading.lastFrameAt == 1 && afterLoading.busyEndedAt == 21 && !afterLoading.isBusy, "frame clock: the end of loading is not a frame")

    // Returning from the background after an earlier model load must not treat the old
    // `busyEndedAt` as a frame from the new foreground session and immediately declare a stall.
    var foregroundAfterLoad = FrameWatchdog()
    foregroundAfterLoad.start(now: 0)
    if let ended = afterLoading.busyEndedAt {
        foregroundAfterLoad.busy(now: ended)
    }
    foregroundAfterLoad.stop()
    foregroundAfterLoad.start(now: 200)
    if let ended = clock.read(now: 200.5).busyEndedAt {
        foregroundAfterLoad.busy(now: ended)
    }
    expect(foregroundAfterLoad.check(now: 200.5) == nil, "watchdog: old model-load timestamp does not trigger an immediate stall after foreground return")
    expect(foregroundAfterLoad.check(now: 204.5) == nil, "watchdog: full startup grace still applies after foreground return")
    expect(foregroundAfterLoad.check(now: 205.5) == .stalled, "watchdog: stalls only after startup grace expires without frames")

    // The end of a model load during an interruption keeps the camera counted as working
    // before the stall, but never announces it as back.
    var loadThenInterrupt = FrameWatchdog()
    loadThenInterrupt.start(now: 0)
    _ = loadThenInterrupt.frameArrived(at: 1.0)
    loadThenInterrupt.busy(now: 2.0)
    loadThenInterrupt.markStalled(now: 3.0)
    loadThenInterrupt.busy(now: 4.0)
    expect(loadThenInterrupt.isStalled && loadThenInterrupt.frameArrived(at: 2.9) == nil, "watchdog: loading ending after an interruption is no resume")
    expect(loadThenInterrupt.stalledSince == 3.0, "watchdog: the stall began at the interruption")
}

// MARK: - Rollback: what the trackers recorded for a sentence never heard

func runSpokenRollbackTests() {
    func car(x: Double = 400, approaching: Bool = false, meters: Double? = nil, areaRatio: Double = 0.05) -> [SceneDetection] {
        var detection = SceneDetection(
            label: "car",
            koreanLabel: "차량",
            confidence: 0.9,
            bbox: BoundingBox(x1: x, y1: 900, x2: x + 280, y2: 1300),
            frameWidth: 1080,
            position: HorizontalPosition(centerX: x + 140, frameWidth: 1080),
            areaRatio: areaRatio,
            verticalRatio: 0.68
        )
        detection.approaching = approaching
        detection.distanceMeters = meters
        return GuidanceRules.enrichAndPrioritize([detection])
    }

    // Chosen, never heard, chosen again.
    let tracker = GuidanceEventTracker { _ in 0 }
    let first = tracker.chooseEvents(car(), now: 10)
    expect(first.map(\.type) == [.newObject] && first.first?.commit != nil, "rollback: the car is announced with a commit")
    expect(tracker.chooseEvents(car(), now: 10.2).isEmpty, "rollback: normally the car is not announced again so soon")
    if let commit = first.first?.commit {
        tracker.rollback(commit)
    }
    let again = tracker.chooseEvents(car(), now: 10.4)
    expect(again.map(\.type) == [.newObject], "rollback: a sentence never heard is chosen again, got \(again.map(\.type))")

    // A later sentence keeps its cooldown; only the dropped one is undone.
    let later = GuidanceEventTracker { _ in 0 }
    let older = later.chooseEvents(car(), now: 20)
    expect(later.chooseEvents(car(x: 60), now: 22).map(\.type) == [.newObject], "rollback: a second car on the left is announced")
    if let commit = older.first?.commit {
        later.rollback(commit)
    }
    expect(later.chooseEvents(car(), now: 22.2).isEmpty, "rollback: the newer sentence's cooldown still holds")
    expect(later.chooseEvents(car(), now: 23.6).map(\.type) == [.newObject], "rollback: then the dropped one comes back")

    // An approaching warning never heard comes back, although the car is still approaching.
    let approach = GuidanceEventTracker { _ in 0 }
    _ = approach.chooseEvents(car(), now: 30)
    let warned = approach.chooseEvents(car(approaching: true), now: 33)
    expect(warned.map(\.type) == [.approaching], "rollback: the car is said to be approaching, got \(warned.map(\.type))")
    expect(approach.chooseEvents(car(approaching: true), now: 33.1).isEmpty, "rollback: normally not said again while it keeps approaching")
    if let commit = warned.first?.commit {
        approach.rollback(commit)
    }
    let rewarned = approach.chooseEvents(car(approaching: true), now: 33.2)
    expect(rewarned.map(\.type) == [.approaching], "rollback: an approaching warning never heard is chosen again, got \(rewarned.map(\.type))")

    // Entering the front zone, never heard, comes back. Both boxes are in the same 192 px
    // bucket (576-768), on either side of the right third's edge (720).
    let front = GuidanceEventTracker { _ in 0 }
    _ = front.chooseEvents(car(x: 600), now: 40)
    let entered = front.chooseEvents(car(x: 560), now: 43)
    expect(entered.map(\.type) == [.enteredFrontZone], "rollback: the car enters the front zone, got \(entered.map(\.type))")
    if let commit = entered.first?.commit {
        front.rollback(commit)
    }
    expect(front.chooseEvents(car(x: 560), now: 43.2).map(\.type) == [.enteredFrontZone], "rollback: entering the front zone, never heard, is chosen again")

    // Coming a meter closer (LiDAR) in the walking line, never heard, comes back.
    let closer = GuidanceEventTracker { _ in 0 }
    _ = closer.chooseEvents(car(meters: 4.0), now: 60)
    let nearer = closer.chooseEvents(car(meters: 2.8), now: 67)
    expect(nearer.map(\.type) == [.closer], "rollback: the car is a meter closer, got \(nearer.map(\.type))")
    if let commit = nearer.first?.commit {
        closer.rollback(commit)
    }
    expect(closer.chooseEvents(car(meters: 2.8), now: 67.2).map(\.type) == [.closer], "rollback: a closer event never heard is chosen again")

    // Two sentences about one object, both dropped, the older first (the usual order: the
    // newer pushes the older out of the queue): neither comes back as heard.
    let twice = GuidanceEventTracker { _ in 0 }
    let firstSentence = twice.chooseEvents(car(), now: 80)
    let secondSentence = twice.chooseEvents(car(approaching: true), now: 83)
    expect(secondSentence.map(\.type) == [.approaching], "rollback twice: the second sentence is the approach")
    for sentence in [firstSentence, secondSentence] {
        if let commit = sentence.first?.commit {
            twice.rollback(commit)
        }
    }
    // The approach is over 2 s after the flag was last on: the car is new again.
    let afterBoth = twice.chooseEvents(car(), now: 85.4)
    expect(afterBoth.map(\.type) == [.newObject], "rollback twice: the car is new again, got \(afterBoth.map(\.type))")

    // The same two drops, but the car is seen again while its approach still lasts: the
    // approach, never heard, is its first sentence.
    let twiceSoon = GuidanceEventTracker { _ in 0 }
    let soonFirst = twiceSoon.chooseEvents(car(), now: 80)
    let soonSecond = twiceSoon.chooseEvents(car(approaching: true), now: 83)
    for sentence in [soonFirst, soonSecond] {
        if let commit = sentence.first?.commit {
            twiceSoon.rollback(commit)
        }
    }
    let soonAgain = twiceSoon.chooseEvents(car(), now: 83.2)
    expect(soonAgain.map(\.type) == [.approaching], "rollback twice: the approach never heard comes first, got \(soonAgain.map(\.type))")

    // announced(): only an announcement in front counts, while the object is less than half a
    // meter nearer than then, and not one inherited from another object behind it.
    let heard = GuidanceEventTracker { _ in 0 }
    _ = heard.chooseEvents(car(meters: 1.4), now: 90)
    expect(heard.announced(car(meters: 1.0)[0], near: 0.96), "announced: 0.44 m nearer still counts")
    expect(!heard.announced(car(meters: 1.0)[0], near: 0.85), "announced: 0.55 m nearer does not")
    _ = heard.chooseEvents(car(meters: 2.5), now: 90.2)
    expect(!heard.announced(car(meters: 2.5)[0], near: 1.2), "announced: a farther object under the same key was never announced")
    let side = GuidanceEventTracker { _ in 0 }
    _ = side.chooseEvents(car(x: 60, meters: 1.2), now: 95)
    expect(!side.announced(car(x: 60, meters: 1.2)[0], near: 1.2), "announced: a sentence about the left side does not name an obstacle in front")
    let gone = GuidanceEventTracker { _ in 0 }
    _ = gone.chooseEvents(car(meters: 1.4), now: 100)
    _ = gone.chooseEvents(car(meters: 1.2), now: 101.5)
    expect(!gone.announced(car(meters: 1.2)[0], near: 1.2), "announced: an object out of sight for over a second may have left; its announcement no longer counts")

    // The LiDAR obstacle warning.
    let obstacles = CloseObstacleTracker()
    func step(_ time: Double, _ distance: Double?) -> CloseObstacle? {
        obstacles.update(distance.map { CloseObstacle(distance: $0, isHeadHeight: false) }, now: time)
    }
    _ = step(0.0, 1.2)
    expect(step(0.2, 1.2) != nil, "obstacle rollback: announced on the second frame")
    let commit = obstacles.lastCommit
    expect(step(0.4, 1.2) == nil, "obstacle rollback: not repeated once heard")
    if let commit {
        obstacles.rollback(commit)
    }
    expect(step(0.6, 1.2)?.distance == 1.2, "obstacle rollback: announced again after it was never heard")
    expect(step(0.8, 0.65)?.distance == 0.65, "obstacle rollback: half a meter closer is announced")
    if let commit {
        obstacles.rollback(commit)
    }
    expect(step(1.0, 0.6) == nil, "obstacle rollback: an old commit does not undo a newer announcement")

    // Two announcements dropped, the older first: neither stays recorded.
    let pair = CloseObstacleTracker()
    _ = pair.update(CloseObstacle(distance: 1.4, isHeadHeight: false), now: 0)
    _ = pair.update(CloseObstacle(distance: 1.4, isHeadHeight: false), now: 0.2)
    let olderWarning = pair.lastCommit
    _ = pair.update(CloseObstacle(distance: 0.85, isHeadHeight: false), now: 0.4)
    let newerWarning = pair.lastCommit
    for dropped in [olderWarning, newerWarning] {
        if let dropped {
            pair.rollback(dropped)
        }
    }
    expect(pair.update(CloseObstacle(distance: 0.8, isHeadHeight: false), now: 0.6)?.distance == 0.8, "obstacle rollback twice: announced again")

    // Named by the detector's guidance: counted as seen and, when named now, as announced.
    let named = CloseObstacleTracker()
    let ahead = CloseObstacle(distance: 1.2, isHeadHeight: false)
    let firstNaming = named.named(ahead, now: 0, announcedNow: true)
    expect(firstNaming.commit != nil && firstNaming.isNews, "obstacle named: a sentence naming it now is its announcement, and news")
    expect(!named.named(ahead, now: 0.1, announcedNow: false).isNews, "obstacle named: named again at the same distance is not news")
    expect(named.update(ahead, now: 0.2) == nil, "obstacle named: the generic warning does not repeat it")
    named.named(ahead, now: 1.0, announcedNow: false)
    named.named(ahead, now: 1.6, announcedNow: false)
    expect(named.update(ahead, now: 2.0) == nil, "obstacle named: still not repeated while named for over a second")
    expect(named.update(CloseObstacle(distance: 0.65, isHeadHeight: false), now: 2.2)?.distance == 0.65, "obstacle named: half a meter closer is announced")
    let dropNamed = CloseObstacleTracker()
    if let commit = dropNamed.named(ahead, now: 0, announcedNow: true).commit {
        dropNamed.rollback(commit)
    }
    expect(dropNamed.update(ahead, now: 0.2)?.distance == 1.2, "obstacle named: a naming sentence never heard leaves the warning to come")

    // The named object steps aside and an obstacle behind it, never announced, is in reach.
    let revealed = CloseObstacleTracker()
    revealed.named(CloseObstacle(distance: 0.8, isHeadHeight: false), now: 0, announcedNow: true)
    revealed.named(CloseObstacle(distance: 0.8, isHeadHeight: false), now: 0.2, announcedNow: false)
    expect(revealed.update(CloseObstacle(distance: 1.4, isHeadHeight: false), now: 0.4)?.distance == 1.4, "obstacle named: an obstacle revealed farther behind is announced")

    // A naming sentence is recorded at its own distance, not at an older, closer one.
    let renamed = CloseObstacleTracker()
    renamed.named(CloseObstacle(distance: 0.8, isHeadHeight: false), now: 0, announcedNow: true)
    renamed.named(CloseObstacle(distance: 1.0, isHeadHeight: false), now: 0.2, announcedNow: true)
    expect(renamed.update(CloseObstacle(distance: 0.5, isHeadHeight: false), now: 0.4)?.distance == 0.5, "obstacle named: half a meter closer than the latest naming is announced")

    // Braille blocks: an announcement never heard is made again.
    var leftCells = BrailleMask.empty
    for row in 40..<80 {
        for column in 2..<8 {
            leftCells.cells[row * BrailleMask.columns + column] = true
        }
    }
    let braille = BrailleBlockTracker()
    _ = braille.update(leftCells, now: 0, canSpeak: true)
    _ = braille.update(leftCells, now: 0.2, canSpeak: true)
    expect(braille.update(leftCells, now: 0.4, canSpeak: true) != nil, "braille rollback: announced")
    let brailleCommit = braille.lastCommit
    expect(braille.update(leftCells, now: 0.6, canSpeak: true) == nil, "braille rollback: not repeated once heard")
    if let brailleCommit {
        braille.rollback(brailleCommit)
    }
    expect(braille.update(leftCells, now: 0.8, canSpeak: true) == "왼쪽에 점자블록이 있어요.", "braille rollback: an announcement never heard is made again")

    // Two announcements dropped, the older first: the side never heard is not kept.
    var rightCells = BrailleMask.empty
    for row in 40..<80 {
        for column in 37..<43 {
            rightCells.cells[row * BrailleMask.columns + column] = true
        }
    }
    let sides = BrailleBlockTracker()
    for time in [0.0, 0.2, 0.4] {
        _ = sides.update(leftCells, now: time, canSpeak: true)
    }
    let leftCommit = sides.lastCommit
    for time in [5.0, 5.2, 5.4] {
        _ = sides.update(rightCells, now: time, canSpeak: true)
    }
    let rightCommit = sides.lastCommit
    for commit in [leftCommit, rightCommit] {
        if let commit {
            sides.rollback(commit)
        }
    }
    for time in [6.0, 6.2] {
        _ = sides.update(leftCells, now: time, canSpeak: true)
    }
    expect(sides.update(leftCells, now: 6.4, canSpeak: true) == "왼쪽에 점자블록이 있어요.", "braille rollback twice: the left side, never heard, is announced")
}
