import CoreGraphics
import Foundation

nonisolated struct LiveSceneResult {
    /// Sentence to speak now; empty when nothing new is worth announcing.
    var voiceGuide: String
    /// Highest risk level among the announced objects, used to decide whether to interrupt speech.
    var voiceUrgency: RiskLevel
    /// Detections sorted by guidance priority (riskiest first).
    let detections: [SceneDetection]
    /// `voiceGuide` broken into individual sentences, each panned toward its object's horizontal angle.
    var sentences: [SpokenSentence] = []
    /// Anything solid in the walking path within reach, from LiDAR depth.
    var closeObstacle: CloseObstacle?
    /// A downward step, curb drop, or descending staircase ahead, from LiDAR depth.
    var groundDropOff: GroundDropOff?
    /// Dense monocular/fused depth corridor clearance + unclassified wall/door/dark barrier.
    var corridorProfile: DepthCorridorProfile?
    /// Structured narration contexts for optional async on-device LLM (`FoundationModels`) phrasing.
    var narrationContexts: [NarrationContext] = []
    /// The sentence starts with a warning to stop for an obstacle within a meter.
    var isStopWarning = false
    /// It says that what the sentence before named is now coming at the user in the walking line.
    var isApproachFollowUp = false
    /// It tells a mover crossing in from the side, raised for that; how it ranks without the raise.
    var withoutCrossing: SpeechPriority.Plain?
    /// It warns of a mover coming at the user in the walking line, not from the side.
    var isInLineApproach = false
    /// The walking direction the approach tracker used (camera-yaw radians), nil for the frame's
    /// middle column. For field-test traces.
    var walkingHeading: Double?
    /// What the trackers recorded as spoken for this sentence. Hand it to
    /// `SceneAnalyzer.forget(_:)` if the sentence is never heard.
    var speechToken: SceneAnalyzer.SpeechToken?

    var speechPriority: SpeechPriority {
        SpeechPriority(
            urgency: voiceUrgency, isStopWarning: isStopWarning, isApproachFollowUp: isApproachFollowUp,
            withoutCrossing: withoutCrossing, isInLineApproach: isInLineApproach
        )
    }

    static let empty = LiveSceneResult(voiceGuide: "", voiceUrgency: .low, detections: [])

    /// Places a confirmed pedestrian-signal state change at the front of the spoken guidance and
    /// elevates urgency to at least `.high`, replacing a redundant generic "신호등이 있어요" sentence
    /// when nothing else was announced.
    mutating func prependSignalAnnouncement(_ message: String, pan: Float = 0) {
        let trimmed = voiceGuide.trimmingCharacters(in: .whitespaces)
        let isRedundantGenericLightOnly = !trimmed.isEmpty
            && trimmed.contains("신호등")
            && !trimmed.contains(". ")
        let signalSentence = SpokenSentence(text: message, pan: pan)
        if trimmed.isEmpty || isRedundantGenericLightOnly {
            voiceGuide = message
            sentences = [signalSentence]
        } else {
            voiceGuide = "\(message) \(trimmed)"
            let existing = sentences.isEmpty ? [SpokenSentence(text: trimmed, pan: 0)] : sentences
            sentences = [signalSentence] + existing
        }
        voiceUrgency = max(voiceUrgency, .high)
        if var plain = withoutCrossing {
            plain.urgency = max(plain.urgency, .high)
            withoutCrossing = plain
        }
    }

    /// Appends a supplementary calm sentence (such as braille guide blocks) with its stereo pan.
    mutating func appendSupplementarySentence(_ message: String, pan: Float) {
        guard !message.isEmpty else { return }
        if voiceGuide.isEmpty {
            voiceGuide = message
            sentences = [SpokenSentence(text: message, pan: pan)]
        } else {
            if sentences.isEmpty {
                sentences = [SpokenSentence(text: voiceGuide, pan: 0)]
            }
            voiceGuide = "\(voiceGuide) \(message)"
            sentences.append(SpokenSentence(text: message, pan: pan))
        }
    }
}

/// Turns detector output into prioritized detections and spoken guidance.
///
/// Port of the backend live pipeline (`vision_service` → `safety_service` →
/// `guidance_message_service`). Call it from one serial queue; it keeps state
/// across frames to detect approaching objects and to avoid repeating itself.
nonisolated final class SceneAnalyzer {
    static let koreanLabels: [String: String] = [
        "person": "사람",
        "car": "차량",
        "truck": "트럭",
        "bus": "버스",
        "bicycle": "자전거",
        "motorcycle": "오토바이",
        "scooter": "전동 킥보드",
        "wheelchair": "휠체어",
        "stroller": "유모차",
        "traffic_light": "신호등",
        "traffic_sign": "교통 표지판",
        "pole": "기둥",
        "bollard": "볼라드 / 차단봉",
        "bench": "벤치",
        "tree_trunk": "나무",
        "movable_signage": "입간판",
        "potted_plant": "화분",
        "parking_meter": "주차 정산기",
        "stop": "버스 정류장",
        "table": "테이블",
        "barricade": "바리케이드",
        "chair": "의자",
        "fire_hydrant": "소화전",
        "kiosk": "가판대",
        "carrier": "카트",
        "dog": "강아지",
        "traffic_light_controller": "신호 제어함",
        "power_controller": "전기 분전함",
        "traffic_cone": "라바콘",
        "trash": "쓰레기",
        "trash_bin": "쓰레기통",
        "crosswalk": "횡단보도",
        "door": "출입문",
        "stairs": "계단",
    ]

    /// What the trackers recorded for one spoken sentence.
    nonisolated struct SpeechToken {
        fileprivate let generation: Int
        fileprivate let events: [GuidanceEventTracker.Commit]
        fileprivate let obstacle: CloseObstacleTracker.Commit?
        fileprivate let dropOff: GroundDropOffTracker.Commit?
        fileprivate let barrier: UnclassifiedBarrierTracker.Commit?
    }

    /// Boxes smaller than 1% of the frame are ignored.
    private static let minimumAreaRatio = 0.01

    private let approachTracker = ApproachTracker(minGrowthRatio: 1.28)
    private let eventTracker: GuidanceEventTracker
    private let obstacleTracker = CloseObstacleTracker()
    private let dropOffTracker = GroundDropOffTracker()
    private let barrierTracker = UnclassifiedBarrierTracker()
    let narrator = GenerativeGuidanceNarrator()
    private let useGenerativeNarration: Bool
    /// Changes on every reset, so tokens from before it are ignored.
    private var generation = 0

    init(
        eventTracker: GuidanceEventTracker = GuidanceEventTracker(calmerSpeech: true),
        useGenerativeNarration: Bool = false
    ) {
        self.eventTracker = eventTracker
        self.useGenerativeNarration = useGenerativeNarration
    }

    func reset() {
        generation += 1
        approachTracker.reset()
        eventTracker.reset()
        obstacleTracker.reset()
        dropOffTracker.reset()
        barrierTracker.reset()
        // Keep `narrator` anti-repetition memory across scene resets so back-to-back alerts
        // never repeat the same sentence phrasing.
    }

    /// The sentence was never heard: the speech queue dropped it or something cut it off.
    /// Undoes what the trackers recorded for it, so a later frame announces the same thing
    /// again if it still holds.
    func forget(_ token: SpeechToken) {
        guard token.generation == generation else { return }

        for commit in token.events.reversed() {
            eventTracker.rollback(commit)
        }
        if let obstacle = token.obstacle {
            obstacleTracker.rollback(obstacle)
        }
        if let dropOff = token.dropOff {
            dropOffTracker.rollback(dropOff)
        }
        if let barrier = token.barrier {
            barrierTracker.rollback(barrier)
        }
    }

    /// - Parameters:
    ///   - rawDetections: Detector output in `frameSize` pixel coordinates.
    ///   - now: Monotonic timestamp in seconds.
    ///   - depth: LiDAR depth for the same frame, when the device has a LiDAR camera.
    ///   - gravity: CoreMotion gravity in device coordinates, needed to find close
    ///     obstacles in the depth.
    ///   - walkingSpeed: The user's walking speed (m/s) from `WalkingSpeedEstimator`, nil when
    ///     unknown. With it, the focal length and gravity, things the user merely walks toward
    ///     are not taken for coming closer.
    ///   - focalLength: The camera's focal length in `frameSize` pixels.
    func analyze(
        _ rawDetections: [RawDetection],
        frameSize: CGSize,
        now: TimeInterval,
        depth: DepthMap? = nil,
        depthIsHardwareLiDAR: Bool = true,
        monocularField: MonocularDepthField? = nil,
        monocularScale: Double = 1.10,
        gravity: (x: Double, y: Double, z: Double)? = nil,
        walkingSpeed: Double? = nil,
        focalLength: Double? = nil,
        cameraYaw: Double? = nil,
        briefingStyle: VoiceBriefingStyle = .natural
    ) -> LiveSceneResult {
        let frameWidth = Double(frameSize.width)
        let frameHeight = Double(frameSize.height)
        let frameArea = max(1, frameWidth * frameHeight)

        // The backend rounded these values for its JSON response before applying
        // thresholds; rounding the same way keeps iOS decisions identical to it.
        var detections = rawDetections.compactMap { raw -> SceneDetection? in
            let areaRatio = rounded(min(1, raw.bbox.area / frameArea), places: 6)
            guard areaRatio >= Self.minimumAreaRatio else { return nil }

            let bbox = BoundingBox(
                x1: rounded(raw.bbox.x1, places: 2),
                y1: rounded(raw.bbox.y1, places: 2),
                x2: rounded(raw.bbox.x2, places: 2),
                y2: rounded(raw.bbox.y2, places: 2)
            )
            return SceneDetection(
                label: raw.label,
                koreanLabel: Self.koreanLabels[raw.label] ?? raw.label,
                confidence: rounded(raw.confidence, places: 4),
                bbox: bbox,
                frameWidth: frameWidth,
                position: HorizontalPosition(centerX: raw.bbox.centerX, frameWidth: frameWidth),
                areaRatio: areaRatio,
                verticalRatio: rounded(max(0, min(1, raw.bbox.y2 / max(1, frameHeight))), places: 4),
                distanceMeters: depth?.distance(to: raw.bbox, uprightFrameSize: frameSize)
                    ?? monocularField?.estimatedDistance(for: raw.bbox, frameSize: frameSize, scaleFactor: monocularScale)
            )
        }

        // Walking speed, focal length and gravity together let the tracker take the user's own
        // walking out of the box growth; without any of them it works as before.
        var ego: EgoMotion?
        if let walkingSpeed, let focalLength, let gravity, let pitch = EgoMotion.pitch(gravity: gravity) {
            ego = EgoMotion(speed: walkingSpeed, focalLength: focalLength, pitch: pitch, cameraYaw: cameraYaw)
        }
        let tracked = approachTracker.update(
            detections.map { (label: $0.label, bbox: $0.bbox) },
            frameWidth: frameWidth,
            frameHeight: frameHeight,
            now: now,
            ego: ego,
            distances: detections.map(\.distanceMeters)
        )
        for (index, track) in tracked.enumerated() {
            detections[index].trackID = track.trackID
            if let growthRatio = track.growthRatio {
                detections[index].approaching = true
                detections[index].growthRatio = growthRatio
                detections[index].crossing = track.crossing
            }
        }

        let prioritized = GuidanceRules.enrichAndPrioritize(detections)
        let corridor = monocularField?.analyzeCorridors(
            scaleFactor: monocularScale,
            detections: prioritized,
            frameSize: frameSize
        )

        var obstacle: CloseObstacle?
        var dropOff: GroundDropOff?
        if depthIsHardwareLiDAR, let depth, let gravity {
            obstacle = CloseObstacleDetector.find(in: depth, gravity: gravity)
            dropOff = GroundDropOffDetector.find(in: depth, gravity: gravity)
        }
        var events = prioritized.isEmpty ? [] : eventTracker.chooseEvents(prioritized, now: now, limit: 2)

        let dropWarning = dropOffTracker.update(dropOff, now: now)
        let dropCommit = dropWarning == nil ? nil : dropOffTracker.lastCommit

        // The detector's guidance names the obstacle when a sentence placing it in front of
        // the user is chosen now, or was announced when it was about as close. That sentence
        // stands in for the generic warning. A detection never spoken (too unsure, not yet
        // confirmed, or dropped from the speech queue) does not.
        var warning: CloseObstacle?
        var standIn: CloseObstacle?
        var obstacleCommit: CloseObstacleTracker.Commit?
        if let found = obstacle {
            if events.contains(where: { $0.detection.position == .center && Self.detection($0.detection, shows: found) }) {
                let naming = obstacleTracker.named(found, now: now, announcedNow: true)
                obstacleCommit = naming.commit
                // It speaks with the warning's urgency only when the warning would have been
                // news; a repeat naming must not cut off other critical guidance.
                standIn = naming.isNews ? found : nil
            } else if prioritized.contains(where: { Self.detection($0, shows: found) && eventTracker.announced($0, near: found.distance) }) {
                obstacleTracker.named(found, now: now, announcedNow: false)
            } else {
                warning = obstacleTracker.update(found, now: now)
                obstacleCommit = warning == nil ? nil : obstacleTracker.lastCommit
            }
        } else {
            _ = obstacleTracker.update(nil, now: now)
        }

        // Unclassified monocular-depth barrier (walls, glass doors, dark night obstacles outside
        // the 31 YOLO classes): announce when no LiDAR CloseObstacle or center YOLO event already spoke.
        let centerEventSpoken = events.contains { $0.detection.position == .center || GuidanceRules.reachesPath($0.detection) }
        var barrierWarning: UnclassifiedBarrier?
        var barrierCommit: UnclassifiedBarrierTracker.Commit?
        if obstacle == nil && !centerEventSpoken {
            barrierWarning = barrierTracker.update(corridor?.unclassifiedBarrier, now: now)
            barrierCommit = barrierWarning == nil ? nil : barrierTracker.lastCommit
        } else if corridor?.unclassifiedBarrier == nil {
            _ = barrierTracker.update(nil, now: now)
        }

        guard !prioritized.isEmpty || obstacle != nil || dropOff != nil || corridor?.unclassifiedBarrier != nil else {
            // Nothing to say, but the tracker still holds a walking direction (for the trace).
            var empty = LiveSceneResult.empty
            empty.corridorProfile = corridor
            empty.walkingHeading = approachTracker.currentHeading
            return empty
        }

        // A spoken depth warning leaves room for at most one detector sentence, so speech stays short.
        let depthWarningCount = (warning != nil ? 1 : 0) + (dropWarning != nil ? 1 : 0) + (barrierWarning != nil ? 1 : 0)
        let maxDetectorEvents = max(0, 2 - depthWarningCount)
        if events.count > maxDetectorEvents {
            for extra in events.dropFirst(maxDetectorEvents).reversed() {
                if let commit = extra.commit {
                    eventTracker.rollback(commit)
                }
            }
            events = Array(events.prefix(maxDetectorEvents))
        }

        var narrationContexts: [NarrationContext] = []
        var spokenSentences: [SpokenSentence] = []
        if useGenerativeNarration {
            for (idx, event) in events.enumerated() {
                let det = event.detection
                let companion: SceneDetection? = (idx == 0 && events.count == 1)
                    ? prioritized.first(where: { $0.label != det.label || $0.position != det.position })
                    : nil
                let isStop = (standIn.map { $0.distance < 1.0 } ?? false)
                    || (det.distanceMeters.map { $0 < 1.05 } ?? false && (det.position == .center || GuidanceRules.reachesPath(det)))
                let ctx = NarrationContext(
                    primaryLabel: det.label,
                    primaryNoun: det.koreanLabel,
                    position: det.position,
                    distanceMeters: det.distanceMeters,
                    riskLevel: det.riskLevel,
                    eventType: event.type,
                    isApproaching: det.approaching,
                    isCrossing: det.crossing,
                    isFixedObject: GuidanceRules.isFixed(det.label),
                    isStopUrgent: isStop,
                    secondaryNoun: companion?.koreanLabel,
                    secondaryPosition: companion?.position,
                    corridor: corridor
                )
                narrationContexts.append(ctx)
                spokenSentences.append(
                    SpokenSentence(
                        text: narrator.composeImmediate(ctx, briefingStyle: briefingStyle),
                        pan: SpatialAudio.pan(for: det.bbox, frameWidth: frameWidth)
                    )
                )
            }
        } else {
            spokenSentences = events.map {
                SpokenSentence(text: $0.message, pan: SpatialAudio.pan(for: $0.detection.bbox, frameWidth: frameWidth))
            }
        }

        if let barrierWarning {
            let isStop = barrierWarning.distanceMeters < 1.10
            let barrierCtx = NarrationContext(
                primaryLabel: "unclassified_barrier",
                primaryNoun: barrierWarning.koreanNoun,
                position: barrierWarning.position,
                distanceMeters: barrierWarning.distanceMeters,
                riskLevel: isStop ? .critical : .high,
                eventType: .newObject,
                isApproaching: false,
                isCrossing: false,
                isFixedObject: true,
                isStopUrgent: isStop,
                secondaryNoun: prioritized.first?.koreanLabel,
                secondaryPosition: prioritized.first?.position,
                corridor: corridor
            )
            let barrierText = narrator.composeImmediate(barrierCtx, briefingStyle: briefingStyle)
            narrationContexts.insert(barrierCtx, at: 0)
            spokenSentences.insert(SpokenSentence(text: barrierText, pan: 0), at: 0)
        }
        if let dropWarning {
            let dropText = (useGenerativeNarration && briefingStyle == .concise)
                ? ConciseBriefingFormatter.dropOff(dropWarning)
                : GroundDropOffTracker.message(for: dropWarning)
            spokenSentences.insert(SpokenSentence(text: dropText, pan: 0), at: 0)
        }
        if let warning {
            let insertAt = (dropWarning != nil && dropWarning!.distance < warning.distance) ? 1 : 0
            let warnText: String
            if useGenerativeNarration {
                let warnCtx = NarrationContext(
                    primaryLabel: "close_obstacle",
                    primaryNoun: warning.isHeadHeight ? "머리 높이 장애물" : "앞쪽 장애물",
                    position: .center,
                    distanceMeters: warning.distance,
                    riskLevel: warning.distance < 1.0 ? .critical : .high,
                    eventType: .newObject,
                    isApproaching: false,
                    isCrossing: false,
                    isFixedObject: true,
                    isStopUrgent: warning.distance < 1.0,
                    secondaryNoun: nil,
                    secondaryPosition: nil,
                    corridor: corridor
                )
                narrationContexts.insert(warnCtx, at: min(insertAt, narrationContexts.count))
                warnText = narrator.composeImmediate(warnCtx, briefingStyle: briefingStyle)
            } else {
                warnText = CloseObstacleTracker.message(for: warning)
            }
            spokenSentences.insert(SpokenSentence(text: warnText, pan: 0), at: min(insertAt, spokenSentences.count))
        }
        // Within a meter, the sentence standing in for the warning says what the warning says
        // first; the detector's own wording often does not ask the user to stop.
        if !useGenerativeNarration, let standIn, standIn.distance < 1.0, !spokenSentences.contains(where: { $0.text.contains("멈춰") }) {
            let leadPan = spokenSentences.first?.pan ?? 0
            spokenSentences.insert(SpokenSentence(text: "멈춰 주세요.", pan: leadPan), at: 0)
        }
        // The warning, or the sentence that stands in for it, is as urgent as the obstacle:
        // high within 1.5 m, and within a meter a stop warning that outranks other critical speech.
        let urgentObstacle = warning ?? standIn
        let obstacleUrgency = urgentObstacle.map { $0.distance < 1.0 ? RiskLevel.critical : .high }
        let barrierUrgency = barrierWarning.map { $0.distanceMeters < 1.10 ? RiskLevel.critical : .high }
        let dropUrgency = dropWarning.map { ($0.distance < 1.2 || ($0.kind == .stairsDown && $0.distance < 1.8)) ? RiskLevel.critical : .high }
        let combinedDepthUrgency: RiskLevel? = [obstacleUrgency, barrierUrgency, dropUrgency].compactMap { $0 }.max()
        let isDepthStop = (urgentObstacle.map { $0.distance < 1.0 } ?? false)
            || (barrierWarning.map { $0.distanceMeters < 1.10 } ?? false)
            || (dropWarning.map { $0.distance < 1.2 } ?? false)

        let priority = SpeechPriority(
            events: events,
            obstacleUrgency: combinedDepthUrgency,
            isStopWarning: isDepthStop
        )
        let commits = events.compactMap(\.commit)
        let token = commits.isEmpty && obstacleCommit == nil && dropCommit == nil && barrierCommit == nil
            ? nil
            : SpeechToken(
                generation: generation,
                events: commits,
                obstacle: obstacleCommit,
                dropOff: dropCommit,
                barrier: barrierCommit
            )
        return LiveSceneResult(
            voiceGuide: spokenSentences.map(\.text).joined(separator: " "),
            voiceUrgency: priority.urgency,
            detections: prioritized,
            sentences: spokenSentences,
            closeObstacle: obstacle,
            groundDropOff: dropOff,
            corridorProfile: corridor,
            narrationContexts: narrationContexts,
            isStopWarning: priority.isStopWarning,
            isApproachFollowUp: priority.isApproachFollowUp,
            withoutCrossing: priority.withoutCrossing,
            isInLineApproach: priority.isInLineApproach,
            walkingHeading: approachTracker.currentHeading,
            speechToken: token
        )
    }

    /// A detection across the middle of the frame at about the obstacle's distance.
    private static func detection(_ detection: SceneDetection, shows obstacle: CloseObstacle) -> Bool {
        guard let meters = detection.distanceMeters, abs(meters - obstacle.distance) <= 0.4 else { return false }
        return detection.position == .center || GuidanceRules.reachesPath(detection)
    }

    private func rounded(_ value: Double, places: Int) -> Double {
        let scale = pow(10, Double(places))
        return (value * scale).rounded(.toNearestOrEven) / scale
    }
}

nonisolated extension SpeechPriority {
    /// The priority of a sentence telling `events`, said after a close-obstacle warning (or the
    /// sentence standing in for one) as urgent as `obstacleUrgency`, nil without one.
    init(events: [GuidanceEvent], obstacleUrgency: RiskLevel? = nil, isStopWarning: Bool = false) {
        let withObstacle = { (urgency: RiskLevel) in obstacleUrgency.map { max(urgency, $0) } ?? urgency }
        self.init(
            urgency: withObstacle(events.map(\.speechUrgency).max() ?? .low),
            isStopWarning: isStopWarning,
            isApproachFollowUp: events.contains(where: \.isApproachFollowUp)
        )
        if events.contains(where: \.isCrossingApproach) {
            withoutCrossing = Plain(
                urgency: withObstacle(events.map(\.detection.riskLevel).max() ?? .low),
                isApproachFollowUp: events.contains { $0.isCrossingApproach ? $0.isFollowUpWithoutCrossing : $0.isApproachFollowUp }
            )
        }
        isInLineApproach = events.contains(where: \.isInLineApproach)
    }
}
