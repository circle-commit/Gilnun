import Foundation

/// Risk scoring, distance estimation and Korean speech templates for live guidance.
///
/// Port of `backend/services/guidance_message_service.py`. Keep the two in sync;
/// `frontend/IOS_Swift/Tests/run_tests.sh` checks this file against the Python code.
nonisolated enum GuidanceRules {
    nonisolated enum ObjectGroup: String {
        case vehicle
        case mobility
        case person
        case obstacle
        case traffic
    }

    nonisolated struct DistanceThresholds {
        let veryCloseArea: Double
        let veryCloseVertical: Double
        let closeArea: Double
        let closeVertical: Double
        let nearArea: Double
        let nearVertical: Double
    }

    static let highestRiskLabels: Set<String> = ["car", "truck", "bus"]
    static let highRiskLabels: Set<String> = ["motorcycle", "scooter", "bicycle"]
    static let mediumHighRiskLabels: Set<String> = [
        "bollard", "pole", "movable_signage", "tree_trunk", "barricade", "fire_hydrant", "traffic_cone",
    ]
    static let mediumRiskLabels: Set<String> = ["person", "wheelchair", "stroller", "carrier", "dog"]
    static let lowerRiskLabels: Set<String> = ["bench", "potted_plant", "traffic_sign", "traffic_light"]
    static let immediateSpeechLabels = highestRiskLabels.union(["motorcycle", "scooter"])
    static let lowConfidenceSpeechLabels = highestRiskLabels
        .union(highRiskLabels)
        .union(["wheelchair", "stroller", "bollard", "barricade", "traffic_cone", "trash_bin"])
    static let noisySpeechLabels: Set<String> = [
        "pole", "tree_trunk", "traffic_sign", "traffic_light", "movable_signage",
        "trash", "chair", "table", "carrier",
    ]
    /// Fixed objects without a risk set of their own. "stop" is a bus stop.
    static let otherObstacleLabels: Set<String> = [
        "parking_meter", "stop", "table", "chair", "kiosk", "traffic_light_controller", "power_controller",
        "trash", "trash_bin",
    ]
    static let obstacleLabels = mediumHighRiskLabels.union(["bench", "potted_plant"]).union(otherObstacleLabels)
    static let mobilityLabels = highRiskLabels.union(["wheelchair", "stroller", "carrier", "dog"])
    static let guidanceLabels = highestRiskLabels
        .union(highRiskLabels)
        .union(mediumHighRiskLabels)
        .union(mediumRiskLabels)
        .union(lowerRiskLabels)
        .union(otherObstacleLabels)

    // Small ground obstacles can be close while their boxes are still small.
    static let groundObstacleDistanceLabels: Set<String> = [
        "bollard", "pole", "tree_trunk", "movable_signage", "bench",
        "potted_plant", "parking_meter", "table", "fire_hydrant",
        "traffic_cone", "trash", "trash_bin",
    ]

    static let defaultDistanceThresholds = DistanceThresholds(
        veryCloseArea: 0.09, veryCloseVertical: 0.86,
        closeArea: 0.04, closeVertical: 0.68,
        nearArea: 0.018, nearVertical: 0.52
    )

    // Large objects occupy a lot of pixels even when they are not immediately near.
    static let vehicleDistanceThresholds = DistanceThresholds(
        veryCloseArea: 0.16, veryCloseVertical: 0.90,
        closeArea: 0.08, closeVertical: 0.76,
        nearArea: 0.035, nearVertical: 0.58
    )
    static let personDistanceThresholds = DistanceThresholds(
        veryCloseArea: 0.11, veryCloseVertical: 0.88,
        closeArea: 0.055, closeVertical: 0.72,
        nearArea: 0.025, nearVertical: 0.54
    )
    static let mobilityDistanceThresholds = DistanceThresholds(
        veryCloseArea: 0.08, veryCloseVertical: 0.84,
        closeArea: 0.035, closeVertical: 0.64,
        nearArea: 0.016, nearVertical: 0.48
    )
    static let groundObstacleDistanceThresholds = DistanceThresholds(
        veryCloseArea: 0.035, veryCloseVertical: 0.80,
        closeArea: 0.018, closeVertical: 0.60,
        nearArea: 0.01, nearVertical: 0.42
    )
    static let trafficDistanceThresholds = DistanceThresholds(
        veryCloseArea: 0.08, veryCloseVertical: 0.90,
        closeArea: 0.035, closeVertical: 0.76,
        nearArea: 0.016, nearVertical: 0.60
    )

    // MARK: Risk

    static func objectGroup(for label: String) -> ObjectGroup {
        if highestRiskLabels.contains(label) {
            return .vehicle
        }
        if mobilityLabels.contains(label) {
            return .mobility
        }
        if label == "person" {
            return .person
        }
        if obstacleLabels.contains(label) {
            return .obstacle
        }
        if label == "traffic_sign" || label == "traffic_light" {
            return .traffic
        }
        return .obstacle
    }

    /// Things that stay put: the user walks toward them; they never come closer.
    static func isFixed(_ label: String) -> Bool {
        let group = objectGroup(for: label)
        return group == .obstacle || group == .traffic
    }

    /// The box spans the frame's middle, so the object reaches into the walking line even
    /// when its center sits in a side third.
    static func reachesPath(_ detection: SceneDetection) -> Bool {
        let middle = detection.frameWidth / 2
        return detection.bbox.x1 <= middle && middle <= detection.bbox.x2
    }

    /// Risk shown on screen. "위험" (85 and up) is for what is in the way or coming at the
    /// user; anything else shows as "주의" at most. A fixed object only "approaches" because
    /// the user walks toward it.
    static func displayRisk(_ detection: SceneDetection) -> Int {
        let distance = distanceLevel(of: detection)
        let near = distance == .close || distance == .veryClose
        let inTheWay = detection.frontDangerZone || (reachesPath(detection) && near)
            || (detection.approaching && !isFixed(detection.label))
        return inTheWay ? detection.riskScore : min(detection.riskScore, 84)
    }

    static func distanceLevel(label: String, areaRatio: Double, verticalRatio: Double) -> DistanceLevel {
        let thresholds = distanceThresholds(for: label)
        let area = clamp01(areaRatio)
        let vertical = clamp01(verticalRatio)

        if area >= thresholds.veryCloseArea || vertical >= thresholds.veryCloseVertical {
            return .veryClose
        }
        if area >= thresholds.closeArea || vertical >= thresholds.closeVertical {
            return .close
        }
        if area >= thresholds.nearArea || vertical >= thresholds.nearVertical {
            return .near
        }
        return .far
    }

    /// Uses the LiDAR distance when there is one; otherwise estimates from the box like the backend.
    static func distanceLevel(of detection: SceneDetection) -> DistanceLevel {
        if let meters = detection.distanceMeters {
            return distanceLevel(meters: meters)
        }
        return distanceLevel(label: detection.label, areaRatio: detection.areaRatio, verticalRatio: detection.verticalRatio)
    }

    /// At walking speed (about 1.2 m/s) these are roughly 1, 2 and 4 seconds away.
    static func distanceLevel(meters: Double) -> DistanceLevel {
        if meters < 1.2 {
            return .veryClose
        }
        if meters < 2.5 {
            return .close
        }
        if meters < 5.0 {
            return .near
        }
        return .far
    }

    static func isFrontDangerZone(_ detection: SceneDetection) -> Bool {
        guard detection.position == .center else { return false }
        let distance = distanceLevel(of: detection)
        return distance == .close || distance == .veryClose
    }

    static func riskScore(for detection: SceneDetection) -> Int {
        let confidence = clamp01(detection.confidence)
        let areaRatio = clamp01(detection.areaRatio)
        let verticalRatio = clamp01(detection.verticalRatio)

        var score = baseRisk(for: detection.label)
        score += positionBonus(for: detection.position)
        score += min(24, Int(areaRatio * 200))
        score += min(14, Int(verticalRatio * 14))
        score += Int(confidence * 8)

        if detection.approaching {
            score += detection.position == .center ? 24 : 13
        }

        if isFrontDangerZone(detection) {
            score += 10
        }

        return max(0, min(100, score))
    }

    /// Attaches safety metadata and sorts by live-guidance priority (riskiest first).
    static func enrichAndPrioritize(_ detections: [SceneDetection]) -> [SceneDetection] {
        let scored = detections.map { detection -> SceneDetection in
            var enriched = detection
            enriched.frontDangerZone = isFrontDangerZone(detection)
            enriched.riskScore = riskScore(for: detection)
            enriched.riskLevel = RiskLevel(score: enriched.riskScore)
            return enriched
        }

        return stableSorted(scored) { lhs, rhs in
            if lhs.riskScore != rhs.riskScore {
                return lhs.riskScore > rhs.riskScore
            }
            if (lhs.position == .center) != (rhs.position == .center) {
                return lhs.position == .center
            }
            if lhs.areaRatio != rhs.areaRatio {
                return lhs.areaRatio > rhs.areaRatio
            }
            return lhs.confidence > rhs.confidence
        }
    }

    // MARK: Speech

    nonisolated struct MessageContext {
        let label: String
        let koreanLabel: String
        let particle: String
        let position: HorizontalPosition
        let riskLevel: RiskLevel
        let objectGroup: ObjectGroup
        let eventType: GuidanceEventType
        let approaching: Bool
        let newlyDetected: Bool
        let distanceLevel: DistanceLevel
        let frontWord: String
    }

    nonisolated enum TemplateCondition {
        case lowLeft
        case lowRight
        case mediumVisible
        case frontObstacle
        case frontObstacleNamed
        case centerApproaching
        case criticalFront
        case sideApproaching
        case sidePerson
        case frontVehicle
        case frontHighRisk
        case highRisk
        case highNear
        case anyGuidance

        func matches(_ context: MessageContext) -> Bool {
            let isCenter = context.position == .center
            let isNear = context.distanceLevel == .close || context.distanceLevel == .veryClose

            switch self {
            case .lowLeft:
                return !context.approaching && context.position == .left && context.riskLevel == .low
            case .lowRight:
                return !context.approaching && context.position == .right && context.riskLevel == .low
            case .mediumVisible:
                return !context.approaching && context.riskLevel == .medium && context.distanceLevel != .veryClose
            case .frontObstacle:
                return isCenter && context.objectGroup == .obstacle && context.riskLevel >= .medium
            case .frontObstacleNamed:
                return !context.approaching && isCenter && context.objectGroup == .obstacle && context.riskLevel >= .high
            case .centerApproaching:
                return context.approaching && isCenter
            case .criticalFront:
                return context.riskLevel == .critical && isCenter && isNear
            case .sideApproaching:
                return context.approaching && !isCenter
            case .sidePerson:
                // Someone coming at the user from the side is said to be coming, not passing.
                return context.objectGroup == .person && !isCenter && !context.approaching
            case .frontVehicle:
                return !context.approaching && context.objectGroup == .vehicle && isCenter && context.riskLevel != .critical
            case .frontHighRisk:
                return !context.approaching && isCenter && context.riskLevel >= .high
            case .highRisk:
                return !context.approaching && context.riskLevel == .high
            case .highNear:
                return !context.approaching && context.riskLevel == .high && isNear
            case .anyGuidance:
                return !context.approaching && context.riskLevel <= .medium
            }
        }
    }

    nonisolated struct MessageTemplate {
        let text: String
        let baseWeight: Int
        let condition: TemplateCondition
        let tags: Set<String>
    }

    static let messageTemplates: [MessageTemplate] = [
        MessageTemplate(text: "왼쪽에 {korean_label}{particle} 있어요.", baseWeight: 18, condition: .lowLeft, tags: ["low", "side", "natural"]),
        MessageTemplate(text: "오른쪽에 {korean_label}{particle} 있어요.", baseWeight: 18, condition: .lowRight, tags: ["low", "side", "natural"]),
        MessageTemplate(text: "{position_ko}에 {korean_label}{particle} 보여요.", baseWeight: 13, condition: .mediumVisible, tags: ["medium", "new"]),
        MessageTemplate(text: "{position_ko}에 {korean_label}{particle} 보여요. 조심해서 지나가 주세요.", baseWeight: 12, condition: .mediumVisible, tags: ["medium", "action"]),
        MessageTemplate(text: "{front_word}에 {korean_label}{particle} 있어요. 천천히 이동해 주세요.", baseWeight: 26, condition: .frontObstacle, tags: ["obstacle", "front", "action", "medium"]),
        MessageTemplate(text: "{front_word}에 장애물이 있어요. 천천히 이동해 주세요.", baseWeight: 24, condition: .frontObstacle, tags: ["obstacle", "front", "action", "medium"]),
        MessageTemplate(text: "정면에 {korean_label}{particle} 있어요. 조심해 주세요.", baseWeight: 24, condition: .frontObstacleNamed, tags: ["obstacle", "front", "urgent"]),
        MessageTemplate(text: "정면 {korean_label}{particle} 가까워지고 있어요. 잠시 멈춰 주세요.", baseWeight: 34, condition: .centerApproaching, tags: ["approaching", "front", "urgent", "action"]),
        MessageTemplate(text: "정면의 {korean_label}{particle} 가까워지고 있어요. 주의해 주세요.", baseWeight: 22, condition: .centerApproaching, tags: ["approaching", "front", "urgent"]),
        MessageTemplate(text: "주의해 주세요. {korean_label}{particle} 바로 앞에 있어요.", baseWeight: 34, condition: .criticalFront, tags: ["critical", "front", "urgent", "action"]),
        MessageTemplate(text: "잠시 멈춰 주세요. 정면에 {korean_label}{particle} 가까워요.", baseWeight: 30, condition: .criticalFront, tags: ["critical", "front", "urgent", "action"]),
        MessageTemplate(text: "{position_from_ko} {korean_label}{particle} 다가오고 있어요.", baseWeight: 18, condition: .sideApproaching, tags: ["approaching", "side", "natural"]),
        MessageTemplate(text: "{position_ko}의 {korean_label}{particle} 가까워지고 있어요.", baseWeight: 18, condition: .sideApproaching, tags: ["approaching", "side"]),
        MessageTemplate(text: "{position_from_ko} {korean_label}{particle} 지나가고 있어요.", baseWeight: 20, condition: .sidePerson, tags: ["person", "side", "natural"]),
        MessageTemplate(text: "{position_ko}에 사람이 있어요. 살짝 주의해 주세요.", baseWeight: 11, condition: .sidePerson, tags: ["person", "side", "medium"]),
        MessageTemplate(text: "{position_ko}에 {korean_label}{particle} 보여요.", baseWeight: 9, condition: .sidePerson, tags: ["person", "side", "new"]),
        MessageTemplate(text: "{front_word}에 {korean_label}{particle} 보여요. 주의해 주세요.", baseWeight: 24, condition: .frontVehicle, tags: ["vehicle", "front", "new", "urgent"]),
        MessageTemplate(text: "정면에 {korean_label}{particle} 가까워요. 조심해 주세요.", baseWeight: 22, condition: .frontHighRisk, tags: ["front", "urgent", "near"]),
        MessageTemplate(text: "{position_ko}에 {korean_label}{particle} 있어요. 주의해 주세요.", baseWeight: 13, condition: .highRisk, tags: ["urgent"]),
        MessageTemplate(text: "{position_ko}에 {korean_label}{particle} 가까이 있어요.", baseWeight: 14, condition: .highNear, tags: ["urgent", "near", "natural"]),
        MessageTemplate(text: "{position_ko}에 {korean_label}{particle} 있어요.", baseWeight: 8, condition: .anyGuidance, tags: ["natural"]),
        MessageTemplate(text: "{position_ko}에 {korean_label}{particle} 보여요.", baseWeight: 7, condition: .anyGuidance, tags: ["new", "natural"]),
    ]

    static let fallbackTemplate = "{position_ko}에 {korean_label}{particle} 있어요."

    static func messageContext(for detection: SceneDetection, eventType: GuidanceEventType) -> MessageContext {
        let koreanLabel = detection.koreanLabel.isEmpty ? "장애물" : detection.koreanLabel
        return MessageContext(
            label: detection.label,
            koreanLabel: koreanLabel,
            particle: particle(for: koreanLabel),
            position: detection.position,
            riskLevel: detection.riskLevel,
            objectGroup: objectGroup(for: detection.label),
            eventType: eventType,
            approaching: detection.approaching || eventType == .approaching,
            newlyDetected: eventType == .newObject,
            distanceLevel: distanceLevel(of: detection),
            frontWord: highestRiskLabels.contains(detection.label) ? "앞쪽" : "앞"
        )
    }

    /// Templates that fit the situation, with their selection weights.
    static func weightedTemplates(for context: MessageContext) -> [(text: String, weight: Int)] {
        let weighted = messageTemplates
            .filter { $0.condition.matches(context) }
            .map { (text: $0.text, weight: templateWeight($0.baseWeight, context: context, tags: $0.tags)) }
        return weighted.isEmpty ? [(text: fallbackTemplate, weight: 1)] : weighted
    }

    /// Picks a weighted template so repeated guidance does not sound robotic.
    /// `random` returns a uniform value in `0...upperBound`.
    static func detectionMessage(
        for detection: SceneDetection,
        eventType: GuidanceEventType,
        calmerSpeech: Bool = false,
        random: (Double) -> Double
    ) -> String {
        let context = messageContext(for: detection, eventType: eventType)
        var templates = weightedTemplates(for: context)
        // "다가오고 있어요" made a pole sound like it was moving.
        if calmerSpeech && isFixed(detection.label) {
            let still = templates.filter { !$0.text.contains("다가오고") }
            templates = still.isEmpty ? templates : still
        }
        let template = chooseWeightedTemplate(templates, random: random)
        let message = format(template, with: context)
        guard let meters = detection.distanceMeters else { return message }
        return "\(message) \(distancePhrase(meters: meters))"
    }

    /// Spoken LiDAR distance: half meters up close, whole meters farther away.
    static func distancePhrase(meters: Double) -> String {
        if meters < 1.0 {
            return "1미터 안이에요."
        }
        let rounded = meters < 3.0 ? (meters * 2).rounded() / 2 : meters.rounded()
        let number = rounded == rounded.rounded() ? String(Int(rounded)) : String(format: "%.1f", rounded)
        return "약 \(number)미터 거리예요."
    }

    static func particle(for label: String) -> String {
        guard let last = label.unicodeScalars.last else { return "이" }

        let code = Int(last.value)
        if (0xAC00...0xD7A3).contains(code) {
            return (code - 0xAC00) % 28 != 0 ? "이" : "가"
        }
        return "이"
    }

    // MARK: Helpers

    private static func distanceThresholds(for label: String) -> DistanceThresholds {
        if groundObstacleDistanceLabels.contains(label) {
            return groundObstacleDistanceThresholds
        }

        switch objectGroup(for: label) {
        case .vehicle: return vehicleDistanceThresholds
        case .person: return personDistanceThresholds
        case .mobility: return mobilityDistanceThresholds
        case .traffic: return trafficDistanceThresholds
        case .obstacle: return defaultDistanceThresholds
        }
    }

    private static func baseRisk(for label: String) -> Int {
        if highestRiskLabels.contains(label) { return 70 }
        if highRiskLabels.contains(label) { return 58 }
        if mediumHighRiskLabels.contains(label) { return 48 }
        if mediumRiskLabels.contains(label) { return 36 }
        if lowerRiskLabels.contains(label) { return 22 }
        return 28
    }

    private static func positionBonus(for position: HorizontalPosition) -> Int {
        switch position {
        case .center: return 15
        case .right: return 6
        case .left: return 5
        }
    }

    private static func templateWeight(_ baseWeight: Int, context: MessageContext, tags: Set<String>) -> Int {
        var weight = baseWeight
        let isUrgentOrAction = tags.contains("urgent") || tags.contains("action")

        switch context.eventType {
        case .approaching:
            weight += tags.contains("approaching") ? 24 : -4
        case .riskIncreased, .closer, .enteredFrontZone:
            weight += isUrgentOrAction ? 18 : 2
        case .newObject:
            weight += tags.contains("new") ? 12 : 3
        }

        switch context.riskLevel {
        case .critical:
            weight += tags.contains("critical") ? 34 : isUrgentOrAction ? 18 : -8
        case .high:
            weight += isUrgentOrAction ? 16 : 0
        case .medium:
            weight += tags.contains("medium") || tags.contains("action") ? 12 : 2
        case .low:
            weight += tags.contains("low") || tags.contains("natural") ? 16 : -6
        }

        switch context.position {
        case .center:
            weight += tags.contains("front") || tags.contains("action") ? 16 : 2
        case .right:
            weight += tags.contains("side") ? 8 : 1
        case .left:
            weight += tags.contains("side") ? 7 : 1
        }

        switch context.objectGroup {
        case .vehicle:
            weight += tags.contains("vehicle") || tags.contains("urgent") ? 16 : 0
        case .mobility, .obstacle:
            weight += tags.contains("obstacle") || tags.contains("action") ? 13 : 3
        case .person:
            weight += tags.contains("person") || tags.contains("natural") ? 12 : 0
        case .traffic:
            break
        }

        switch context.distanceLevel {
        case .veryClose:
            weight += tags.contains("critical") || tags.contains("near") || tags.contains("action") ? 16 : -4
        case .close:
            weight += tags.contains("near") || isUrgentOrAction ? 10 : 0
        case .far:
            weight += tags.contains("low") || tags.contains("natural") ? 8 : -4
        case .near:
            break
        }

        return max(1, weight)
    }

    private static func chooseWeightedTemplate(
        _ templates: [(text: String, weight: Int)],
        random: (Double) -> Double
    ) -> String {
        let total = templates.reduce(0) { $0 + max(0, $1.weight) }
        guard total > 0 else { return templates[0].text }

        let cursor = random(Double(total))
        var running = 0.0
        for template in templates {
            running += Double(max(0, template.weight))
            if cursor <= running {
                return template.text
            }
        }
        return templates[templates.count - 1].text
    }

    private static func format(_ template: String, with context: MessageContext) -> String {
        template
            .replacingOccurrences(of: "{korean_label}", with: context.koreanLabel)
            .replacingOccurrences(of: "{particle}", with: context.particle)
            .replacingOccurrences(of: "{position_ko}", with: context.position.koreanName)
            .replacingOccurrences(of: "{position_from_ko}", with: context.position.koreanName + "에서")
            .replacingOccurrences(of: "{front_word}", with: context.frontWord)
    }

    private static func clamp01(_ value: Double) -> Double {
        max(0, min(1, value))
    }
}

/// Python's `sorted` is stable; Swift's sort is not guaranteed to be, so ties keep input order.
nonisolated func stableSorted<Element>(
    _ elements: [Element],
    by areInIncreasingOrder: (Element, Element) -> Bool
) -> [Element] {
    elements.enumerated()
        .sorted { lhs, rhs in
            if areInIncreasingOrder(lhs.element, rhs.element) { return true }
            if areInIncreasingOrder(rhs.element, lhs.element) { return false }
            return lhs.offset < rhs.offset
        }
        .map(\.element)
}

nonisolated enum GuidanceEventType: String {
    case newObject = "new_object"
    case closer
    case riskIncreased = "risk_increased"
    case enteredFrontZone = "entered_front_zone"
    case approaching
}

nonisolated struct GuidanceEvent {
    let type: GuidanceEventType
    let detection: SceneDetection
    let priority: Int
    var message = ""
    /// Its box mostly overlaps another box of the same class in the frame: likely one object the
    /// detector returned twice (whole body and upper body).
    var sharesBox = false
    /// It says that what the sentence chosen just before named is now coming at the user in the
    /// walking line; the speech queue lets it cut that sentence off (see `SpeechPriority`).
    var isApproachFollowUp = false
    /// It says that a mover coming in from the side is on its way into the walking line. It is
    /// spoken as critical: behind, or cut off by, a sentence about something standing, it would
    /// be heard only once the mover is in the user's way.
    var isCrossingApproach = false
    /// Without the raise for a crossing approach, it would still be a follow-up: the last
    /// sentence chosen named it and it is in the center third or spans the frame's middle.
    var isFollowUpWithoutCrossing = false
    /// The urgency the speech queue gives the sentence.
    var speechUrgency: RiskLevel {
        isCrossingApproach ? .critical : detection.riskLevel
    }
    /// It warns of a mover coming at the user in the walking line, not from the side: a
    /// crossing approach does not cut it off or hold it back (see `SpeechPriority`).
    var isInLineApproach: Bool {
        type == .approaching && !detection.crossing && !GuidanceRules.isFixed(detection.label)
            && (detection.position == .center || GuidanceRules.reachesPath(detection))
    }
    /// What choosing it recorded in the tracker, to undo if its sentence is never heard.
    var commit: GuidanceEventTracker.Commit? = nil
}

/// Event-based speech suppression for live guidance.
///
/// Objects are told apart by the approach tracker's track ids (`SceneDetection.trackID`);
/// without them, by class and a coarse horizontal column. Cooldowns per object keep one object
/// from being narrated over and over; cooldowns per class and side keep a crowd or a row of
/// parked cars from being narrated one by one. Port of the backend's `GuidanceEventTracker`.
nonisolated final class GuidanceEventTracker {
    nonisolated struct Cooldowns {
        var global: TimeInterval = 1.5
        var object: TimeInterval = 6.0
        var situation: TimeInterval = 8.0
        var signature: TimeInterval = 10.0
        var staleAfter: TimeInterval = 12.0
    }

    /// What the tracker knows about one object. The first group is what was last seen; the
    /// second is what the user was last told, which every change is compared with, so a change
    /// that happens during a cooldown is still announced once the cooldown is over instead of
    /// being lost with the frame it happened in.
    fileprivate nonisolated struct SituationState {
        var lastSeenAt: TimeInterval
        var seenCount = 0
        /// Start of the current approach, kept through a flickering flag; nil when not approaching.
        var approachSince: TimeInterval? = nil
        var lastApproachingAt: TimeInterval = 0
        /// The current approach was flagged from the side (`SceneDetection.crossing`) at least
        /// once: the object counts as in the walking line until the approach ends.
        var crossingApproach = false
        /// When it last came into the center third; nil while it is beside it.
        var frontSince: TimeInterval? = nil

        var lastSpokenAt: TimeInterval = 0
        var spokenRiskScore = 0
        var spokenRiskLevel = RiskLevel.low
        var spokenAreaRatio = 0.0
        /// When it was last announced while coming closer, and while in front of the user.
        var approachSpokenAt: TimeInterval = 0
        var frontSpokenAt: TimeInterval = 0
        /// LiDAR distance when this object was last announced.
        var spokenDistanceMeters: Double? = nil
        /// LiDAR distance when it was last announced as being in front of the user. Cleared
        /// once a reading half a meter farther shows another object took over this record.
        /// Only the close-obstacle check reads it, never `classifyEvent`.
        var announcedMeters: Double? = nil

        /// Back to what the user had been told at `previous`, leaving what was seen alone.
        mutating func restoreAnnouncement(from previous: SituationState, approachSpokenAt: TimeInterval, frontSpokenAt: TimeInterval) {
            lastSpokenAt = previous.lastSpokenAt
            spokenRiskScore = previous.spokenRiskScore
            spokenRiskLevel = previous.spokenRiskLevel
            spokenAreaRatio = previous.spokenAreaRatio
            self.approachSpokenAt = approachSpokenAt
            self.frontSpokenAt = frontSpokenAt
            spokenDistanceMeters = previous.spokenDistanceMeters
            announcedMeters = previous.announcedMeters
        }

        /// Never told: it is new again.
        mutating func clearAnnouncement() {
            lastSpokenAt = 0
            spokenRiskScore = 0
            spokenRiskLevel = .low
            spokenAreaRatio = 0
            approachSpokenAt = 0
            frontSpokenAt = 0
            spokenDistanceMeters = nil
            announcedMeters = nil
        }
    }

    /// What `chooseEvents` recorded when it chose an event, so `rollback(_:)` can undo it if
    /// the sentence is never heard.
    nonisolated struct Commit {
        fileprivate let objectKey: String
        /// The object as it was before the frame that chose the event.
        fileprivate let previousState: SituationState?
        fileprivate let situationKey: String
        fileprivate let previousSituationAt: TimeInterval?
        fileprivate let sideKey: String?
        fileprivate let previousSideAt: TimeInterval?
        fileprivate let signatureKey: String
        fileprivate let previousSignatureAt: TimeInterval?
        fileprivate let previousLastSpokenAt: TimeInterval
        fileprivate let spokenAt: TimeInterval
    }

    /// The backend bucketed box centers every 192 px on 1080 px wide frames.
    private static let referenceFrameWidth = 1080.0
    private static let objectBucketWidth = 192.0
    /// An approach lasts until the approaching flag has been off this long; one after that is news.
    private static let approachRearm: TimeInterval = 2.0
    /// Coming closer and stepping into the walking line are said once each time they happen, so
    /// they wait only for the global gap, not for the object's own cooldown.
    private static let escalations: Set<GuidanceEventType> = [.approaching, .enteredFrontZone]
    /// Two boxes of one class overlapping this much (of the smaller box) are likely one object.
    private static let sharedBoxOverlap = 0.7

    private let cooldowns: Cooldowns
    /// The iOS app's changes after a field test, where guidance changed every 2.3 s and half
    /// of it was about trees and poles beside the path: fixed objects beside the path are
    /// spoken only within reach, calm guidance waits `calmGap` after the last sentence, and
    /// fixed objects are never said to be coming closer. Off, the tracker matches the backend.
    private let calmerSpeech: Bool
    private static let calmGap: TimeInterval = 4.0
    private let random: (Double) -> Double
    private var states: [String: SituationState] = [:]
    /// Last sentence per event, class and side; also per class and side beside the path ("side:…").
    private var lastSituationAt: [String: TimeInterval] = [:]
    private var lastSignatureAt: [String: TimeInterval] = [:]
    private var lastSpokenAt: TimeInterval = 0
    /// Times of sentences withdrawn after a newer sentence had already recorded over them, by
    /// record ("object:…", "situation:…", "signature:…" or "global"). When the newer one is
    /// withdrawn too, its rollback must not bring their times back.
    private var withdrawnTimes: [String: [TimeInterval]] = [:]

    init(
        cooldowns: Cooldowns = Cooldowns(),
        calmerSpeech: Bool = false,
        random: @escaping (Double) -> Double = { Double.random(in: 0...$0) }
    ) {
        self.cooldowns = cooldowns
        self.calmerSpeech = calmerSpeech
        self.random = random
    }

    func reset() {
        states.removeAll()
        lastSituationAt.removeAll()
        lastSignatureAt.removeAll()
        lastSpokenAt = 0
        withdrawnTimes.removeAll()
    }

    /// Returns up to `limit` events worth announcing now, each with its sentence.
    func chooseEvents(_ detections: [SceneDetection], now: TimeInterval, limit: Int = 2) -> [GuidanceEvent] {
        states = states.filter { now - $0.value.lastSeenAt <= cooldowns.staleAfter }

        let shared = Self.indexesSharingBox(detections)
        var candidates: [(event: GuidanceEvent, previous: SituationState?)] = []
        for (index, detection) in detections.enumerated() {
            guard passesSpeechConfidence(detection) else {
                rememberSeen(detection, now: now, speechEligible: false)
                continue
            }

            guard isTemporallyConfirmed(detection) else {
                rememberSeen(detection, now: now)
                continue
            }

            // Remembered while quiet, so it is spoken on its first frame within reach.
            if calmerSpeech && Self.isOutOfTheWay(detection) {
                rememberSeen(detection, now: now)
                continue
            }

            let previous = states[objectKey(detection)]
            rememberSeen(detection, now: now)
            var detection = detection
            if states[objectKey(detection)]?.crossingApproach == true {
                detection.crossing = true
            }
            if var event = classifyEvent(detection, previous: previous) {
                event.sharesBox = shared.contains(index)
                candidates.append((event, previous))
            }
        }

        let ordered = stableSorted(candidates) { lhs, rhs in
            if lhs.event.priority != rhs.event.priority {
                return lhs.event.priority > rhs.event.priority
            }
            // At the same priority, what is in the walking line goes first: a car parked beside
            // the path scores as high as a scooter coming down it.
            let lhsInLine = Self.inWalkingLine(lhs.event.detection)
            let rhsInLine = Self.inWalkingLine(rhs.event.detection)
            if lhsInLine != rhsInLine {
                return lhsInLine
            }
            if lhs.event.detection.riskScore != rhs.event.detection.riskScore {
                return lhs.event.detection.riskScore > rhs.event.detection.riskScore
            }
            return lhs.event.detection.confidence > rhs.event.detection.confidence
        }

        var selected: [GuidanceEvent] = []
        for candidate in ordered {
            var event = candidate.event
            event.message = GuidanceRules.detectionMessage(
                for: event.detection, eventType: event.type, calmerSpeech: calmerSpeech, random: random
            )
            guard !event.message.isEmpty, canSpeak(event, now: now) else { continue }

            if event.type == .approaching, Self.inWalkingLine(event.detection),
               let state = states[objectKey(event.detection)], state.lastSpokenAt > 0, state.lastSpokenAt == lastSpokenAt {
                event.isApproachFollowUp = true
            }
            if event.type == .approaching, event.detection.crossing, !GuidanceRules.isFixed(event.detection.label) {
                event.isFollowUpWithoutCrossing = event.isApproachFollowUp
                    && (event.detection.position == .center || GuidanceRules.reachesPath(event.detection))
                event.isCrossingApproach = true
                // Its first approach, or a new one at a higher risk level, also cuts in on a
                // sentence of the same urgency: waiting for it to end, it would be dropped.
                if let state = states[objectKey(event.detection)],
                   state.approachSpokenAt <= 0 || Self.isCrossingEscalation(event.detection, state) {
                    event.isApproachFollowUp = true
                }
            }
            event.commit = markSpoken(event, previous: candidate.previous, now: now)
            selected.append(event)
            if selected.count >= limit {
                break
            }
        }

        return selected
    }

    /// The sentence for an event chosen earlier was never heard (the speech queue dropped it
    /// or something cut it off). Undoes what choosing it recorded, so a later frame announces
    /// the object again if that still holds. Anything a later sentence recorded is left alone.
    func rollback(_ commit: Commit) {
        let objectRecord = "object:" + commit.objectKey
        if var state = states[commit.objectKey] {
            if state.lastSpokenAt == commit.spokenAt {
                if let previous = commit.previousState, !isWithdrawn(previous.lastSpokenAt, from: objectRecord) {
                    // Back to what the user had been told before, so the next frame sees the same
                    // change again. An approach or front entry recorded by a sentence that was
                    // itself withdrawn later does not come back.
                    state.restoreAnnouncement(
                        from: previous,
                        approachSpokenAt: isWithdrawn(previous.approachSpokenAt, from: objectRecord) ? 0 : previous.approachSpokenAt,
                        frontSpokenAt: isWithdrawn(previous.frontSpokenAt, from: objectRecord) ? 0 : previous.frontSpokenAt
                    )
                } else {
                    // Its first announcement, or the one before it was never heard either: it is
                    // new again.
                    state.clearAnnouncement()
                }
            } else {
                // A newer sentence recorded over this one; only what this one alone said is undone.
                markWithdrawn(commit.spokenAt, from: objectRecord)
                if state.approachSpokenAt == commit.spokenAt {
                    let earlier = commit.previousState?.approachSpokenAt ?? 0
                    state.approachSpokenAt = isWithdrawn(earlier, from: objectRecord) ? 0 : earlier
                }
                if state.frontSpokenAt == commit.spokenAt {
                    let earlier = commit.previousState?.frontSpokenAt ?? 0
                    state.frontSpokenAt = isWithdrawn(earlier, from: objectRecord) ? 0 : earlier
                }
            }
            states[commit.objectKey] = state
        } else {
            markWithdrawn(commit.spokenAt, from: objectRecord)
        }

        restoreSituation(commit.situationKey, to: commit.previousSituationAt, spokenAt: commit.spokenAt)
        if let sideKey = commit.sideKey {
            restoreSituation(sideKey, to: commit.previousSideAt, spokenAt: commit.spokenAt)
        }

        let signatureRecord = "signature:" + commit.signatureKey
        if lastSignatureAt[commit.signatureKey] == commit.spokenAt {
            lastSignatureAt[commit.signatureKey] = isWithdrawn(commit.previousSignatureAt, from: signatureRecord)
                ? nil : commit.previousSignatureAt
        } else {
            markWithdrawn(commit.spokenAt, from: signatureRecord)
        }

        if lastSpokenAt == commit.spokenAt {
            lastSpokenAt = isWithdrawn(commit.previousLastSpokenAt, from: "global") ? 0 : commit.previousLastSpokenAt
        } else {
            markWithdrawn(commit.spokenAt, from: "global")
        }
    }

    private func restoreSituation(_ key: String, to previous: TimeInterval?, spokenAt: TimeInterval) {
        let record = "situation:" + key
        if lastSituationAt[key] == spokenAt {
            lastSituationAt[key] = isWithdrawn(previous, from: record) ? nil : previous
        } else {
            markWithdrawn(spokenAt, from: record)
        }
    }

    private func isWithdrawn(_ time: TimeInterval?, from record: String) -> Bool {
        guard let time, time > 0 else { return false }
        return withdrawnTimes[record]?.contains(time) ?? false
    }

    private func markWithdrawn(_ time: TimeInterval, from record: String) {
        withdrawnTimes[record] = Array(((withdrawnTimes[record] ?? []) + [time]).suffix(8))
    }

    /// Whether this object was announced as being in front, and the announcement not
    /// withdrawn, when it was at most half a meter farther than `meters` (by LiDAR): what the
    /// user heard still describes it.
    func announced(_ detection: SceneDetection, near meters: Double) -> Bool {
        guard let state = states[objectKey(detection)], state.lastSpokenAt > 0,
              let spoken = state.announcedMeters else { return false }
        return spoken - meters < 0.5
    }

    /// Compares the object with what the user was last told about it, not with the last frame.
    private func classifyEvent(_ detection: SceneDetection, previous: SituationState?) -> GuidanceEvent? {
        guard GuidanceRules.guidanceLabels.contains(detection.label),
              let state = states[objectKey(detection)] else { return nil }

        let riskScore = detection.riskScore
        let isCenterFront = Self.isCenterFront(detection)

        guard let previous, previous.lastSpokenAt > 0 else {
            // Never announced. Coming closer is said first: a plain "new object" sentence would
            // hide the approach behind its own cooldown.
            if state.approachSince != nil {
                return GuidanceEvent(type: .approaching, detection: detection, priority: 95)
            }
            if riskScore >= 35 || isCenterFront {
                return GuidanceEvent(type: .newObject, detection: detection, priority: 45)
            }
            return nil
        }

        // Still said on a frame where the flag flickered off: the approach lasts until the flag
        // has been off for `approachRearm`.
        if let since = state.approachSince, state.approachSpokenAt < since {
            return GuidanceEvent(type: .approaching, detection: detection, priority: 95)
        }

        // Beside the path, growth since the last sentence is no news: walking past a parked car
        // makes its box grow without its being in the user's way, and a second sentence about it
        // would hold back the warning about a car that is driving at the user.
        guard Self.inWalkingLine(detection) else { return nil }

        if isCenterFront, let since = state.frontSince, state.frontSpokenAt < since {
            return GuidanceEvent(type: .enteredFrontZone, detection: detection, priority: 85)
        }

        let scoreDelta = riskScore - state.spokenRiskScore
        let levelDelta = detection.riskLevel.rank - state.spokenRiskLevel.rank
        let areaDelta = detection.areaRatio - state.spokenAreaRatio

        if scoreDelta >= 18 || (levelDelta >= 1 && scoreDelta >= 8) {
            return GuidanceEvent(type: .riskIncreased, detection: detection, priority: 80 + max(levelDelta, 0) * 5)
        }

        // With LiDAR, announce again once an object is a meter closer than last time and near.
        if let meters = detection.distanceMeters, let spoken = state.spokenDistanceMeters,
           spoken - meters >= 1.0, meters < 3.0, riskScore >= 35 {
            return GuidanceEvent(type: .closer, detection: detection, priority: 72)
        }

        if areaDelta >= 0.035 && riskScore >= 45 {
            return GuidanceEvent(type: .closer, detection: detection, priority: 72)
        }

        return nil
    }

    private func rememberSeen(_ detection: SceneDetection, now: TimeInterval, speechEligible: Bool = true) {
        let key = objectKey(detection)
        let previous = states[key]
        var state = previous ?? SituationState(lastSeenAt: now)

        // The announcement no longer describes what is in front of the user once the object has
        // been out of sight for over a second (it may have left), or once a reading half a
        // meter farther shows another object behind it now holds this key.
        state.announcedMeters = previous.flatMap { previous -> Double? in
            guard now - previous.lastSeenAt <= 1.0, let announced = previous.announcedMeters else { return nil }
            return detection.distanceMeters.map { $0 - announced > 0.5 } == true ? nil : announced
        }

        state.lastSeenAt = now
        if speechEligible {
            state.seenCount += 1
        }

        // One approach lasts through a flickering flag. It ends once the flag has been off for
        // `approachRearm`; an approach after that is announced again.
        if detection.approaching {
            if state.approachSince == nil || now - state.lastApproachingAt >= Self.approachRearm {
                state.approachSince = now
                state.crossingApproach = false
            }
            state.lastApproachingAt = now
            if detection.crossing {
                state.crossingApproach = true
            }
        } else if state.approachSince != nil && now - state.lastApproachingAt >= Self.approachRearm {
            state.approachSince = nil
            state.crossingApproach = false
        }

        if !Self.isCenterFront(detection) {
            state.frontSince = nil
        } else if state.frontSince == nil {
            state.frontSince = now
        }

        states[key] = state
    }

    private func canSpeak(_ event: GuidanceEvent, now: TimeInterval) -> Bool {
        let state = states[objectKey(event.detection)]

        if now - lastSpokenAt < cooldowns.global && !outranksOwnSentence(event, state: state) {
            return false
        }
        if calmerSpeech && !Self.isUrgent(event) && now - lastSpokenAt < Self.calmGap {
            return false
        }

        if !Self.escalations.contains(event.type), let state, now - state.lastSpokenAt < cooldowns.object {
            return false
        }

        // Something that can move, coming at the user in the walking line, is said even right
        // after another one like it. Only its first approach: later ones, and approaches beside
        // the path (walking past parked cars makes them "approach"), wait like everything else.
        if event.type == .approaching, !GuidanceRules.isFixed(event.detection.label),
           Self.inWalkingLine(event.detection), let state, state.approachSpokenAt <= 0 || Self.isCrossingEscalation(event.detection, state),
           !event.sharesBox {
            return true
        }

        // A newcomer beside the path waits while a sentence about another of its kind on the
        // same side is recent, so a row of parked cars is not narrated car by car.
        if event.type == .newObject, let sideKey = Self.sideKey(event.detection),
           now - (lastSituationAt[sideKey] ?? 0) < cooldowns.situation {
            return false
        }

        if now - (lastSituationAt[situationKey(event)] ?? 0) < cooldowns.situation {
            return false
        }

        if now - (lastSignatureAt[speechSignature(event)] ?? 0) < cooldowns.signature {
            return false
        }

        return true
    }

    /// The sentence just chosen was about this object, and this one says it is now coming at
    /// the user, or into the walking line, more urgently: it is said at once (the speech queue
    /// lets the more urgent sentence cut in) instead of after the global gap. A person walking
    /// toward the user is first seen as "정면에 사람이 보여요" and flagged approaching a frame or
    /// two later; 1.5 s more would cost about 4 m.
    private func outranksOwnSentence(_ event: GuidanceEvent, state: SituationState?) -> Bool {
        guard Self.escalations.contains(event.type), let state, state.lastSpokenAt > 0,
              state.lastSpokenAt == lastSpokenAt, Self.inWalkingLine(event.detection) else { return false }
        return event.detection.riskLevel.rank > state.spokenRiskLevel.rank
    }

    private func markSpoken(_ event: GuidanceEvent, previous: SituationState?, now: TimeInterval) -> Commit {
        let key = objectKey(event.detection)
        let situation = situationKey(event)
        let side = Self.sideKey(event.detection)
        let signature = speechSignature(event)
        let commit = Commit(
            objectKey: key,
            previousState: previous,
            situationKey: situation,
            previousSituationAt: lastSituationAt[situation],
            sideKey: side,
            previousSideAt: side.flatMap { lastSituationAt[$0] },
            signatureKey: signature,
            previousSignatureAt: lastSignatureAt[signature],
            previousLastSpokenAt: lastSpokenAt,
            spokenAt: now
        )

        if var state = states[key] {
            let detection = event.detection
            state.lastSpokenAt = now
            state.spokenRiskScore = detection.riskScore
            state.spokenRiskLevel = detection.riskLevel
            state.spokenAreaRatio = detection.areaRatio
            if event.type == .approaching || detection.approaching {
                state.approachSpokenAt = now
            }
            if Self.isCenterFront(detection) {
                state.frontSpokenAt = now
            }
            state.spokenDistanceMeters = detection.distanceMeters
            // A sentence about an object at the side ("왼쪽에 …") does not tell the user it is in
            // front of them.
            state.announcedMeters = detection.position == .center ? detection.distanceMeters : nil
            states[key] = state
        }
        lastSituationAt[situation] = now
        if let side {
            lastSituationAt[side] = now
        }
        lastSignatureAt[signature] = now
        lastSpokenAt = now
        return commit
    }

    /// A new approach of a mover coming in from the side, at a higher risk level than the
    /// approach sentence chosen last about it, which may still wait in the speech queue: it is
    /// said like a first approach.
    private static func isCrossingEscalation(_ detection: SceneDetection, _ state: SituationState) -> Bool {
        detection.crossing && !GuidanceRules.isFixed(detection.label) && state.approachSince != nil
            && state.approachSpokenAt > 0 && state.approachSpokenAt == state.lastSpokenAt
            && detection.riskLevel.rank > state.spokenRiskLevel.rank
    }

    private static func isCenterFront(_ detection: SceneDetection) -> Bool {
        detection.frontDangerZone || detection.position == .center
    }

    /// In the center third, a box that spans the frame's middle, or on its way in from the side.
    private static func inWalkingLine(_ detection: SceneDetection) -> Bool {
        detection.position == .center || GuidanceRules.reachesPath(detection) || detection.crossing
    }

    /// Class and side of an object beside the path; nil for one in the walking line.
    private static func sideKey(_ detection: SceneDetection) -> String? {
        inWalkingLine(detection) ? nil : "side:\(detection.label):\(detection.position.rawValue)"
    }

    /// Indexes of boxes that mostly overlap another box of the same class in the frame.
    private static func indexesSharingBox(_ detections: [SceneDetection]) -> Set<Int> {
        var shared = Set<Int>()
        for first in detections.indices {
            for second in detections.indices where second > first && detections[second].label == detections[first].label {
                let a = detections[first].bbox
                let b = detections[second].bbox
                let smaller = min(a.area, b.area)
                if smaller > 0 && a.intersectionArea(with: b) >= sharedBoxOverlap * smaller {
                    shared.insert(first)
                    shared.insert(second)
                }
            }
        }
        return shared
    }

    /// A fixed object beside the path and out of reach: 1.5 m with LiDAR, the box's
    /// "very close" level without. One that reaches into the path is never out of the way.
    private static func isOutOfTheWay(_ detection: SceneDetection) -> Bool {
        let outOfReach = detection.distanceMeters.map { $0 >= 1.5 } ?? (GuidanceRules.distanceLevel(of: detection) != .veryClose)
        return GuidanceRules.isFixed(detection.label) && detection.position != .center
            && !GuidanceRules.reachesPath(detection) && outOfReach
    }

    /// In the path, coming closer or within 2.5 m: spoken without the calm gap.
    private static func isUrgent(_ event: GuidanceEvent) -> Bool {
        let detection = event.detection
        let distance = GuidanceRules.distanceLevel(of: detection)
        return detection.position == .center || event.type == .approaching || detection.approaching
            || distance == .close || distance == .veryClose
    }

    private func passesSpeechConfidence(_ detection: SceneDetection) -> Bool {
        let confidence = max(0, min(1, detection.confidence))

        if GuidanceRules.lowConfidenceSpeechLabels.contains(detection.label) {
            return confidence >= 0.22
        }
        if GuidanceRules.noisySpeechLabels.contains(detection.label) {
            return confidence >= 0.55
        }
        return confidence >= 0.35
    }

    /// Requires a few sightings of the same object before speaking, except for urgent ones.
    private func isTemporallyConfirmed(_ detection: SceneDetection) -> Bool {
        let confidence = max(0, min(1, detection.confidence))

        if GuidanceRules.immediateSpeechLabels.contains(detection.label) && confidence >= 0.35 {
            return true
        }
        if detection.approaching {
            return true
        }

        let seenCount = (states[objectKey(detection)]?.seenCount ?? 0) + 1
        let requiredCount = GuidanceRules.noisySpeechLabels.contains(detection.label) ? 3 : 2
        return seenCount >= requiredCount
    }

    /// One object across frames: its track, or, for callers without track ids, its class and a
    /// coarse 192 px column (on 1080 px wide frames).
    private func objectKey(_ detection: SceneDetection) -> String {
        if let trackID = detection.trackID {
            return "\(detection.label)#\(trackID)"
        }
        let scale = detection.frameWidth > 0 ? Self.referenceFrameWidth / detection.frameWidth : 1
        let bucket = Int((detection.bbox.centerX * scale / Self.objectBucketWidth).rounded(.down))
        return "\(detection.label):\(bucket)"
    }

    private func situationKey(_ event: GuidanceEvent) -> String {
        "\(event.type.rawValue):\(event.detection.label):\(event.detection.position.rawValue)"
    }

    private func speechSignature(_ event: GuidanceEvent) -> String {
        let detection = event.detection
        let distance = GuidanceRules.distanceLevel(of: detection)
        return "\(event.type.rawValue):\(detection.label):\(detection.position.rawValue):\(detection.riskLevel.rawValue):\(distance.rawValue)"
    }
}
