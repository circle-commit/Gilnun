import CoreGraphics
import Foundation

/// Visual staircase hazard detected by the 34-class `YOLO26m v4` detector (`stairs`), providing
/// elevation safety warnings on EVERY iPhone (including non-LiDAR models).
nonisolated struct VisualStairsHazard: Equatable, Sendable {
    let position: HorizontalPosition
    let distanceMeters: Double?
    let isImmediateStop: Bool
    let bbox: BoundingBox
}

/// Output from `NavigationLandmarkTracker` for one live frame (`crosswalk`, `door`, `stairs`).
nonisolated struct NavigationLandmarkUpdate: Equatable, Sendable {
    let visualStairs: VisualStairsHazard?
    let sceneDetections: [SceneDetection]
    let primaryDetection: SceneDetection?
    let spokenMessage: String?
    let spokenUrgency: RiskLevel
    let stereoPan: Float
    let commit: NavigationLandmarkTracker.Commit?
}

/// Stateful tracker for the 3 destination & crossing landmarks introduced in `YOLO26m v4`
/// (`crosswalk`, `door`, `stairs`).
///
/// Keeping landmarks in a dedicated tracker (separate from `GuidanceRules.obstacleLabels`) prevents
/// telling a blind pedestrian to "dodge left/right around a crosswalk or entrance door", while still
/// escalating `stairs` to `.caution` / `.stop` in `GuidanceDecisionResolver`.
nonisolated final class NavigationLandmarkTracker {
    static let landmarkLabels: Set<String> = ["crosswalk", "door", "stairs"]

    nonisolated struct Commit: Equatable, Sendable {
        fileprivate let generation: Int
        fileprivate let key: String
        fileprivate let previousSpokenAt: TimeInterval?
        fileprivate let previousSpokenMeters: Double?
    }

    var minimumAreaRatio: Double = 0.012
    var framesToConfirm: Int = 2
    var landmarkCooldown: TimeInterval = 10.0
    var stairsStopDistanceMeters: Double = 1.30

    private var consecutiveByLabel: [String: Int] = [:]
    private var lastSeenAtByLabel: [String: TimeInterval] = [:]
    private var lastSpokenAtByKey: [String: TimeInterval] = [:]
    private var lastSpokenMetersByKey: [String: Double] = [:]
    private var generation: Int = 0

    init() {}

    func reset() {
        generation &+= 1
        consecutiveByLabel.removeAll()
        lastSeenAtByLabel.removeAll()
        lastSpokenAtByKey.removeAll()
        lastSpokenMetersByKey.removeAll()
    }

    func rollback(_ commit: Commit) {
        guard commit.generation == generation else { return }
        if let prevTime = commit.previousSpokenAt {
            lastSpokenAtByKey[commit.key] = prevTime
        } else {
            lastSpokenAtByKey.removeValue(forKey: commit.key)
        }
        if let prevMeters = commit.previousSpokenMeters {
            lastSpokenMetersByKey[commit.key] = prevMeters
        } else {
            lastSpokenMetersByKey.removeValue(forKey: commit.key)
        }
    }

    func update(
        rawDetections: [RawDetection],
        frameSize: CGSize,
        depth: DepthMap?,
        monocularField: MonocularDepthField?,
        monocularScale: Double,
        hasLiDARDropOff: Bool,
        hasActiveSignal: Bool,
        briefingStyle: VoiceBriefingStyle,
        canSpeak: Bool,
        allowCalmLandmarks: Bool = true,
        now: TimeInterval
    ) -> NavigationLandmarkUpdate {
        let fw = max(1.0, Double(frameSize.width))
        let fh = max(1.0, Double(frameSize.height))
        let frameArea = fw * fh

        // Expire stale consecutive counters after 1.2s of absence.
        for (lbl, seenAt) in lastSeenAtByLabel where now - seenAt > 1.2 {
            consecutiveByLabel[lbl] = 0
        }

        // Pick highest-confidence box per landmark class (`stairs` > `crosswalk` > `door` priority).
        var bestByLabel: [String: (raw: RawDetection, areaRatio: Double, verticalRatio: Double, position: HorizontalPosition, meters: Double?)] = [:]
        for raw in rawDetections where Self.landmarkLabels.contains(raw.label) {
            let areaRatio = min(1.0, raw.bbox.area / frameArea)
            guard areaRatio >= minimumAreaRatio else { continue }
            if let existing = bestByLabel[raw.label], existing.raw.confidence >= raw.confidence {
                continue
            }
            let pos = HorizontalPosition(centerX: raw.bbox.centerX, frameWidth: fw)
            let vRatio = max(0.0, min(1.0, raw.bbox.y2 / fh))
            let meters = depth?.distance(to: raw.bbox, uprightFrameSize: frameSize)
                ?? monocularField?.estimatedDistance(for: raw.bbox, frameSize: frameSize, scaleFactor: monocularScale)
            bestByLabel[raw.label] = (raw, areaRatio, vRatio, pos, meters)
        }

        for lbl in Self.landmarkLabels {
            if bestByLabel[lbl] != nil {
                consecutiveByLabel[lbl, default: 0] += 1
                lastSeenAtByLabel[lbl] = now
            } else if let seenAt = lastSeenAtByLabel[lbl], now - seenAt > 0.5 {
                consecutiveByLabel[lbl] = 0
            }
        }

        // 1. Visual `stairs` safety evaluation (active when confirmed >= 2 frames and LiDAR hasn't already flagged `GroundDropOff`).
        var visualStairs: VisualStairsHazard?
        if !hasLiDARDropOff,
           let st = bestByLabel["stairs"],
           (consecutiveByLabel["stairs"] ?? 0) >= framesToConfirm {
            let reachesCenter = (st.position == .center) || (st.raw.bbox.x1 <= fw * 0.5 && fw * 0.5 <= st.raw.bbox.x2)
            let closeByMeters = st.meters.map { $0 < stairsStopDistanceMeters } ?? false
            let closeByGeometry = reachesCenter && st.areaRatio >= 0.18 && st.verticalRatio >= 0.88
            visualStairs = VisualStairsHazard(
                position: st.position,
                distanceMeters: st.meters,
                isImmediateStop: reachesCenter && (closeByMeters || closeByGeometry),
                bbox: st.raw.bbox
            )
        }

        // 2. Choose at most one confirmed landmark announcement in priority order: `stairs` -> `crosswalk` -> `door`.
        let orderedCandidates = ["stairs", "crosswalk", "door"]
        var sceneDetections: [SceneDetection] = []
        var spokenMessage: String?
        var spokenUrgency: RiskLevel = .low
        var stereoPan: Float = 0
        var commit: Commit?
        var primaryDetection: SceneDetection?

        for lbl in orderedCandidates {
            guard let info = bestByLabel[lbl],
                  (consecutiveByLabel[lbl] ?? 0) >= framesToConfirm else {
                continue
            }
            let boxRisk: Int = {
                switch lbl {
                case "stairs":    return (visualStairs?.isImmediateStop == true) ? 90 : 72
                case "crosswalk": return 52
                default:          return 45
                }
            }()
            let koreanName: String = {
                switch lbl {
                case "stairs":    return "계단"
                case "crosswalk": return "횡단보도"
                default:          return "출입문"
                }
            }()
            var det = SceneDetection(
                label: lbl,
                koreanLabel: koreanName,
                confidence: info.raw.confidence,
                bbox: info.raw.bbox,
                frameWidth: fw,
                position: info.position,
                areaRatio: info.areaRatio,
                verticalRatio: info.verticalRatio,
                distanceMeters: info.meters
            )
            det.riskScore = boxRisk
            det.riskLevel = RiskLevel(score: boxRisk)
            sceneDetections.append(det)

            if lbl == "stairs" && hasLiDARDropOff {
                // Hardware LiDAR `GroundDropOffTracker` already handles metric stair warnings.
                continue
            }
            if primaryDetection == nil {
                primaryDetection = det
            }
            if lbl == "crosswalk" && hasActiveSignal {
                // `PedestrianSignalTracker` is already announcing the crosswalk light state.
                continue
            }

            let eligibleToSpeak = canSpeak && (lbl == "stairs" || allowCalmLandmarks)
            guard eligibleToSpeak, spokenMessage == nil else { continue }
            let key = "\(lbl):\(info.position.rawValue)"
            let prevTime = lastSpokenAtByKey[key]
            let prevMeters = lastSpokenMetersByKey[key]
            let gotMuchCloser: Bool = {
                guard lbl == "stairs", let pm = prevMeters, let cm = info.meters else { return false }
                return pm - cm >= 0.8 && cm < 2.2
            }()
            let cooldownReady = prevTime == nil || (now - (prevTime ?? -.infinity) >= landmarkCooldown) || gotMuchCloser
            guard cooldownReady else { continue }

            lastSpokenAtByKey[key] = now
            if let m = info.meters {
                lastSpokenMetersByKey[key] = m
            }
            commit = Commit(
                generation: generation,
                key: key,
                previousSpokenAt: prevTime,
                previousSpokenMeters: prevMeters
            )
            stereoPan = SpatialAudio.pan(for: info.raw.bbox, frameWidth: fw)
            let formatted = Self.formatSpeech(
                label: lbl,
                position: info.position,
                meters: info.meters,
                isImmediateStop: visualStairs?.isImmediateStop ?? false,
                style: briefingStyle
            )
            spokenMessage = formatted.text
            spokenUrgency = formatted.urgency
        }

        return NavigationLandmarkUpdate(
            visualStairs: visualStairs,
            sceneDetections: sceneDetections,
            primaryDetection: primaryDetection,
            spokenMessage: spokenMessage,
            spokenUrgency: spokenUrgency,
            stereoPan: stereoPan,
            commit: commit
        )
    }

    static func formatSpeech(
        label: String,
        position: HorizontalPosition,
        meters: Double?,
        isImmediateStop: Bool,
        style: VoiceBriefingStyle
    ) -> (text: String, urgency: RiskLevel) {
        let distCompact = meters.flatMap(ConciseBriefingFormatter.compactMeters)
        switch label {
        case "stairs":
            if isImmediateStop {
                let text = (style == .concise)
                    ? "정지, 바로 앞 계단."
                    : "멈춰 주세요. 바로 앞에 계단이 있어요."
                return (text, .critical)
            }
            if style == .concise {
                let d = distCompact.map { " \($0)" } ?? ""
                return ("\(position.koreanName) 계단\(d), 주의.", .high)
            }
            if let d = distCompact {
                return ("\(position.koreanName) 약 \(d) 앞에 계단이 있어요. 발밑을 주의해 주세요.", .high)
            }
            return ("\(position.koreanName)에 계단이 있어요. 발밑 단차를 주의해 주세요.", .high)

        case "crosswalk":
            if style == .concise {
                return ("\(position.koreanName) 횡단보도, 차 소리 확인.", .medium)
            }
            switch position {
            case .center:
                return ("전방에 횡단보도가 있어요. 신호와 좌우 차 소리를 확인해 주세요.", .medium)
            case .left:
                return ("왼쪽 앞에 횡단보도가 있어요. 방향을 맞춰 차 소리를 확인해 주세요.", .medium)
            case .right:
                return ("오른쪽 앞에 횡단보도가 있어요. 방향을 맞춰 차 소리를 확인해 주세요.", .medium)
            }

        default: // "door"
            if style == .concise {
                let d = distCompact.map { " \($0)" } ?? ""
                return ("\(position.koreanName) 출입문\(d).", .low)
            }
            if let d = distCompact {
                return ("\(position.koreanName) 약 \(d) 앞에 출입문이 있어요.", .low)
            }
            return ("\(position.koreanName)에 출입문이 보여요.", .low)
        }
    }
}

/// Automatic low-beam rear LED torch controller (`0.35` level) for nighttime Live Walking mode.
///
/// - **Pocket-safe**: shuts off in `0s` whenever `isFrameOccluded` or `.lensCovered` is detected.
/// - **Anti-oscillation deadband**: activates below `meanLuma < 24` sustained for `2.0s`, and stays on
///   until ambient scene brightness reaches `meanLuma >= 72` sustained for `3.5s` so the low-beam torch's
///   own ground reflection (`meanLuma ~ 30..45`) never causes ON/OFF blinking.
/// - **Thermally governed**: shuts off immediately when `PerformanceGovernor` disables `allowAutoTorch`.
nonisolated final class LiveNightTorchController {
    static let enabledDefaultsKey = "GilnunAutoNightTorchEnabled"
    static let lowBeamTorchLevel: Float = 0.35

    private static let prefLock = NSLock()
    private nonisolated(unsafe) static var cachedEnabled: Bool?

    static func isAutoNightTorchEnabled(defaults: UserDefaults = .standard) -> Bool {
        if defaults === UserDefaults.standard {
            return prefLock.withLock {
                if let cachedEnabled {
                    return cachedEnabled
                }
                let val = (defaults.object(forKey: enabledDefaultsKey) as? Bool) ?? true
                cachedEnabled = val
                return val
            }
        }
        return (defaults.object(forKey: enabledDefaultsKey) as? Bool) ?? true
    }

    static func setAutoNightTorchEnabled(_ enabled: Bool, defaults: UserDefaults = .standard) {
        defaults.set(enabled, forKey: enabledDefaultsKey)
        if defaults === UserDefaults.standard {
            prefLock.withLock {
                cachedEnabled = enabled
            }
        }
    }

    var darkActivationThresholdLuma: Double = 24.0
    var brightDeactivationThresholdLuma: Double = 72.0
    var darkSustainSeconds: TimeInterval = 2.0
    var brightSustainSeconds: TimeInterval = 3.5
    var spokenNoticeCooldown: TimeInterval = 60.0

    private(set) var isTorchActive: Bool = false
    private var darkSince: TimeInterval?
    private var brightSince: TimeInterval?
    private var lastNoticeAt: TimeInterval = -.infinity

    init() {}

    func reset() {
        isTorchActive = false
        darkSince = nil
        brightSince = nil
    }

    nonisolated struct Decision: Equatable, Sendable {
        /// Desired hardware torch level (`nil` = `.off`, `0.35` = low-beam `.on`).
        let desiredTorchLevel: Float?
        let didChange: Bool
        let spokenNotice: String?
    }

    func evaluate(
        meanLuma: Double?,
        isFrameOccluded: Bool,
        activeViewIssue: CameraViewIssue?,
        allowAutoTorch: Bool,
        isUserEnabled: Bool,
        briefingStyle: VoiceBriefingStyle,
        now: TimeInterval
    ) -> Decision {
        let wasActive = isTorchActive

        // Immediate safety / thermal / user shutoff conditions (`0s` latency).
        if !isUserEnabled || !allowAutoTorch || isFrameOccluded || activeViewIssue == .lensCovered {
            isTorchActive = false
            darkSince = nil
            brightSince = nil
            return Decision(desiredTorchLevel: nil, didChange: wasActive, spokenNotice: nil)
        }

        guard let luma = meanLuma else {
            return Decision(
                desiredTorchLevel: isTorchActive ? Self.lowBeamTorchLevel : nil,
                didChange: false,
                spokenNotice: nil
            )
        }

        if !isTorchActive {
            brightSince = nil
            if luma < darkActivationThresholdLuma {
                if let since = darkSince {
                    if now - since >= darkSustainSeconds {
                        isTorchActive = true
                        darkSince = nil
                    }
                } else {
                    darkSince = now
                }
            } else {
                darkSince = nil
            }
        } else {
            darkSince = nil
            if luma >= brightDeactivationThresholdLuma {
                if let since = brightSince {
                    if now - since >= brightSustainSeconds {
                        isTorchActive = false
                        brightSince = nil
                    }
                } else {
                    brightSince = now
                }
            } else {
                brightSince = nil
            }
        }

        let changed = (isTorchActive != wasActive)
        var notice: String?
        if changed, isTorchActive, now - lastNoticeAt >= spokenNoticeCooldown {
            lastNoticeAt = now
            notice = (briefingStyle == .concise) ? "야간 보조등 켜짐." : "어두워서 야간 보조등을 켰어요."
        }

        return Decision(
            desiredTorchLevel: isTorchActive ? Self.lowBeamTorchLevel : nil,
            didChange: changed,
            spokenNotice: notice
        )
    }
}
