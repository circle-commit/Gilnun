import AVFoundation
import CoreGraphics
import CoreImage
import Foundation

/// Rollback handle for spoken sentences dropped by `SpeechQueue` before reaching the user's ears.
nonisolated struct LiveFrameCommit: @unchecked Sendable {
    let speechToken: SceneAnalyzer.SpeechToken?
    let brailleCommit: BrailleBlockTracker.Commit?
    let signalCommit: PedestrianSignalTracker.Commit?
    let viewHealthCommit: CameraViewHealthMonitor.Commit?
    let landmarkCommit: NavigationLandmarkTracker.Commit?
    let spotTextCommit: LiveSpotTextReader.Commit?

    init(
        speechToken: SceneAnalyzer.SpeechToken?,
        brailleCommit: BrailleBlockTracker.Commit?,
        signalCommit: PedestrianSignalTracker.Commit?,
        viewHealthCommit: CameraViewHealthMonitor.Commit? = nil,
        landmarkCommit: NavigationLandmarkTracker.Commit? = nil,
        spotTextCommit: LiveSpotTextReader.Commit? = nil
    ) {
        self.speechToken = speechToken
        self.brailleCommit = brailleCommit
        self.signalCommit = signalCommit
        self.viewHealthCommit = viewHealthCommit
        self.landmarkCommit = landmarkCommit
        self.spotTextCommit = spotTextCommit
    }

    var isEmpty: Bool {
        speechToken == nil
            && brailleCommit == nil
            && signalCommit == nil
            && viewHealthCommit == nil
            && landmarkCommit == nil
            && spotTextCommit == nil
    }
}

/// Complete output of one analyzed live camera frame, produced off the main thread on `videoQueue`.
nonisolated struct LiveFrameOutput: @unchecked Sendable {
    let result: LiveSceneResult
    let shownDetections: [SceneDetection]
    let boxes: [LiveGuidanceBox]
    let direction: String
    let displayedRisk: Int
    let brailleMask: BrailleMask
    let activeSignal: ActivePedestrianSignal?
    let decision: GuidanceDecision
    let hazardHaptic: LiveHazardHaptic?
    let nightTorchDecision: LiveNightTorchController.Decision
    let hasNewGuide: Bool
    let shouldClearGuide: Bool
    let allowLiveLLM: Bool
    let frameSize: CGSize
    let capturedAt: TimeInterval
    let commit: LiveFrameCommit
}

/// Encapsulates all `videoQueue`-confined live perception models, trackers, depth fusion, and
/// `GuidanceDecision` stabilization so `CameraManager` stays focused on hardware session & lifecycle.
nonisolated final class LivePerceptionPipeline: @unchecked Sendable {
    /// Every detection is eligible for reticle visualization; only the top target is drawn so
    /// low-vision users see one clear focus mark instead of a cluttered overlay.
    static let liveBoxMinRisk = 0
    static let liveBoxMaxCount = 1

    let liveGuideDisplayDuration: TimeInterval = 3.0
    let riskDisplayHold: TimeInterval = 1.5

    private let sceneAnalyzer = SceneAnalyzer(useGenerativeNarration: true)
    private var objectDetector: ObjectDetector?
    private var objectDetectorFailed = false
    private var monocularDepthEstimator: MonocularDepthEstimator?
    private var monocularDepthFailed = false
    private var latestMonocularField: MonocularDepthField?
    private var monocularScaleEMA: Double = 1.10
    private var liveFrameCounter: Int = 0
    private var brailleSegmenter: BrailleBlockSegmenter?
    private var brailleSegmenterFailed = false
    private var latestBrailleMask: BrailleMask = .empty
    private let brailleTracker = BrailleBlockTracker()
    private let signalTracker = PedestrianSignalTracker()
    private let viewHealthMonitor = CameraViewHealthMonitor()
    private let landmarkTracker = NavigationLandmarkTracker()
    private let spotTextReader = LiveSpotTextReader()
    private let nightTorchController = LiveNightTorchController()
    private var hazardHapticPolicy = LiveHazardHapticPolicy()
    private var decisionStabilizer = GuidanceDecisionStabilizer()

    private var lastSignalRect: CGRect?
    private var lastSignalSeenAt: TimeInterval = -.infinity
    private var lastLiveAnalysisTime: TimeInterval = 0
    private var loggedFirstDepthFrame = false
    private var lastLiveGuideTime: TimeInterval = 0
    private var displayedRiskScore = 0
    private var displayedRiskTime: TimeInterval = 0

    private let onBusyChanged: @Sendable (Bool, TimeInterval) -> Void
    private let onDetectorUnavailable: @Sendable (String) -> Void

    var narrator: GenerativeGuidanceNarrator {
        sceneAnalyzer.narrator
    }

    init(
        onBusyChanged: @escaping @Sendable (Bool, TimeInterval) -> Void = { _, _ in },
        onDetectorUnavailable: @escaping @Sendable (String) -> Void = { _ in }
    ) {
        self.onBusyChanged = onBusyChanged
        self.onDetectorUnavailable = onDetectorUnavailable
    }

    func preloadModels() {
        _ = loadObjectDetectorIfNeeded()
        _ = loadMonocularDepthIfNeeded()
        _ = loadBrailleSegmenterIfNeeded()
    }

    func warmUpModelsWithDummyFrame() {
        let detector = loadObjectDetectorIfNeeded()
        let monoDepth = loadMonocularDepthIfNeeded()
        let segmenter = loadBrailleSegmenterIfNeeded()
        let dummy = CIImage(color: .black).cropped(to: CGRect(x: 0, y: 0, width: 540, height: 960))
        _ = try? detector?.detect(in: dummy)
        _ = try? monoDepth?.estimate(in: dummy)
        _ = try? segmenter?.segment(in: dummy)
    }

    func resetForModeSwitch(now: TimeInterval) {
        sceneAnalyzer.reset()
        brailleTracker.reset()
        latestBrailleMask = .empty
        signalTracker.reset()
        viewHealthMonitor.reset()
        landmarkTracker.reset()
        spotTextReader.reset()
        nightTorchController.reset()
        hazardHapticPolicy.reset()
        decisionStabilizer.reset()
        latestMonocularField = nil
        monocularScaleEMA = 1.10
        liveFrameCounter = 0
        lastSignalRect = nil
        lastSignalSeenAt = -.infinity
        lastLiveGuideTime = now
        displayedRiskScore = 0
    }

    func resetForCameraStall() {
        sceneAnalyzer.reset()
        brailleTracker.reset()
        latestBrailleMask = .empty
        signalTracker.reset()
        viewHealthMonitor.reset()
        landmarkTracker.reset()
        spotTextReader.reset()
        nightTorchController.reset()
        hazardHapticPolicy.reset()
        decisionStabilizer.reset()
        lastSignalRect = nil
        lastSignalSeenAt = -.infinity
    }

    func resetForForegroundResume() {
        sceneAnalyzer.reset()
        brailleTracker.reset()
        latestBrailleMask = .empty
        viewHealthMonitor.reset()
        landmarkTracker.reset()
        spotTextReader.reset()
        nightTorchController.reset()
        decisionStabilizer.reset()
    }

    func rollback(_ commit: LiveFrameCommit) {
        if let token = commit.speechToken {
            sceneAnalyzer.forget(token)
        }
        if let brailleCommit = commit.brailleCommit {
            brailleTracker.rollback(brailleCommit)
        }
        if let signalCommit = commit.signalCommit {
            signalTracker.rollback(signalCommit)
        }
        if let viewHealthCommit = commit.viewHealthCommit {
            viewHealthMonitor.rollback(viewHealthCommit)
        }
        if let landmarkCommit = commit.landmarkCommit {
            landmarkTracker.rollback(landmarkCommit)
        }
        if let spotTextCommit = commit.spotTextCommit {
            spotTextReader.rollback(spotTextCommit)
        }
    }

    /// On-demand single-frame detection used by offline Scene QA when no cached live detections exist.
    func detectSnapshot(_ snapshot: CIImage) -> [SceneDetection] {
        guard let detector = loadObjectDetectorIfNeeded(),
              let raws = try? detector.detect(in: snapshot) else {
            return []
        }
        let frameSize = snapshot.extent.size
        let fw = max(1.0, Double(frameSize.width))
        let fh = max(1.0, Double(frameSize.height))
        let fa = fw * fh
        let mapped = raws.compactMap { raw -> SceneDetection? in
            let area = min(1.0, raw.bbox.area / fa)
            guard area >= 0.008 else { return nil }
            return SceneDetection(
                label: raw.label,
                koreanLabel: SceneAnalyzer.koreanLabels[raw.label] ?? raw.label,
                confidence: raw.confidence,
                bbox: raw.bbox,
                frameWidth: fw,
                position: HorizontalPosition(centerX: raw.bbox.centerX, frameWidth: fw),
                areaRatio: area,
                verticalRatio: max(0, min(1, raw.bbox.y2 / fh)),
                distanceMeters: nil
            )
        }
        return GuidanceRules.enrichAndPrioritize(mapped)
    }

    /// Runs the paced live perception & guidance pipeline for one camera frame.
    /// Returns `nil` when throttled by `budget.liveAnalysisInterval` or when inference skips a frame.
    func analyzeFrame(
        pixelBuffer: CVPixelBuffer,
        depthData: AVDepthData?,
        capturedAt: TimeInterval,
        now: TimeInterval,
        budget: PerformanceBudget,
        videoFieldOfView: Double?,
        depthFieldOfView: Double?,
        gravity: (x: Double, y: Double, z: Double)?,
        walkingSpeed: Double?,
        cameraYaw: Double?,
        traceRecorder: DebugTraceRecorder?,
        fieldRecorder: FieldFeedbackRecorder?
    ) -> LiveFrameOutput? {
        guard now - lastLiveAnalysisTime >= budget.liveAnalysisInterval else { return nil }
        lastLiveAnalysisTime = now

        guard let detector = loadObjectDetectorIfNeeded() else { return nil }

        let frame = ObjectDetector.uprightFrame(from: pixelBuffer)
        let frameSize = frame.extent.size
        let detections: [RawDetection]
        do {
            detections = try detector.detect(in: frame)
        } catch {
            return nil
        }

        let rawLiDAR = depthData.flatMap { DepthMap(depthData: $0, horizontalFieldOfView: depthFieldOfView) }
        let hasHardwareLiDAR = (rawLiDAR != nil)
        let frameMetrics = CameraFrameQualityMetrics.sample(pixelBuffer: pixelBuffer)
        let hasOpenLiDAR = CameraFrameQualityMetrics.hasOpenHardwareLiDARView(rawLiDAR)
        let isFrameOccluded = frameMetrics?.isLikelyLensCovered(
            hasDetections: !detections.isEmpty,
            hasOpenLiDAR: hasOpenLiDAR
        ) ?? false

        if let rawLiDAR, !loggedFirstDepthFrame {
            loggedFirstDepthFrame = true
            let center = BoundingBox(
                x1: frameSize.width * 0.4,
                y1: frameSize.height * 0.4,
                x2: frameSize.width * 0.6,
                y2: frameSize.height * 0.6
            )
            let centerDistance = rawLiDAR.distance(to: center, uprightFrameSize: frameSize).map { "\($0) m" } ?? "no reading"
            let source = depthData?.cameraCalibrationData != nil ? "calibration" : "field of view"
            print("LiDAR first depth frame: \(rawLiDAR.width)x\(rawLiDAR.height), screen center \(centerDistance), intrinsics from \(source): \(String(describing: rawLiDAR.intrinsics)), gravity \(String(describing: gravity))")
        }

        // Scale ANE Monocular Depth (`Depth Anything V2 Small`) according to `PerformanceGovernor`.
        // Skip monocular depth on covered/occluded frames so normalized uniform disparity cannot
        // hallucinate a fake wall barrier while the phone is covered by a finger or inside a pocket.
        liveFrameCounter &+= 1
        if isFrameOccluded {
            latestMonocularField = nil
        } else if let depthStride = budget.monocularDepthStride {
            if latestMonocularField == nil || (liveFrameCounter - 1) % depthStride == 0 {
                if let mono = loadMonocularDepthIfNeeded(),
                   let estimated = try? mono.estimate(in: frame) {
                    latestMonocularField = estimated
                }
            }
        } else {
            latestMonocularField = nil
        }

        let effectiveDepth: DepthMap?
        if let monoField = latestMonocularField {
            let calibrated = monoField.calibratedDepthMap(
                fusing: rawLiDAR,
                gravity: gravity,
                verticalFOVDegrees: videoFieldOfView ?? 62.0,
                scaleEMA: &monocularScaleEMA
            )
            effectiveDepth = calibrated.depthMap
        } else {
            effectiveDepth = rawLiDAR
        }

        let voicePrefs = VoiceGuidanceSettingsStore.current()
        let briefingStyle = voicePrefs.briefingStyle

        let focalLength = videoFieldOfView.flatMap { fov -> Double? in
            fov > 0 ? Double(frameSize.height) / 2 / tan(fov * .pi / 360) : nil
        }
        let obstacleDetections = detections.filter { !NavigationLandmarkTracker.landmarkLabels.contains($0.label) }
        var result = sceneAnalyzer.analyze(
            obstacleDetections,
            frameSize: frameSize,
            now: now,
            depth: effectiveDepth,
            depthIsHardwareLiDAR: hasHardwareLiDAR,
            monocularField: latestMonocularField,
            monocularScale: monocularScaleEMA,
            gravity: gravity,
            walkingSpeed: walkingSpeed,
            focalLength: focalLength,
            cameraYaw: cameraYaw,
            briefingStyle: briefingStyle
        )

        // Pedestrian crosswalk signal reading & state tracking
        let mainSignal = PedestrianSignalReader.mainSignal(
            in: detections,
            frameWidth: Double(frameSize.width),
            frameHeight: Double(frameSize.height)
        )
        let lamp = mainSignal.map {
            PedestrianSignalReader.read(in: frame, box: $0.bbox, context: detector.context, colorSpace: detector.colorSpace)
        }
        let canSpeakSignal = !result.isStopWarning && result.voiceUrgency < .critical
        let signalPan = mainSignal.map { SpatialAudio.pan(for: $0.bbox, frameWidth: Double(frameSize.width)) } ?? 0
        var signalCommit: PedestrianSignalTracker.Commit?
        let signalNews = signalTracker.update(lamp: lamp, now: now, canSpeak: canSpeakSignal)
        if let signalNews {
            let signalMessage = (briefingStyle == .concise)
                ? ConciseBriefingFormatter.signal(signalNews.state)
                : signalNews.message
            result.prependSignalAnnouncement(signalMessage, pan: signalPan)
            signalCommit = signalTracker.lastCommit
        }
        if let mainSignal {
            lastSignalRect = Self.normalizedRect(for: mainSignal.bbox, imageSize: frameSize)
            lastSignalSeenAt = now
        }
        let activeSignal: ActivePedestrianSignal? = {
            guard let visual = signalTracker.visualState,
                  let rect = lastSignalRect,
                  now - lastSignalSeenAt <= riskDisplayHold else {
                return nil
            }
            return ActivePedestrianSignal(state: visual, rect: rect)
        }()

        // 34-class navigation landmarks (`stairs`, `crosswalk`, `door`)
        let canSpeakLandmark = !result.isStopWarning && result.voiceUrgency < .critical
        let allowCalmLandmarks = result.voiceGuide.isEmpty || (result.sentences.count < 2 && result.voiceUrgency < .high)
        let landmark = landmarkTracker.update(
            rawDetections: detections,
            frameSize: frameSize,
            depth: effectiveDepth,
            monocularField: latestMonocularField,
            monocularScale: monocularScaleEMA,
            hasLiDARDropOff: result.groundDropOff != nil,
            hasActiveSignal: activeSignal != nil,
            briefingStyle: briefingStyle,
            canSpeak: canSpeakLandmark,
            allowCalmLandmarks: allowCalmLandmarks,
            now: now
        )
        if let landmarkSpeech = landmark.spokenMessage {
            if landmark.visualStairs?.isImmediateStop == true {
                result.prependSignalAnnouncement(landmarkSpeech, pan: landmark.stereoPan)
                result.isStopWarning = true
                result.voiceUrgency = .critical
            } else {
                result.appendSupplementarySentence(landmarkSpeech, pan: landmark.stereoPan)
                result.voiceUrgency = max(result.voiceUrgency, landmark.spokenUrgency)
            }
        }

        // Supplementary braille segmentation paced by `PerformanceGovernor`
        let brailleMask: BrailleMask
        var ranBrailleThisFrame = false
        if let brailleStride = budget.brailleStride {
            if (liveFrameCounter - 1) % brailleStride == 0 {
                latestBrailleMask = (try? loadBrailleSegmenterIfNeeded()?.segment(in: frame)) ?? .empty
                ranBrailleThisFrame = true
            }
            brailleMask = latestBrailleMask
        } else {
            if latestBrailleMask != .empty {
                latestBrailleMask = .empty
                brailleTracker.reset()
            }
            brailleMask = .empty
        }
        let canSpeakBraille = result.voiceGuide.isEmpty || (result.sentences.count < 2 && result.voiceUrgency < .high)
        var brailleCommit: BrailleBlockTracker.Commit?
        if ranBrailleThisFrame,
           let message = brailleTracker.update(brailleMask, now: now, canSpeak: canSpeakBraille) {
            let braillePos = BrailleBlockTracker.position(of: brailleMask)
            let brailleTrend = BrailleBlockTracker.pathTrend(of: brailleMask)
            let braillePan = braillePos.map(SpatialAudio.pan(for:)) ?? 0
            let spokenBraille = (briefingStyle == .concise)
                ? (braillePos.map { ConciseBriefingFormatter.braille($0, trend: brailleTrend) } ?? message)
                : message
            result.appendSupplementarySentence(spokenBraille, pan: braillePan)
            brailleCommit = brailleTracker.lastCommit
        }

        // Paced ROI spot-OCR (`bus` route numbers, `traffic_sign` / `stop` / `kiosk` / `door` labels)
        let spotCandidates = result.detections + landmark.sceneDetections
        let allowSpotOCR = (budget.level <= .warm) && !isFrameOccluded && !result.isStopWarning
        let canSpeakSpotText = result.voiceGuide.isEmpty || (result.sentences.count < 2 && result.voiceUrgency < .high)
        let spotEval = spotTextReader.evaluate(
            frame: frame,
            detections: spotCandidates,
            context: detector.context,
            colorSpace: detector.colorSpace,
            allowSpotOCR: allowSpotOCR,
            canSpeak: canSpeakSpotText,
            now: now
        )
        if let spokenSpot = spotEval.spokenMatch {
            let spotText = (briefingStyle == .concise) ? spokenSpot.conciseSpeech : spokenSpot.naturalSpeech
            let spotPan = SpatialAudio.pan(for: spokenSpot.bbox, frameWidth: Double(frameSize.width))
            result.appendSupplementarySentence(spotText, pan: spotPan)
        }

        let viewHealth = viewHealthMonitor.update(
            metrics: frameMetrics,
            gravity: gravity,
            rawDetections: detections,
            hasOpenLiDAR: hasOpenLiDAR,
            hasBraille: brailleMask != .empty,
            hasDropOff: result.groundDropOff != nil,
            hasActiveSignal: activeSignal != nil,
            canSpeak: false,
            now: now
        )

        let rawDecision = GuidanceDecisionResolver.resolve(
            GuidanceDecisionInput(
                result: result,
                signal: activeSignal?.state,
                viewIssue: viewHealth.activeIssue,
                visualStairs: landmark.visualStairs
            )
        )
        var viewHealthCommit: CameraViewHealthMonitor.Commit?
        if rawDecision.action == .checkCamera,
           let activeIssue = viewHealth.activeIssue,
           result.voiceGuide.isEmpty,
           let coaching = viewHealthMonitor.consumeSpokenCoaching(for: activeIssue, now: now) {
            let coachingText = (briefingStyle == .concise)
                ? ConciseBriefingFormatter.cameraIssue(activeIssue)
                : coaching.message
            result.appendSupplementarySentence(coachingText, pan: 0)
            result.voiceUrgency = max(result.voiceUrgency, .medium)
            viewHealthCommit = coaching.commit
        }

        let nightTorchDecision = nightTorchController.evaluate(
            meanLuma: frameMetrics?.meanLuma,
            isFrameOccluded: isFrameOccluded,
            activeViewIssue: viewHealth.activeIssue,
            allowAutoTorch: budget.allowAutoTorch,
            isUserEnabled: LiveNightTorchController.isAutoNightTorchEnabled(),
            briefingStyle: briefingStyle,
            now: now
        )

        let previousTone = decisionStabilizer.current.tone
        let decision = decisionStabilizer.update(rawDecision, now: now)
        let escalated = decision.tone > previousTone && decision.tone >= .caution
        let isNewAlert = (!result.voiceGuide.isEmpty && result.voiceUrgency >= .high)
            || signalNews != nil
            || escalated
        let hazardHaptic = hazardHapticPolicy.evaluate(decision: decision, isNewAlert: isNewAlert, now: now)

        if let traceRecorder {
            traceRecorder.frame(
                now: now,
                capturedAt: capturedAt,
                frameSize: frameSize,
                detections: detections,
                distances: detections.map { effectiveDepth?.distance(to: $0.bbox, uprightFrameSize: frameSize) },
                hasDepth: effectiveDepth != nil,
                gravity: gravity,
                walkingSpeed: walkingSpeed,
                focalLength: focalLength,
                cameraYaw: cameraYaw,
                result: result,
                spoken: result.voiceGuide
            )
        }

        fieldRecorder?.recordLiveFrame(
            frame: frame,
            frameSize: frameSize,
            capturedAt: capturedAt,
            now: now,
            rawDetections: detections,
            result: result,
            decision: decision,
            pedestrianSignal: activeSignal?.state,
            brailleMask: brailleMask,
            budget: budget
        )

        let hasNewGuide = !result.voiceGuide.isEmpty
        if hasNewGuide {
            lastLiveGuideTime = now
        }
        let shouldClearGuide = !hasNewGuide && now - lastLiveGuideTime > liveGuideDisplayDuration

        let shownObstacles = stableSorted(result.detections) { GuidanceRules.displayRisk($0) > GuidanceRules.displayRisk($1) }
        let shown = shownObstacles + landmark.sceneDetections
        var boxes = Self.makeLiveBoxes(from: shownObstacles, imageSize: frameSize)
        if let lmDet = landmark.primaryDetection,
           boxes.first.map({ $0.riskScore < lmDet.riskScore }) ?? true {
            boxes = [
                LiveGuidanceBox(
                    rect: Self.normalizedRect(for: lmDet.bbox, imageSize: frameSize),
                    riskScore: lmDet.riskScore,
                    label: lmDet.koreanLabel,
                    positionLabel: lmDet.position.koreanName,
                    distanceText: lmDet.distanceMeters.map { String(format: "%.1fm", $0) }
                ),
            ]
        }
        if let activeMatch = spotEval.activeMatch,
           let firstBox = boxes.first,
           firstBox.label == SceneAnalyzer.koreanLabels[activeMatch.label] {
            boxes[0] = LiveGuidanceBox(
                rect: firstBox.rect,
                riskScore: firstBox.riskScore,
                label: activeMatch.displayBadge,
                positionLabel: firstBox.positionLabel,
                distanceText: firstBox.distanceText
            )
        }
        if let activeSignal, boxes.first.map({ $0.riskScore < max(55, activeSignal.state.minimumDisplayRisk) }) ?? true {
            let sigRisk = max(55, activeSignal.state.minimumDisplayRisk)
            boxes = [
                LiveGuidanceBox(
                    rect: activeSignal.rect,
                    riskScore: sigRisk,
                    label: activeSignal.state.badgeText,
                    positionLabel: "정면",
                    distanceText: nil
                ),
            ]
        }

        let primaryDetection = shownObstacles.first ?? landmark.sceneDetections.first
        let obstacleRisk = result.closeObstacle.map { $0.distance < 1.0 ? 90 : 70 } ?? 0
        let barrierRisk = result.corridorProfile?.unclassifiedBarrier.map { $0.distanceMeters < 1.15 ? 88 : 68 } ?? 0
        let dropOffRisk = result.groundDropOff?.displayRisk ?? 0
        let visualStairsRisk = landmark.visualStairs.map { $0.isImmediateStop ? 90 : 72 } ?? 0
        let signalRisk = activeSignal?.state.minimumDisplayRisk ?? 0
        let riskScore = max(
            max(shownObstacles.first.map(GuidanceRules.displayRisk) ?? 0, max(obstacleRisk, barrierRisk)),
            max(signalRisk, max(dropOffRisk, visualStairsRisk))
        )
        if riskScore >= displayedRiskScore || now - displayedRiskTime > riskDisplayHold {
            displayedRiskScore = riskScore
            displayedRiskTime = now
        }

        let commit = LiveFrameCommit(
            speechToken: result.speechToken,
            brailleCommit: brailleCommit,
            signalCommit: signalCommit,
            viewHealthCommit: viewHealthCommit,
            landmarkCommit: landmark.commit,
            spotTextCommit: spotEval.commit
        )

        return LiveFrameOutput(
            result: result,
            shownDetections: shown,
            boxes: boxes,
            direction: primaryDetection?.position.rawValue ?? "center",
            displayedRisk: displayedRiskScore,
            brailleMask: brailleMask,
            activeSignal: activeSignal,
            decision: decision,
            hazardHaptic: hazardHaptic,
            nightTorchDecision: nightTorchDecision,
            hasNewGuide: hasNewGuide,
            shouldClearGuide: shouldClearGuide,
            allowLiveLLM: budget.allowLiveLLM && briefingStyle == .natural,
            frameSize: frameSize,
            capturedAt: capturedAt,
            commit: commit
        )
    }

    // MARK: - Lazy Core ML Model Loaders

    private func loadObjectDetectorIfNeeded() -> ObjectDetector? {
        if let objectDetector {
            return objectDetector
        }
        guard !objectDetectorFailed else { return nil }

        onBusyChanged(true, ProcessInfo.processInfo.systemUptime)
        defer { onBusyChanged(false, ProcessInfo.processInfo.systemUptime) }
        do {
            let detector = try ObjectDetector()
            objectDetector = detector
            return detector
        } catch {
            objectDetectorFailed = true
            print("Object detector unavailable: \(error)")
            onDetectorUnavailable("비전 모델을 사용할 수 없습니다.")
            return nil
        }
    }

    private func loadMonocularDepthIfNeeded() -> MonocularDepthEstimator? {
        if let monocularDepthEstimator {
            return monocularDepthEstimator
        }
        guard !monocularDepthFailed else { return nil }

        onBusyChanged(true, ProcessInfo.processInfo.systemUptime)
        defer { onBusyChanged(false, ProcessInfo.processInfo.systemUptime) }
        do {
            monocularDepthEstimator = try MonocularDepthEstimator()
        } catch {
            monocularDepthFailed = true
            print("Monocular depth estimator unavailable: \(error)")
        }
        return monocularDepthEstimator
    }

    private func loadBrailleSegmenterIfNeeded() -> BrailleBlockSegmenter? {
        if let brailleSegmenter {
            return brailleSegmenter
        }
        guard !brailleSegmenterFailed else { return nil }

        onBusyChanged(true, ProcessInfo.processInfo.systemUptime)
        defer { onBusyChanged(false, ProcessInfo.processInfo.systemUptime) }
        do {
            brailleSegmenter = try BrailleBlockSegmenter()
        } catch {
            brailleSegmenterFailed = true
            print("Braille block segmenter unavailable: \(error)")
        }
        return brailleSegmenter
    }

    // MARK: - View Space Geometry

    static func makeLiveBoxes(from detections: [SceneDetection], imageSize: CGSize) -> [LiveGuidanceBox] {
        guard imageSize.width > 0, imageSize.height > 0 else { return [] }

        return detections
            .filter { $0.riskScore >= liveBoxMinRisk }
            .prefix(liveBoxMaxCount)
            .map { detection in
                LiveGuidanceBox(
                    rect: normalizedRect(for: detection.bbox, imageSize: imageSize),
                    riskScore: GuidanceRules.displayRisk(detection),
                    label: detection.koreanLabel,
                    positionLabel: detection.position.koreanName,
                    distanceText: detection.distanceMeters.map { String(format: "%.1fm", $0) }
                )
            }
    }

    static func normalizedRect(for bbox: BoundingBox, imageSize: CGSize) -> CGRect {
        CGRect(
            x: bbox.x1 / imageSize.width,
            y: bbox.y1 / imageSize.height,
            width: (bbox.x2 - bbox.x1) / imageSize.width,
            height: (bbox.y2 - bbox.y1) / imageSize.height
        )
    }
}
