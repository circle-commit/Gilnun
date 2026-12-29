import CoreVideo
import Foundation

func runCameraViewHealthAndNMSTests() {
    testContainmentNMSMergesNestedSameObject()
    testContainmentNMSPreservesDistinctAndNonVehicleBoxes()
    testCameraPoseAnglesPitchAndRoll()
    testFrameQualitySeparatesOcclusionFromNightStreetAndLiDAR()
    testViewHealthHysteresisCooldownRollbackAndFastRecovery()
    testGuidanceDecisionAndOfflineSceneQAViewIssueSafety()
    testVoiceSpeedPresetsPersistenceAndConciseBriefings()
}

private func testContainmentNMSMergesNestedSameObject() {
    // Real Bbox_0170 failure pattern: full parked car box + visible-nose box at IoU = 0.472 (< 0.50 NMS)
    // with 100% containment.
    let fullCar = RawDetection(
        label: "car",
        confidence: 0.5468,
        bbox: BoundingBox(x1: 0.0, y1: 702.79, x2: 156.26, y2: 783.69)
    )
    let visibleNoseCar = RawDetection(
        label: "car",
        confidence: 0.4690,
        bbox: BoundingBox(x1: 73.19, y1: 710.67, x2: 155.68, y2: 782.94)
    )

    let merged = ObjectDetector.suppressNestedDuplicates([visibleNoseCar, fullCar])
    expect(merged.count == 1, "nested car duplicate merges into 1 detection, got \(merged.count)")
    expect(merged.first?.label == "car", "merged label remains car")
    expect(abs((merged.first?.confidence ?? 0) - 0.5468) < 1e-6, "merged detection keeps highest confidence")
    expect(merged.first?.bbox == fullCar.bbox, "merged bbox equals full physical vehicle extent")

    // Confidence-order flip invariance: even when the smaller visible-part box briefly edges out the
    // full amodal box in confidence, union expansion preserves the full envelope so `ApproachTracker`
    // never sees a 2x box-area jump on the next frame.
    let noseSlightlyHigher = RawDetection(label: "car", confidence: 0.56, bbox: visibleNoseCar.bbox)
    let fullSlightlyLower = RawDetection(label: "car", confidence: 0.52, bbox: fullCar.bbox)
    let flippedMerged = ObjectDetector.suppressNestedDuplicates([noseSlightlyHigher, fullSlightlyLower])
    expect(flippedMerged.count == 1, "flipped confidence nested pair still merges into 1")
    expect(flippedMerged.first?.bbox == fullCar.bbox, "union envelope prevents 2x area oscillation across frames")

    // Cross-vehicle nested duplicate (`truck` + nested `car` on the same delivery truck).
    let truckOuter = RawDetection(
        label: "truck",
        confidence: 0.64,
        bbox: BoundingBox(x1: 100, y1: 300, x2: 340, y2: 520)
    )
    let carInner = RawDetection(
        label: "car",
        confidence: 0.48,
        bbox: BoundingBox(x1: 112, y1: 315, x2: 325, y2: 515)
    )
    let vehicleMerged = ObjectDetector.suppressNestedDuplicates([carInner, truckOuter])
    expect(vehicleMerged.count == 1 && vehicleMerged.first?.label == "truck", "dual truck/car nested box collapses to truck")
}

private func testContainmentNMSPreservesDistinctAndNonVehicleBoxes() {
    // 1. Traffic cone and pedestrian standing directly in front of a parked car (100% contained, different non-vehicle class).
    let parkedCar = RawDetection(
        label: "car",
        confidence: 0.72,
        bbox: BoundingBox(x1: 0.0, y1: 680.0, x2: 200.0, y2: 820.0)
    )
    let coneInFront = RawDetection(
        label: "traffic_cone",
        confidence: 0.63,
        bbox: BoundingBox(x1: 54.0, y1: 735.0, x2: 86.0, y2: 810.0)
    )
    let pedestrianInFront = RawDetection(
        label: "person",
        confidence: 0.81,
        bbox: BoundingBox(x1: 110.0, y1: 690.0, x2: 165.0, y2: 815.0)
    )
    let mixed = ObjectDetector.suppressNestedDuplicates([parkedCar, coneInFront, pedestrianInFront])
    expect(mixed.count == 3, "non-vehicle classes in front of a car must never be merged, got \(mixed.count)")

    // 2. Real Bbox_0168 adjacent overlapping parked cars (`containment = 0.753 < 0.85`).
    let carA = RawDetection(
        label: "car",
        confidence: 0.9013,
        bbox: BoundingBox(x1: 461.86, y1: 55.18, x2: 607.31, y2: 225.41)
    )
    let carB = RawDetection(
        label: "car",
        confidence: 0.4667,
        bbox: BoundingBox(x1: 544.85, y1: 53.65, x2: 608.0, y2: 277.37)
    )
    let twoCars = ObjectDetector.suppressNestedDuplicates([carA, carB])
    expect(twoCars.count == 2, "distinct overlapping cars below 0.85 containment stay separate")

    // 3. Small distant car visible above/behind a huge close car (`areaRatio < 0.25`).
    let hugeForegroundCar = RawDetection(
        label: "car",
        confidence: 0.88,
        bbox: BoundingBox(x1: 50, y1: 400, x2: 450, y2: 900) // area = 200,000
    )
    let distantSmallCar = RawDetection(
        label: "car",
        confidence: 0.52,
        bbox: BoundingBox(x1: 180, y1: 405, x2: 240, y2: 455) // area = 3,000 (`ratio = 0.015 < 0.25`)
    )
    let depthSeparated = ObjectDetector.suppressNestedDuplicates([hugeForegroundCar, distantSmallCar])
    expect(depthSeparated.count == 2, "small distant car with tiny areaRatio is not swallowed by foreground car")
}

private func testCameraPoseAnglesPitchAndRoll() {
    // Normal chest-held walking (~20° downward pitch, upright portrait)
    let p20 = 20.0 * .pi / 180.0
    let normal = CameraPoseAngles.from(gravity: (x: 0.0, y: -cos(p20), z: -sin(p20)))
    expect(normal != nil, "normal gravity produces valid pose")
    expect(abs((normal?.pitchDegrees ?? 0) - 20.0) < 0.2, "expected ~20° downward pitch")
    expect(abs(normal?.rollDegrees ?? 99) < 0.2, "expected ~0° portrait roll")

    // Steep downward pitch at shoes (65° downward)
    let p65 = 65.0 * .pi / 180.0
    let low = CameraPoseAngles.from(gravity: (x: 0.0, y: -cos(p65), z: -sin(p65)))
    expect((low?.pitchDegrees ?? 0) > 64.0, "65° downward pitch detected")

    // Upward tilt toward sky (-28°)
    let pUp = -28.0 * .pi / 180.0
    let high = CameraPoseAngles.from(gravity: (x: 0.0, y: -cos(pUp), z: -sin(pUp)))
    expect((high?.pitchDegrees ?? 0) < -27.0, "-28° upward pitch detected")

    // Landscape sideways hold (~85° roll)
    let roll85 = 85.0 * .pi / 180.0
    let sideways = CameraPoseAngles.from(gravity: (x: sin(roll85), y: -cos(roll85), z: -0.15))
    expect(abs(sideways?.rollDegrees ?? 0) > 80.0, "landscape sideways roll > 80° detected")

    // Flat face-up on table (`gravity = (0, 0.02, -1)`): roll should be nil (no gimbal-lock sideways jitter)
    let flat = CameraPoseAngles.from(gravity: (x: 0.02, y: 0.01, z: -0.999))
    expect((flat?.pitchDegrees ?? 0) > 85.0, "flat face-up phone reports ~90° downward pitch")
    expect(flat?.rollDegrees == nil, "flat horizontal phone suppresses undefined roll")
}

private func testFrameQualitySeparatesOcclusionFromNightStreetAndLiDAR() {
    // 1. Dark pocket / palm occlusion on a bi-planar 420f camera buffer.
    if let darkYUV = makeTest420fBuffer(width: 160, height: 120, lumaAt: { _, _ in 8 }) {
        let m = CameraFrameQualityMetrics.sample(pixelBuffer: darkYUV)
        expect(m != nil, "sampled 420f buffer")
        expect(m?.isLikelyLensCovered(hasDetections: false, hasOpenLiDAR: false) == true, "uniform dark 420f buffer is flagged as lensCovered")
    } else {
        expect(false, "could not allocate test 420f buffer")
    }

    // 2. Lit finger pressed against lens on a 32BGRA buffer (warm uniform blur, luma ~88, near-zero gradient).
    if let fingerBGRA = makeTestBGRABuffer(width: 120, height: 160, rgbAt: { x, y in
        // Gentle radial skin vignette without sharp edges
        let dx = Double(x) / 120.0 - 0.5
        let dy = Double(y) / 160.0 - 0.5
        let v = max(0, min(255, Int(115.0 - 12.0 * (dx * dx + dy * dy))))
        return (r: UInt8(v), g: UInt8(v * 7 / 10), b: UInt8(v * 6 / 10))
    }) {
        let m = CameraFrameQualityMetrics.sample(pixelBuffer: fingerBGRA)
        expect(m?.isLikelyLensCovered(hasDetections: false, hasOpenLiDAR: false) == true, "blurred lit finger BGRA buffer is flagged as lensCovered")
    } else {
        expect(false, "could not allocate test BGRA buffer")
    }

    // 3. Dark outdoor night street: 88% dark asphalt/sky (`luma = 10`), plus distant streetlights & storefront edges (`luma = 135`).
    if let nightStreet = makeTest420fBuffer(width: 160, height: 120, lumaAt: { x, y in
        if (y >= 25 && y <= 42 && (x % 38) < 8) || (y == 62) {
            return 135
        }
        return 10
    }) {
        let m = CameraFrameQualityMetrics.sample(pixelBuffer: nightStreet)
        expect(m?.isLowLightWithStructure == true, "night street recognized as low-light with preserved structure")
        expect(m?.isLikelyLensCovered(hasDetections: false, hasOpenLiDAR: false) == false, "dark night street with streetlights must NOT trigger false lensCovered")
    } else {
        expect(false, "could not allocate night street 420f buffer")
    }

    // 4. 0-lux pitch-black hallway on a LiDAR iPhone Pro (`meters = 2.2m` ahead): open LiDAR prevents false lensCovered.
    let openLiDAR = DepthMap(width: 24, height: 18, meters: [Float](repeating: 2.2, count: 24 * 18))
    let coveredLiDAR = DepthMap(width: 24, height: 18, meters: [Float](repeating: 0.0, count: 24 * 18))
    expect(CameraFrameQualityMetrics.hasOpenHardwareLiDARView(openLiDAR) == true, "2.2m LiDAR corridor counts as open hardware view")
    expect(CameraFrameQualityMetrics.hasOpenHardwareLiDARView(coveredLiDAR) == false, "missing/zero LiDAR readings do not count as open view")

    let blackGrid = CameraFrameQualityMetrics.fromGrid(samples: [Double](repeating: 4.0, count: 384), rows: 24, cols: 16)
    expect(blackGrid?.isLikelyLensCovered(hasDetections: false, hasOpenLiDAR: true) == false, "open LiDAR suppresses lensCovered in 0-lux room")
}

private func testViewHealthHysteresisCooldownRollbackAndFastRecovery() {
    let monitor = CameraViewHealthMonitor()
    let healthyMetrics = CameraFrameQualityMetrics(meanLuma: 110, lumaStdDev: 38, meanAbsGradient: 14, contrastSpan: 130)
    let occludedMetrics = CameraFrameQualityMetrics(meanLuma: 6, lumaStdDev: 1.2, meanAbsGradient: 0.4, contrastSpan: 3.0)

    let normalPitch = 18.0 * .pi / 180.0
    let normalGravity = (x: 0.0, y: -cos(normalPitch), z: -sin(normalPitch))
    let steepPitch = 64.0 * .pi / 180.0
    let steepGravity = (x: 0.0, y: -cos(steepPitch), z: -sin(steepPitch))
    let skyPitch = -28.0 * .pi / 180.0
    let skyGravity = (x: 0.0, y: -cos(skyPitch), z: -sin(skyPitch))

    // Brief 0.9s downward glance (< 1.5s threshold) must NOT trigger `.aimedTooLow`.
    _ = monitor.update(
        metrics: healthyMetrics, gravity: steepGravity, rawDetections: [],
        hasOpenLiDAR: false, hasBraille: false, hasDropOff: false, hasActiveSignal: false,
        canSpeak: true, now: 10.0
    )
    let brief = monitor.update(
        metrics: healthyMetrics, gravity: steepGravity, rawDetections: [],
        hasOpenLiDAR: false, hasBraille: false, hasDropOff: false, hasActiveSignal: false,
        canSpeak: true, now: 10.9
    )
    expect(brief.activeIssue == nil && brief.spokenCoaching == nil, "brief 0.9s glance down does not trigger posture warning")

    // Sustained 1.55s downward pitch triggers `.aimedTooLow` and speaks once.
    let triggered = monitor.update(
        metrics: healthyMetrics, gravity: steepGravity, rawDetections: [],
        hasOpenLiDAR: false, hasBraille: false, hasDropOff: false, hasActiveSignal: false,
        canSpeak: true, now: 11.55
    )
    expect(triggered.activeIssue == .aimedTooLow, "1.55s steep downward pitch activates aimedTooLow")
    expect(triggered.spokenCoaching?.contains("들어 주세요") == true, "speaks lift-phone coaching")

    // Cooldown blocks repeat speech 2s later, while rollback restores immediate speech if dropped by SpeechQueue.
    let duringCooldown = monitor.update(
        metrics: healthyMetrics, gravity: steepGravity, rawDetections: [],
        hasOpenLiDAR: false, hasBraille: false, hasDropOff: false, hasActiveSignal: false,
        canSpeak: true, now: 13.5
    )
    expect(duringCooldown.activeIssue == .aimedTooLow && duringCooldown.spokenCoaching == nil, "10s cooldown suppresses repeat speech")

    if let commit = triggered.commit {
        monitor.rollback(commit)
    }
    let afterRollback = monitor.update(
        metrics: healthyMetrics, gravity: steepGravity, rawDetections: [],
        hasOpenLiDAR: false, hasBraille: false, hasDropOff: false, hasActiveSignal: false,
        canSpeak: true, now: 13.7
    )
    expect(afterRollback.spokenCoaching != nil, "rollback re-enables coaching when dropped by SpeechQueue")

    // Fast `< 0.4s` recovery (`0.30s`) back to healthy state AND instant stabilizer release!
    var stabilizer = GuidanceDecisionStabilizer()
    let cautionDecision = GuidanceDecisionResolver.resolve(GuidanceDecisionInput(viewIssue: .aimedTooLow))
    _ = stabilizer.update(cautionDecision, now: 13.7)
    expect(stabilizer.current.action == .checkCamera, "stabilizer enters checkCamera")

    _ = monitor.update(
        metrics: healthyMetrics, gravity: normalGravity, rawDetections: [],
        hasOpenLiDAR: false, hasBraille: false, hasDropOff: false, hasActiveSignal: false,
        canSpeak: true, now: 14.0
    )
    let recovered = monitor.update(
        metrics: healthyMetrics, gravity: normalGravity, rawDetections: [],
        hasOpenLiDAR: false, hasBraille: false, hasDropOff: false, hasActiveSignal: false,
        canSpeak: true, now: 14.32
    )
    expect(recovered.activeIssue == nil, "recovers in 0.32s (< 0.4s) once posture returns to normal")
    let clearDecision = stabilizer.update(
        GuidanceDecisionResolver.resolve(GuidanceDecisionInput(viewIssue: recovered.activeIssue)),
        now: 14.32
    )
    expect(clearDecision == .clear, "GuidanceDecisionStabilizer releases checkCamera immediately without extra 1.0s lag")

    // Context suppression: looking upward (`-28°`) while tracking an overhead `traffic_light` must NOT nag!
    monitor.reset()
    let overheadLight = RawDetection(
        label: "traffic_light",
        confidence: 0.72,
        bbox: BoundingBox(x1: 220, y1: 40, x2: 280, y2: 140)
    )
    _ = monitor.update(
        metrics: healthyMetrics, gravity: skyGravity, rawDetections: [overheadLight],
        hasOpenLiDAR: false, hasBraille: false, hasDropOff: false, hasActiveSignal: false,
        canSpeak: true, now: 20.0
    )
    let withLight = monitor.update(
        metrics: healthyMetrics, gravity: skyGravity, rawDetections: [overheadLight],
        hasOpenLiDAR: false, hasBraille: false, hasDropOff: false, hasActiveSignal: false,
        canSpeak: true, now: 22.0
    )
    expect(withLight.activeIssue == nil, "overhead traffic_light suppresses aimedTooHigh coaching")

    // Lens occlusion activates after 1.2s sustain.
    monitor.reset()
    _ = monitor.update(
        metrics: occludedMetrics, gravity: normalGravity, rawDetections: [],
        hasOpenLiDAR: false, hasBraille: false, hasDropOff: false, hasActiveSignal: false,
        canSpeak: true, now: 30.0
    )
    let covered = monitor.update(
        metrics: occludedMetrics, gravity: normalGravity, rawDetections: [],
        hasOpenLiDAR: false, hasBraille: false, hasDropOff: false, hasActiveSignal: false,
        canSpeak: true, now: 31.25
    )
    expect(covered.activeIssue == .lensCovered, "1.25s covered lens activates lensCovered")
}

private func testGuidanceDecisionAndOfflineSceneQAViewIssueSafety() {
    // 1. View issue prevents false-safe `.clear` ("앞길이 비어 있습니다").
    let coveredDecision = GuidanceDecisionResolver.resolve(GuidanceDecisionInput(viewIssue: .lensCovered))
    expect(coveredDecision.action == .checkCamera, "lensCovered resolves to checkCamera")
    expect(coveredDecision.reason == .viewIssue, "lensCovered reason is viewIssue")
    expect(coveredDecision.tone == .caution, "checkCamera uses warm amber caution tone")
    expect(coveredDecision.allowsGenerativeRephrase == false, "checkCamera disables generative LLM rephrasing")
    expect(GuidanceDecisionCopy.badge(for: coveredDecision) == "시야 확인", "badge is 시야 확인")
    expect(GuidanceDecisionCopy.headline(for: coveredDecision) == "카메라가 가려져 있어요", "headline warns lens is covered")
    expect(GuidanceDecisionCopy.conflicts("앞길이 깨끗해요.", with: coveredDecision), "all-clear phrasing conflicts with checkCamera")

    // 2. Real hazards and crosswalk signals ALWAYS override `viewIssue`!
    let closeStop = GuidanceDecisionResolver.resolve(
        GuidanceDecisionInput(
            closeObstacle: CloseObstacle(distance: 0.75, isHeadHeight: false),
            viewIssue: .aimedTooLow
        )
    )
    expect(closeStop.action == .stop && closeStop.reason == .closeObstacle, "<1m obstacle overrides viewIssue")

    let redLight = GuidanceDecisionResolver.resolve(
        GuidanceDecisionInput(
            signal: .red,
            viewIssue: .tiltedSideways
        )
    )
    expect(redLight.action == .waitSignal && redLight.reason == .redSignal, "red crosswalk signal overrides viewIssue")

    // 3. Offline Scene Q&A never claims "앞길이 비어 있는 것으로 보여요" when the lens is covered!
    let qaCovered = OnDeviceSceneSummarizer.answerQuestion(
        question: "앞길 비어 있어?",
        detections: [],
        viewIssue: .lensCovered
    )
    expect(qaCovered.contains("카메라가 가려져"), "offline Q&A warns when lens is covered instead of claiming clear path")
    expect(!qaCovered.contains("비어 있는 것으로"), "offline Q&A must not claim path is clear while lens is covered")
}

private func testVoiceSpeedPresetsPersistenceAndConciseBriefings() {
    // 1. Speech rate presets increase monotonically and scale simulator pacing inversely.
    expect(VoiceSpeechRatePreset.slow.utteranceRate < VoiceSpeechRatePreset.normal.utteranceRate, "slow < normal rate")
    expect(VoiceSpeechRatePreset.normal.utteranceRate == 0.50, "normal rate matches default 0.50")
    expect(VoiceSpeechRatePreset.normal.utteranceRate < VoiceSpeechRatePreset.fast.utteranceRate, "normal < fast rate")
    expect(VoiceSpeechRatePreset.fast.utteranceRate < VoiceSpeechRatePreset.veryFast.utteranceRate, "fast < veryFast rate")
    expect(VoiceSpeechRatePreset.veryFast.durationScale < 1.0, "faster speech shortens durationScale")

    // 2. Isolated UserDefaults round-trip & explicit-rate flag.
    let suiteName = "com.minhui.Gilnun.VoiceSettingsTest.\(UUID().uuidString)"
    if let defaults = UserDefaults(suiteName: suiteName) {
        defer { defaults.removePersistentDomain(forName: suiteName) }
        let initial = VoiceGuidanceSettingsStore.load(from: defaults)
        expect(initial == .default, "fresh defaults load normal + natural with hasExplicitSpeechRate == false")

        VoiceGuidanceSettingsStore.setSpeechRate(.fast, defaults: defaults)
        VoiceGuidanceSettingsStore.setBriefingStyle(.concise, defaults: defaults)
        let saved = VoiceGuidanceSettingsStore.load(from: defaults)
        expect(saved.speechRate == .fast, "persists .fast speech rate")
        expect(saved.briefingStyle == .concise, "persists .concise briefing style")
        expect(saved.hasExplicitSpeechRate == true, "marks explicit speech rate selection")
    } else {
        expect(false, "could not create isolated UserDefaults suite")
    }

    // 3. Concise briefing formatting & strict alignment with `GuidanceDecisionCopy.conflicts`.
    let corridorLeftOpen = DepthCorridorProfile(
        leftClearMeters: 3.4,
        centerClearMeters: 1.5,
        rightClearMeters: 1.2,
        safeBypass: .left,
        unclassifiedBarrier: nil
    )
    let signageCtx = NarrationContext(
        primaryLabel: "movable_signage",
        primaryNoun: "입간판",
        position: .center,
        distanceMeters: 1.8,
        riskLevel: .high,
        eventType: .newObject,
        isApproaching: false,
        isCrossing: false,
        isFixedObject: true,
        isStopUrgent: false,
        secondaryNoun: nil,
        secondaryPosition: nil,
        corridor: corridorLeftOpen
    )
    let narrator = GenerativeGuidanceNarrator()
    let naturalText = narrator.composeImmediate(signageCtx, briefingStyle: .natural)
    let conciseText = narrator.composeImmediate(signageCtx, briefingStyle: .concise)
    expect(conciseText == "정면 입간판 1.8미터, 왼쪽 열림.", "concise obstacle + left bypass phrasing, got \(conciseText)")
    expect(conciseText.count < naturalText.count, "concise briefing is shorter than natural phrasing")

    let bypassLeftDecision = GuidanceDecision(
        action: .bypassLeft,
        reason: .hazard,
        subject: "입간판",
        position: .center,
        distance: 1.8
    )
    expect(!GuidanceDecisionCopy.conflicts(conciseText, with: bypassLeftDecision), "concise bypassLeft text never conflicts with decision")

    let stopBollardCtx = NarrationContext(
        primaryLabel: "bollard",
        primaryNoun: "볼라드 / 차단봉",
        position: .center,
        distanceMeters: 0.8,
        riskLevel: .critical,
        eventType: .newObject,
        isApproaching: false,
        isCrossing: false,
        isFixedObject: true,
        isStopUrgent: true,
        secondaryNoun: nil,
        secondaryPosition: nil,
        corridor: DepthCorridorProfile(
            leftClearMeters: 1.1,
            centerClearMeters: 0.8,
            rightClearMeters: 3.1,
            safeBypass: .right,
            unclassifiedBarrier: nil
        )
    )
    let stopConcise = ConciseBriefingFormatter.compose(stopBollardCtx)
    expect(stopConcise == "정지, 볼라드. 오른쪽 열림.", "slashes stripped and stop + open side emitted: \(stopConcise)")

    let moverCtx = NarrationContext(
        primaryLabel: "bicycle",
        primaryNoun: "자전거",
        position: .center,
        distanceMeters: 2.0,
        riskLevel: .critical,
        eventType: .approaching,
        isApproaching: true,
        isCrossing: false,
        isFixedObject: false,
        isStopUrgent: false,
        secondaryNoun: nil,
        secondaryPosition: nil,
        corridor: corridorLeftOpen
    )
    let moverConcise = ConciseBriefingFormatter.compose(moverCtx)
    expect(moverConcise == "정면 자전거 접근 2미터, 왼쪽 열림.", "concise approaching mover phrasing: \(moverConcise)")

    expect(ConciseBriefingFormatter.signal(.red) == "적색 신호, 대기.", "concise red signal")
    expect(ConciseBriefingFormatter.signal(.freshGreen).contains("차 소리"), "concise green signal still warns to check traffic sound")
    expect(
        ConciseBriefingFormatter.dropOff(GroundDropOff(distance: 0.9, dropDepth: 0.35, kind: .stairsDown))
            == "정지, 바로 앞 내리막 계단.",
        "concise close stairs drop-off"
    )
    expect(ConciseBriefingFormatter.cameraIssue(.lensCovered) == "렌즈 가림, 확인.", "concise camera occlusion prompt")
    expect(
        ConciseBriefingFormatter.decisionSummary(bypassLeftDecision) == "정면 입간판, 1.8미터, 왼쪽 열림.",
        "concise single-tap decision summary"
    )

    // 4. End-to-end SceneAnalyzer concise mode check.
    let analyzer = SceneAnalyzer(useGenerativeNarration: true)
    let rawSign = RawDetection(
        label: "movable_signage",
        confidence: 0.84,
        bbox: BoundingBox(x1: 210, y1: 420, x2: 390, y2: 780)
    )
    let firstFrame = analyzer.analyze([rawSign], frameSize: CGSize(width: 600, height: 1000), now: 10.0, briefingStyle: .concise)
    let secondFrame = analyzer.analyze([rawSign], frameSize: CGSize(width: 600, height: 1000), now: 10.25, briefingStyle: .concise)
    let thirdFrame = analyzer.analyze([rawSign], frameSize: CGSize(width: 600, height: 1000), now: 10.50, briefingStyle: .concise)
    let spoken = [firstFrame.voiceGuide, secondFrame.voiceGuide, thirdFrame.voiceGuide].first { !$0.isEmpty } ?? ""
    expect(spoken.contains("정면 입간판"), "SceneAnalyzer emits concise keyword briefing when confirmed, got '\(spoken)'")
    expect(!spoken.contains("놓여 있어요"), "SceneAnalyzer concise mode omits verbose predicate, got '\(spoken)'")
}

private func makeTest420fBuffer(width: Int, height: Int, lumaAt: (Int, Int) -> UInt8) -> CVPixelBuffer? {
    var buffer: CVPixelBuffer?
    let attrs = [kCVPixelBufferIOSurfacePropertiesKey: [:] as [CFString: Any]] as CFDictionary
    guard CVPixelBufferCreate(
        kCFAllocatorDefault,
        width,
        height,
        kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
        attrs,
        &buffer
    ) == kCVReturnSuccess, let buffer else {
        return nil
    }
    CVPixelBufferLockBaseAddress(buffer, [])
    defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
    guard let yBase = CVPixelBufferGetBaseAddressOfPlane(buffer, 0) else { return nil }
    let yRowBytes = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0)
    let yPtr = yBase.assumingMemoryBound(to: UInt8.self)
    for y in 0..<height {
        for x in 0..<width {
            yPtr[y * yRowBytes + x] = lumaAt(x, y)
        }
    }
    if let uvBase = CVPixelBufferGetBaseAddressOfPlane(buffer, 1) {
        let uvHeight = CVPixelBufferGetHeightOfPlane(buffer, 1)
        let uvRowBytes = CVPixelBufferGetBytesPerRowOfPlane(buffer, 1)
        memset(uvBase, 128, uvHeight * uvRowBytes)
    }
    return buffer
}

private func makeTestBGRABuffer(
    width: Int,
    height: Int,
    rgbAt: (Int, Int) -> (r: UInt8, g: UInt8, b: UInt8)
) -> CVPixelBuffer? {
    var buffer: CVPixelBuffer?
    let attrs = [kCVPixelBufferIOSurfacePropertiesKey: [:] as [CFString: Any]] as CFDictionary
    guard CVPixelBufferCreate(
        kCFAllocatorDefault,
        width,
        height,
        kCVPixelFormatType_32BGRA,
        attrs,
        &buffer
    ) == kCVReturnSuccess, let buffer else {
        return nil
    }
    CVPixelBufferLockBaseAddress(buffer, [])
    defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
    guard let base = CVPixelBufferGetBaseAddress(buffer) else { return nil }
    let rowBytes = CVPixelBufferGetBytesPerRow(buffer)
    let ptr = base.assumingMemoryBound(to: UInt8.self)
    for y in 0..<height {
        for x in 0..<width {
            let rgb = rgbAt(x, y)
            let offset = y * rowBytes + x * 4
            ptr[offset] = rgb.b
            ptr[offset + 1] = rgb.g
            ptr[offset + 2] = rgb.r
            ptr[offset + 3] = 255
        }
    }
    return buffer
}
