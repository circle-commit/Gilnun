import CoreGraphics
import Foundation

func runSpotTextAndNavigationTests() {
    let frameSize = CGSize(width: 1080, height: 1920)

    // MARK: - 1. LiveSpotTextParser & LiveSpotTextReader (Korean Bus Numbers vs License Plates + Signs/Doors)

    expect(
        LiveSpotTextParser.isKoreanLicensePlate("서울 74사 1234")
            && LiveSpotTextParser.isKoreanLicensePlate("70자 5812")
            && LiveSpotTextParser.isKoreanLicensePlate("경기71바9012")
            && !LiveSpotTextParser.isKoreanLicensePlate("7016")
            && !LiveSpotTextParser.isKoreanLicensePlate("M6410")
            && !LiveSpotTextParser.isKoreanLicensePlate("종로09"),
        "spot OCR: distinguishes Korean vehicle license plates from transit route numbers"
    )

    expect(
        LiveSpotTextParser.extractBusRouteNumber(from: ["HYUNDAI", "서울 74사 1234", "저상"]) == nil,
        "spot OCR: rejects bus rear/front license plate when no route sign is visible"
    )
    expect(
        LiveSpotTextParser.extractBusRouteNumber(from: ["서울 74사 1234", "7016번"]) == "7016",
        "spot OCR: skips license plate and extracts city bus route 7016"
    )
    expect(
        LiveSpotTextParser.extractBusRouteNumber(from: ["광역 M6410"]) == "M6410"
            && LiveSpotTextParser.extractBusRouteNumber(from: ["심야 N13"]) == "N13"
            && LiveSpotTextParser.extractBusRouteNumber(from: ["마을 종로 9번"]) == "종로09",
        "spot OCR: extracts metropolitan (M6410), night (N13), and district village (종로09) bus routes"
    )

    let centerBox = BoundingBox(x1: 340, y1: 520, x2: 740, y2: 1280)
    let busMatch = LiveSpotTextParser.parse(
        objectLabel: "bus",
        position: .center,
        bbox: centerBox,
        rawLines: ["70자 5812", "272"]
    )
    expect(
        busMatch?.displayBadge == "272번 버스"
            && busMatch?.naturalSpeech == "정면 버스는 272번이에요."
            && busMatch?.conciseSpeech == "정면 272번 버스.",
        "spot OCR: formats natural and concise Korean bus route announcements"
    )

    let signMatch = LiveSpotTextParser.parse(
        objectLabel: "traffic_sign",
        position: .right,
        bbox: centerBox,
        rawLines: ["서울특별시청", "보행자 우회"]
    )
    expect(
        signMatch?.displayBadge == "표지판 · 보행자 우회"
            && signMatch?.naturalSpeech == "표지판 안내, 보행자 우회.",
        "spot OCR: prioritizes actionable pedestrian keywords on street signs"
    )

    let doorMatch = LiveSpotTextParser.parse(
        objectLabel: "door",
        position: .center,
        bbox: centerBox,
        rawLines: ["OPEN 09:00", "24시 약국"]
    )
    expect(
        doorMatch?.displayBadge == "출입문 · 24시 약국"
            && doorMatch?.conciseSpeech == "출입문, 24시 약국.",
        "spot OCR: prioritizes pharmacy/entrance keywords on door ROIs"
    )

    let spotReader = LiveSpotTextReader()
    let busDet = SceneDetection(
        label: "bus",
        koreanLabel: "버스",
        confidence: 0.84,
        bbox: centerBox,
        frameWidth: 1080,
        position: .center,
        areaRatio: 0.14,
        verticalRatio: 0.67
    )
    let firstRead = spotReader.recordRecognizedLines(["7016"], for: busDet, canSpeak: true, now: 10.0)
    expect(firstRead.shouldSpeak && firstRead.commit != nil, "spot reader: speaks new bus route immediately")
    let duplicateRead = spotReader.recordRecognizedLines(["7016"], for: busDet, canSpeak: true, now: 15.0)
    expect(
        !duplicateRead.shouldSpeak && duplicateRead.match?.displayBadge == "7016번 버스",
        "spot reader: holds display badge while suppressing duplicate speech within 22s cooldown"
    )
    if let commit = firstRead.commit {
        spotReader.rollback(commit)
    }
    let afterRollback = spotReader.recordRecognizedLines(["7016"], for: busDet, canSpeak: true, now: 16.0)
    expect(afterRollback.shouldSpeak, "spot reader: rollback restores speech when utterance was dropped")

    // MARK: - 2. BrailleBlockTracker Curvature / Turn Coaching

    func makeBrailleMask(nearCols: Range<Int>, forwardCols: Range<Int>) -> BrailleMask {
        var mask = BrailleMask.empty
        for row in 32..<56 {
            for col in forwardCols {
                mask.cells[row * BrailleMask.columns + col] = true
            }
        }
        for row in 56..<80 {
            for col in nearCols {
                mask.cells[row * BrailleMask.columns + col] = true
            }
        }
        return mask
    }

    let straightBraille = makeBrailleMask(nearCols: 20..<25, forwardCols: 20..<25)
    let rightTurnBraille = makeBrailleMask(nearCols: 18..<23, forwardCols: 29..<34)
    let leftTurnBraille = makeBrailleMask(nearCols: 20..<25, forwardCols: 9..<14)

    expect(BrailleBlockTracker.pathTrend(of: straightBraille) == .straight, "braille trend: straight band stays .straight")
    expect(BrailleBlockTracker.pathTrend(of: rightTurnBraille) == .curvingRight, "braille trend: forward shift +11 cols detects .curvingRight")
    expect(BrailleBlockTracker.pathTrend(of: leftTurnBraille) == .curvingLeft, "braille trend: forward shift -11 cols detects .curvingLeft")
    expect(
        ConciseBriefingFormatter.braille(.center, trend: .curvingRight) == "점자블록 오른쪽 꺾임."
            && ConciseBriefingFormatter.braille(.center, trend: .curvingLeft) == "점자블록 왼쪽 꺾임."
            && ConciseBriefingFormatter.braille(.center, trend: .straight) == "정면 점자블록.",
        "braille concise formatter: formats straight and turning tactile paths"
    )

    let brailleTracker = BrailleBlockTracker()
    _ = brailleTracker.update(straightBraille, now: 1.0, canSpeak: true)
    _ = brailleTracker.update(straightBraille, now: 1.2, canSpeak: true)
    let straightMsg = brailleTracker.update(straightBraille, now: 1.4, canSpeak: true)
    expect(straightMsg == "앞에 점자블록이 있어요.", "braille tracker: straight path keeps standard message")

    _ = brailleTracker.update(rightTurnBraille, now: 6.0, canSpeak: true)
    _ = brailleTracker.update(rightTurnBraille, now: 6.2, canSpeak: true)
    let turnMsg = brailleTracker.update(rightTurnBraille, now: 6.4, canSpeak: true)
    expect(
        turnMsg == "점자블록이 오른쪽으로 꺾여 이어져요.",
        "braille tracker: announces tactile right-turn corner ahead, got \(String(describing: turnMsg))"
    )

    // MARK: - 3. 34-Class NavigationLandmarkTracker (`crosswalk`, `door`, `stairs`), Decision & Offline Q&A

    expect(
        FieldFeedbackRecorder.classIndex(for: "crosswalk") == 31
            && FieldFeedbackRecorder.classIndex(for: "door") == 32
            && FieldFeedbackRecorder.classIndex(for: "stairs") == 33,
        "field recorder: maps v4 navigation classes to indices 31..33 while keeping 31-class v3 parity"
    )

    let landmarkTracker = NavigationLandmarkTracker()
    let crosswalkRaw = RawDetection(
        label: "crosswalk",
        confidence: 0.78,
        bbox: BoundingBox(x1: 120, y1: 1080, x2: 960, y2: 1840)
    )
    let cwFrame1 = landmarkTracker.update(
        rawDetections: [crosswalkRaw],
        frameSize: frameSize,
        depth: nil,
        monocularField: nil,
        monocularScale: 1.0,
        hasLiDARDropOff: false,
        hasActiveSignal: false,
        briefingStyle: .natural,
        canSpeak: true,
        now: 10.0
    )
    expect(cwFrame1.spokenMessage == nil, "landmark tracker: waits 2 consecutive frames before confirming crosswalk")

    let cwFrame2 = landmarkTracker.update(
        rawDetections: [crosswalkRaw],
        frameSize: frameSize,
        depth: nil,
        monocularField: nil,
        monocularScale: 1.0,
        hasLiDARDropOff: false,
        hasActiveSignal: false,
        briefingStyle: .natural,
        canSpeak: true,
        now: 10.2
    )
    expect(
        cwFrame2.spokenMessage?.contains("횡단보도") == true && cwFrame2.visualStairs == nil,
        "landmark tracker: announces unsignalized crosswalk on frame 2"
    )
    let openCorridor = DepthCorridorProfile(
        leftClearMeters: 3.4,
        centerClearMeters: 3.2,
        rightClearMeters: 3.5,
        safeBypass: .left,
        unclassifiedBarrier: nil
    )
    var cwDecisionInput = GuidanceDecisionInput(
        result: .empty,
        signal: nil,
        viewIssue: nil,
        visualStairs: cwFrame2.visualStairs
    )
    cwDecisionInput.corridor = openCorridor
    let cwDecision = GuidanceDecisionResolver.resolve(cwDecisionInput)
    expect(
        cwDecision.action == .proceed,
        "landmark decision: crosswalk never triggers false obstacle bypassLeft/bypassRight, got \(cwDecision)"
    )

    // Signalized crosswalk suppresses redundant crosswalk announcement while keeping Q&A detection.
    landmarkTracker.reset()
    _ = landmarkTracker.update(
        rawDetections: [crosswalkRaw],
        frameSize: frameSize,
        depth: nil,
        monocularField: nil,
        monocularScale: 1.0,
        hasLiDARDropOff: false,
        hasActiveSignal: true,
        briefingStyle: .natural,
        canSpeak: true,
        now: 20.0
    )
    let signalizedCW = landmarkTracker.update(
        rawDetections: [crosswalkRaw],
        frameSize: frameSize,
        depth: nil,
        monocularField: nil,
        monocularScale: 1.0,
        hasLiDARDropOff: false,
        hasActiveSignal: true,
        briefingStyle: .natural,
        canSpeak: true,
        now: 20.2
    )
    expect(
        signalizedCW.spokenMessage == nil && signalizedCW.sceneDetections.first?.label == "crosswalk",
        "landmark tracker: stays quiet when PedestrianSignalTracker is already active"
    )

    // Distant vs close visual `stairs` on non-LiDAR iPhones
    landmarkTracker.reset()
    let farStairsRaw = RawDetection(
        label: "stairs",
        confidence: 0.81,
        bbox: BoundingBox(x1: 320, y1: 860, x2: 760, y2: 1420) // area ~ 0.119, verticalRatio ~ 0.74
    )
    _ = landmarkTracker.update(
        rawDetections: [farStairsRaw],
        frameSize: frameSize,
        depth: nil,
        monocularField: nil,
        monocularScale: 1.0,
        hasLiDARDropOff: false,
        hasActiveSignal: false,
        briefingStyle: .natural,
        canSpeak: true,
        now: 30.0
    )
    let farStairsUpdate = landmarkTracker.update(
        rawDetections: [farStairsRaw],
        frameSize: frameSize,
        depth: nil,
        monocularField: nil,
        monocularScale: 1.0,
        hasLiDARDropOff: false,
        hasActiveSignal: false,
        briefingStyle: .natural,
        canSpeak: true,
        now: 30.2
    )
    expect(
        farStairsUpdate.visualStairs?.isImmediateStop == false,
        "visual stairs: mid-distance stairs without LiDAR triggers caution rather than immediate stop"
    )
    let farStairsDecision = GuidanceDecisionResolver.resolve(
        GuidanceDecisionInput(result: .empty, signal: nil, viewIssue: nil, visualStairs: farStairsUpdate.visualStairs)
    )
    expect(
        farStairsDecision.action == .slowDown
            && farStairsDecision.tone == .caution
            && GuidanceDecisionCopy.badge(for: farStairsDecision) == "계단 주의",
        "visual stairs decision: mid-distance stairs resolves to .slowDown + '계단 주의' badge, got \(farStairsDecision)"
    )

    landmarkTracker.reset()
    let closeStairsRaw = RawDetection(
        label: "stairs",
        confidence: 0.86,
        bbox: BoundingBox(x1: 140, y1: 980, x2: 940, y2: 1860) // area ~ 0.34, verticalRatio ~ 0.969
    )
    _ = landmarkTracker.update(
        rawDetections: [closeStairsRaw],
        frameSize: frameSize,
        depth: nil,
        monocularField: nil,
        monocularScale: 1.0,
        hasLiDARDropOff: false,
        hasActiveSignal: false,
        briefingStyle: .concise,
        canSpeak: true,
        now: 40.0
    )
    let closeStairsUpdate = landmarkTracker.update(
        rawDetections: [closeStairsRaw],
        frameSize: frameSize,
        depth: nil,
        monocularField: nil,
        monocularScale: 1.0,
        hasLiDARDropOff: false,
        hasActiveSignal: false,
        briefingStyle: .concise,
        canSpeak: true,
        now: 40.2
    )
    let closeStairsDecision = GuidanceDecisionResolver.resolve(
        GuidanceDecisionInput(result: .empty, signal: nil, viewIssue: nil, visualStairs: closeStairsUpdate.visualStairs)
    )
    expect(
        closeStairsUpdate.visualStairs?.isImmediateStop == true
            && closeStairsUpdate.spokenMessage == "정지, 바로 앞 계단."
            && closeStairsDecision.action == .stop
            && GuidanceDecisionCopy.badge(for: closeStairsDecision) == "계단 정지",
        "visual stairs close: escalates to immediate .stop on non-LiDAR devices"
    )

    // Door detection + Offline Scene QA answers for `door`, `stairs`, and unsignalized `crosswalk`
    landmarkTracker.reset()
    let doorRaw = RawDetection(
        label: "door",
        confidence: 0.79,
        bbox: BoundingBox(x1: 380, y1: 420, x2: 720, y2: 1520)
    )
    _ = landmarkTracker.update(
        rawDetections: [doorRaw],
        frameSize: frameSize,
        depth: nil,
        monocularField: nil,
        monocularScale: 1.0,
        hasLiDARDropOff: false,
        hasActiveSignal: false,
        briefingStyle: .natural,
        canSpeak: true,
        now: 50.0
    )
    let doorUpdate = landmarkTracker.update(
        rawDetections: [doorRaw],
        frameSize: frameSize,
        depth: nil,
        monocularField: nil,
        monocularScale: 1.0,
        hasLiDARDropOff: false,
        hasActiveSignal: false,
        briefingStyle: .natural,
        canSpeak: true,
        now: 50.2
    )
    expect(doorUpdate.spokenMessage == "정면에 출입문이 보여요.", "landmark tracker: announces confirmed entrance door")

    let doorQAAnswer = OnDeviceSceneSummarizer.answerQuestion(
        question: "앞에 출입문 어디 있어?",
        detections: doorUpdate.sceneDetections
    )
    expect(
        doorQAAnswer.contains("정면에 출입문이 감지돼요"),
        "offline QA: answers entrance door query from v4 landmark detection: \(doorQAAnswer)"
    )
    let stairsQAAnswer = OnDeviceSceneSummarizer.answerQuestion(
        question: "앞에 계단 있어?",
        detections: farStairsUpdate.sceneDetections,
        dropOff: nil
    )
    expect(
        stairsQAAnswer.contains("계단이 감지돼요"),
        "offline QA: answers stairs query on non-LiDAR device using visual stairs detection: \(stairsQAAnswer)"
    )
    let crosswalkQAAnswer = OnDeviceSceneSummarizer.answerQuestion(
        question: "횡단보도 있어?",
        detections: cwFrame2.sceneDetections,
        signalState: nil
    )
    expect(
        crosswalkQAAnswer.contains("횡단보도가 감지되지만 보행 신호등은 보이지 않아요"),
        "offline QA: warns about unsignalized crosswalk when no traffic light is visible: \(crosswalkQAAnswer)"
    )

    // MARK: - 4. LiveNightTorchController (Low-Beam Deadband + Instant Pocket/Thermal Shutoff)

    let torch = LiveNightTorchController()
    let t0 = torch.evaluate(
        meanLuma: 14.0,
        isFrameOccluded: false,
        activeViewIssue: nil,
        allowAutoTorch: true,
        isUserEnabled: true,
        briefingStyle: .natural,
        now: 100.0
    )
    expect(t0.desiredTorchLevel == nil && !t0.didChange, "night torch: waits 2.0s of darkness before turning on")

    let t1 = torch.evaluate(
        meanLuma: 15.0,
        isFrameOccluded: false,
        activeViewIssue: nil,
        allowAutoTorch: true,
        isUserEnabled: true,
        briefingStyle: .natural,
        now: 102.1
    )
    expect(
        t1.desiredTorchLevel == LiveNightTorchController.lowBeamTorchLevel
            && t1.didChange
            && t1.spokenNotice == "어두워서 야간 보조등을 켰어요.",
        "night torch: activates 0.35 low-beam torch after 2.0s of dark walking"
    )

    // Ground reflection raises meanLuma to ~38..48 -> deadband (< 72) must prevent oscillation!
    let tReflected = torch.evaluate(
        meanLuma: 42.0,
        isFrameOccluded: false,
        activeViewIssue: nil,
        allowAutoTorch: true,
        isUserEnabled: true,
        briefingStyle: .natural,
        now: 106.5
    )
    expect(
        tReflected.desiredTorchLevel == LiveNightTorchController.lowBeamTorchLevel && !tReflected.didChange,
        "night torch: anti-oscillation deadband keeps torch steady under its own ground reflection"
    )

    // Putting phone in pocket / covering lens shuts off in 0.0s!
    let tPocket = torch.evaluate(
        meanLuma: 4.0,
        isFrameOccluded: true,
        activeViewIssue: .lensCovered,
        allowAutoTorch: true,
        isUserEnabled: true,
        briefingStyle: .natural,
        now: 106.7
    )
    expect(
        tPocket.desiredTorchLevel == nil && tPocket.didChange,
        "night torch: shuts off in 0s when lens is covered or phone enters a pocket"
    )

    // Re-enter dark alley, then walk under bright streetlamp (>= 72 luma sustained 3.5s) -> turns off cleanly
    _ = torch.evaluate(
        meanLuma: 12.0,
        isFrameOccluded: false,
        activeViewIssue: nil,
        allowAutoTorch: true,
        isUserEnabled: true,
        briefingStyle: .concise,
        now: 110.0
    )
    let tReOn = torch.evaluate(
        meanLuma: 12.0,
        isFrameOccluded: false,
        activeViewIssue: nil,
        allowAutoTorch: true,
        isUserEnabled: true,
        briefingStyle: .concise,
        now: 112.2
    )
    expect(tReOn.desiredTorchLevel == LiveNightTorchController.lowBeamTorchLevel, "night torch: turns back on once uncovered in dark")

    _ = torch.evaluate(
        meanLuma: 84.0,
        isFrameOccluded: false,
        activeViewIssue: nil,
        allowAutoTorch: true,
        isUserEnabled: true,
        briefingStyle: .concise,
        now: 115.0
    )
    let tBrightOff = torch.evaluate(
        meanLuma: 85.0,
        isFrameOccluded: false,
        activeViewIssue: nil,
        allowAutoTorch: true,
        isUserEnabled: true,
        briefingStyle: .concise,
        now: 118.6
    )
    expect(
        tBrightOff.desiredTorchLevel == nil && tBrightOff.didChange,
        "night torch: turns off cleanly after 3.5s under bright ambient lighting"
    )
}
