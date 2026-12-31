import CoreGraphics
import CoreImage
import Foundation

func runFieldFeedbackAndPipelineTests() {
    // 1. 34-class index parity with ObjectDetector thresholds
    expect(FieldFeedbackRecorder.orderedClassNames.count == 34, "field recorder: 34 ordered classes")
    expect(
        Set(FieldFeedbackRecorder.orderedClassNames) == Set(ObjectDetector.classConfidenceThresholds.keys),
        "field recorder: orderedClassNames matches ObjectDetector 34-class keys"
    )
    expect(FieldFeedbackRecorder.classIndex(for: "person") == 0, "field recorder: person is class 0")
    expect(FieldFeedbackRecorder.classIndex(for: "bollard") == 12, "field recorder: bollard is class 12")
    expect(FieldFeedbackRecorder.classIndex(for: "potted_plant") == 16, "field recorder: potted_plant is class 16")
    expect(FieldFeedbackRecorder.classIndex(for: "traffic_cone") == 28, "field recorder: traffic_cone is class 28")
    expect(FieldFeedbackRecorder.classIndex(for: "trash_bin") == 30, "field recorder: trash_bin is class 30")
    expect(FieldFeedbackRecorder.classIndex(for: "crosswalk") == 31, "field recorder: crosswalk is class 31")
    expect(FieldFeedbackRecorder.classIndex(for: "door") == 32, "field recorder: door is class 32")
    expect(FieldFeedbackRecorder.classIndex(for: "stairs") == 33, "field recorder: stairs is class 33")

    // 2. Normalized YOLO label formatting
    let raw = RawDetection(
        label: "bollard",
        confidence: 0.81234,
        bbox: BoundingBox(x1: 270, y1: 480, x2: 540, y2: 960)
    )
    let boxRecord = FieldFeedbackRecorder.makeRawBoxRecord(raw, frameWidth: 1080, frameHeight: 1920)
    expect(boxRecord.classIndex == 12, "yolo box: class index 12")
    expect(abs(boxRecord.yoloXYWHNormalized[0] - 0.375) < 1e-6, "yolo box: cx = 0.375")
    expect(abs(boxRecord.yoloXYWHNormalized[1] - 0.375) < 1e-6, "yolo box: cy = 0.375")
    expect(abs(boxRecord.yoloXYWHNormalized[2] - 0.250) < 1e-6, "yolo box: w = 0.250")
    expect(abs(boxRecord.yoloXYWHNormalized[3] - 0.250) < 1e-6, "yolo box: h = 0.250")
    let yoloLine = FieldFeedbackRecorder.formatYOLOLabels(for: [boxRecord])
    expect(yoloLine == "12 0.375000 0.375000 0.250000 0.250000\n", "yolo box: formatted Ultralytics .txt line")

    // 3. Consolidated LiveUIState & LiveGuidanceBox deterministic Equatable diffing
    let boxA = LiveGuidanceBox(
        rect: CGRect(x: 0.25, y: 0.40, width: 0.20, height: 0.30),
        riskScore: 82,
        label: "볼라드 / 차단봉",
        positionLabel: "정면",
        distanceText: "1.4m"
    )
    let boxB = LiveGuidanceBox(
        rect: CGRect(x: 0.25, y: 0.40, width: 0.20, height: 0.30),
        riskScore: 82,
        label: "볼라드 / 차단봉",
        positionLabel: "정면",
        distanceText: "1.4m"
    )
    expect(boxA == boxB && boxA.id == boxB.id, "LiveGuidanceBox: identical detections equate without UUID churn")

    var uiState = LiveUIState.initial
    uiState.isRunning = true
    uiState.riskScore = 82
    uiState.boxes = [boxA]
    uiState.decision = GuidanceDecision(
        action: .bypassRight,
        reason: .hazard,
        subject: "볼라드 / 차단봉",
        position: .center,
        distance: 1.4
    )
    let hint = SceneQACoordinator.sensorHint(from: uiState)
    expect(hint?.contains("정면 볼라드 / 차단봉 1.4m") == true, "SceneQACoordinator: builds sensor hint from LiveUIState")
    uiState.clearPerceptionOverlays(resetDecisionToStarting: true)
    expect(!uiState.isRunning && uiState.boxes.isEmpty && uiState.decision == .starting, "LiveUIState: clearPerceptionOverlays resets fields")

    // 4. TextReadingCoordinator formatting & duplicate suppression
    let emptySpoken = TextReadingCoordinator.formatSpokenGuide(detectedText: "", notes: "")
    expect(emptySpoken == "현재 화면에서 읽을 수 있는 문자를 찾지 못했습니다.", "TextReadingCoordinator: empty OCR fallback message")
    let textCoord = TextReadingCoordinator()
    expect(textCoord.shouldSpeakConfirmedText("약국", notes: "") == true, "TextReadingCoordinator: speaks fresh OCR text")
    expect(textCoord.shouldSpeakConfirmedText("약국", notes: "") == false, "TextReadingCoordinator: suppresses immediate duplicate")

    // 5. Rolling ~3s buffer, FIFO disk eviction, tag refinement, and POSIX ustar .tar round-trip
    let tempRoot = FileManager.default.temporaryDirectory
        .appendingPathComponent("gilnun_field_tests_\(UUID().uuidString)", isDirectory: true)
    defer { try? FileManager.default.removeItem(at: tempRoot) }

    let recorder = FieldFeedbackRecorder(
        rootDirectory: tempRoot.appendingPathComponent("reports", isDirectory: true),
        maxSavedReports: 2,
        windowDuration: 3.0,
        keyframeInterval: 0.5,
        maxBufferedFrames: 10,
        maxBufferedKeyframes: 4
    )
    let sampleImage = CIImage(color: CIColor(red: 0.2, green: 0.4, blue: 0.7))
        .cropped(to: CGRect(x: 0, y: 0, width: 360, height: 640))
    let sampleDecision = GuidanceDecision(
        action: .bypassRight,
        reason: .hazard,
        subject: "볼라드 / 차단봉",
        position: .center,
        distance: 1.5
    )
    var sampleResult = LiveSceneResult(voiceGuide: "오른편으로 비켜 가세요", voiceUrgency: .high, detections: [])
    sampleResult.sentences = [SpokenSentence(text: "오른편으로 비켜 가세요", pan: 0)]

    // Feed 5 frames across 4.0 seconds (t = 10.0, 11.0, 12.0, 13.0, 13.6); t=10.0 should prune (> 3.0s old at 13.6)
    for t in [10.0, 11.0, 12.0, 13.0, 13.6] {
        recorder.recordLiveFrame(
            frame: sampleImage,
            frameSize: CGSize(width: 1080, height: 1920),
            capturedAt: t,
            now: t,
            rawDetections: [raw],
            result: sampleResult,
            decision: sampleDecision,
            pedestrianSignal: nil,
            brailleMask: .empty,
            budget: PerformanceLevel.full.budget
        )
    }

    let first = recorder.captureReport(
        tag: .general,
        mode: "live",
        latestGuide: "오른편으로 비켜 가세요",
        fallbackSnapshot: sampleImage,
        now: 13.6,
        createdAt: Date(timeIntervalSince1970: 1_800_000_001),
        appVersion: "1.0 (15)"
    )
    expect(first != nil, "field recorder: writes report bundle")
    if let first {
        // t=10.0 was 3.6s before 13.6 (> 3.0s window), so only [11.0, 12.0, 13.0, 13.6] remain
        expect(first.frames.count == 4, "field recorder: prunes frames older than 3s window (got \(first.frames.count))")
        expect(first.frames.last?.relativeOffsetSeconds == 0, "field recorder: latest frame offset is 0.0s")
        expect(recorder.updateTag(reportID: first.reportID, to: .falsePositive), "field recorder: retags saved report to falsePositive")
    }

    // Add 2 more reports to verify FIFO cap (`maxSavedReports = 2` evicts the oldest report)
    _ = recorder.captureReport(
        tag: .falseNegative,
        mode: "live",
        latestGuide: "",
        fallbackSnapshot: sampleImage,
        now: 13.8,
        createdAt: Date(timeIntervalSince1970: 1_800_000_010),
        appVersion: "1.0 (15)"
    )
    _ = recorder.captureReport(
        tag: .falsePositive,
        mode: "live",
        latestGuide: "",
        fallbackSnapshot: sampleImage,
        now: 14.0,
        createdAt: Date(timeIntervalSince1970: 1_800_000_020),
        appVersion: "1.0 (15)"
    )

    let inv = recorder.inventory()
    expect(inv.totalCount == 2, "field recorder: enforces maxSavedReports=2 FIFO cap (got \(inv.totalCount))")
    expect(inv.falseNegativeCount == 1 && inv.falsePositiveCount == 1, "field recorder: tracks FP/FN inventory counts")

    // Export POSIX ustar .tar archive and verify round-trip readability
    do {
        let tarURL = try recorder.exportTarArchive(
            outputDirectory: tempRoot,
            now: Date(timeIntervalSince1970: 1_800_000_030)
        )
        let tarData = try Data(contentsOf: tarURL)
        expect(tarData.count % 512 == 0 && tarData.count >= 2048, "tar archiver: 512-byte block aligned")
        let unpacked = FieldReportTarArchiver.readArchive(tarData)
        let paths = unpacked.map(\.path)
        expect(paths.contains { $0.hasSuffix("/manifest.json") }, "tar archiver: contains manifest.json")
        expect(paths.contains { $0.hasSuffix("/frame_latest.txt") }, "tar archiver: contains frame_latest.txt")
    } catch {
        expect(false, "tar archiver failed: \(error)")
    }

    recorder.clearAllReports()
    expect(recorder.inventory().totalCount == 0, "field recorder: clearAllReports empties inventory")
}
