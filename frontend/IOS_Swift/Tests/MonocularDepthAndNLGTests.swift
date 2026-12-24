import CoreGraphics
import CoreImage
import Foundation

/// Tests the On-Device Monocular Depth (`Depth Anything V2 Small` Core ML) pipeline,
/// LiDAR hole-filling fusion, unclassified wall/glass-door/dark-obstacle detection,
/// left/right safe bypass corridor selection, and Generative Contextual Korean NLG diversity.
func runMonocularDepthAndNLGTests(depthModelURL: URL, repoRoot: URL) {
    let gw = MonocularDepthField.defaultGridWidth
    let gh = MonocularDepthField.defaultGridHeight

    // 1. Open street + right-side obstacle + left-side clear corridor -> recommends `.left` bypass
    var rightBlockedGrid = [Float](repeating: 0, count: gw * gh)
    for r in 0..<gh {
        let v = Double(r) / Double(gh - 1)
        // Smooth perspective ground gradient from far (`0.08` at top) to near (`0.88` at bottom)
        let baseGround = Float(0.08 + 0.80 * pow(v, 1.8))
        for c in 0..<gw {
            let u = Double(c) / Double(gw - 1)
            var d = baseGround
            // Obstacle blocking center-right (`u in 0.42...0.95`, `v in 0.25...0.72`) at ~1.7m (`d = 0.65`)
            if u >= 0.42 && u <= 0.95 && v >= 0.25 && v <= 0.72 {
                d = max(d, 0.65)
            }
            rightBlockedGrid[r * gw + c] = d
        }
    }
    let rightBlockedField = MonocularDepthField(width: gw, height: gh, disparity: rightBlockedGrid)
    var scaleEMA = 1.10
    let cal = rightBlockedField.calibratedDepthMap(
        fusing: nil,
        gravity: (x: 0, y: -0.97, z: -0.22),
        verticalFOVDegrees: 62.0,
        scaleEMA: &scaleEMA
    )
    expect(cal.depthMap.width == gh && cal.depthMap.height == gw, "mono calibration: produces sensor-oriented DepthMap 96x64")

    let frameSize = CGSize(width: 1080, height: 1920)
    let rightCorridor = rightBlockedField.analyzeCorridors(
        scaleFactor: cal.scaleFactor,
        detections: [],
        frameSize: frameSize
    )
    expect(rightCorridor.safeBypass == .left, "mono corridor: center-right obstacle recommends .left bypass, got \(rightCorridor.safeBypass)")
    expect(rightCorridor.leftClearMeters > rightCorridor.rightClearMeters + 0.7, "mono corridor: left clearance (\(rightCorridor.leftClearMeters)m) > right (\(rightCorridor.rightClearMeters)m)")

    // 2. Flat wall / closed glass door blocking the entire center path with ZERO YOLO detections
    var wallGrid = [Float](repeating: 0, count: gw * gh)
    for r in 0..<gh {
        for c in 0..<gw {
            let u = Double(c) / Double(gw - 1)
            // Center and left blocked by a 1.3m wall (`d = 0.82`), right open hallway (`d = 0.22`)
            wallGrid[r * gw + c] = (u < 0.66) ? 0.82 : 0.22
        }
    }
    let wallField = MonocularDepthField(width: gw, height: gh, disparity: wallGrid)
    let wallProfile = wallField.analyzeCorridors(scaleFactor: 1.08, detections: [], frameSize: frameSize)
    expect(
        wallProfile.unclassifiedBarrier?.kind == .wallOrDoor,
        "mono wall detector: catches flat wall/glass door with 0 YOLO boxes, got \(String(describing: wallProfile.unclassifiedBarrier))"
    )
    expect(wallProfile.safeBypass == .right, "mono wall detector: finds open right hallway bypass")

    // SceneAnalyzer announces the unclassified wall after 2-frame temporal confirmation even with 0 YOLO detections
    let genAnalyzer = SceneAnalyzer(
        eventTracker: GuidanceEventTracker(cooldowns: .init(global: 0, object: 0, situation: 0, signature: 0), calmerSpeech: true),
        useGenerativeNarration: true
    )
    let r1 = genAnalyzer.analyze(
        [], frameSize: frameSize, now: 10.0,
        depth: nil, depthIsHardwareLiDAR: false,
        monocularField: wallField, monocularScale: 1.08
    )
    expect(r1.voiceGuide.isEmpty, "unclassified wall: frame 1 waits for temporal confirmation")
    let r2 = genAnalyzer.analyze(
        [], frameSize: frameSize, now: 10.2,
        depth: nil, depthIsHardwareLiDAR: false,
        monocularField: wallField, monocularScale: 1.08
    )
    expect(
        !r2.voiceGuide.isEmpty && (r2.voiceGuide.contains("벽") || r2.voiceGuide.contains("장애물")) && r2.voiceGuide.contains("오른"),
        "unclassified wall: frame 2 speaks barrier + right bypass guidance: \(r2.voiceGuide)"
    )

    // 3. Hardware LiDAR + Monocular hole-filling fusion (dark black car at night returning 0.0 in LiDAR)
    let lidarW = 32
    let lidarH = 24
    var lidarMeters = [Float](repeating: 2.5, count: lidarW * lidarH)
    // Punch a blind-spot hole (`0.0`) covering the inner half of `centerBox` in sensor coordinates
    for r in 6..<18 {
        for c in 10..<22 {
            lidarMeters[r * lidarW + c] = 0.0
        }
    }
    let holeyLiDAR = DepthMap(
        width: lidarW,
        height: lidarH,
        meters: lidarMeters,
        intrinsics: DepthIntrinsics(fx: 28, fy: 28, cx: 16, cy: 12)
    )
    var uniformMono = [Float](repeating: 0.44, count: gw * gh)
    // Closer dark obstacle in upright center (`d = 0.72` -> ~1.53m when `0.44` anchors to `2.5m`, `k = 1.10`)
    for r in 32..<64 {
        for c in 20..<44 {
            uniformMono[r * gw + c] = 0.72
        }
    }
    let darkCarField = MonocularDepthField(width: gw, height: gh, disparity: uniformMono)
    var lidarScale = 1.10
    let fused = darkCarField.calibratedDepthMap(fusing: holeyLiDAR, gravity: nil, scaleEMA: &lidarScale).depthMap
    let centerBox = BoundingBox(x1: 420, y1: 760, x2: 660, y2: 1180)
    expect(holeyLiDAR.distance(to: centerBox, uprightFrameSize: frameSize) == nil, "LiDAR blind spot: raw holey LiDAR returns nil on dark car")
    if let filledMeters = fused.distance(to: centerBox, uprightFrameSize: frameSize) {
        expect(filledMeters > 1.1 && filledMeters < 2.1, "LiDAR + mono fusion: fills dark car blind-spot hole accurately (\(filledMeters)m)")
    } else {
        expect(false, "LiDAR + mono fusion: expected valid metric reading in filled blind spot")
    }

    // 4. Generative Contextual Korean NLG: anti-repetition diversity across 6 consecutive alerts & LLM safety guardrails
    let nlg = ContextualKoreanNLG()
    var generatedSet = Set<String>()
    for i in 0..<6 {
        let ctx = NarrationContext(
            primaryLabel: "car",
            primaryNoun: "차량",
            position: .center,
            distanceMeters: 2.2,
            riskLevel: .high,
            eventType: .newObject,
            isApproaching: false,
            isCrossing: false,
            isFixedObject: false,
            isStopUrgent: false,
            secondaryNoun: (i % 2 == 0) ? "입간판" : nil,
            secondaryPosition: (i % 2 == 0) ? .right : nil,
            corridor: rightCorridor
        )
        let line = nlg.compose(ctx)
        expect(line.contains("차량") && (line.contains("왼쪽") || line.contains("왼편")), "contextual NLG[\(i)]: names hazard + open left corridor: \(line)")
        generatedSet.insert(line)
    }
    expect(generatedSet.count == 6, "contextual NLG anti-repetition: produced \(generatedSet.count)/6 distinct natural Korean sentences")

    // Korean Hangul particle check (`차량 -> 이`, `의자 -> 가`, `볼라드 / 차단봉 -> 차단봉/볼라드`)
    expect(ContextualKoreanNLG.subjectParticle(for: "차량") == "이", "Hangul particle: 차량+이")
    expect(ContextualKoreanNLG.subjectParticle(for: "의자") == "가", "Hangul particle: 의자+가")
    expect(!ContextualKoreanNLG.cleanSpokenNoun("볼라드 / 차단봉", turn: 1).contains("/"), "cleanSpokenNoun strips slash alias")

    // Safety validator blocks inverted left/right LLM direction hallucinations
    let leftSafeCtx = NarrationContext(
        primaryLabel: "barricade",
        primaryNoun: "바리케이드",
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
        corridor: rightCorridor // safeBypass == .left
    )
    expect(
        ContextualKoreanNLG.validateLLMOutput("앞에 바리케이드가 있으니 오른쪽으로 비켜 가세요.", context: leftSafeCtx) == nil,
        "LLM safety guardrail: blocks hallucinated right-turn advice when only left corridor is clear"
    )
    expect(
        ContextualKoreanNLG.validateLLMOutput("두 걸음 앞에 바리케이드가 놓여 있으니 비어 있는 왼쪽 길로 돌아가세요.", context: leftSafeCtx) != nil,
        "LLM safety guardrail: accepts grounded natural Korean sentence with matching left bypass"
    )

    // 5. Real Core ML `MonocularDepth.mlmodelc` inference check on a real sidewalk test image
    do {
        let estimator = try MonocularDepthEstimator(compiledModelURL: depthModelURL)
        let imgURL = repoRoot.appendingPathComponent("test_images/Bbox_0099_MP_SEL_011528.jpg")
        if let full = CIImage(contentsOf: imgURL) {
            let cropW = min(full.extent.width, (full.extent.height * 9.0 / 16.0).rounded())
            let portrait = full.cropped(to: CGRect(x: (full.extent.width - cropW) / 2, y: 0, width: cropW, height: full.extent.height))
            let field = try estimator.estimate(in: portrait)
            let skyTop = field.percentileDisparity(uRange: 0.25...0.75, vRange: 0.04...0.18, percentile: 0.5) ?? 1.0
            let nearGround = field.percentileDisparity(uRange: 0.25...0.75, vRange: 0.82...0.96, percentile: 0.5) ?? 0.0
            expect(
                nearGround > skyTop + 0.20,
                "Core ML MonocularDepth real image: near ground disparity (\(nearGround)) > far top (\(skyTop))"
            )
        } else {
            expect(false, "Core ML MonocularDepth test: could not load sample test image")
        }
    } catch {
        expect(false, "Core ML MonocularDepth real model test failed: \(error)")
    }
}
