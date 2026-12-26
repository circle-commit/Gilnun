import CoreGraphics
import Foundation

// MARK: - LiDAR Ground Drop-Off & Descending Stairs Detection

func runDropOffTests() {
    runDropOffGeometryTests()
    runDropOffTrackerAndRollbackTests()
    runDropOffAnalyzerAndHapticTests()
}

private let dropIntrinsics = DepthIntrinsics(fx: 250, fy: 250, cx: 160, cy: 90)

/// Ray-traces a piecewise longitudinal terrain profile `floorDepthBelowCamera(ahead, across)`
/// (positive meters below the phone, e.g. `1.20` for flat ground at chest height) into a 320x180
/// sensor-oriented LiDAR `DepthMap`.
///
/// Steps along each pixel's 3D ray so vertical step risers, occlusion shadows behind cliff edges,
/// sloped wheelchair ramps, and ascending stairs are rendered with true perspective occlusion.
private func renderTerrain(
    pitchDownDegrees: Double,
    intrinsics: DepthIntrinsics? = dropIntrinsics,
    floorBelowCamera: (_ ahead: Double, _ across: Double) -> Double
) -> (depth: DepthMap, gravity: (x: Double, y: Double, z: Double)) {
    let width = 320
    let height = 180
    let angle = pitchDownDegrees * .pi / 180.0
    let down = (x: 0.0, y: -cos(angle), z: -sin(angle))
    let lookDown = -down.z
    let fwdLen = (1.0 - lookDown * lookDown).squareRoot()
    let forward = (
        x: -lookDown * down.x / fwdLen,
        y: -lookDown * down.y / fwdLen,
        z: (-1.0 - lookDown * down.z) / fwdLen
    )
    let side = (
        x: forward.y * down.z - forward.z * down.y,
        y: forward.z * down.x - forward.x * down.z,
        z: forward.x * down.y - forward.y * down.x
    )

    var meters = [Float](repeating: 0, count: width * height)
    for row in 0..<height {
        for column in 0..<width {
            let rayX = (Double(column) + 0.5 - dropIntrinsics.cx) / dropIntrinsics.fx
            let rayY = (Double(row) + 0.5 - dropIntrinsics.cy) / dropIntrinsics.fy
            let ray = (x: -rayY, y: -rayX, z: -1.0)
            let rateAhead = ray.x * forward.x + ray.y * forward.y + ray.z * forward.z
            let rateAcross = ray.x * side.x + ray.y * side.y + ray.z * side.z
            let rateUp = -(ray.x * down.x + ray.y * down.y + ray.z * down.z)

            guard rateAhead > 0.05, rateUp < -0.02 else { continue }

            // March along camera-z depth `z` in 2 cm steps with linear refinement on hit.
            var hitZ: Double?
            var prevZ = 0.20
            var prevAbove = true
            var z = 0.22
            while z <= 5.0 {
                let ahead = rateAhead * z
                let across = rateAcross * z
                let rayYHeight = rateUp * z
                let terrainY = -floorBelowCamera(ahead, across)
                if rayYHeight <= terrainY {
                    if prevAbove {
                        let prevAhead = rateAhead * prevZ
                        let prevAcross = rateAcross * prevZ
                        let prevTerrainY = -floorBelowCamera(prevAhead, prevAcross)
                        let prevDiff = rateUp * prevZ - prevTerrainY
                        let currDiff = terrainY - rayYHeight
                        let frac = (prevDiff + currDiff) > 1e-6 ? prevDiff / (prevDiff + currDiff) : 0.5
                        hitZ = prevZ + frac * (z - prevZ)
                    } else {
                        hitZ = z
                    }
                    break
                }
                prevZ = z
                prevAbove = true
                z += 0.02
            }
            if let hitZ {
                meters[row * width + column] = Float(hitZ)
            }
        }
    }
    return (DepthMap(width: width, height: height, meters: meters, intrinsics: intrinsics), down)
}

private func runDropOffGeometryTests() {
    // 1. Flat ground at multiple phone pitches and user heights -> never a drop-off
    for (pitch, camH) in [(0.0, 1.2), (18.0, 1.2), (30.0, 1.2), (24.0, 0.95), (24.0, 1.48)] {
        let rendered = renderTerrain(pitchDownDegrees: pitch) { _, _ in camH }
        expect(
            GroundDropOffDetector.find(in: rendered.depth, gravity: rendered.gravity) == nil,
            "drop-off flat ground (pitch=\(pitch), camH=\(camH)): expected nil"
        )
    }

    // 2. Smooth wheelchair / sidewalk downhill ramp (8% and 12% continuous downhill slope) -> never a sudden step!
    for grade in [0.08, 0.12] {
        let ramp = renderTerrain(pitchDownDegrees: 24.0) { ahead, _ in
            1.20 + grade * max(0, ahead - 0.5)
        }
        let found = GroundDropOffDetector.find(in: ramp.depth, gravity: ramp.gravity)
        expect(found == nil, "drop-off smooth \(Int(grade * 100))% downhill ramp: must not false-alarm, got \(String(describing: found))")
    }

    // 3. Ascending stairs (+17 cm steps rising up ahead) -> not a downward drop-off
    let stairsUp = renderTerrain(pitchDownDegrees: 22.0) { ahead, _ in
        if ahead < 1.3 { return 1.20 }
        let step = min(4, Int(((ahead - 1.3) / 0.30).rounded(.down)) + 1)
        return 1.20 - Double(step) * 0.17
    }
    expect(
        GroundDropOffDetector.find(in: stairsUp.depth, gravity: stairsUp.gravity) == nil,
        "drop-off ascending stairs: never reported as downward drop-off"
    )

    // 4. Tiny sidewalk crack / 4 cm unevenness -> ignored (< 14 cm threshold)
    let shallowBump = renderTerrain(pitchDownDegrees: 25.0) { ahead, _ in
        ahead < 1.3 ? 1.20 : 1.24
    }
    expect(
        GroundDropOffDetector.find(in: shallowBump.depth, gravity: shallowBump.gravity) == nil,
        "drop-off 4 cm pavement unevenness: ignored"
    )

    // 5. Single 19 cm curb step-down at 1.30 m ahead -> `.stepDown`, accurate edge distance, NO phantom CloseObstacle!
    let curb = renderTerrain(pitchDownDegrees: 26.0) { ahead, _ in
        ahead < 1.30 ? 1.20 : 1.39
    }
    let curbDrop = GroundDropOffDetector.find(in: curb.depth, gravity: curb.gravity)
    expect(curbDrop?.kind == .stepDown, "curb 19 cm at 1.30 m: classified as .stepDown, got \(String(describing: curbDrop))")
    if let curbDrop {
        expect(abs(curbDrop.distance - 1.30) <= 0.12, "curb edge distance near 1.30 m, got \(curbDrop.distance)")
        expect(abs(curbDrop.dropDepth - 0.19) <= 0.04, "curb dropDepth near 0.19 m, got \(curbDrop.dropDepth)")
    }
    expect(
        CloseObstacleDetector.find(in: curb.depth, gravity: curb.gravity) == nil,
        "curb drop-off must not trick CloseObstacleDetector into seeing a phantom wall"
    )

    // 6. Multi-step descending staircase starting at 1.40 m ahead (4 risers x 17 cm = 68 cm drop)
    let stairsDown = renderTerrain(pitchDownDegrees: 25.0) { ahead, _ in
        if ahead < 1.40 { return 1.20 }
        let step = min(4, Int(((ahead - 1.40) / 0.28).rounded(.down)) + 1)
        return 1.20 + Double(step) * 0.17
    }
    let stairDrop = GroundDropOffDetector.find(in: stairsDown.depth, gravity: stairsDown.gravity)
    expect(stairDrop?.kind == .stairsDown, "descending stairs at 1.40 m: classified as .stairsDown, got \(String(describing: stairDrop))")
    if let stairDrop {
        expect(abs(stairDrop.distance - 1.40) <= 0.14, "descending stairs edge distance near 1.40 m, got \(stairDrop.distance)")
        expect(stairDrop.dropDepth >= 0.30, "descending stairs dropDepth >= 0.30 m, got \(stairDrop.dropDepth)")
    }
    expect(
        CloseObstacleDetector.find(in: stairsDown.depth, gravity: stairsDown.gravity) == nil,
        "descending stairs must not cause CloseObstacleDetector to hallucinate a wall on the upper landing"
    )

    // 7. Side ditch outside the ±0.35 m walking corridor -> ignored
    let sideDitch = renderTerrain(pitchDownDegrees: 25.0) { _, across in
        abs(across) > 0.45 ? 1.80 : 1.20
    }
    expect(
        GroundDropOffDetector.find(in: sideDitch.depth, gravity: sideDitch.gravity) == nil,
        "drop-off beside the walking path (>0.45 m across): ignored"
    )
}

private func runDropOffTrackerAndRollbackTests() {
    let tracker = GroundDropOffTracker()
    let farStairs = GroundDropOff(distance: 1.9, dropDepth: 0.51, kind: .stairsDown)
    let slightlyCloser = GroundDropOff(distance: 1.6, dropDepth: 0.51, kind: .stairsDown)
    let brinkStairs = GroundDropOff(distance: 0.95, dropDepth: 0.68, kind: .stairsDown)

    expect(tracker.update(farStairs, now: 10.0) == nil, "drop-off tracker: first frame waits for confirmation")
    let firstAnnounced = tracker.update(farStairs, now: 10.2)
    expect(firstAnnounced == farStairs, "drop-off tracker: second frame announces")
    expect(
        firstAnnounced.map(GroundDropOffTracker.message(for:)) == "앞에 내려가는 계단이 있어요. 조심해 주세요. 약 2미터 거리예요.",
        "drop-off tracker: 1.9 m stairs message includes distance"
    )
    expect(tracker.update(slightlyCloser, now: 10.4) == nil, "drop-off tracker: 0.3 m closer does not repeat")

    let brinkAnnounced = tracker.update(brinkStairs, now: 10.6)
    expect(brinkAnnounced == brinkStairs, "drop-off tracker: >= 0.5 m closer escalates")
    let brinkCommit = tracker.lastCommit
    expect(
        brinkAnnounced.map(GroundDropOffTracker.message(for:)) == "멈춰 주세요. 바로 앞에 내려가는 계단이 있어요.",
        "drop-off tracker: <1.2 m stairs message commands immediate stop"
    )

    // Rollback of a dropped brink stop warning re-announces on the next frame
    if let brinkCommit {
        tracker.rollback(brinkCommit)
    }
    expect(
        tracker.update(brinkStairs, now: 10.8) == brinkStairs,
        "drop-off tracker rollback: cut-off stop warning re-announces immediately"
    )
}

private func runDropOffAnalyzerAndHapticTests() {
    let frameSize = CGSize(width: 1080, height: 1920)
    let brinkScene = renderTerrain(pitchDownDegrees: 30.0) { ahead, _ in
        if ahead < 1.00 { return 1.20 }
        let step = min(4, Int(((ahead - 1.00) / 0.28).rounded(.down)) + 1)
        return 1.20 + Double(step) * 0.18
    }

    let analyzer = SceneAnalyzer()
    var haptics = LiveHazardHapticPolicy()

    let f1 = analyzer.analyze([], frameSize: frameSize, now: 20.0, depth: brinkScene.depth, gravity: brinkScene.gravity)
    expect(f1.voiceGuide.isEmpty && f1.groundDropOff?.kind == .stairsDown, "analyzer drop-off: frame 1 populates UI state silently")

    let f2 = analyzer.analyze([], frameSize: frameSize, now: 20.2, depth: brinkScene.depth, gravity: brinkScene.gravity)
    expect(
        f2.voiceGuide == "멈춰 주세요. 바로 앞에 내려가는 계단이 있어요."
            && f2.isStopWarning
            && f2.voiceUrgency == .critical,
        "analyzer drop-off: frame 2 speaks critical stop warning, got '\(f2.voiceGuide)'"
    )
    let f2Decision = GuidanceDecisionResolver.resolve(GuidanceDecisionInput(result: f2, signal: nil))
    expect(
        f2Decision.action == .stop && f2Decision.reason == .dropOff && GuidanceDecisionCopy.badge(for: f2Decision) == "내리막 계단",
        "analyzer drop-off: decision is a stairs stop, got \(f2Decision)"
    )
    expect(
        haptics.evaluate(decision: f2Decision, isNewAlert: true, now: 20.2) == .stopDanger,
        "analyzer drop-off: triggers urgent triple-burst stopDanger haptic"
    )

    // If SpeechQueue drops f2's sentence, `analyzer.forget(token)` restores it for frame 3!
    if let token = f2.speechToken {
        analyzer.forget(token)
    }
    let f3 = analyzer.analyze([], frameSize: frameSize, now: 20.4, depth: brinkScene.depth, gravity: brinkScene.gravity)
    expect(
        f3.voiceGuide == "멈춰 주세요. 바로 앞에 내려가는 계단이 있어요.",
        "analyzer drop-off forget: dropped stop warning is re-spoken on next frame"
    )
}
