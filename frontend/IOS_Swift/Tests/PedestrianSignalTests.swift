import CoreGraphics
import CoreImage
import Foundation

/// Tests pedestrian signal lamp reading (synthetic RGBA, cropped CIImage, and real night-time
/// crosswalk Core ML + YUV camera frames), multi-frame confirmation, collision deferral, and
/// SpeechQueue rollback safety.
func runPedestrianSignalTests(modelURL: URL, repoRoot: URL) {
    let red: (UInt8, UInt8, UInt8) = (0xFF, 0x2A, 0x20)
    let green: (UInt8, UInt8, UInt8) = (0x20, 0xE0, 0xB0)
    let housing: (UInt8, UInt8, UInt8) = (0x20, 0x20, 0x20)
    let bg: (UInt8, UInt8, UInt8) = (0x80, 0x80, 0x80)
    let signalBox = BoundingBox(x1: 100, y1: 50, x2: 140, y2: 150)

    // 40x100 vertical signal housing at (100, 50) in a 300x400 top-left RGBA8 frame.
    func makeRGBAFrame(topLamp: (UInt8, UInt8, UInt8)?, bottomLamp: (UInt8, UInt8, UInt8)?) -> [UInt8] {
        let width = 300
        let height = 400
        var pixels = [UInt8](repeating: 0xFF, count: width * height * 4)
        for y in 0..<height {
            for x in 0..<width {
                var color = bg
                if (50..<150).contains(y), (100..<140).contains(x) {
                    let lamp = y < 100 ? topLamp : bottomLamp
                    let cy = y < 100 ? 75 : 125
                    let inLamp = (x - 120) * (x - 120) + (y - cy) * (y - cy) < 12 * 12
                    color = (inLamp && lamp != nil) ? lamp! : housing
                }
                let offset = (y * width + x) * 4
                pixels[offset] = color.0
                pixels[offset + 1] = color.1
                pixels[offset + 2] = color.2
                pixels[offset + 3] = 0xFF
            }
        }
        return pixels
    }

    func makeCIImage(rgba: [UInt8], width: Int, height: Int, colorSpace: CGColorSpace) -> CIImage? {
        let data = Data(rgba)
        guard let provider = CGDataProvider(data: data as CFData),
              let cgImage = CGImage(
                  width: width,
                  height: height,
                  bitsPerComponent: 8,
                  bitsPerPixel: 32,
                  bytesPerRow: width * 4,
                  space: colorSpace,
                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                  provider: provider,
                  decode: nil,
                  shouldInterpolate: false,
                  intent: .defaultIntent
              ) else {
            return nil
        }
        return CIImage(cgImage: cgImage)
    }

    // 1. Synthetic RGBA buffer & CIImage coordinate conversion tests
    let redFrame = makeRGBAFrame(topLamp: red, bottomLamp: nil)
    let greenFrame = makeRGBAFrame(topLamp: nil, bottomLamp: green)
    let darkFrame = makeRGBAFrame(topLamp: nil, bottomLamp: nil)
    let bothFrame = makeRGBAFrame(topLamp: red, bottomLamp: green)
    let invertedFrame = makeRGBAFrame(topLamp: green, bottomLamp: red)

    expect(PedestrianSignalReader.read(rgba: redFrame, width: 300, height: 400, box: signalBox) == .red, "signal reader: red on top")
    expect(PedestrianSignalReader.read(rgba: greenFrame, width: 300, height: 400, box: signalBox) == .green, "signal reader: green below")
    expect(PedestrianSignalReader.read(rgba: darkFrame, width: 300, height: 400, box: signalBox) == .dark, "signal reader: neither lit is dark")
    expect(PedestrianSignalReader.read(rgba: bothFrame, width: 300, height: 400, box: signalBox) == .unknown, "signal reader: both lit is unknown")
    expect(PedestrianSignalReader.read(rgba: invertedFrame, width: 300, height: 400, box: signalBox) == .unknown, "signal reader: inverted colors rejected")

    let ciContext = CIContext(options: [.cacheIntermediates: false])
    let sRGB = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
    if let redCI = makeCIImage(rgba: redFrame, width: 300, height: 400, colorSpace: sRGB),
       let greenCI = makeCIImage(rgba: greenFrame, width: 300, height: 400, colorSpace: sRGB) {
        expect(
            PedestrianSignalReader.read(in: redCI, box: signalBox, context: ciContext, colorSpace: sRGB) == .red,
            "signal CIImage reader: top-left box maps to top red lamp"
        )
        expect(
            PedestrianSignalReader.read(in: greenCI, box: signalBox, context: ciContext, colorSpace: sRGB) == .green,
            "signal CIImage reader: top-left box maps to bottom green lamp"
        )
        // Non-zero CIImage extent.origin (as produced by CIImage.cropped(to:))
        let shifted = greenCI.transformed(by: CGAffineTransform(translationX: 120, y: 80))
        expect(
            PedestrianSignalReader.read(in: shifted, box: signalBox, context: ciContext, colorSpace: sRGB) == .green,
            "signal CIImage reader: handles non-zero CIImage extent origin"
        )
    } else {
        expect(false, "could not build synthetic CIImages for pedestrian signal test")
    }

    // 2. Candidate selection (tall pedestrian signal ahead vs horizontal vehicle light / side / faint)
    func light(_ x1: Double, _ y1: Double, _ x2: Double, _ y2: Double, confidence: Double = 0.8) -> RawDetection {
        RawDetection(label: "traffic_light", confidence: confidence, bbox: BoundingBox(x1: x1, y1: y1, x2: x2, y2: y2))
    }
    let vehicle = light(500, 100, 620, 140)
    let pedestrianAhead = light(520, 300, 545, 360)
    let pedestrianAside = light(20, 300, 60, 400)
    let faint = light(530, 500, 560, 570, confidence: 0.2)
    let chosen = PedestrianSignalReader.mainSignal(
        in: [vehicle, pedestrianAside, faint, pedestrianAhead],
        frameWidth: 1080,
        frameHeight: 1920
    )
    expect(chosen?.bbox == pedestrianAhead.bbox, "mainSignal: chooses tall confident signal ahead")
    expect(
        PedestrianSignalReader.mainSignal(in: [vehicle], frameWidth: 1080, frameHeight: 1920) == nil,
        "mainSignal: horizontal vehicle signal is rejected"
    )

    // 3. Multi-frame confirmation, flashing green, and mid-phase green safety rules
    let tracker = PedestrianSignalTracker()
    var now = 0.0
    func see(_ lamp: SignalLamp?, frames: Int = 1, canSpeak: Bool = true) -> [String] {
        var out: [String] = []
        for _ in 0..<frames {
            now += 0.25
            if let msg = tracker.update(lamp: lamp, now: now, canSpeak: canSpeak)?.message {
                out.append(msg)
            }
        }
        return out
    }

    expect(see(.red, frames: 2).isEmpty, "signal tracker: two readings are not enough")
    let redSpoken = see(.red, frames: 2)
    expect(redSpoken == ["보행 신호가 빨간불이에요. 기다려 주세요."], "signal tracker: red confirmed after agreeing frames: \(redSpoken)")
    expect(tracker.visualState == .red && tracker.visualState?.minimumDisplayRisk == 85, "signal tracker: red raises visual display risk floor to 85")
    expect(see(.red, frames: 8).isEmpty, "signal tracker: steady red is not repeated")
    expect(see(.green, frames: 1).isEmpty && see(.unknown, frames: 1).isEmpty, "signal tracker: single green glitch is ignored")

    let greenSpoken = see(.green, frames: 4)
    expect(
        greenSpoken == ["보행 신호가 초록불로 바뀌었어요. 차 소리를 확인하고 건너세요."],
        "signal tracker: fresh green after red tells user to check car sounds: \(greenSpoken)"
    )
    expect(tracker.visualState == .freshGreen, "signal tracker: freshGreen visual state")

    var flashingSpoken: [String] = []
    for _ in 0..<4 {
        flashingSpoken += see(.dark, frames: 2)
        flashingSpoken += see(.green, frames: 2)
    }
    expect(
        flashingSpoken == ["보행 신호 초록불이 깜빡여요. 건너지 말고 다음 신호를 기다려 주세요."],
        "signal tracker: flashing green announced once: \(flashingSpoken)"
    )
    expect(tracker.visualState == .flashingGreen && tracker.visualState?.minimumDisplayRisk == 85, "signal tracker: flashing green raises risk floor to 85")
    expect(see(.green, frames: 4).isEmpty, "signal tracker: steady frames right after flashing do not re-announce green")

    now += 10.0
    expect(tracker.update(lamp: nil, now: now) == nil && tracker.visualState == nil, "signal tracker: resets after signal leaves view")
    let midPhaseSpoken = see(.green, frames: 4)
    expect(midPhaseSpoken.count == 1 && midPhaseSpoken[0].contains("다음 신호를 기다리면"), "signal tracker: mid-phase green advises waiting for next cycle: \(midPhaseSpoken)")
    expect(tracker.visualState == .midPhaseGreen, "signal tracker: midPhaseGreen visual state")

    // 4. Collision deferral (`canSpeak: false`) & SpeechQueue rollback (`rollback(_:)`)
    let deferred = PedestrianSignalTracker()
    var t = 10.0
    for _ in 0..<4 {
        t += 0.25
        expect(deferred.update(lamp: .red, now: t, canSpeak: false) == nil, "deferred red: silent while collision warning speaks")
    }
    expect(deferred.visualState == .red, "deferred red: UI visual state still updates immediately")
    // Light turns green once the collision alert finishes: must still know it turned from confirmed red!
    var afterDefer: [String] = []
    for _ in 0..<4 {
        t += 0.25
        if let msg = deferred.update(lamp: .green, now: t, canSpeak: true)?.message {
            afterDefer.append(msg)
        }
    }
    expect(
        afterDefer == ["보행 신호가 초록불로 바뀌었어요. 차 소리를 확인하고 건너세요."],
        "deferred red -> green: remembers confirmed red even when red speech was deferred: \(afterDefer)"
    )

    // Rollback of a fresh-green announcement cut off by SpeechQueue must re-announce as fresh green!
    let rollbackTracker = PedestrianSignalTracker()
    var rt = 50.0
    for _ in 0..<4 {
        rt += 0.25
        _ = rollbackTracker.update(lamp: .red, now: rt)
    }
    var firstGreen: SignalAnnouncement?
    for _ in 0..<4 {
        rt += 0.25
        if let ann = rollbackTracker.update(lamp: .green, now: rt) {
            firstGreen = ann
        }
    }
    expect(firstGreen?.state == .freshGreen, "signal rollback: initial announcement is freshGreen")
    if let commit = rollbackTracker.lastCommit {
        rollbackTracker.rollback(commit)
    }
    rt += 0.25
    let reannounced = rollbackTracker.update(lamp: .green, now: rt)
    expect(
        reannounced?.message == "보행 신호가 초록불로 바뀌었어요. 차 소리를 확인하고 건너세요.",
        "signal rollback: dropped freshGreen re-announces as freshGreen, not midPhaseGreen: \(String(describing: reannounced))"
    )

    // LiveSceneResult.prependSignalAnnouncement deduplication & urgency elevation
    var genericLightScene = LiveSceneResult(voiceGuide: "앞에 신호등이 있어요.", voiceUrgency: .low, detections: [])
    genericLightScene.prependSignalAnnouncement("보행 신호가 빨간불이에요. 기다려 주세요.")
    expect(
        genericLightScene.voiceGuide == "보행 신호가 빨간불이에요. 기다려 주세요." && genericLightScene.voiceUrgency == .high,
        "prependSignalAnnouncement: replaces redundant generic traffic_light sentence and raises urgency"
    )
    var bollardScene = LiveSceneResult(voiceGuide: "앞에 볼라드가 있어요.", voiceUrgency: .medium, detections: [])
    bollardScene.prependSignalAnnouncement("보행 신호가 빨간불이에요. 기다려 주세요.")
    expect(
        bollardScene.voiceGuide == "보행 신호가 빨간불이에요. 기다려 주세요. 앞에 볼라드가 있어요." && bollardScene.voiceUrgency == .high,
        "prependSignalAnnouncement: prepends signal news ahead of non-critical obstacle guidance"
    )

    // 5. Real night-time Korean crosswalk photo (`test_images/Bbox_0110_MP_SEL_013485.jpg`)
    // Tested through both JPEG CIImage and simulated 4:2:0 YUV camera buffer!
    do {
        let detector = try ObjectDetector(compiledModelURL: modelURL)
        let photoURL = repoRoot.appendingPathComponent("test_images/Bbox_0110_MP_SEL_013485.jpg")
        guard let fullImage = CIImage(contentsOf: photoURL) else {
            expect(false, "could not load \(photoURL.path)")
            return
        }
        let crop = fullImage.cropped(to: CGRect(x: 656, y: fullImage.extent.height - 1080, width: 608, height: 1080))
        let jpegDetections = try detector.detect(in: crop)
        let jpegSignal = PedestrianSignalReader.mainSignal(in: jpegDetections, frameWidth: 608, frameHeight: 1080)
        expect(jpegSignal != nil, "real crosswalk (jpeg): pedestrian signal across the street is detected")
        if let jpegSignal {
            let lamp = PedestrianSignalReader.read(in: crop, box: jpegSignal.bbox, context: detector.context, colorSpace: detector.colorSpace)
            expect(lamp == .red, "real crosswalk (jpeg): signal across the street is read as red, got \(lamp)")
        }

        if let yuvCameraFrame = cameraFrame(from: crop, context: ciContext) {
            let camDetections = try detector.detect(in: yuvCameraFrame)
            let camSignal = PedestrianSignalReader.mainSignal(in: camDetections, frameWidth: 608, frameHeight: 1080)
            expect(camSignal != nil, "real crosswalk (YUV camera): pedestrian signal is detected")
            if let camSignal {
                let lamp = PedestrianSignalReader.read(in: yuvCameraFrame, box: camSignal.bbox, context: detector.context, colorSpace: detector.colorSpace)
                expect(lamp == .red, "real crosswalk (YUV camera): signal across the street is read as red, got \(lamp)")
            }
        } else {
            expect(false, "could not build YUV camera frame for real crosswalk test")
        }
    } catch {
        expect(false, "real crosswalk pedestrian signal test failed: \(error)")
    }
}
