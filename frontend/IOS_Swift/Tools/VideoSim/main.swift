import AVFoundation
import CoreGraphics
import CoreImage
import CoreText
import CoreVideo
import Foundation

// Gilnun End-to-End Video Simulator (macOS).
// Runs a real or synthetic sidewalk-walking video (.mp4 / .mov) through the app's exact bundled
// Core ML models (`SidewalkDetector.mlpackage` + `BrailleBlockModel.mlpackage`) and Swift live
// guidance pipeline (`SceneAnalyzer` -> `ApproachTracker` -> `GuidanceEngine` -> `GuidanceSpeechQueue`),
// producing:
//   1. An annotated MP4 preview video with bounding boxes, braille mask, and Korean TTS captions.
//   2. A JSON report of frame detections, spoken timeline, inference latency, and speech rate.
//   3. Optional automated pass/fail assertions for CI / regression testing.

struct SimArguments {
    var makeSamplePath: String?
    var repoRootPath: String = "."
    var videoPath: String = ""
    var detectorModelPath: String = ""
    var brailleModelPath: String = ""
    var depthModelPath: String = ""
    var outVideoPath: String?
    var outJSONPath: String?
    var analysisInterval: Double = 0.2
    var walkingSpeed: Double? = nil
    var sceneCuts: [Double] = []
    var expectClasses: [String] = []
    var minSpeeches: Int = 1
    var maxSpeechesPerMin: Double = 45.0
}

func parseArguments() -> SimArguments {
    var args = SimArguments()
    var it = CommandLine.arguments.dropFirst().makeIterator()
    while let flag = it.next() {
        switch flag {
        case "--make-sample": args.makeSamplePath = it.next()
        case "--repo-root": args.repoRootPath = it.next() ?? "."
        case "--video": args.videoPath = it.next() ?? ""
        case "--detector": args.detectorModelPath = it.next() ?? ""
        case "--braille": args.brailleModelPath = it.next() ?? ""
        case "--depth": args.depthModelPath = it.next() ?? ""
        case "--out-video": args.outVideoPath = it.next()
        case "--out-json": args.outJSONPath = it.next()
        case "--interval": args.analysisInterval = Double(it.next() ?? "0.2") ?? 0.2
        case "--walking-speed": args.walkingSpeed = Double(it.next() ?? "")
        case "--scene-cuts":
            args.sceneCuts = (it.next() ?? "")
                .split(separator: ",")
                .compactMap { Double($0.trimmingCharacters(in: .whitespaces)) }
                .sorted()
        case "--expect-classes":
            args.expectClasses = (it.next() ?? "")
                .split(separator: ",")
                .map { $0.trimmingCharacters(in: .whitespaces) }
                .filter { !$0.isEmpty }
        case "--min-speeches": args.minSpeeches = Int(it.next() ?? "1") ?? 1
        case "--max-speeches-per-min": args.maxSpeechesPerMin = Double(it.next() ?? "40") ?? 40.0
        default:
            if args.videoPath.isEmpty { args.videoPath = flag }
        }
    }
    if args.makeSamplePath != nil {
        return args
    }
    if args.videoPath.isEmpty || args.detectorModelPath.isEmpty || args.brailleModelPath.isEmpty {
        fputs("usage: gilnun-videosim --video <walk.mp4> --detector <SidewalkDetector.mlmodelc> --braille <BrailleBlockModel.mlmodelc> [--out-video annotated.mp4] [--out-json report.json] [--expect-classes person,bollard] [--min-speeches N] [--max-speeches-per-min M]\n", stderr)
        exit(2)
    }
    return args
}

func generateSampleWalkVideo(outPath: String, repoRoot: String) throws {
    let segments: [(relPath: String, duration: Double, z0: CGFloat, z1: CGFloat, fx: CGFloat, fy: CGFloat)] = [
        ("test_images/Bbox_0165_MP_SEL_026018.jpg", 4.0, 1.00, 1.48, 0.52, 0.54),
        ("test_images/Bbox_0151_MP_SEL_023054.jpg", 4.0, 1.00, 1.45, 0.45, 0.55),
        ("test_images/Bbox_0170_MP_SEL_031192.jpg", 4.0, 1.05, 1.55, 0.36, 0.68),
        ("test_images/Bbox_0221_MP_SEL_037129.jpg", 4.0, 1.00, 1.45, 0.44, 0.44),
        ("test_images/Bbox_0110_MP_SEL_013485.jpg", 4.0, 1.00, 1.18, 0.42, 0.36),
    ]
    let outW = 540
    let outH = 960
    let fps = 15

    let outURL = URL(fileURLWithPath: outPath)
    try FileManager.default.createDirectory(at: outURL.deletingLastPathComponent(), withIntermediateDirectories: true)
    try? FileManager.default.removeItem(at: outURL)

    let assetWriter = try AVAssetWriter(outputURL: outURL, fileType: .mp4)
    let input = AVAssetWriterInput(mediaType: .video, outputSettings: [
        AVVideoCodecKey: AVVideoCodecType.h264,
        AVVideoWidthKey: outW,
        AVVideoHeightKey: outH,
    ])
    input.expectsMediaDataInRealTime = false
    let adaptor = AVAssetWriterInputPixelBufferAdaptor(
        assetWriterInput: input,
        sourcePixelBufferAttributes: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: outW,
            kCVPixelBufferHeightKey as String: outH,
        ]
    )
    assetWriter.add(input)
    assetWriter.startWriting()
    assetWriter.startSession(atSourceTime: .zero)

    let ciContext = CIContext(options: [.cacheIntermediates: false])
    let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
    let repoURL = URL(fileURLWithPath: repoRoot)
    var totalFrames = 0

    for seg in segments {
        let imgURL = repoURL.appendingPathComponent(seg.relPath)
        guard let rawImage = CIImage(contentsOf: imgURL, options: [.applyOrientationProperty: true]) else {
            fputs("Missing sample image: \(imgURL.path)\n", stderr)
            exit(1)
        }
        let norm = rawImage.transformed(by: CGAffineTransform(translationX: -rawImage.extent.minX, y: -rawImage.extent.minY))
        let srcW = norm.extent.width
        let srcH = norm.extent.height
        let cropW = min(srcW, (srcH * 9.0 / 16.0).rounded())
        let left = ((srcW - cropW) / 2.0).rounded(.down)
        let portrait = norm
            .cropped(to: CGRect(x: left, y: 0, width: cropW, height: srcH))
            .transformed(by: CGAffineTransform(translationX: -left, y: 0))

        let nFrames = max(1, Int((seg.duration * Double(fps)).rounded()))
        for i in 0..<nFrames {
            while !input.isReadyForMoreMediaData {
                Thread.sleep(forTimeInterval: 0.002)
            }
            let t = CGFloat(i) / CGFloat(max(1, nFrames - 1))
            let zoom = seg.z0 + (seg.z1 - seg.z0) * t
            let bob = CGFloat(0.004 * sin(2.0 * .pi * 1.7 * (Double(i) / Double(fps))))
            let fy = min(0.95, max(0.05, seg.fy + bob))

            let winW = cropW / zoom
            let winH = srcH / zoom
            let cx = seg.fx * cropW
            let cyBottom = (1.0 - fy) * srcH
            let x1 = max(0, min(cropW - winW, cx - winW / 2))
            let y1 = max(0, min(srcH - winH, cyBottom - winH / 2))

            let patch = portrait
                .cropped(to: CGRect(x: x1, y: y1, width: winW, height: winH))
                .transformed(by: CGAffineTransform(translationX: -x1, y: -y1))
                .transformed(by: CGAffineTransform(scaleX: CGFloat(outW) / winW, y: CGFloat(outH) / winH))

            var pixelBuffer: CVPixelBuffer?
            if let pool = adaptor.pixelBufferPool,
               CVPixelBufferPoolCreatePixelBuffer(nil, pool, &pixelBuffer) == kCVReturnSuccess,
               let buffer = pixelBuffer {
                ciContext.render(patch, to: buffer, bounds: CGRect(x: 0, y: 0, width: outW, height: outH), colorSpace: colorSpace)
                adaptor.append(buffer, withPresentationTime: CMTime(value: CMTimeValue(totalFrames), timescale: CMTimeScale(fps)))
            }
            totalFrames += 1
        }
    }

    input.markAsFinished()
    let sema = DispatchSemaphore(value: 0)
    assetWriter.finishWriting { sema.signal() }
    sema.wait()
    print(String(format: "Generated %d frames (%.1fs @ %dfps, %dx%d) -> %@", totalFrames, Double(totalFrames) / Double(fps), fps, outW, outH, outPath))
}

struct QueuedSpeech {
    let text: String
    let urgency: RiskLevel
    let token: SceneAnalyzer.SpeechToken?
    let brailleCommit: BrailleBlockTracker.Commit?
    let signalCommit: PedestrianSignalTracker.Commit?
}

struct PlayingSpeech {
    let item: QueuedSpeech
    let priority: SpeechPriority
    let startedAt: Double
    let endsAt: Double
}

struct SpokenEvent {
    let time: Double
    let urgency: String
    let text: String
    let interruptedPrevious: Bool
}

func estimateTTSDuration(_ text: String) -> Double {
    max(1.2, Double(text.count) * 0.125)
}

func urgencyName(_ level: RiskLevel) -> String {
    switch level {
    case .low: return "low"
    case .medium: return "medium"
    case .high: return "high"
    case .critical: return "critical"
    }
}

func riskRGB(_ score: Int) -> (CGFloat, CGFloat, CGFloat) {
    if score >= 85 { return (0.88, 0.18, 0.18) }
    if score >= 55 { return (1.00, 0.70, 0.18) }
    return (0.16, 0.52, 0.96)
}

func drawText(_ text: String, in ctx: CGContext, rect: CGRect, fontSize: CGFloat, bold: Bool, color: CGColor) {
    let fontName = bold ? "AppleSDGothicNeo-Bold" : "AppleSDGothicNeo-Medium"
    let font = CTFontCreateWithName(fontName as CFString, fontSize, nil)
    let attrs: [NSAttributedString.Key: Any] = [
        NSAttributedString.Key(kCTFontAttributeName as String): font,
        NSAttributedString.Key(kCTForegroundColorAttributeName as String): color,
    ]
    let attrStr = NSAttributedString(string: text, attributes: attrs)
    let line = CTLineCreateWithAttributedString(attrStr)
    let bounds = CTLineGetBoundsWithOptions(line, [])
    ctx.saveGState()
    ctx.textMatrix = .identity
    let x = rect.minX + max(0, (rect.width - bounds.width) / 2)
    let y = rect.minY + (rect.height - bounds.height) / 2 - bounds.minY
    ctx.textPosition = CGPoint(x: x, y: y)
    CTLineDraw(line, ctx)
    ctx.restoreGState()
}

func drawLeftText(_ text: String, in ctx: CGContext, x: CGFloat, yCenter: CGFloat, fontSize: CGFloat, bold: Bool, color: CGColor) -> CGFloat {
    let fontName = bold ? "AppleSDGothicNeo-Bold" : "AppleSDGothicNeo-Medium"
    let font = CTFontCreateWithName(fontName as CFString, fontSize, nil)
    let attrs: [NSAttributedString.Key: Any] = [
        NSAttributedString.Key(kCTFontAttributeName as String): font,
        NSAttributedString.Key(kCTForegroundColorAttributeName as String): color,
    ]
    let attrStr = NSAttributedString(string: text, attributes: attrs)
    let line = CTLineCreateWithAttributedString(attrStr)
    let bounds = CTLineGetBoundsWithOptions(line, [])
    ctx.saveGState()
    ctx.textMatrix = .identity
    ctx.textPosition = CGPoint(x: x, y: yCenter - bounds.height / 2 - bounds.minY)
    CTLineDraw(line, ctx)
    ctx.restoreGState()
    return bounds.width
}

func renderAnnotatedFrame(
    baseImage: CIImage,
    ciContext: CIContext,
    colorSpace: CGColorSpace,
    detections: [SceneDetection],
    brailleMask: BrailleMask,
    activeSpeech: String?,
    riskScore: Int,
    timeSec: Double,
    pool: CVPixelBufferPool
) -> CVPixelBuffer? {
    var pixelBuffer: CVPixelBuffer?
    guard CVPixelBufferPoolCreatePixelBuffer(nil, pool, &pixelBuffer) == kCVReturnSuccess,
          let buffer = pixelBuffer else { return nil }

    let width = CVPixelBufferGetWidth(buffer)
    let height = CVPixelBufferGetHeight(buffer)
    let extent = baseImage.extent
    let normalized = baseImage
        .transformed(by: CGAffineTransform(translationX: -extent.minX, y: -extent.minY))
        .transformed(by: CGAffineTransform(scaleX: CGFloat(width) / extent.width, y: CGFloat(height) / extent.height))
    ciContext.render(normalized, to: buffer, bounds: CGRect(x: 0, y: 0, width: width, height: height), colorSpace: colorSpace)

    CVPixelBufferLockBaseAddress(buffer, [])
    defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
    guard let baseAddr = CVPixelBufferGetBaseAddress(buffer),
          let ctx = CGContext(
              data: baseAddr,
              width: width,
              height: height,
              bitsPerComponent: 8,
              bytesPerRow: CVPixelBufferGetBytesPerRow(buffer),
              space: colorSpace,
              bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
          ) else { return buffer }

    let w = CGFloat(width)
    let h = CGFloat(height)
    let white = CGColor(colorSpace: colorSpace, components: [1, 1, 1, 1])!
    let black = CGColor(colorSpace: colorSpace, components: [0, 0, 0, 1])!

    // 1. Braille mask overlay (origin top-left -> CoreGraphics bottom-left)
    let cellW = w / CGFloat(BrailleMask.columns)
    let cellH = h / CGFloat(BrailleMask.rows)
    ctx.setFillColor(CGColor(colorSpace: colorSpace, components: [1.0, 0.82, 0.0, 0.35])!)
    for r in 0..<BrailleMask.rows {
        for c in 0..<BrailleMask.columns where brailleMask[c, r] {
            let rect = CGRect(x: CGFloat(c) * cellW, y: h - CGFloat(r + 1) * cellH, width: cellW + 0.5, height: cellH + 0.5)
            ctx.fill(rect)
        }
    }

    // 2. Top-3 prioritized bounding boxes
    let scaleX = w / extent.width
    let scaleY = h / extent.height
    let topDetections = stableSorted(detections) { GuidanceRules.displayRisk($0) > GuidanceRules.displayRisk($1) }.prefix(3)
    for det in topDetections {
        let rx = CGFloat(det.bbox.x1) * scaleX
        let ryTop = CGFloat(det.bbox.y1) * scaleY
        let rw = CGFloat(det.bbox.x2 - det.bbox.x1) * scaleX
        let rh = CGFloat(det.bbox.y2 - det.bbox.y1) * scaleY
        let ry = h - ryTop - rh
        let score = GuidanceRules.displayRisk(det)
        let (cr, cg, cb) = riskRGB(score)
        let strokeColor = CGColor(colorSpace: colorSpace, components: [cr, cg, cb, 0.95])!

        ctx.setStrokeColor(strokeColor)
        ctx.setLineWidth(3.0)
        let boxRect = CGRect(x: rx, y: ry, width: rw, height: rh)
        ctx.stroke(boxRect)

        let distStr = det.distanceMeters.map { String(format: " %.1fm", $0) } ?? ""
        let tag = "\(det.koreanLabel) · \(det.position.koreanName)\(distStr)"
        let pillH: CGFloat = 24
        let pillW = min(w - rx - 4, CGFloat(tag.count) * 12.5 + 16)
        let pillY = min(h - pillH - 4, ry + rh + 2)
        let pillRect = CGRect(x: max(4, rx), y: pillY, width: max(64, pillW), height: pillH)
        ctx.setFillColor(CGColor(colorSpace: colorSpace, components: [cr, cg, cb, 0.90])!)
        let pillPath = CGPath(roundedRect: pillRect, cornerWidth: 6, cornerHeight: 6, transform: nil)
        ctx.addPath(pillPath)
        ctx.fillPath()
        _ = drawLeftText(tag, in: ctx, x: pillRect.minX + 8, yCenter: pillRect.midY, fontSize: 13, bold: true, color: score >= 55 && score < 85 ? black : white)
    }

    // 3. Top status chip
    let chipRect = CGRect(x: (w - 220) / 2, y: h - 52, width: 220, height: 34)
    ctx.setFillColor(CGColor(colorSpace: colorSpace, components: [0.07, 0.10, 0.14, 0.82])!)
    ctx.addPath(CGPath(roundedRect: chipRect, cornerWidth: 17, cornerHeight: 17, transform: nil))
    ctx.fillPath()
    drawText(String(format: "길눈 자동 시뮬레이션 · %.1fs", timeSec), in: ctx, rect: chipRect, fontSize: 14, bold: true, color: white)

    // 4. Bottom guidance card when TTS is speaking
    if let speech = activeSpeech, !speech.isEmpty {
        let cardRect = CGRect(x: 16, y: 22, width: w - 32, height: 76)
        let (cr, cg, cb) = riskRGB(riskScore)
        ctx.setFillColor(CGColor(colorSpace: colorSpace, components: [cr * 0.85, cg * 0.85, cb * 0.85, 0.92])!)
        ctx.addPath(CGPath(roundedRect: cardRect, cornerWidth: 18, cornerHeight: 18, transform: nil))
        ctx.fillPath()
        let ink = (riskScore >= 55 && riskScore < 85) ? black : white
        drawText("🔊 " + speech, in: ctx, rect: cardRect.insetBy(dx: 12, dy: 8), fontSize: 17, bold: true, color: ink)
    }

    return buffer
}

// MARK: - Main Simulation Loop

let args = parseArguments()
if let sampleOut = args.makeSamplePath {
    try generateSampleWalkVideo(outPath: sampleOut, repoRoot: args.repoRootPath)
    exit(0)
}
let detector = try ObjectDetector(compiledModelURL: URL(fileURLWithPath: args.detectorModelPath))
let brailleSegmenter = try BrailleBlockSegmenter(compiledModelURL: URL(fileURLWithPath: args.brailleModelPath))
let monocularDepth = args.depthModelPath.isEmpty
    ? nil
    : (try? MonocularDepthEstimator(compiledModelURL: URL(fileURLWithPath: args.depthModelPath)))
var cachedMonoField: MonocularDepthField?
var monoScaleEMA: Double = 1.10
let sceneAnalyzer = SceneAnalyzer(useGenerativeNarration: true)
let brailleTracker = BrailleBlockTracker()
let signalTracker = PedestrianSignalTracker()
var speechQueue = GuidanceSpeechQueue<QueuedSpeech>()
var playing: PlayingSpeech?

let asset = AVURLAsset(url: URL(fileURLWithPath: args.videoPath))
let tracks = try DispatchSemaphore.blockingLoadVideoTracks(from: asset)
guard let videoTrack = tracks.first else {
    fputs("No video track found in \(args.videoPath)\n", stderr)
    exit(1)
}
let preferredTransform = (try? DispatchSemaphore.blockingLoadTransform(from: videoTrack)) ?? .identity
let nominalFPS = Double((try? DispatchSemaphore.blockingLoadNominalFPS(from: videoTrack)) ?? 15.0)
let outFPS = max(1, Int(nominalFPS.rounded()))

let reader = try AVAssetReader(asset: asset)
let readerSettings: [String: Any] = [
    kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
]
let trackOutput = AVAssetReaderTrackOutput(track: videoTrack, outputSettings: readerSettings)
trackOutput.alwaysCopiesSampleData = false
reader.add(trackOutput)
guard reader.startReading() else {
    fputs("Could not start reading \(args.videoPath): \(String(describing: reader.error))\n", stderr)
    exit(1)
}

let ciContext = CIContext(options: [.cacheIntermediates: false])
let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()

var writer: AVAssetWriter?
var writerInput: AVAssetWriterInput?
var adaptor: AVAssetWriterInputPixelBufferAdaptor?

var nextAnalysisTime = 0.0
var lastDetections: [SceneDetection] = []
var lastBrailleMask: BrailleMask = .empty
var lastRiskScore = 0
var frameCount = 0
var analyzedFrames = 0
var totalInferenceMs = 0.0
var classCounts: [String: Int] = [:]
var braillePositiveFrames = 0
var spokenTimeline: [SpokenEvent] = []
var droppedCount = 0
var lastVideoTime = 0.0
var pendingCuts = args.sceneCuts

func forget(_ item: QueuedSpeech) {
    droppedCount += 1
    if let token = item.token {
        sceneAnalyzer.forget(token)
    }
    if let commit = item.brailleCommit {
        brailleTracker.rollback(commit)
    }
    if let commit = item.signalCommit {
        signalTracker.rollback(commit)
    }
}

while let sample = trackOutput.copyNextSampleBuffer() {
    guard let imageBuffer = CMSampleBufferGetImageBuffer(sample) else { continue }
    let pts = CMSampleBufferGetPresentationTimeStamp(sample)
    let t = pts.isValid && pts.isNumeric ? max(0, CMTimeGetSeconds(pts)) : Double(frameCount) / max(1.0, nominalFPS)
    // Offset simulated uptime by 100s so `GuidanceEventTracker.lastSpokenAt == 0` doesn't mute t < 4s.
    let simNow = 100.0 + t
    lastVideoTime = t

    if let nextCut = pendingCuts.first, t + 1e-4 >= nextCut {
        pendingCuts.removeFirst()
        sceneAnalyzer.reset()
        brailleTracker.reset()
        signalTracker.reset()
        cachedMonoField = nil
        monoScaleEMA = 1.10
        _ = speechQueue.clear()
        playing = nil
    }

    var ciImage = CIImage(cvPixelBuffer: imageBuffer)
    if preferredTransform != .identity {
        ciImage = ciImage.transformed(by: preferredTransform)
        ciImage = ciImage.transformed(by: CGAffineTransform(translationX: -ciImage.extent.minX, y: -ciImage.extent.minY))
    }
    // If landscape video without rotation metadata was supplied, center-crop 9:16 like the app evaluation tools.
    if ciImage.extent.width > ciImage.extent.height {
        let h = ciImage.extent.height
        let cropW = min(ciImage.extent.width, (h * 9.0 / 16.0).rounded())
        let left = ((ciImage.extent.width - cropW) / 2.0).rounded(.down)
        ciImage = ciImage.cropped(to: CGRect(x: left, y: 0, width: cropW, height: h))
        ciImage = ciImage.transformed(by: CGAffineTransform(translationX: -ciImage.extent.minX, y: -ciImage.extent.minY))
    }
    let frameSize = ciImage.extent.size

    // Advance simulated TTS playback clock
    if let current = playing, simNow >= current.endsAt {
        playing = nil
        let next = speechQueue.next(now: simNow)
        next.dropped.forEach(forget)
        if let entry = next.speak {
            playing = PlayingSpeech(
                item: entry.item,
                priority: entry.priority,
                startedAt: simNow,
                endsAt: simNow + estimateTTSDuration(entry.item.text)
            )
            spokenTimeline.append(SpokenEvent(
                time: t,
                urgency: urgencyName(entry.item.urgency),
                text: entry.item.text,
                interruptedPrevious: false
            ))
        }
    }

    if t + 1e-6 >= nextAnalysisTime {
        nextAnalysisTime = t + args.analysisInterval
        let t0 = CFAbsoluteTimeGetCurrent()
        let rawDetections = (try? detector.detect(in: ciImage)) ?? []
        let mask = (try? brailleSegmenter.segment(in: ciImage)) ?? .empty
        if cachedMonoField == nil || analyzedFrames % 2 == 0 {
            if let estimated = try? monocularDepth?.estimate(in: ciImage) {
                cachedMonoField = estimated
            }
        }
        totalInferenceMs += (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        analyzedFrames += 1

        for raw in rawDetections {
            classCounts[raw.label, default: 0] += 1
        }
        if BrailleBlockTracker.position(of: mask) != nil {
            braillePositiveFrames += 1
        }

        // Standard ~62 deg vertical portrait FOV -> focal length in upright pixels
        let simGravity = (x: 0.0, y: -0.98, z: -0.18)
        let calibratedDepth: DepthMap? = cachedMonoField.map { field in
            field.calibratedDepthMap(
                fusing: nil,
                gravity: simGravity,
                verticalFOVDegrees: 62.0,
                scaleEMA: &monoScaleEMA
            ).depthMap
        }
        let focalLength = Double(frameSize.height) / 2.0 / tan(62.0 * .pi / 360.0)
        var result = sceneAnalyzer.analyze(
            rawDetections,
            frameSize: frameSize,
            now: simNow,
            depth: calibratedDepth,
            depthIsHardwareLiDAR: false,
            monocularField: cachedMonoField,
            monocularScale: monoScaleEMA,
            gravity: simGravity,
            walkingSpeed: args.walkingSpeed,
            focalLength: focalLength,
            cameraYaw: nil
        )

        let mainSignal = PedestrianSignalReader.mainSignal(
            in: rawDetections,
            frameWidth: Double(frameSize.width),
            frameHeight: Double(frameSize.height)
        )
        let lamp = mainSignal.map {
            PedestrianSignalReader.read(in: ciImage, box: $0.bbox, context: detector.context, colorSpace: detector.colorSpace)
        }
        let canSpeakSignal = !result.isStopWarning && result.voiceUrgency < .critical
        var signalCommit: PedestrianSignalTracker.Commit?
        if let signalNews = signalTracker.update(lamp: lamp, now: simNow, canSpeak: canSpeakSignal) {
            result.prependSignalAnnouncement(signalNews.message)
            signalCommit = signalTracker.lastCommit
        }

        let canSpeakBraille = result.voiceGuide.isEmpty || result.voiceUrgency < .high
        var brailleCommit: BrailleBlockTracker.Commit?
        if let brailleMsg = brailleTracker.update(mask, now: simNow, canSpeak: canSpeakBraille) {
            result.voiceGuide = [result.voiceGuide, brailleMsg].filter { !$0.isEmpty }.joined(separator: " ")
            brailleCommit = brailleTracker.lastCommit
        }

        lastDetections = result.detections
        lastBrailleMask = mask
        let topScore = max(
            result.detections.map(GuidanceRules.displayRisk).max() ?? 0,
            signalTracker.visualState?.minimumDisplayRisk ?? 0
        )
        lastRiskScore = topScore

        if !result.voiceGuide.isEmpty {
            let queued = QueuedSpeech(
                text: result.voiceGuide,
                urgency: result.voiceUrgency,
                token: result.speechToken,
                brailleCommit: brailleCommit,
                signalCommit: signalCommit
            )
            let decision = speechQueue.offer(
                queued,
                priority: result.speechPriority,
                now: simNow,
                playing: playing?.priority
            )
            decision.dropped.forEach(forget)
            if decision.speakNow {
                let interrupted = playing != nil
                playing = PlayingSpeech(
                    item: queued,
                    priority: result.speechPriority,
                    startedAt: simNow,
                    endsAt: simNow + estimateTTSDuration(queued.text)
                )
                spokenTimeline.append(SpokenEvent(
                    time: t,
                    urgency: urgencyName(queued.urgency),
                    text: queued.text,
                    interruptedPrevious: interrupted
                ))
            }
        }
    }

    if let outPath = args.outVideoPath {
        if writer == nil {
            let outURL = URL(fileURLWithPath: outPath)
            try? FileManager.default.removeItem(at: outURL)
            let w = Int(frameSize.width.rounded()) & ~1
            let h = Int(frameSize.height.rounded()) & ~1
            let assetWriter = try AVAssetWriter(outputURL: outURL, fileType: .mp4)
            let settings: [String: Any] = [
                AVVideoCodecKey: AVVideoCodecType.h264,
                AVVideoWidthKey: w,
                AVVideoHeightKey: h,
            ]
            let input = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
            input.expectsMediaDataInRealTime = false
            let poolAttrs: [String: Any] = [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                kCVPixelBufferWidthKey as String: w,
                kCVPixelBufferHeightKey as String: h,
                kCVPixelBufferCGImageCompatibilityKey as String: true,
                kCVPixelBufferCGBitmapContextCompatibilityKey as String: true,
            ]
            let inputAdaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: poolAttrs)
            assetWriter.add(input)
            assetWriter.startWriting()
            assetWriter.startSession(atSourceTime: .zero)
            writer = assetWriter
            writerInput = input
            adaptor = inputAdaptor
        }

        if let input = writerInput, let adaptor, let pool = adaptor.pixelBufferPool {
            while !input.isReadyForMoreMediaData {
                Thread.sleep(forTimeInterval: 0.002)
            }
            if let annotated = renderAnnotatedFrame(
                baseImage: ciImage,
                ciContext: ciContext,
                colorSpace: colorSpace,
                detections: lastDetections,
                brailleMask: lastBrailleMask,
                activeSpeech: playing?.item.text,
                riskScore: lastRiskScore,
                timeSec: t,
                pool: pool
            ) {
                adaptor.append(annotated, withPresentationTime: CMTime(value: CMTimeValue(frameCount), timescale: CMTimeScale(outFPS)))
            }
        }
    }

    frameCount += 1
}

if let input = writerInput, let writer {
    input.markAsFinished()
    let sema = DispatchSemaphore(value: 0)
    writer.finishWriting { sema.signal() }
    sema.wait()
}

let durationSec = max(0.1, lastVideoTime + 1.0 / max(1.0, nominalFPS))
let avgLatencyMs = analyzedFrames > 0 ? totalInferenceMs / Double(analyzedFrames) : 0.0
let speechesPerMin = Double(spokenTimeline.count) / (durationSec / 60.0)

print("=== Gilnun End-to-End Video Simulation ===")
print(String(format: "Video: %@ (%.1fs, %d frames, %d analyzed @ %.1f Hz)", args.videoPath, durationSec, frameCount, analyzedFrames, 1.0 / args.analysisInterval))
print(String(format: "Core ML latency (SidewalkDetector 31c + BrailleBlockModel): %.1f ms/frame", avgLatencyMs))
let sortedClasses = classCounts.sorted { $0.value > $1.value }.map { "\($0.key)(\($0.value))" }.joined(separator: ", ")
print("Detected classes: \(sortedClasses.isEmpty ? "(none)" : sortedClasses)")
print("Braille-block frames: \(braillePositiveFrames)/\(analyzedFrames)")
print(String(format: "Spoken utterances: %d (%.1f/min, %d dropped/preempted)", spokenTimeline.count, speechesPerMin, droppedCount))
print("\n--- Spoken Guidance Timeline ---")
for ev in spokenTimeline {
    let tag = ev.interruptedPrevious ? " [PREEMPT]" : ""
    let paddedUrgency = ev.urgency.uppercased().padding(toLength: 8, withPad: " ", startingAt: 0)
    print("\(String(format: "[%05.1fs]", ev.time)) [\(paddedUrgency)] \(ev.text)\(tag)")
}

var failures: [String] = []
if spokenTimeline.count < args.minSpeeches {
    failures.append("Expected at least \(args.minSpeeches) spoken utterances, got \(spokenTimeline.count)")
}
if speechesPerMin > args.maxSpeechesPerMin {
    failures.append(String(format: "Speech rate %.1f/min exceeded max %.1f/min", speechesPerMin, args.maxSpeechesPerMin))
}
for expected in args.expectClasses where (classCounts[expected] ?? 0) == 0 {
    failures.append("Expected class '\(expected)' was never detected")
}

if let jsonPath = args.outJSONPath {
    let report: [String: Any] = [
        "video": args.videoPath,
        "duration_sec": (durationSec * 100).rounded() / 100,
        "total_frames": frameCount,
        "analyzed_frames": analyzedFrames,
        "avg_coreml_latency_ms": (avgLatencyMs * 100).rounded() / 100,
        "detected_class_counts": classCounts,
        "braille_positive_frames": braillePositiveFrames,
        "speeches_per_min": (speechesPerMin * 10).rounded() / 10,
        "dropped_utterances": droppedCount,
        "spoken_timeline": spokenTimeline.map { [
            "time_sec": ($0.time * 100).rounded() / 100,
            "urgency": $0.urgency,
            "text": $0.text,
            "interrupted_previous": $0.interruptedPrevious,
        ] },
        "passed": failures.isEmpty,
        "failures": failures,
    ]
    if let data = try? JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys]) {
        try? data.write(to: URL(fileURLWithPath: jsonPath))
    }
}

if !failures.isEmpty {
    print("\n[FAIL] Automated E2E checks failed:")
    for f in failures { print("  - \(f)") }
    exit(1)
}
print("\n[PASS] All automated E2E video checks passed.")

extension DispatchSemaphore {
    static func blockingLoadVideoTracks(from asset: AVAsset) throws -> [AVAssetTrack] {
        var result: Result<[AVAssetTrack], Error>!
        let sema = DispatchSemaphore(value: 0)
        Task.detached {
            do {
                let tracks = try await asset.loadTracks(withMediaType: .video)
                result = .success(tracks)
            } catch {
                result = .failure(error)
            }
            sema.signal()
        }
        sema.wait()
        return try result.get()
    }

    static func blockingLoadTransform(from track: AVAssetTrack) throws -> CGAffineTransform {
        var result: Result<CGAffineTransform, Error>!
        let sema = DispatchSemaphore(value: 0)
        Task.detached {
            do {
                result = .success(try await track.load(.preferredTransform))
            } catch {
                result = .failure(error)
            }
            sema.signal()
        }
        sema.wait()
        return try result.get()
    }

    static func blockingLoadNominalFPS(from track: AVAssetTrack) throws -> Float {
        var result: Result<Float, Error>!
        let sema = DispatchSemaphore(value: 0)
        Task.detached {
            do {
                result = .success(try await track.load(.nominalFrameRate))
            } catch {
                result = .failure(error)
            }
            sema.signal()
        }
        sema.wait()
        return try result.get()
    }
}
