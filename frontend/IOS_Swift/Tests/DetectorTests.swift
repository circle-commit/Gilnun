import CoreImage
import CoreVideo
import Foundation

private struct GoldenCase: Decodable {
    let image: String
    let crop: [Int]
    let detections: [GoldenDetection]
}

private struct GoldenDetection: Decodable {
    let label: String
    let confidence: Double
    let bbox: [Double]
}

/// Runs the Core ML detector on the golden portrait crops and checks that it finds
/// the same objects as the PyTorch checkpoint (see make_detector_golden.py).
///
/// Each crop is checked twice: decoded straight from the JPEG, and through the app's
/// camera path (a landscape YUV sensor buffer rotated by `ObjectDetector.uprightFrame`).
func runDetectorTests(modelURL: URL, goldenURL: URL, repoRoot: URL) {
    let detector: ObjectDetector
    let cases: [GoldenCase]
    do {
        detector = try ObjectDetector(compiledModelURL: modelURL)
        cases = try JSONDecoder().decode([GoldenCase].self, from: Data(contentsOf: goldenURL))
    } catch {
        expect(false, "could not set up detector test: \(error)")
        return
    }

    expect(ObjectDetector.minimumConfidence(for: "trash_bin") == 0.24, "trash_bin uses calibrated 0.24 floor")
    expect(ObjectDetector.minimumConfidence(for: "pole") == 0.48, "pole uses calibrated 0.48 floor")
    expect(ObjectDetector.minimumConfidence(for: "movable_signage") == 0.40, "movable_signage uses calibrated 0.40 floor")
    expect(ObjectDetector.minimumConfidence(for: "crosswalk") == 0.35, "crosswalk uses calibrated 0.35 floor")
    expect(ObjectDetector.minimumConfidence(for: "door") == 0.20, "door uses calibrated 0.20 floor")
    expect(ObjectDetector.minimumConfidence(for: "stairs") == 0.25, "stairs uses calibrated 0.25 floor")
    expect(ObjectDetector.minimumConfidence(for: "unknown_future_class") == ObjectDetector.defaultConfidenceThreshold, "unknown labels fall back to default 0.25")

    let context = CIContext()
    let paths: [(name: String, maxConfidenceGap: Double, prepare: (CIImage) -> CIImage?)] = [
        // Core ML FP16 (ANE on device vs CPU/GPU on CI runners) + CIImage bilinear resize vs FP32 PyTorch + OpenCV
        // at 960x544 (where sub-10px distant bollards/pedestrians sit on the steep p~0.45 sigmoid slope).
        ("jpeg", 0.10, { $0 }),
        // 4:2:0 YUV chroma subsampling halves horizontal color resolution on ~9px-wide distant bollards/poles.
        ("camera", 0.20, { cameraFrame(from: $0, context: context) }),
    ]

    for path in paths {
        var stats = MatchStats()
        for testCase in cases {
            guard let image = CIImage(contentsOf: repoRoot.appendingPathComponent(testCase.image)) else {
                expect(false, "could not load \(testCase.image)")
                continue
            }

            // Golden crops use top-left pixel coordinates; Core Image's origin is bottom-left.
            let x = Double(testCase.crop[0])
            let y = Double(testCase.crop[1])
            let width = Double(testCase.crop[2])
            let height = Double(testCase.crop[3])
            let crop = image.cropped(to: CGRect(x: x, y: image.extent.height - y - height, width: width, height: height))

            guard let frame = path.prepare(crop) else {
                expect(false, "\(path.name) \(testCase.image): could not build frame")
                continue
            }
            expect(
                frame.extent.width == width && frame.extent.height == height,
                "\(path.name) \(testCase.image): frame is \(frame.extent.size), expected upright \(width)x\(height)"
            )

            do {
                let detections = try detector.detect(in: frame)
                stats.compare(detections, with: testCase.detections, detector: detector, name: "\(path.name) \(testCase.image)")
            } catch {
                expect(false, "\(path.name) \(testCase.image): detection failed: \(error)")
            }
        }

        expect(
            stats.largestConfidenceGap <= path.maxConfidenceGap,
            "\(path.name): confidence differs by \(stats.largestConfidenceGap) (limit \(path.maxConfidenceGap))"
        )
        print(
            "detector (\(path.name)): matched \(stats.matched)/\(stats.expected) PyTorch detections, " +
            "max confidence gap \(String(format: "%.4f", stats.largestConfidenceGap)), " +
            "min IoU \(String(format: "%.3f", stats.smallestIoU))"
        )
    }
}

private struct MatchStats {
    var matched = 0
    var expected = 0
    var largestConfidenceGap = 0.0
    var smallestIoU = 1.0

    mutating func compare(_ detections: [RawDetection], with golden: [GoldenDetection], detector: ObjectDetector, name: String) {
        var used = Set<Int>()
        var matchedDetectionForRef = [Int: Int]()
        var mergedRefsForDetection = [Int: [Int]]()

        let referenceBoxes = golden.map {
            BoundingBox(x1: $0.bbox[0], y1: $0.bbox[1], x2: $0.bbox[2], y2: $0.bbox[3])
        }

        // Pass 1: match every reference box that has a direct 1-to-1 Core ML counterpart (IoU >= 0.8).
        for refIndex in golden.indices {
            expected += 1
            let reference = golden[refIndex]
            let referenceBox = referenceBoxes[refIndex]
            let iou = { (index: Int) in detections[index].bbox.intersectionOverUnion(with: referenceBox) }
            let best = detections.indices
                .filter { !used.contains($0) && detections[$0].label == reference.label }
                .max { iou($0) < iou($1) }

            if let best, iou(best) >= 0.8 {
                used.insert(best)
                matched += 1
                matchedDetectionForRef[refIndex] = best
                mergedRefsForDetection[best, default: []].append(refIndex)
                smallestIoU = min(smallestIoU, iou(best))
            }
        }

        // Pass 2: a secondary nested box sitting right below PyTorch's 0.50 NMS cliff (e.g. visible
        // vehicle nose vs. amodal box at IoU ~0.47, containment >= 85%) can legitimately cross 0.50
        // after 4:2:0 YUV subsampling and merge into the already-matched primary detection.
        for refIndex in golden.indices where matchedDetectionForRef[refIndex] == nil {
            let reference = golden[refIndex]
            let referenceBox = referenceBoxes[refIndex]
            let mergedInto = used.first { detIndex in
                guard detections[detIndex].label == reference.label else { return false }
                let detBox = detections[detIndex].bbox
                let iou = detBox.intersectionOverUnion(with: referenceBox)
                let minArea = min(detBox.area, referenceBox.area)
                let containment = minArea > 0 ? detBox.intersectionArea(with: referenceBox) / minArea : 0
                return iou >= detector.iouThreshold - 0.05 && containment >= 0.85
            }

            if let mergedInto {
                matched += 1
                mergedRefsForDetection[mergedInto, default: []].append(refIndex)
            } else {
                let borderline = detector.minimumConfidence(for: reference.label) + 0.08
                expect(reference.confidence < borderline, "\(name): missed \(reference.label) (\(reference.confidence))")
            }
        }

        for (detIndex, refIndices) in mergedRefsForDetection {
            let gap = refIndices
                .map { abs(detections[detIndex].confidence - golden[$0].confidence) }
                .min() ?? 0
            largestConfidenceGap = max(largestConfidenceGap, gap)
        }

        for index in detections.indices where !used.contains(index) {
            let borderline = detector.minimumConfidence(for: detections[index].label) + 0.08
            expect(detections[index].confidence < borderline, "\(name): unexpected \(detections[index].label) (\(detections[index].confidence))")
        }
    }
}

/// Simulates what the camera delivers: the upright crop rotated into the sensor's
/// landscape orientation, stored as a full-range 4:2:0 YUV buffer, then turned
/// upright again by the same function the app uses.
func cameraFrame(from upright: CIImage, context: CIContext) -> CIImage? {
    let origin = CGAffineTransform(translationX: -upright.extent.minX, y: -upright.extent.minY)
    let rotated = upright.transformed(by: origin).oriented(.left)
    let sensorImage = rotated.transformed(by: CGAffineTransform(translationX: -rotated.extent.minX, y: -rotated.extent.minY))

    var buffer: CVPixelBuffer?
    let attributes = [kCVPixelBufferIOSurfacePropertiesKey: [:] as [CFString: Any]] as CFDictionary
    guard CVPixelBufferCreate(
        kCFAllocatorDefault,
        Int(sensorImage.extent.width),
        Int(sensorImage.extent.height),
        kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
        attributes,
        &buffer
    ) == kCVReturnSuccess, let buffer else {
        return nil
    }

    CVBufferSetAttachment(buffer, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_709_2, .shouldPropagate)
    CVBufferSetAttachment(buffer, kCVImageBufferColorPrimariesKey, kCVImageBufferColorPrimaries_ITU_R_709_2, .shouldPropagate)
    CVBufferSetAttachment(buffer, kCVImageBufferTransferFunctionKey, kCVImageBufferTransferFunction_ITU_R_709_2, .shouldPropagate)
    context.render(sensorImage, to: buffer)

    return ObjectDetector.uprightFrame(from: buffer)
}
