#if DEBUG
import AVFoundation
import CoreImage
import CoreMedia
import CoreVideo
import Foundation

/// Feeds a local `.mp4` / `.mov` file into `CameraManager` as synthetic camera `CMSampleBuffer`s
/// when launched with `-GilnunVideoFeed /path/to/video.mp4` (or `GILNUN_VIDEO_FEED`), enabling
/// full on-screen E2E testing in the iOS Simulator without physical camera hardware.
nonisolated final class DebugVideoFeeder: @unchecked Sendable {
    static func configuredVideoURL() -> URL? {
        let envPath = ProcessInfo.processInfo.environment["GILNUN_VIDEO_FEED"]
        let argPath = UserDefaults.standard.string(forKey: "GilnunVideoFeed")
        guard let raw = (envPath?.isEmpty == false ? envPath : argPath), !raw.isEmpty else {
            return nil
        }
        let url = URL(fileURLWithPath: raw)
        return FileManager.default.fileExists(atPath: url.path) ? url : nil
    }

    private let url: URL
    private let feederQueue = DispatchQueue(label: "com.minhui.Gilnun.debugVideoFeeder")
    private let analysisQueue: DispatchQueue
    private let ciContext = CIContext(options: [.cacheIntermediates: false])
    private let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
    private let stateLock = NSLock()
    private var isStopped = false
    private var isAnalyzing = false
    private var lastSubmittedAt: TimeInterval = 0
    private var activeReader: AVAssetReader?
    private var activeOutput: AVAssetReaderTrackOutput?

    init(url: URL, analysisQueue: DispatchQueue) {
        self.url = url
        self.analysisQueue = analysisQueue
    }

    func stop() {
        stateLock.withLock { isStopped = true }
        feederQueue.async { [weak self] in
            self?.activeReader?.cancelReading()
            self?.activeReader = nil
            self?.activeOutput = nil
        }
    }

    private var stopped: Bool {
        stateLock.withLock { isStopped }
    }

    private func tryBeginAnalysis(now: TimeInterval, minInterval: TimeInterval = 0.18) -> Bool {
        stateLock.withLock {
            guard !isStopped, !isAnalyzing, now - lastSubmittedAt >= minInterval else {
                return false
            }
            isAnalyzing = true
            lastSubmittedAt = now
            return true
        }
    }

    private func finishAnalysis() {
        stateLock.withLock { isAnalyzing = false }
    }

    func start(
        onPreviewImage: @escaping @Sendable (CGImage) -> Void,
        onSampleBuffer: @escaping @Sendable (CMSampleBuffer) -> Void
    ) {
        feederQueue.async { [weak self] in
            self?.streamPass(onPreviewImage: onPreviewImage, onSampleBuffer: onSampleBuffer)
        }
    }

    private func streamPass(
        onPreviewImage: @escaping @Sendable (CGImage) -> Void,
        onSampleBuffer: @escaping @Sendable (CMSampleBuffer) -> Void
    ) {
        guard !stopped else { return }

        let asset = AVURLAsset(url: url)
        let sema = DispatchSemaphore(value: 0)
        var loadedTrack: AVAssetTrack?
        var transform: CGAffineTransform = .identity
        var fps: Double = 15.0

        Task.detached {
            if let track = try? await asset.loadTracks(withMediaType: .video).first {
                loadedTrack = track
                transform = (try? await track.load(.preferredTransform)) ?? .identity
                let rate = Double((try? await track.load(.nominalFrameRate)) ?? 15.0)
                if rate > 1 { fps = rate }
            }
            sema.signal()
        }
        sema.wait()

        guard let track = loadedTrack,
              let reader = try? AVAssetReader(asset: asset) else {
            NSLog("[GilnunSim] Failed to open video track at %@", url.path)
            return
        }

        let output = AVAssetReaderTrackOutput(
            track: track,
            outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        )
        output.alwaysCopiesSampleData = false
        reader.add(output)
        guard reader.startReading() else {
            NSLog("[GilnunSim] AVAssetReader failed to startReading")
            return
        }

        self.activeReader = reader
        self.activeOutput = output

        let effectiveFPS = max(5.0, min(30.0, fps))
        let frameInterval = 1.0 / effectiveFPS
        let passStart = ProcessInfo.processInfo.systemUptime
        var frameIndex = 0
        NSLog("[GilnunSim] Streaming virtual camera feed from %@ @ %.1f fps", url.lastPathComponent, effectiveFPS)

        func step() {
            guard !self.stopped else {
                reader.cancelReading()
                return
            }

            let elapsed = ProcessInfo.processInfo.systemUptime - passStart
            var latestSample: CMSampleBuffer?
            repeat {
                guard let next = output.copyNextSampleBuffer() else {
                    if latestSample == nil {
                        self.activeReader = nil
                        self.activeOutput = nil
                        self.feederQueue.asyncAfter(deadline: .now() + 0.25) { [weak self] in
                            self?.streamPass(onPreviewImage: onPreviewImage, onSampleBuffer: onSampleBuffer)
                        }
                        return
                    }
                    break
                }
                latestSample = next
                frameIndex += 1
            } while Double(frameIndex) * frameInterval < elapsed - frameInterval

            guard let sample = latestSample,
                  let imageBuffer = CMSampleBufferGetImageBuffer(sample) else {
                return
            }

            var upright = CIImage(cvPixelBuffer: imageBuffer)
            if transform != .identity {
                upright = upright.transformed(by: transform)
                upright = upright.transformed(by: CGAffineTransform(translationX: -upright.extent.minX, y: -upright.extent.minY))
            }
            if upright.extent.width > upright.extent.height {
                let h = upright.extent.height
                let cropW = min(upright.extent.width, (h * 9.0 / 16.0).rounded())
                let left = ((upright.extent.width - cropW) / 2.0).rounded(.down)
                upright = upright.cropped(to: CGRect(x: left, y: 0, width: cropW, height: h))
                upright = upright.transformed(by: CGAffineTransform(translationX: -upright.extent.minX, y: -upright.extent.minY))
            }

            if let cgImage = self.ciContext.createCGImage(upright, from: upright.extent) {
                onPreviewImage(cgImage)
            }

            let now = ProcessInfo.processInfo.systemUptime
            if self.tryBeginAnalysis(now: now) {
                // CameraManager expects landscape sensor orientation (rotated `.right` back to upright).
                let sensorOriented = upright.oriented(.left)
                let sensorImage = sensorOriented.transformed(
                    by: CGAffineTransform(translationX: -sensorOriented.extent.minX, y: -sensorOriented.extent.minY)
                )
                self.analysisQueue.async { [weak self] in
                    defer { self?.finishAnalysis() }
                    guard let sensorSample = self?.makeSampleBuffer(from: sensorImage) else { return }
                    onSampleBuffer(sensorSample)
                }
            }

            let nextTarget = passStart + Double(frameIndex) * frameInterval
            let delay = max(0.005, nextTarget - ProcessInfo.processInfo.systemUptime)
            self.feederQueue.asyncAfter(deadline: .now() + delay) {
                step()
            }
        }

        step()
    }

    private func makeSampleBuffer(from image: CIImage) -> CMSampleBuffer? {
        let width = max(2, Int(image.extent.width.rounded()))
        let height = max(2, Int(image.extent.height.rounded()))
        let attrs: [CFString: Any] = [
            kCVPixelBufferIOSurfacePropertiesKey: [:] as [CFString: Any],
            kCVPixelBufferCGImageCompatibilityKey: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey: true,
        ]
        var pixelBuffer: CVPixelBuffer?
        guard CVPixelBufferCreate(
            kCFAllocatorDefault, width, height, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &pixelBuffer
        ) == kCVReturnSuccess, let buffer = pixelBuffer else {
            return nil
        }

        ciContext.render(image, to: buffer, bounds: CGRect(x: 0, y: 0, width: width, height: height), colorSpace: colorSpace)

        var formatDesc: CMVideoFormatDescription?
        guard CMVideoFormatDescriptionCreateForImageBuffer(
            allocator: kCFAllocatorDefault, imageBuffer: buffer, formatDescriptionOut: &formatDesc
        ) == noErr, let formatDesc else {
            return nil
        }

        let now = ProcessInfo.processInfo.systemUptime
        var timing = CMSampleTimingInfo(
            duration: CMTime(value: 1, timescale: 15),
            presentationTimeStamp: CMTime(seconds: now, preferredTimescale: 600),
            decodeTimeStamp: .invalid
        )
        var sampleBuffer: CMSampleBuffer?
        guard CMSampleBufferCreateReadyWithImageBuffer(
            allocator: kCFAllocatorDefault,
            imageBuffer: buffer,
            formatDescription: formatDesc,
            sampleTiming: &timing,
            sampleBufferOut: &sampleBuffer
        ) == noErr else {
            return nil
        }
        return sampleBuffer
    }
}
#endif
