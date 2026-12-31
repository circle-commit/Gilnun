import CoreGraphics
import CoreImage
import Foundation

/// User-selected classification for an outdoor TestFlight field report.
nonisolated enum FieldReportTag: String, Codable, CaseIterable, Equatable, Sendable {
    case general = "general"
    case falsePositive = "false_positive"
    case falseNegative = "false_negative"

    var koreanBadge: String {
        switch self {
        case .general:       return "일반"
        case .falsePositive: return "오탐"
        case .falseNegative: return "미탐"
        }
    }

    var koreanTitle: String {
        switch self {
        case .general:       return "일반 캡처"
        case .falsePositive: return "오탐 (헛경고)"
        case .falseNegative: return "미탐 (장애물 놓침)"
        }
    }

    var spokenConfirmation: String {
        switch self {
        case .general:       return "직전 3초 장면을 저장했어요."
        case .falsePositive: return "오탐으로 표시해 저장했어요."
        case .falseNegative: return "미탐으로 표시해 저장했어요."
        }
    }
}

/// Consolidated UI state for TestFlight field false-positive / false-negative reporting.
nonisolated struct FieldFeedbackUIState: Equatable, Sendable {
    var isQuickButtonVisible: Bool
    var savedReportCount: Int
    var falsePositiveCount: Int
    var falseNegativeCount: Int
    var generalCount: Int
    var totalBytes: Int
    var recentToastReportID: String?
    var recentToastTag: FieldReportTag?

    var formattedStorageSize: String {
        if totalBytes <= 0 {
            return "0 KB"
        }
        if totalBytes < 1_000_000 {
            return "\(max(1, totalBytes / 1_000)) KB"
        }
        return String(format: "%.1f MB", Double(totalBytes) / 1_000_000.0)
    }

    static func initial(
        isQuickButtonVisible: Bool = true,
        inventory: FieldReportInventory = .empty
    ) -> FieldFeedbackUIState {
        FieldFeedbackUIState(
            isQuickButtonVisible: isQuickButtonVisible,
            savedReportCount: inventory.totalCount,
            falsePositiveCount: inventory.falsePositiveCount,
            falseNegativeCount: inventory.falseNegativeCount,
            generalCount: inventory.generalCount,
            totalBytes: inventory.totalBytes,
            recentToastReportID: nil,
            recentToastTag: nil
        )
    }

    mutating func apply(inventory: FieldReportInventory) {
        savedReportCount = inventory.totalCount
        falsePositiveCount = inventory.falsePositiveCount
        falseNegativeCount = inventory.falseNegativeCount
        generalCount = inventory.generalCount
        totalBytes = inventory.totalBytes
    }
}

nonisolated struct FieldReportInventory: Equatable, Sendable {
    let totalCount: Int
    let falsePositiveCount: Int
    let falseNegativeCount: Int
    let generalCount: Int
    let totalBytes: Int

    static let empty = FieldReportInventory(
        totalCount: 0,
        falsePositiveCount: 0,
        falseNegativeCount: 0,
        generalCount: 0,
        totalBytes: 0
    )
}

nonisolated struct FieldRawBoxRecord: Codable, Equatable, Sendable {
    let classIndex: Int?
    let label: String
    let confidence: Double
    let bboxXYXY: [Double]
    let yoloXYWHNormalized: [Double]
}

nonisolated struct FieldSceneBoxRecord: Codable, Equatable, Sendable {
    let label: String
    let koreanLabel: String
    let position: String
    let distanceMeters: Double?
    let riskScore: Int
    let approaching: Bool
}

nonisolated struct FieldDecisionRecord: Codable, Equatable, Sendable {
    let action: String
    let tone: Int
    let reason: String
    let subject: String?
    let distanceMeters: Double?
    let bypass: String

    init(decision: GuidanceDecision) {
        action = decision.action.rawValue
        tone = decision.tone.rawValue
        reason = decision.reason.rawValue
        subject = decision.subject
        distanceMeters = decision.distance.map { Self.round2($0) }
        switch decision.action {
        case .bypassLeft:  bypass = "left"
        case .bypassRight: bypass = "right"
        default:           bypass = "straight"
        }
    }

    private static func round2(_ value: Double) -> Double {
        (value * 100).rounded() / 100
    }
}

nonisolated struct FieldFrameRecord: Codable, Equatable, Sendable {
    var relativeOffsetSeconds: Double
    let capturedAtUptime: Double
    let frameWidth: Int
    let frameHeight: Int
    let rawDetections: [FieldRawBoxRecord]
    let prioritizedDetections: [FieldSceneBoxRecord]
    let decision: FieldDecisionRecord
    let spokenGuide: String
    let pedestrianSignal: String?
    let dropOff: String?
    let corridorClearancesMeters: [Double]?
    let unclassifiedBarrierMeters: Double?
    let hasBraille: Bool
    let performanceLevel: String
}

nonisolated struct FieldReportManifest: Codable, Equatable, Sendable {
    static let currentFormatVersion = 1

    let formatVersion: Int
    let reportID: String
    let createdAtISO8601: String
    var tag: FieldReportTag
    let mode: String
    let appVersion: String
    let modelName: String
    let deviceModel: String
    let osVersion: String
    let latestSpokenGuide: String
    let latestFrameFile: String?
    let yoloLabelFile: String
    let contextFrameFiles: [String]
    let frames: [FieldFrameRecord]
}

nonisolated enum FieldReportExportError: Error, Equatable {
    case noSavedReports
    case writeFailed(String)

    var koreanMessage: String {
        switch self {
        case .noSavedReports:
            return "저장된 현장 캡처가 아직 없습니다."
        case .writeFailed(let detail):
            return "캡처 묶음 파일을 만들지 못했습니다. (\(detail))"
        }
    }
}

/// Rolling ~3-second in-memory flight recorder for outdoor TestFlight walks.
///
/// Design invariants:
/// - **Zero disk I/O during normal walking**: frames and compact `540×960` JPEG keyframes stay in
///   a bounded ring buffer (`<= 5` keyframes, `< 400 KB` RAM) until the user explicitly taps capture.
/// - **Zero camera `CVPixelBufferPool` retention**: keyframes are immediately encoded to `Data`,
///   never retaining live `CVPixelBuffer`-backed `CIImage` handles.
/// - **Thermal safety**: periodic keyframe encoding pauses automatically in `.conserve` / `.critical`
///   performance stages; an on-demand snapshot is still encoded if the user taps capture.
/// - **Ready for YOLO v4 fine-tuning**: writes `frame_latest.jpg` + `frame_latest.txt` (exact 31-class
///   normalized `cx cy w h`) + preceding 3s context JPEGs + `manifest.json`, and exports a single
///   standard POSIX `.tar` archive for AirDrop / Google Drive upload.
nonisolated final class FieldFeedbackRecorder: @unchecked Sendable {
    static let quickButtonDefaultsKey = "GilnunFieldQuickButtonVisible"
    static let folderName = "GilnunFieldReports"
    static let modelIdentifier = "yolo26m_34c_v4"

    /// Exact 34-class index mapping (`0...33`) matching `vision/thresholds.py` and `SidewalkDetector`.
    static let orderedClassNames: [String] = [
        "person",
        "car",
        "truck",
        "bus",
        "bicycle",
        "motorcycle",
        "scooter",
        "wheelchair",
        "stroller",
        "traffic_light",
        "traffic_sign",
        "pole",
        "bollard",
        "bench",
        "tree_trunk",
        "movable_signage",
        "potted_plant",
        "parking_meter",
        "stop",
        "table",
        "barricade",
        "chair",
        "fire_hydrant",
        "kiosk",
        "carrier",
        "dog",
        "traffic_light_controller",
        "power_controller",
        "traffic_cone",
        "trash",
        "trash_bin",
        "crosswalk",
        "door",
        "stairs",
    ]

    private static let classIndexByName: [String: Int] = Dictionary(
        uniqueKeysWithValues: orderedClassNames.enumerated().map { ($0.element, $0.offset) }
    )

    static func classIndex(for label: String) -> Int? {
        classIndexByName[label]
    }

    static func isQuickButtonVisible(defaults: UserDefaults = .standard) -> Bool {
        if defaults.object(forKey: quickButtonDefaultsKey) == nil {
            return true
        }
        return defaults.bool(forKey: quickButtonDefaultsKey)
    }

    static func setQuickButtonVisible(_ visible: Bool, defaults: UserDefaults = .standard) {
        defaults.set(visible, forKey: quickButtonDefaultsKey)
    }

    private struct BufferedKeyframe {
        let capturedAt: TimeInterval
        let jpegData: Data
    }

    let rootDirectory: URL
    let maxSavedReports: Int
    let windowDuration: TimeInterval
    let keyframeInterval: TimeInterval
    let maxBufferedFrames: Int
    let maxBufferedKeyframes: Int

    private let lock = NSLock()
    private let imageContext = CIContext(options: [.cacheIntermediates: false])
    private var frameBuffer: [FieldFrameRecord] = []
    private var keyframeBuffer: [BufferedKeyframe] = []
    private var lastKeyframeAt: TimeInterval = -.infinity

    init(
        rootDirectory: URL? = nil,
        maxSavedReports: Int = 30,
        windowDuration: TimeInterval = 3.2,
        keyframeInterval: TimeInterval = 0.65,
        maxBufferedFrames: Int = 16,
        maxBufferedKeyframes: Int = 5
    ) {
        if let rootDirectory {
            self.rootDirectory = rootDirectory
        } else {
            let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first
                ?? FileManager.default.temporaryDirectory
            self.rootDirectory = docs.appendingPathComponent(Self.folderName, isDirectory: true)
        }
        self.maxSavedReports = max(1, maxSavedReports)
        self.windowDuration = max(0.5, windowDuration)
        self.keyframeInterval = max(0.2, keyframeInterval)
        self.maxBufferedFrames = max(2, maxBufferedFrames)
        self.maxBufferedKeyframes = max(1, maxBufferedKeyframes)
    }

    func resetBuffer() {
        lock.withLock {
            frameBuffer.removeAll(keepingCapacity: true)
            keyframeBuffer.removeAll(keepingCapacity: true)
            lastKeyframeAt = -.infinity
        }
    }

    /// Records one analyzed live frame into the rolling ~3-second memory buffer.
    func recordLiveFrame(
        frame: CIImage,
        frameSize: CGSize,
        capturedAt: TimeInterval,
        now: TimeInterval,
        rawDetections: [RawDetection],
        result: LiveSceneResult,
        decision: GuidanceDecision,
        pedestrianSignal: PedestrianSignalVisualState?,
        brailleMask: BrailleMask,
        budget: PerformanceBudget
    ) {
        let fw = max(1.0, Double(frameSize.width))
        let fh = max(1.0, Double(frameSize.height))
        let rawRecords = rawDetections.map { raw in
            Self.makeRawBoxRecord(raw, frameWidth: fw, frameHeight: fh)
        }
        let sceneRecords = result.detections.prefix(8).map { det in
            FieldSceneBoxRecord(
                label: det.label,
                koreanLabel: det.koreanLabel,
                position: det.position.rawValue,
                distanceMeters: det.distanceMeters.map { Self.round2($0) },
                riskScore: det.riskScore,
                approaching: det.approaching
            )
        }
        let clearances = result.corridorProfile.map { profile in
            [
                Self.round2(profile.leftClearMeters),
                Self.round2(profile.centerClearMeters),
                Self.round2(profile.rightClearMeters),
            ]
        }
        let barrierDist = result.corridorProfile?.unclassifiedBarrier.map { Self.round2($0.distanceMeters) }
        let dropOffSummary = result.groundDropOff.map {
            "\($0.kind.rawValue):\(Self.round2($0.distance))m"
        }
        let perfLabel: String = {
            switch budget.level {
            case .full:     return "full"
            case .warm:     return "warm"
            case .conserve: return "conserve"
            case .critical: return "critical"
            }
        }()

        let record = FieldFrameRecord(
            relativeOffsetSeconds: 0,
            capturedAtUptime: capturedAt,
            frameWidth: Int(fw.rounded()),
            frameHeight: Int(fh.rounded()),
            rawDetections: rawRecords,
            prioritizedDetections: Array(sceneRecords),
            decision: FieldDecisionRecord(decision: decision),
            spokenGuide: result.voiceGuide,
            pedestrianSignal: pedestrianSignal?.badgeText,
            dropOff: dropOffSummary,
            corridorClearancesMeters: clearances,
            unclassifiedBarrierMeters: barrierDist,
            hasBraille: brailleMask.cells.contains(true),
            performanceLevel: perfLabel
        )

        let shouldEncodeKeyframe: Bool = lock.withLock {
            frameBuffer.append(record)
            pruneFramesLocked(referenceTime: capturedAt)
            guard budget.level <= .warm, now - lastKeyframeAt >= keyframeInterval else {
                return false
            }
            lastKeyframeAt = now
            return true
        }

        guard shouldEncodeKeyframe else { return }
        if let jpeg = SceneQAImageEncoder.encodeJPEG(
            frame: frame,
            context: imageContext,
            maxLongSide: 960,
            compressionQuality: 0.78
        ) {
            lock.withLock {
                keyframeBuffer.append(BufferedKeyframe(capturedAt: capturedAt, jpegData: jpeg))
                pruneKeyframesLocked(referenceTime: capturedAt)
            }
        }
    }

    /// Freezes the current ~3-second ring buffer and writes a self-contained report directory to disk.
    @discardableResult
    func captureReport(
        tag: FieldReportTag = .general,
        mode: String = "live",
        latestGuide: String = "",
        fallbackSnapshot: CIImage? = nil,
        now: TimeInterval = ProcessInfo.processInfo.systemUptime,
        createdAt: Date = Date(),
        appVersion: String? = nil
    ) -> FieldReportManifest? {
        let snapshotState: (frames: [FieldFrameRecord], keyframes: [BufferedKeyframe]) = lock.withLock {
            pruneFramesLocked(referenceTime: now)
            pruneKeyframesLocked(referenceTime: now)
            return (frameBuffer, keyframeBuffer)
        }

        var keyframes = snapshotState.keyframes
        let newestGap = keyframes.last.map { now - $0.capturedAt } ?? .infinity
        if newestGap > 0.85,
           let fallbackSnapshot,
           let freshJPEG = SceneQAImageEncoder.encodeJPEG(
               frame: fallbackSnapshot,
               context: imageContext,
               maxLongSide: 960,
               compressionQuality: 0.80
           ) {
            keyframes.append(BufferedKeyframe(capturedAt: now, jpegData: freshJPEG))
        }

        guard !snapshotState.frames.isEmpty || !keyframes.isEmpty else {
            return nil
        }

        let anchorTime = snapshotState.frames.last?.capturedAtUptime
            ?? keyframes.last?.capturedAt
            ?? now
        let normalizedFrames: [FieldFrameRecord] = snapshotState.frames.map { entry in
            var copy = entry
            copy.relativeOffsetSeconds = Self.round2(entry.capturedAtUptime - anchorTime)
            return copy
        }

        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.timeZone = TimeZone.current
        formatter.dateFormat = "yyyyMMdd-HHmmss"
        let stamp = formatter.string(from: createdAt)
        let shortSuffix = String(UUID().uuidString.lowercased().prefix(6))
        let reportID = "report-\(stamp)-\(shortSuffix)"
        let reportDir = rootDirectory.appendingPathComponent(reportID, isDirectory: true)

        let fm = FileManager.default
        do {
            try fm.createDirectory(at: reportDir, withIntermediateDirectories: true)

            var latestFrameFilename: String?
            var contextFilenames: [String] = []
            if let latestKeyframe = keyframes.last {
                let name = "frame_latest.jpg"
                try latestKeyframe.jpegData.write(to: reportDir.appendingPathComponent(name), options: .atomic)
                latestFrameFilename = name

                let preceding = keyframes.dropLast()
                for (index, item) in preceding.enumerated() {
                    let ctxName = String(format: "context_%02d.jpg", index + 1)
                    try item.jpegData.write(to: reportDir.appendingPathComponent(ctxName), options: .atomic)
                    contextFilenames.append(ctxName)
                }
            }

            let yoloFilename = "frame_latest.txt"
            let yoloContent = Self.formatYOLOLabels(for: normalizedFrames.last?.rawDetections ?? [])
            try Data(yoloContent.utf8).write(to: reportDir.appendingPathComponent(yoloFilename), options: .atomic)

            let iso = ISO8601DateFormatter()
            iso.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
            let resolvedAppVersion = appVersion ?? Self.defaultAppVersionString()

            let manifest = FieldReportManifest(
                formatVersion: FieldReportManifest.currentFormatVersion,
                reportID: reportID,
                createdAtISO8601: iso.string(from: createdAt),
                tag: tag,
                mode: mode,
                appVersion: resolvedAppVersion,
                modelName: Self.modelIdentifier,
                deviceModel: Self.deviceModelIdentifier(),
                osVersion: ProcessInfo.processInfo.operatingSystemVersionString,
                latestSpokenGuide: latestGuide,
                latestFrameFile: latestFrameFilename,
                yoloLabelFile: yoloFilename,
                contextFrameFiles: contextFilenames,
                frames: normalizedFrames
            )

            try Self.writeManifest(manifest, to: reportDir)
            pruneSavedReportsOnDisk()
            return manifest
        } catch {
            try? fm.removeItem(at: reportDir)
            print("Field report capture failed: \(error)")
            return nil
        }
    }

    /// Updates `manifest.json` in place when the user refines a quick capture into `오탐` or `미탐`.
    @discardableResult
    func updateTag(reportID: String, to newTag: FieldReportTag) -> Bool {
        let reportDir = rootDirectory.appendingPathComponent(reportID, isDirectory: true)
        let manifestURL = reportDir.appendingPathComponent("manifest.json")
        guard let data = try? Data(contentsOf: manifestURL),
              var manifest = try? JSONDecoder().decode(FieldReportManifest.self, from: data) else {
            return false
        }
        manifest.tag = newTag
        do {
            try Self.writeManifest(manifest, to: reportDir)
            return true
        } catch {
            return false
        }
    }

    /// Scans saved report directories on disk to summarize counts and storage usage.
    func inventory() -> FieldReportInventory {
        let dirs = sortedReportDirectories()
        guard !dirs.isEmpty else { return .empty }

        var fp = 0
        var fn = 0
        var general = 0
        var bytes = 0
        let decoder = JSONDecoder()

        for dir in dirs {
            bytes += Self.directoryByteSize(dir)
            let manifestURL = dir.appendingPathComponent("manifest.json")
            if let data = try? Data(contentsOf: manifestURL),
               let manifest = try? decoder.decode(FieldReportManifest.self, from: data) {
                switch manifest.tag {
                case .falsePositive: fp += 1
                case .falseNegative: fn += 1
                case .general:       general += 1
                }
            } else {
                general += 1
            }
        }

        return FieldReportInventory(
            totalCount: dirs.count,
            falsePositiveCount: fp,
            falseNegativeCount: fn,
            generalCount: general,
            totalBytes: bytes
        )
    }

    func clearAllReports() {
        let fm = FileManager.default
        if fm.fileExists(atPath: rootDirectory.path) {
            try? fm.removeItem(at: rootDirectory)
        }
    }

    /// Packs all saved field reports into a single standard POSIX `.tar` file ready for Share Sheet / AirDrop.
    func exportTarArchive(outputDirectory: URL? = nil, now: Date = Date()) throws -> URL {
        let dirs = sortedReportDirectories()
        guard !dirs.isEmpty else {
            throw FieldReportExportError.noSavedReports
        }

        let fm = FileManager.default
        let targetDir = outputDirectory ?? fm.temporaryDirectory
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = "yyyyMMdd_HHmmss"
        let archiveURL = targetDir.appendingPathComponent("gilnun_field_reports_\(formatter.string(from: now)).tar")

        var entries: [(relativePath: String, data: Data, modifiedAt: Date)] = []
        for dir in dirs {
            let folder = dir.lastPathComponent
            let children = (try? fm.contentsOfDirectory(
                at: dir,
                includingPropertiesForKeys: [.isRegularFileKey, .contentModificationDateKey],
                options: [.skipsHiddenFiles]
            ))?.sorted { $0.lastPathComponent < $1.lastPathComponent } ?? []

            for fileURL in children {
                let values = try? fileURL.resourceValues(forKeys: [.isRegularFileKey, .contentModificationDateKey])
                guard values?.isRegularFile == true,
                      let fileData = try? Data(contentsOf: fileURL) else { continue }
                entries.append((
                    relativePath: "\(folder)/\(fileURL.lastPathComponent)",
                    data: fileData,
                    modifiedAt: values?.contentModificationDate ?? now
                ))
            }
        }

        guard !entries.isEmpty else {
            throw FieldReportExportError.noSavedReports
        }

        do {
            try fm.createDirectory(at: targetDir, withIntermediateDirectories: true)
            let tarData = try FieldReportTarArchiver.buildArchive(entries: entries)
            try tarData.write(to: archiveURL, options: .atomic)
            return archiveURL
        } catch let exportErr as FieldReportExportError {
            throw exportErr
        } catch {
            throw FieldReportExportError.writeFailed(error.localizedDescription)
        }
    }

    // MARK: - Helpers

    static func formatYOLOLabels(for detections: [FieldRawBoxRecord]) -> String {
        var lines: [String] = []
        for box in detections {
            guard let classIndex = box.classIndex,
                  box.yoloXYWHNormalized.count == 4 else { continue }
            let vals = box.yoloXYWHNormalized
            lines.append(String(format: "%d %.6f %.6f %.6f %.6f", classIndex, vals[0], vals[1], vals[2], vals[3]))
        }
        return lines.isEmpty ? "" : (lines.joined(separator: "\n") + "\n")
    }

    static func makeRawBoxRecord(_ raw: RawDetection, frameWidth: Double, frameHeight: Double) -> FieldRawBoxRecord {
        let fw = max(1.0, frameWidth)
        let fh = max(1.0, frameHeight)
        let x1 = max(0, min(fw, raw.bbox.x1))
        let y1 = max(0, min(fh, raw.bbox.y1))
        let x2 = max(x1, min(fw, raw.bbox.x2))
        let y2 = max(y1, min(fh, raw.bbox.y2))

        let cx = min(1.0, max(0.0, ((x1 + x2) * 0.5) / fw))
        let cy = min(1.0, max(0.0, ((y1 + y2) * 0.5) / fh))
        let w = min(1.0, max(0.0, (x2 - x1) / fw))
        let h = min(1.0, max(0.0, (y2 - y1) / fh))

        return FieldRawBoxRecord(
            classIndex: classIndex(for: raw.label),
            label: raw.label,
            confidence: (raw.confidence * 10_000).rounded() / 10_000,
            bboxXYXY: [round2(x1), round2(y1), round2(x2), round2(y2)],
            yoloXYWHNormalized: [round6(cx), round6(cy), round6(w), round6(h)]
        )
    }

    private func pruneFramesLocked(referenceTime: TimeInterval) {
        let cutoff = referenceTime - windowDuration
        frameBuffer.removeAll { $0.capturedAtUptime < cutoff }
        if frameBuffer.count > maxBufferedFrames {
            frameBuffer.removeFirst(frameBuffer.count - maxBufferedFrames)
        }
    }

    private func pruneKeyframesLocked(referenceTime: TimeInterval) {
        let cutoff = referenceTime - windowDuration
        keyframeBuffer.removeAll { $0.capturedAt < cutoff }
        if keyframeBuffer.count > maxBufferedKeyframes {
            keyframeBuffer.removeFirst(keyframeBuffer.count - maxBufferedKeyframes)
        }
    }

    private func sortedReportDirectories() -> [URL] {
        let fm = FileManager.default
        guard let urls = try? fm.contentsOfDirectory(
            at: rootDirectory,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles]
        ) else {
            return []
        }
        return urls
            .filter { url in
                url.lastPathComponent.hasPrefix("report-")
                    && ((try? url.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true)
            }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
    }

    private func pruneSavedReportsOnDisk() {
        let dirs = sortedReportDirectories()
        guard dirs.count > maxSavedReports else { return }
        let overflow = dirs.count - maxSavedReports
        let fm = FileManager.default
        for oldDir in dirs.prefix(overflow) {
            try? fm.removeItem(at: oldDir)
        }
    }

    private static func writeManifest(_ manifest: FieldReportManifest, to reportDir: URL) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(manifest)
        try data.write(to: reportDir.appendingPathComponent("manifest.json"), options: .atomic)
    }

    private static func directoryByteSize(_ directory: URL) -> Int {
        let fm = FileManager.default
        guard let children = try? fm.contentsOfDirectory(
            at: directory,
            includingPropertiesForKeys: [.fileSizeKey, .isRegularFileKey],
            options: [.skipsHiddenFiles]
        ) else {
            return 0
        }
        return children.reduce(0) { partial, url in
            let values = try? url.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey])
            guard values?.isRegularFile == true else { return partial }
            return partial + (values?.fileSize ?? 0)
        }
    }

    private static func defaultAppVersionString() -> String {
        let info = Bundle.main.infoDictionary
        let short = info?["CFBundleShortVersionString"] as? String ?? "1.0"
        let build = info?["CFBundleVersion"] as? String ?? "?"
        return "\(short) (\(build))"
    }

    private static func deviceModelIdentifier() -> String {
        var info = utsname()
        uname(&info)
        return withUnsafeBytes(of: &info.machine) { bytes in
            String(decoding: bytes.prefix { $0 != 0 }, as: UTF8.self)
        }
    }

    private static func round2(_ value: Double) -> Double {
        (value * 100).rounded() / 100
    }

    private static func round6(_ value: Double) -> Double {
        (value * 1_000_000).rounded() / 1_000_000
    }
}

/// Minimal pure-Swift POSIX `ustar` `.tar` archive builder & reader (compatible with macOS Archive Utility
/// and Python `tarfile.open`).
nonisolated enum FieldReportTarArchiver {
    static func buildArchive(entries: [(relativePath: String, data: Data, modifiedAt: Date)]) throws -> Data {
        var out = Data()
        for entry in entries {
            let pathBytes = Array(entry.relativePath.utf8)
            guard !pathBytes.isEmpty, pathBytes.count <= 100 else {
                throw FieldReportExportError.writeFailed("path length out of ustar 100-byte range: \(entry.relativePath)")
            }

            var header = [UInt8](repeating: 0, count: 512)
            header.replaceSubrange(0..<pathBytes.count, with: pathBytes)
            writeASCII("0000644\0", into: &header, offset: 100)
            writeASCII("0000000\0", into: &header, offset: 108)
            writeASCII("0000000\0", into: &header, offset: 116)

            let sizeOctal = String(format: "%011o\0", entry.data.count)
            writeASCII(sizeOctal, into: &header, offset: 124)

            let mtimeSeconds = max(0, Int(entry.modifiedAt.timeIntervalSince1970))
            let mtimeOctal = String(format: "%011o\0", mtimeSeconds)
            writeASCII(mtimeOctal, into: &header, offset: 136)

            // Checksum field (148..<156) acts as 8 spaces during header checksum calculation.
            for idx in 148..<156 {
                header[idx] = 0x20
            }
            header[156] = 0x30 // '0' regular file
            writeASCII("ustar\0", into: &header, offset: 257)
            writeASCII("00", into: &header, offset: 263)

            let checksum = header.reduce(0) { $0 + Int($1) }
            let checksumOctal = String(format: "%06o\0 ", checksum)
            writeASCII(checksumOctal, into: &header, offset: 148)

            out.append(contentsOf: header)
            out.append(entry.data)

            let remainder = entry.data.count % 512
            if remainder != 0 {
                out.append(Data(count: 512 - remainder))
            }
        }
        // Standard tar end-of-archive marker: two 512-byte zero blocks.
        out.append(Data(count: 1024))
        return out
    }

    /// Reads `(path, data)` entries back from a `ustar` archive for round-trip verification tests.
    static func readArchive(_ tarData: Data) -> [(path: String, data: Data)] {
        var offset = 0
        var results: [(path: String, data: Data)] = []

        while offset + 512 <= tarData.count {
            let header = tarData[offset..<(offset + 512)]
            if header.allSatisfy({ $0 == 0 }) {
                break
            }
            let nameSlice = header[offset..<(offset + 100)].prefix { $0 != 0 }
            let path = String(decoding: nameSlice, as: UTF8.self)

            let sizeSlice = header[(offset + 124)..<(offset + 136)]
                .prefix { $0 != 0 && $0 != 0x20 }
            let sizeText = String(decoding: sizeSlice, as: UTF8.self)
                .trimmingCharacters(in: .whitespaces)
            let size = Int(sizeText, radix: 8) ?? 0

            let contentStart = offset + 512
            let contentEnd = min(tarData.count, contentStart + size)
            let payload = Data(tarData[contentStart..<contentEnd])
            results.append((path: path, data: payload))

            let paddedSize = ((size + 511) / 512) * 512
            offset = contentStart + paddedSize
        }
        return results
    }

    private static func writeASCII(_ string: String, into buffer: inout [UInt8], offset: Int) {
        let bytes = Array(string.utf8)
        let end = min(buffer.count, offset + bytes.count)
        guard offset < end else { return }
        buffer.replaceSubrange(offset..<end, with: bytes[0..<(end - offset)])
    }
}
