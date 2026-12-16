import CoreMotion
import Foundation

/// Opt-in field-test trace of live guidance, for replaying a real walk on a Mac.
///
/// Off unless the app was launched with the argument `-GilnunDebugTrace YES` (Xcode: Product >
/// Scheme > Edit Scheme > Run > Arguments). The choice is remembered, so later launches from the
/// home screen record too, until `-GilnunDebugTrace NO` or `traceDays` days have passed. App Store
/// users can never turn it on.
///
/// No camera image is stored: only detector boxes, LiDAR distances per box, device-motion samples
/// (10 Hz), the inputs the approach tracker got and the guidance chosen. One JSON object per line
/// in `Documents/GilnunTraces/trace-<date>.jsonl`, which the Files app shows under 길눈.
/// Numbers are written in Swift's shortest round-trip form, so a replay feeds the code the exact
/// same doubles. Lines are built on the caller's queue and written on a utility queue.
nonisolated final class DebugTraceRecorder: @unchecked Sendable {
    static let argumentKey = "GilnunDebugTrace"
    private static let enabledUntilKey = "GilnunDebugTraceEnabledUntil"
    /// Recording turns itself off after this many days, so a test phone does not keep filling up.
    static let traceDays = 3.0
    /// A trace file stops growing here (about 9 hours of walking at ~6 KB/s).
    static let maxFileBytes = 200_000_000
    /// 2: frames carry the camera yaw ("yaw") and the walking direction ("hd").
    static let formatVersion = 2

    private let queue = DispatchQueue(label: "debugTrace", qos: .utility)
    private let handle: FileHandle
    let fileURL: URL
    private var buffer = Data()
    private var written = 0
    private var lastFlush: TimeInterval = 0
    private var full = false

    /// Applies the launch argument (if any) and says whether recording is on.
    static func isEnabled(
        arguments: [String] = ProcessInfo.processInfo.arguments,
        defaults: UserDefaults = .standard,
        now: Date = Date()
    ) -> Bool {
        if let index = arguments.firstIndex(of: "-" + argumentKey), index + 1 < arguments.count {
            switch arguments[index + 1].lowercased() {
            case "yes", "1", "true":
                defaults.set(now.addingTimeInterval(traceDays * 86_400), forKey: enabledUntilKey)
            default:
                defaults.removeObject(forKey: enabledUntilKey)
            }
        }
        guard let until = defaults.object(forKey: enabledUntilKey) as? Date else { return false }
        if until < now {
            defaults.removeObject(forKey: enabledUntilKey)
            return false
        }
        return true
    }

    /// A new trace file when recording is on, else nil.
    static func startIfEnabled(header: [String: TraceValue]) -> DebugTraceRecorder? {
        #if DEBUG
        guard isEnabled() else { return nil }
        return DebugTraceRecorder(header: header)
        #else
        // Release and TestFlight builds never record (they have no file sharing either), even
        // after a Debug build of the same app remembered the opt-in.
        UserDefaults.standard.removeObject(forKey: enabledUntilKey)
        return nil
        #endif
    }

    /// Writes out what is buffered, for example when the app goes to the background.
    func flush() {
        queue.async { self.flushLocked(force: true) }
    }

    init?(header: [String: TraceValue], directory: URL? = nil) {
        let fileManager = FileManager.default
        guard let documents = directory ?? fileManager.urls(for: .documentDirectory, in: .userDomainMask).first else {
            return nil
        }
        let folder = documents.appendingPathComponent("GilnunTraces", isDirectory: true)
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = "yyyyMMdd-HHmmss"
        let url = folder.appendingPathComponent("trace-\(formatter.string(from: Date())).jsonl")
        do {
            try fileManager.createDirectory(at: folder, withIntermediateDirectories: true)
            guard fileManager.createFile(atPath: url.path, contents: nil) else { return nil }
            handle = try FileHandle(forWritingTo: url)
        } catch {
            print("Debug trace unavailable: \(error)")
            return nil
        }
        fileURL = url
        var fields = header
        fields["k"] = .string("hdr")
        fields["format"] = .int(Self.formatVersion)
        fields["wall"] = .string(ISO8601DateFormatter().string(from: Date()))
        fields["uptime"] = .double(ProcessInfo.processInfo.systemUptime)
        fields["model"] = .string(Self.deviceModel)
        fields["os"] = .string(ProcessInfo.processInfo.operatingSystemVersionString)
        let info = Bundle.main.infoDictionary
        fields["app"] = .string("\(info?["CFBundleShortVersionString"] as? String ?? "?") (\(info?["CFBundleVersion"] as? String ?? "?"))")
        append(TraceValue.object(fields).json)
        print("Debug trace recording to \(url.path)")
    }

    deinit {
        // Every queued write holds a reference, so none is pending here, and this may run on
        // `queue` itself (the last write releasing it): flush directly, never `queue.sync`.
        flushLocked(force: true)
        try? handle.close()
    }

    // MARK: - Lines

    /// One device-motion sample, in the order the motion handler received it.
    func motion(_ motion: CMDeviceMotion) {
        let attitude = motion.attitude
        let quaternion = attitude.quaternion
        append(TraceValue.object([
            "k": .string("m"),
            "t": .double(motion.timestamp),
            "ua": .vector(motion.userAcceleration.x, motion.userAcceleration.y, motion.userAcceleration.z),
            "g": .vector(motion.gravity.x, motion.gravity.y, motion.gravity.z),
            "rr": .vector(motion.rotationRate.x, motion.rotationRate.y, motion.rotationRate.z),
            "q": .array([.double(quaternion.x), .double(quaternion.y), .double(quaternion.z), .double(quaternion.w)]),
            "rpy": .vector(attitude.roll, attitude.pitch, attitude.yaw),
        ]).json)
    }

    /// One analyzed live frame: what `SceneAnalyzer.analyze` got and what it chose.
    ///
    /// - Parameters:
    ///   - distances: LiDAR distance per raw detection (same order), nil without a reading.
    ///   - spoken: The sentence handed to speech (guidance plus any braille sentence).
    func frame(
        now: TimeInterval,
        capturedAt: TimeInterval,
        frameSize: CGSize,
        detections: [RawDetection],
        distances: [Double?],
        hasDepth: Bool,
        gravity: (x: Double, y: Double, z: Double)?,
        walkingSpeed: Double?,
        focalLength: Double?,
        cameraYaw: Double?,
        result: LiveSceneResult,
        spoken: String
    ) {
        let raw: [TraceValue] = detections.enumerated().map { index, detection in
            let box = detection.bbox
            return .array([
                .string(detection.label), .double(detection.confidence),
                .double(box.x1), .double(box.y1), .double(box.x2), .double(box.y2),
                index < distances.count ? .optionalDouble(distances[index]) : .null,
            ])
        }
        let chosen: [TraceValue] = result.detections.map { detection in
            .array([
                detection.trackID.map { .int($0) } ?? .null,
                .string(detection.label),
                .bool(detection.approaching),
                .optionalDouble(detection.growthRatio),
                .optionalDouble(detection.distanceMeters),
                .int(detection.riskScore),
                .string(detection.position.rawValue),
            ])
        }
        append(TraceValue.object([
            "k": .string("f"),
            "t": .double(now),
            "cap": .double(capturedAt),
            "w": .double(Double(frameSize.width)),
            "h": .double(Double(frameSize.height)),
            "fl": .optionalDouble(focalLength),
            "g": gravity.map { .vector($0.x, $0.y, $0.z) } ?? .null,
            "v": .optionalDouble(walkingSpeed),
            "yaw": .optionalDouble(cameraYaw),
            "hd": .optionalDouble(result.walkingHeading),
            "depth": .bool(hasDepth),
            "d": .array(raw),
            "o": .array(chosen),
            "obs": result.closeObstacle.map { .array([.double($0.distance), .bool($0.isHeadHeight)]) } ?? .null,
            "say": .string(spoken),
            "urg": .string(result.voiceUrgency.rawValue),
            "stop": .bool(result.isStopWarning),
            "fu": .bool(result.isApproachFollowUp),
        ]).json)
    }

    /// Something else worth lining up with the frames: a sentence that was never heard
    /// ("drop"), a mode change ("mode").
    func note(_ kind: String, _ text: String, at time: TimeInterval = ProcessInfo.processInfo.systemUptime) {
        append(TraceValue.object(["k": .string(kind), "t": .double(time), "text": .string(text)]).json)
    }

    // MARK: - Writing

    private func append(_ line: String) {
        var data = Data(line.utf8)
        data.append(0x0A)
        queue.async {
            guard !self.full else { return }
            if self.written + self.buffer.count + data.count > Self.maxFileBytes {
                self.full = true
                self.buffer.append(Data("{\"k\":\"full\"}\n".utf8))
                self.flushLocked(force: true)
                return
            }
            self.buffer.append(data)
            self.flushLocked(force: false)
        }
    }

    /// On `queue`. Writes about once a second, so a crash loses at most a second.
    private func flushLocked(force: Bool) {
        let now = ProcessInfo.processInfo.systemUptime
        guard !buffer.isEmpty, force || buffer.count >= 64_000 || now - lastFlush >= 1 else { return }
        do {
            try handle.write(contentsOf: buffer)
            written += buffer.count
        } catch {
            full = true
        }
        buffer.removeAll(keepingCapacity: true)
        lastFlush = now
    }

    private static var deviceModel: String {
        var info = utsname()
        uname(&info)
        return withUnsafeBytes(of: &info.machine) { bytes in
            String(decoding: bytes.prefix { $0 != 0 }, as: UTF8.self)
        }
    }
}

/// A minimal JSON value whose doubles print in Swift's shortest round-trip form.
nonisolated indirect enum TraceValue {
    case null
    case bool(Bool)
    case int(Int)
    case double(Double)
    case string(String)
    case array([TraceValue])
    case object([String: TraceValue])

    static func optionalDouble(_ value: Double?) -> TraceValue {
        value.map { .double($0) } ?? .null
    }

    static func vector(_ x: Double, _ y: Double, _ z: Double) -> TraceValue {
        .array([.double(x), .double(y), .double(z)])
    }

    var json: String {
        switch self {
        case .null:
            return "null"
        case .bool(let value):
            return value ? "true" : "false"
        case .int(let value):
            return String(value)
        case .double(let value):
            return value.isFinite ? value.description : "null"
        case .string(let value):
            return Self.quoted(value)
        case .array(let values):
            return "[" + values.map(\.json).joined(separator: ",") + "]"
        case .object(let fields):
            // Sorted keys: the same frame always prints the same line.
            return "{" + fields.sorted { $0.key < $1.key }.map { Self.quoted($0.key) + ":" + $0.value.json }.joined(separator: ",") + "}"
        }
    }

    private static func quoted(_ text: String) -> String {
        var out = "\""
        for scalar in text.unicodeScalars {
            switch scalar {
            case "\"": out += "\\\""
            case "\\": out += "\\\\"
            case "\n": out += "\\n"
            case "\r": out += "\\r"
            case "\t": out += "\\t"
            default:
                if scalar.value < 0x20 {
                    out += String(format: "\\u%04x", scalar.value)
                } else {
                    out.unicodeScalars.append(scalar)
                }
            }
        }
        return out + "\""
    }
}
