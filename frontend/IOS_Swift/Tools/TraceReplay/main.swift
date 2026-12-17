import Foundation

// Gilnun field-trace replay (macOS). Runs a trace recorded by DebugTraceRecorder through the app's
// own tracker/estimator/guidance sources (compiled in by replay.sh) and prints
//   - whether the replay reproduces what the phone decided (speed and approach flags, exactly),
//   - the walking bouts with the estimated speed against the ground truth in ground.json,
//   - pitch / yaw statistics per bout (phone height and hold angle assumptions),
//   - every track the plain growth test flagged, and whether the walking-aware test kept it,
//   - for each object in ground.json: its true distance at the first spoken sentence about it.
//
// Usage: gilnun-replay <trace.jsonl> [--ground ground.json] [--speed replayed|recorded|none]
//                      [--verbose] [--csv speed.csv]

// MARK: - Arguments

var tracePath: String?
var groundPath: String?
var speedMode = "replayed"
var verbose = false
var csvPath: String?
do {
    var it = CommandLine.arguments.dropFirst().makeIterator()
    while let arg = it.next() {
        switch arg {
        case "--ground": groundPath = it.next()
        case "--speed": speedMode = it.next() ?? speedMode
        case "--verbose", "-v": verbose = true
        case "--csv": csvPath = it.next()
        default: tracePath = arg
        }
    }
}
guard let tracePath else {
    print("usage: gilnun-replay <trace.jsonl> [--ground ground.json] [--speed replayed|recorded|none] [--verbose] [--csv out.csv]")
    exit(2)
}

// MARK: - Trace

func num(_ any: Any?) -> Double? { (any as? NSNumber)?.doubleValue }
func vec(_ any: Any?) -> (x: Double, y: Double, z: Double)? {
    guard let a = any as? [NSNumber], a.count == 3 else { return nil }
    return (a[0].doubleValue, a[1].doubleValue, a[2].doubleValue)
}

struct MotionSample {
    let t: Double
    let ua: (x: Double, y: Double, z: Double)
    let g: (x: Double, y: Double, z: Double)
    let rr: (x: Double, y: Double, z: Double)?
    let yaw: Double?
    var vertical: Double {
        let length = (g.x * g.x + g.y * g.y + g.z * g.z).squareRoot()
        return length > 0.1 ? -(ua.x * g.x + ua.y * g.y + ua.z * g.z) / length : 0
    }
    var magnitude: Double { (ua.x * ua.x + ua.y * ua.y + ua.z * ua.z).squareRoot() }
}

struct RecordedOutput {
    let trackID: Int?
    let label: String
    let approaching: Bool
    let growth: Double?
}

struct TraceFrame {
    let t: Double
    let w: Double
    let h: Double
    let focal: Double?
    let gravity: (x: Double, y: Double, z: Double)?
    let speed: Double?
    let captured: Double?
    let cameraYaw: Double?
    let heading: Double?
    /// Format 2 and later record the camera yaw (null when unknown); older traces have no key.
    let hasYaw: Bool
    let raw: [RawDetection]
    let distances: [Double?]
    let outputs: [RecordedOutput]
    let say: String
}

enum Line {
    case motion(MotionSample)
    case frame(TraceFrame)
    case note(kind: String, t: Double, text: String)
}

var header: [String: Any] = [:]
var lines: [Line] = []
var badLines = 0
guard let text = try? String(contentsOfFile: tracePath, encoding: .utf8) else {
    print("cannot read \(tracePath)")
    exit(1)
}
for rawLine in text.split(separator: "\n", omittingEmptySubsequences: true) {
    guard let obj = (try? TraceJSON.parse(rawLine)) as? [String: Any],
          let kind = obj["k"] as? String else {
        badLines += 1  // a line cut off by a crash or the size cap
        continue
    }
    switch kind {
    case "hdr":
        header = obj
    case "m":
        guard let t = num(obj["t"]), let ua = vec(obj["ua"]), let g = vec(obj["g"]) else { badLines += 1; continue }
        lines.append(.motion(MotionSample(t: t, ua: ua, g: g, rr: vec(obj["rr"]), yaw: vec(obj["rpy"])?.z)))
    case "f":
        guard let t = num(obj["t"]), let w = num(obj["w"]), let h = num(obj["h"]) else { badLines += 1; continue }
        var raw: [RawDetection] = []
        var distances: [Double?] = []
        for d in obj["d"] as? [[Any]] ?? [] {
            guard d.count >= 6, let label = d[0] as? String else { continue }
            let n = (1...5).map { num(d[$0]) ?? 0 }
            raw.append(RawDetection(label: label, confidence: n[0], bbox: BoundingBox(x1: n[1], y1: n[2], x2: n[3], y2: n[4])))
            distances.append(d.count > 6 ? num(d[6]) : nil)
        }
        let outputs = (obj["o"] as? [[Any]] ?? []).map { o in
            RecordedOutput(trackID: (o[0] as? NSNumber)?.intValue, label: o[1] as? String ?? "",
                           approaching: (o[2] as? Bool) ?? false, growth: num(o[3]))
        }
        lines.append(.frame(TraceFrame(t: t, w: w, h: h, focal: num(obj["fl"]), gravity: vec(obj["g"]),
                                       speed: num(obj["v"]), captured: num(obj["cap"]), cameraYaw: num(obj["yaw"]),
                                       heading: num(obj["hd"]), hasYaw: obj.keys.contains("yaw"), raw: raw, distances: distances,
                                       outputs: outputs, say: obj["say"] as? String ?? "")))
    default:
        lines.append(.note(kind: kind, t: num(obj["t"]) ?? 0, text: obj["text"] as? String ?? ""))
    }
}
let frames: [TraceFrame] = lines.compactMap { if case .frame(let f) = $0 { return f } else { return nil } }
let motions: [MotionSample] = lines.compactMap { if case .motion(let m) = $0 { return m } else { return nil } }
guard let firstT = (frames.first?.t).map({ min($0, motions.first?.t ?? $0) }) ?? motions.first?.t else {
    print("trace has no frames and no motion samples")
    exit(1)
}
func rel(_ t: Double) -> String { String(format: "%7.2f", t - firstT) }
func f2(_ v: Double?) -> String { v.map { String(format: "%.2f", $0) } ?? "  - " }
func median(_ values: [Double]) -> Double? {
    guard !values.isEmpty else { return nil }
    let s = values.sorted()
    return s.count % 2 == 1 ? s[s.count / 2] : (s[s.count / 2 - 1] + s[s.count / 2]) / 2
}

// MARK: - Ground truth (optional)

struct GroundSegment { let index: Int; let distance: Double?; let note: String }
struct GroundObject {
    let segment: Int; let label: String; let startDistance: Double; let lateral: Double?
    let speedTowardUser: Double; let note: String
}
var groundSegments: [Int: GroundSegment] = [:]
var groundObjects: [GroundObject] = []
if let groundPath {
    guard let data = FileManager.default.contents(atPath: groundPath),
          let obj = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else {
        print("cannot read \(groundPath)")
        exit(1)
    }
    for s in obj["segments"] as? [[String: Any]] ?? [] {
        guard let index = (s["index"] as? NSNumber)?.intValue else { continue }
        groundSegments[index] = GroundSegment(index: index, distance: num(s["distance_m"]), note: s["note"] as? String ?? "")
    }
    for o in obj["objects"] as? [[String: Any]] ?? [] {
        guard let segment = (o["segment"] as? NSNumber)?.intValue, let label = o["label"] as? String,
              let start = num(o["start_distance_m"]) else { continue }
        groundObjects.append(GroundObject(segment: segment, label: label, startDistance: start, lateral: num(o["lateral_m"]),
                                          speedTowardUser: num(o["speed_toward_user_m_s"]) ?? 0, note: o["note"] as? String ?? ""))
    }
}

// MARK: - Replay

func rounded(_ value: Double, places: Int) -> Double {
    let scale = pow(10, Double(places))
    return (value * scale).rounded(.toNearestOrEven) / scale
}

/// SceneAnalyzer.analyze up to the guidance choice, with the recorded LiDAR distances injected
/// (the trace has no depth maps, so the close-obstacle check is not replayed).
final class Pipeline {
    let tracker = ApproachTracker(minGrowthRatio: 1.28)
    let events: GuidanceEventTracker
    private var state: UInt64 = 42 &+ 0x9E3779B97F4A7C15

    init() {
        var box: Pipeline?
        events = GuidanceEventTracker(calmerSpeech: true, random: { upper in (box?.nextRandom() ?? 0.5) * upper })
        box = self
    }

    func nextRandom() -> Double {
        state = state &+ 0x9E3779B97F4A7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        z = z ^ (z >> 31)
        return Double(z >> 11) / Double(1 << 53)
    }

    func reset() {
        tracker.reset()
        events.reset()
    }

    func detections(_ frame: TraceFrame) -> [SceneDetection] {
        let frameArea = max(1, frame.w * frame.h)
        return frame.raw.enumerated().compactMap { index, raw -> SceneDetection? in
            let areaRatio = rounded(min(1, raw.bbox.area / frameArea), places: 6)
            guard areaRatio >= 0.01 else { return nil }
            let bbox = BoundingBox(x1: rounded(raw.bbox.x1, places: 2), y1: rounded(raw.bbox.y1, places: 2),
                                   x2: rounded(raw.bbox.x2, places: 2), y2: rounded(raw.bbox.y2, places: 2))
            return SceneDetection(
                label: raw.label, koreanLabel: SceneAnalyzer.koreanLabels[raw.label] ?? raw.label,
                confidence: rounded(raw.confidence, places: 4), bbox: bbox, frameWidth: frame.w,
                position: HorizontalPosition(centerX: raw.bbox.centerX, frameWidth: frame.w), areaRatio: areaRatio,
                verticalRatio: rounded(max(0, min(1, raw.bbox.y2 / max(1, frame.h))), places: 4),
                distanceMeters: index < frame.distances.count ? frame.distances[index] : nil)
        }
    }

    func run(_ frame: TraceFrame, ego: EgoMotion?) -> (detections: [SceneDetection], say: String) {
        var dets = detections(frame)
        let tracked = tracker.update(dets.map { (label: $0.label, bbox: $0.bbox) }, frameWidth: frame.w, frameHeight: frame.h,
                                     now: frame.t, ego: ego, distances: dets.map(\.distanceMeters))
        for (i, track) in tracked.enumerated() {
            dets[i].trackID = track.trackID
            if let g = track.growthRatio {
                dets[i].approaching = true
                dets[i].growthRatio = g
                dets[i].crossing = track.crossing
            }
        }
        let prioritized = GuidanceRules.enrichAndPrioritize(dets)
        let chosen = prioritized.isEmpty ? [] : events.chooseEvents(prioritized, now: frame.t, limit: 2)
        return (dets, chosen.map(\.message).joined(separator: " "))
    }
}

/// Ground distance of the box bottom, as ApproachTracker computes it (display only).
func groundDistance(_ box: BoundingBox, frameHeight: Double, ego: EgoMotion?) -> Double? {
    guard let ego, box.y2 < 0.99 * frameHeight, ego.focalLength > 0 else { return nil }
    let below = ego.pitch + atan((box.y2 - frameHeight / 2) / ego.focalLength)
    guard below >= 2 * Double.pi / 180 else { return nil }
    return ego.cameraHeight / tan(below)
}

struct TrackSummary {
    let id: Int
    let label: String
    var firstSeen: Double
    var lastSeen: Double
    var frames = 0
    var plainFlags = 0
    var keptFlags = 0
    var firstPlain: (t: Double, z: Double?)?
    var firstKept: (t: Double, z: Double?)?
    var crossingFlags = 0
    var firstCrossing: (t: Double, z: Double?)?
    var nearest: Double?
    var lateralSum = 0.0
    var lateralCount = 0
}

let estimator = WalkingSpeedEstimator()
let yawTracker = CameraYawTracker()
var yawChecked = 0, yawEqual = 0, headingChecked = 0, headingEqual = 0
var firstHeadingMismatch: String?
let walkingAware = Pipeline()
let plain = Pipeline()
var tracks: [Int: TrackSummary] = [:]
var speedChecked = 0, speedEqual = 0, speedMaxDiff = 0.0
var appChecked = 0, appEqual = 0
var firstAppMismatch: String?
var replaySpeeds: [(t: Double, v: Double?, pitch: Double?)] = []
/// Per frame: camera yaw and the walking direction the tracker used, both relative to the camera (degrees).
var replayHeadings: [(t: Double, yaw: Double?, offset: Double?)] = []
var previousKept: Set<Int> = []
var previousPlain: Set<Int> = []
var timeline: [String] = []
var replaySay: [(t: Double, say: String)] = []

for line in lines {
    switch line {
    case .motion(let m):
        estimator.add(time: m.t, userAcceleration: m.ua, gravity: m.g)
        if let rr = m.rr { yawTracker.add(time: m.t, rotationRate: rr, gravity: m.g) }
    case .note(let kind, let t, let text):
        if verbose { timeline.append("\(rel(t))  \(kind.uppercased())  \(text)") }
        // A mode change resets SceneAnalyzer (not the walking-speed estimator) on the phone.
        if kind == "reset" {
            walkingAware.reset()
            plain.reset()
        }
    case .frame(let frame):
        let replayed = estimator.speed(at: frame.t)
        if speedMode == "replayed", frame.speed != nil || estimator.hasData {
            speedChecked += 1
            if replayed == frame.speed { speedEqual += 1 }
            if let a = replayed, let b = frame.speed { speedMaxDiff = max(speedMaxDiff, abs(a - b)) }
        }
        let speed: Double? = speedMode == "recorded" ? frame.speed : speedMode == "none" ? nil : replayed
        let pitch = frame.gravity.flatMap { EgoMotion.pitch(gravity: $0) }
        var ego: EgoMotion?
        // A trace from before the camera yaw was recorded is replayed without it, as it ran.
        let yaw = frame.hasYaw ? yawTracker.yaw(at: frame.captured ?? frame.t) : nil
        if frame.hasYaw {
            yawChecked += 1
            if yaw == frame.cameraYaw { yawEqual += 1 }
        }
        if let speed, let focal = frame.focal, let pitch { ego = EgoMotion(speed: speed, focalLength: focal, pitch: pitch, cameraYaw: yaw) }
        replaySpeeds.append((frame.t, speed, pitch))

        let a = walkingAware.run(frame, ego: ego)
        let b = plain.run(frame, ego: nil)
        let offset = walkingAware.tracker.currentHeading.flatMap { h in yaw.map { (h - $0) * 180 / .pi } }
        replayHeadings.append((frame.t, yaw.map { $0 * 180 / .pi }, offset))
        if frame.hasYaw {
            headingChecked += 1
            if walkingAware.tracker.currentHeading == frame.heading {
                headingEqual += 1
            } else if firstHeadingMismatch == nil {
                firstHeadingMismatch = "\(rel(frame.t)) phone \(String(describing: frame.heading)) replay \(String(describing: walkingAware.tracker.currentHeading))"
            }
        }

        // Did the phone decide the same? (multiset of track id, flag, growth)
        if !frame.outputs.isEmpty || !frame.raw.isEmpty {
            appChecked += 1
            let mine = a.detections.map { "\($0.trackID ?? -1)/\($0.approaching)/\($0.growthRatio.map { String($0) } ?? "-")" }.sorted()
            let theirs = frame.outputs.map { "\($0.trackID ?? -1)/\($0.approaching)/\($0.growth.map { String($0) } ?? "-")" }.sorted()
            if mine == theirs { appEqual += 1 } else if firstAppMismatch == nil {
                firstAppMismatch = "\(rel(frame.t)) phone \(theirs) replay \(mine)"
            }
        }

        var kept: Set<Int> = []
        var flagged: Set<Int> = []
        for (det, plainDet) in zip(a.detections, b.detections) {
            guard let id = det.trackID else { continue }
            let z = det.distanceMeters ?? groundDistance(det.bbox, frameHeight: frame.h, ego: ego)
            var s = tracks[id] ?? TrackSummary(id: id, label: det.label, firstSeen: frame.t, lastSeen: frame.t)
            s.frames += 1
            s.lastSeen = frame.t
            if let z { s.nearest = min(s.nearest ?? z, z) }
            if let z, let ego, ego.focalLength > 0 {
                s.lateralSum += ((det.bbox.x1 + det.bbox.x2) / 2 - frame.w / 2) * z / ego.focalLength
                s.lateralCount += 1
            }
            if plainDet.approaching {
                s.plainFlags += 1
                flagged.insert(id)
                if s.firstPlain == nil { s.firstPlain = (frame.t, z) }
            }
            if det.approaching {
                s.keptFlags += 1
                kept.insert(id)
                if s.firstKept == nil { s.firstKept = (frame.t, z) }
            }
            if det.crossing {
                s.crossingFlags += 1
                if s.firstCrossing == nil { s.firstCrossing = (frame.t, z) }
            }
            tracks[id] = s
            if verbose, kept.contains(id) != previousKept.contains(id) || flagged.contains(id) != previousPlain.contains(id) {
                let state = det.approaching ? "APPROACH" : plainDet.approaching ? "dropped-by-walking-test" : "-"
                timeline.append("\(rel(frame.t))  #\(id) \(det.label) \(state)  z=\(f2(z)) v=\(f2(speed)) growth=\(f2(plainDet.growthRatio))")
            }
        }
        previousKept = kept
        if !a.say.isEmpty { replaySay.append((frame.t, a.say)) }
        previousPlain = flagged
        if verbose, !frame.say.isEmpty || !a.say.isEmpty {
            timeline.append("\(rel(frame.t))  SAY phone: \(frame.say)" + (a.say != frame.say ? "   | replay: \(a.say)" : ""))
        }
    }
}

// MARK: - Walking bouts from the raw vertical acceleration (independent of the estimator)

struct Bout { let index: Int; let start: Double; let end: Double }
var bouts: [Bout] = []
if !motions.isEmpty {
    let window = 1.0
    var walking: [(t: Double, on: Bool)] = []
    var lo = 0, sum = 0.0, sumSq = 0.0
    var values = motions.map(\.vertical)
    for (i, m) in motions.enumerated() {
        sum += values[i]; sumSq += values[i] * values[i]
        while motions[lo].t < m.t - window { sum -= values[lo]; sumSq -= values[lo] * values[lo]; lo += 1 }
        let n = Double(i - lo + 1)
        let rms = (max(0, sumSq / n - (sum / n) * (sum / n))).squareRoot()
        walking.append((m.t, rms > 0.04))
    }
    values.removeAll()
    var start: Double?
    var lastOn = -Double.infinity
    var raw: [(Double, Double)] = []
    for w in walking {
        if w.on {
            if start == nil || w.t - lastOn > 1.5 {
                if let s = start, lastOn - s >= 3 { raw.append((s, lastOn)) }
                start = w.t
            }
            lastOn = w.t
        }
    }
    if let s = start, lastOn - s >= 3 { raw.append((s, lastOn)) }
    // The RMS window lags by half a window at each end.
    bouts = raw.enumerated().map { Bout(index: $0.offset + 1, start: $0.element.0 - window / 2, end: $0.element.1 - window / 2) }
}

/// Shake markers: three or more |userAcceleration| peaks above 1.0 g within 2 s.
var shakes: [Double] = []
do {
    var peaks: [Double] = []
    for m in motions where m.magnitude > 1.0 {
        if let last = peaks.last, m.t - last < 0.25 { continue }
        peaks.append(m.t)
    }
    var i = 0
    while i < peaks.count {
        var j = i
        while j + 1 < peaks.count && peaks[j + 1] - peaks[i] <= 2 { j += 1 }
        if j - i + 1 >= 3 { shakes.append(peaks[i]); i = j + 1 } else { i += 1 }
    }
}

// MARK: - Report

let duration = (max(frames.last?.t ?? 0, motions.last?.t ?? 0)) - firstT
print("TRACE \(tracePath)")
print("  device \(header["model"] ?? "?")  iOS \(header["os"] ?? "?")  app \(header["app"] ?? "?")  lidar \(header["lidar"] ?? "?")  fov \(header["fov"] ?? "?")")
let motionDt = median(zip(motions.dropFirst(), motions).map { $0.t - $1.t })
let frameDt = median(zip(frames.dropFirst(), frames).map { $0.t - $1.t })
print(String(format: "  %.1f s, %d frames (median %.3f s apart), %d motion samples (median %.3f s apart), %d unreadable lines",
             duration, frames.count, frameDt ?? 0, motions.count, motionDt ?? 0, badLines))
print("CONSISTENCY (replay must equal the phone; a difference means the trace or the build differs)")
if speedMode == "replayed" {
    print(String(format: "  walking speed: %d/%d frames identical, max |diff| %.3g m/s", speedEqual, speedChecked, speedMaxDiff))
} else {
    print("  walking speed: --speed \(speedMode) (recorded speeds not checked)")
}
print("  approach flags: \(appEqual)/\(appChecked) frames identical" + (firstAppMismatch.map { ", first difference at \($0)" } ?? ""))
print("  camera yaw: \(yawEqual)/\(yawChecked) frames identical")
print("  walking direction: \(headingEqual)/\(headingChecked) frames identical" + (firstHeadingMismatch.map { ", first difference at \($0)" } ?? ""))

print("WALKING BOUTS (vertical-acceleration RMS > 0.04 g, at least 3 s; ground truth from --ground)")
print("   #   start     end   dur  est_walk  est_med  nil%  zero%  first>0  true   est/true  pitch_mean  pitch_sd  yaw_drift  yaw_sd  yaw_vs_b1")
var firstBoutYaw: Double?
var previousYaw: Double?
for bout in bouts {
    let inside = replaySpeeds.filter { $0.t >= bout.start && $0.t <= bout.end }
    let known = inside.compactMap(\.v)
    let moving = known.filter { $0 > 0 }
    let nilShare = inside.isEmpty ? 0 : Double(inside.count - known.count) / Double(inside.count)
    let zeroShare = inside.isEmpty ? 0 : Double(known.count - moving.count) / Double(inside.count)
    let firstMoving = inside.first { ($0.v ?? 0) > 0 }.map { $0.t - bout.start }
    let pitches = inside.compactMap(\.pitch).map { $0 * 180 / .pi }
    let pitchMean = pitches.isEmpty ? nil : pitches.reduce(0, +) / Double(pitches.count)
    let pitchSD = pitchMean.map { m in (pitches.map { ($0 - m) * ($0 - m) }.reduce(0, +) / Double(pitches.count)).squareRoot() }
    let yaws = motions.filter { $0.t >= bout.start && $0.t <= bout.end }.compactMap(\.yaw).map { $0 * 180 / .pi }
    // Unwrapped yaw relative to the bout's first second: a steady turned hold shows as drift.
    var unwrapped: [Double] = []
    for y in yaws {
        var v = y
        if let last = unwrapped.last ?? previousYaw { while v - last > 180 { v -= 360 }; while v - last < -180 { v += 360 } }
        unwrapped.append(v)
    }
    let yawStart = unwrapped.prefix(10).reduce(0, +) / Double(max(1, min(10, unwrapped.count)))
    let yawEnd = unwrapped.suffix(10).reduce(0, +) / Double(max(1, min(10, unwrapped.count)))
    let yawMean = unwrapped.isEmpty ? 0 : unwrapped.reduce(0, +) / Double(unwrapped.count)
    if let last = unwrapped.last { previousYaw = last }
    if firstBoutYaw == nil, !unwrapped.isEmpty { firstBoutYaw = yawMean }
    // Mean heading against bout 1 (same app session: CoreMotion's arbitrary yaw reference holds).
    let yawVsFirst = unwrapped.isEmpty ? nil : firstBoutYaw.map { yawMean - $0 }
    let yawSD = unwrapped.isEmpty ? 0 : (unwrapped.map { ($0 - yawMean) * ($0 - yawMean) }.reduce(0, +) / Double(unwrapped.count)).squareRoot()
    let afterStart = inside.drop { ($0.v ?? 0) <= 0 }.compactMap(\.v)
    let estMean = afterStart.isEmpty ? nil : afterStart.reduce(0, +) / Double(afterStart.count)
    let truth = groundSegments[bout.index]?.distance.map { $0 / (bout.end - bout.start) }
    let ratio = (estMean != nil && truth != nil) ? estMean! / truth! : nil
    print(String(format: "  %2d %7.1f %7.1f %5.1f    %@     %@  %4.0f  %5.0f    %@   %@    %@       %@      %@     %@   %@   %@",
                 bout.index, bout.start - firstT, bout.end - firstT, bout.end - bout.start, f2(estMean), f2(median(moving)),
                 nilShare * 100, zeroShare * 100, f2(firstMoving), f2(truth), f2(ratio), f2(pitchMean), f2(pitchSD),
                 f2(unwrapped.isEmpty ? nil : yawEnd - yawStart), f2(unwrapped.isEmpty ? nil : yawSD), f2(yawVsFirst))
          + (groundSegments[bout.index].map { "  " + $0.note } ?? ""))
}
if !shakes.isEmpty { print("SHAKE MARKERS at " + shakes.map { rel($0).trimmingCharacters(in: .whitespaces) + " s" }.joined(separator: ", ")) }

print("TRACKS THE PLAIN GROWTH TEST FLAGGED (z: LiDAR or ground plane, h=1.25 m)")
print("    id  label        seen_s  frames  plain  kept  first_plain(t, z)   first_kept(t, z)   nearest_z  mean_lateral  crossing  first_crossing(t, z)")
for s in tracks.values.sorted(by: { $0.firstSeen < $1.firstSeen }) where s.plainFlags > 0 || s.keptFlags > 0 {
    let fp = s.firstPlain.map { "\(rel($0.t)) \(f2($0.z))" } ?? "        -    "
    let fk = s.firstKept.map { "\(rel($0.t)) \(f2($0.z))" } ?? "        -    "
    let lat = s.lateralCount > 0 ? s.lateralSum / Double(s.lateralCount) : nil
    let fc = s.firstCrossing.map { "\(rel($0.t)) \(f2($0.z))" } ?? "-"
    let paddedLabel = s.label.padding(toLength: max(11, s.label.count), withPad: " ", startingAt: 0)
    print(String(format: "  %4d  %@ %6.1f  %6d  %5d  %4d  %@    %@     %@      %@        %4d  %@",
                 s.id, paddedLabel, s.lastSeen - s.firstSeen, s.frames, s.plainFlags, s.keptFlags, fp, fk, f2(s.nearest), f2(lat), s.crossingFlags, fc))
}
// R2: a "crossing" flag on a parked car or a fixed object is a false alarm spoken as critical.
let crossingTracks = tracks.values.filter { $0.crossingFlags > 0 }
print("  crossing (R2): \(crossingTracks.reduce(0) { $0 + $1.crossingFlags }) frames on \(crossingTracks.count) tracks"
      + (crossingTracks.isEmpty ? "" : " (" + crossingTracks.sorted { $0.id < $1.id }.map { "#\($0.id) \($0.label)" }.joined(separator: ", ") + ")"))

if !groundObjects.isEmpty {
    print("GROUND-TRUTH OBJECTS (true distance = start - (walking speed + object speed) * time since bout start)")
    for object in groundObjects {
        guard let bout = bouts.first(where: { $0.index == object.segment }) else {
            print("  segment \(object.segment) \(object.label): no such walking bout"); continue
        }
        let walkSpeed = groundSegments[bout.index]?.distance.map { $0 / (bout.end - bout.start) }
        func trueDistance(_ t: Double) -> Double? {
            walkSpeed.map { object.startDistance - ($0 + object.speedTowardUser) * max(0, t - bout.start) }
        }
        let korean = SceneAnalyzer.koreanLabels[object.label] ?? object.label
        let said = frames.first { $0.t >= bout.start && $0.t <= bout.end + 2 && $0.say.contains(korean) }
        let saidApproach = frames.first { $0.t >= bout.start && $0.t <= bout.end + 2 && $0.say.contains(korean) && $0.say.contains("가까워") }
        let replayNamed = replaySay.first { $0.t >= bout.start && $0.t <= bout.end + 2 && $0.say.contains(korean) && $0.say.contains("가까워") }
        let candidates = tracks.values.filter { $0.label == object.label && $0.lastSeen >= bout.start && $0.firstSeen <= bout.end }
        let firstKept = candidates.compactMap(\.firstKept).filter { $0.t >= bout.start }.min { $0.t < $1.t }
        let firstPlain = candidates.compactMap(\.firstPlain).filter { $0.t >= bout.start }.min { $0.t < $1.t }
        print("  segment \(object.segment) \(object.label) from \(object.startDistance) m" + (object.lateral.map { ", lateral \($0) m" } ?? "") + (object.note.isEmpty ? "" : " (\(object.note))"))
        print("     first sentence naming it:      " + (said.map { "\(rel($0.t)) s, true \(f2(trueDistance($0.t))) m  \"\($0.say)\"" } ?? "never"))
        print("     first approach sentence:       " + (saidApproach.map { "\(rel($0.t)) s, true \(f2(trueDistance($0.t))) m" } ?? "never"))
        print("     replay approach sentence:      " + (replayNamed.map { "\(rel($0.t)) s, true \(f2(trueDistance($0.t))) m  \"\($0.say)\"" } ?? "never"))
        print("     first flag, walking-aware:     " + (firstKept.map { "\(rel($0.t)) s, true \(f2(trueDistance($0.t))) m, estimated \(f2($0.z)) m" } ?? "never"))
        print("     first flag, plain growth test: " + (firstPlain.map { "\(rel($0.t)) s, true \(f2(trueDistance($0.t))) m, estimated \(f2($0.z)) m" } ?? "never"))
    }
}

if verbose {
    print("TIMELINE")
    for line in timeline { print("  " + line) }
}
if let csvPath {
    var out = "t,speed,pitch_deg,yaw_deg,walking_offset_deg\n"
    for (s, h) in zip(replaySpeeds, replayHeadings) {
        out += String(format: "%.3f,%@,%@,%@,%@\n", s.t - firstT, s.v.map { String($0) } ?? "", s.pitch.map { String($0 * 180 / .pi) } ?? "",
                      h.yaw.map { String($0) } ?? "", h.offset.map { String($0) } ?? "")
    }
    try? out.write(toFile: csvPath, atomically: true, encoding: .utf8)
}
