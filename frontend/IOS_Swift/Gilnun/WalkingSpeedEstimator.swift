import Foundation

/// Walking speed from the phone's own motion, without the Motion & Fitness permission.
///
/// Fed with CoreMotion device motion (`userAcceleration` projected on `gravity`, in g), it
/// counts steps as peaks of the vertical acceleration and turns the step rate into a speed with
/// a fixed step length, short on purpose so the speed errs low (toward the plain growth test);
/// lag: three steps (about 1.2 s) after starting to walk, `maxStepInterval` after stopping.
/// Port of `vision/walking_speed.py`; keep the two identical.
nonisolated final class WalkingSpeedEstimator: @unchecked Sendable {
    /// Short on purpose: a cautious walker with a cane steps about 0.5 m. Reading the speed too
    /// high would take real movers for things the user walks toward; too low only keeps today's
    /// flags.
    static let stepLength = 0.55
    /// A step peak rises above this (g) ...
    static let peakThreshold = 0.05
    /// ... and the next one counts only after the signal fell below minus this.
    static let rearmThreshold = 0.02
    static let minStepInterval = 0.3
    /// No step for this long: standing.
    static let maxStepInterval = 1.2
    static let maxSpeed = 2.0
    /// Steps come at a steady rhythm; intervals further apart than this are vibration (a bus
    /// floor) or fidgeting, and the speed is unknown.
    static let maxIntervalSpread = 1.3

    private var samples: [(time: Double, value: Double)] = []
    private var stepTimes: [Double] = []
    private var armed = true

    /// Whether any motion sample came in; without one the speed is unknown.
    private(set) var hasData = false

    func reset() {
        samples.removeAll()
        stepTimes.removeAll()
        armed = true
        hasData = false
    }

    /// - Parameters:
    ///   - time: The sample's timestamp in seconds (same clock as the frames).
    ///   - userAcceleration: CoreMotion `userAcceleration` (g), device coordinates.
    ///   - gravity: CoreMotion `gravity` (g), device coordinates, pointing down.
    func add(time: Double, userAcceleration: (x: Double, y: Double, z: Double), gravity: (x: Double, y: Double, z: Double)) {
        let length = (gravity.x * gravity.x + gravity.y * gravity.y + gravity.z * gravity.z).squareRoot()
        guard length > 0.1 else { return }
        // Upward acceleration: against gravity.
        let up = -(userAcceleration.x * gravity.x + userAcceleration.y * gravity.y + userAcceleration.z * gravity.z) / length
        add(time: time, verticalAcceleration: up)
    }

    func add(time: Double, verticalAcceleration value: Double) {
        hasData = true
        if let last = samples.last, time <= last.time { return }
        samples.append((time, value))
        if samples.count > 3 {
            samples.removeFirst(samples.count - 3)
        }
        if value < -Self.rearmThreshold {
            armed = true
        }
        guard samples.count == 3 else { return }
        let (a, b, c) = (samples[0], samples[1], samples[2])
        guard armed, b.value > Self.peakThreshold, b.value > a.value, b.value >= c.value else { return }

        // The peak between the samples, from a parabola through the three.
        let curvature = a.value - 2 * b.value + c.value
        let step = (c.time - a.time) / 2
        let offset = curvature < 0 ? max(-0.5, min(0.5, 0.5 * (a.value - c.value) / curvature)) : 0
        let peak = b.time + offset * step
        if let previous = stepTimes.last, peak - previous < Self.minStepInterval { return }
        stepTimes.append(peak)
        if stepTimes.count > 6 {
            stepTimes.removeFirst(stepTimes.count - 6)
        }
        armed = false
    }

    /// Walking speed in m/s at `now`; 0 standing, nil without motion data or when the peaks come
    /// at an uneven rhythm.
    func speed(at now: Double) -> Double? {
        guard hasData else { return nil }
        guard let last = stepTimes.last, now - last <= Self.maxStepInterval else { return 0 }
        // The steps of the current walk: back to the first gap longer than a step can be.
        var intervals: [Double] = []
        var index = stepTimes.count - 1
        while index > 0 && intervals.count < 4 {
            let interval = stepTimes[index] - stepTimes[index - 1]
            if interval > Self.maxStepInterval { break }
            intervals.append(interval)
            index -= 1
        }
        guard intervals.count >= 2 else { return 0 }
        if let longest = intervals.max(), let shortest = intervals.min(), longest > Self.maxIntervalSpread * shortest {
            return nil
        }
        let sorted = intervals.sorted()
        let middle = sorted.count / 2
        let median = sorted.count % 2 == 1 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2
        return min(Self.maxSpeed, Self.stepLength / median)
    }
}
