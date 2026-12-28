import Foundation

/// The camera's heading about the vertical, integrated from device motion (no permission), for
/// `EgoMotion.cameraYaw`. Positive turns right; the zero is arbitrary and drifts slowly, which
/// the tracker absorbs (it refits the walking direction continuously).
///
/// Fed on the motion queue with each CMDeviceMotion sample: rotation rate (rad/s, device frame)
/// and gravity (g, device frame). Rotation about "up" (-gravity) counter-clockwise seen from
/// above turns the camera left, so the right-positive yaw rate is rotationRate . gravity / |gravity|.
/// Read with the frame's capture time: interpolated between the two samples around it, or
/// carried on at the last rate for at most `maxExtrapolation` past the newest sample.
nonisolated final class CameraYawTracker: @unchecked Sendable {
    private var samples: [(time: Double, yaw: Double, rate: Double)] = []
    private let keep = 2.0
    private let maxExtrapolation = 0.15
    /// Samples further apart than this (motion updates paused) are not integrated across.
    private let maxGap = 0.5

    func add(time: Double, rotationRate: (x: Double, y: Double, z: Double), gravity: (x: Double, y: Double, z: Double)) {
        let length = (gravity.x * gravity.x + gravity.y * gravity.y + gravity.z * gravity.z).squareRoot()
        guard length > 0.1 else { return }
        let rate = (rotationRate.x * gravity.x + rotationRate.y * gravity.y + rotationRate.z * gravity.z) / length
        if let last = samples.last {
            guard time > last.time else { return }
            if time - last.time >= maxGap {
                // Unknown turn during the gap: start again from the last yaw, nothing to interpolate.
                samples = [(time, last.yaw, rate)]
                return
            }
            // Trapezoid over the interval.
            samples.append((time, last.yaw + (last.rate + rate) / 2 * (time - last.time), rate))
        } else {
            samples.append((time, 0, rate))
        }
        samples.removeAll { time - $0.time > keep }
    }

    func yaw(at time: Double) -> Double? {
        guard let last = samples.last else { return nil }
        if time >= last.time {
            guard time - last.time <= maxExtrapolation else { return nil }
            return last.yaw + last.rate * (time - last.time)
        }
        guard let after = samples.firstIndex(where: { $0.time >= time }) else { return nil }
        guard after > 0 else { return nil }
        let a = samples[after - 1], b = samples[after]
        return a.yaw + (b.yaw - a.yaw) * (time - a.time) / (b.time - a.time)
    }

    func reset() { samples.removeAll() }
}
