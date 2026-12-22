import AVFoundation
import CoreGraphics
import Foundation

/// One spoken guidance sentence paired with its stereo pan direction (`-1.0` left ... `+1.0` right).
nonisolated struct SpokenSentence: Equatable {
    let text: String
    let pan: Float
}

/// Places live spoken guidance in the stereo field so earphone / AirPods / bone-conduction users
/// perceive which side an obstacle or signal is on before the sentence finishes speaking.
///
/// iOS counterpart of Android `SpatialAudio.kt`. Uses plain stereo channel gain shaping without
/// requiring head-tracking hardware, and caps `maxPan` at `0.8` so the far ear still hears `20%`
/// amplitude (and a single-earbud user never misses a warning).
nonisolated enum SpatialAudio {
    /// Maximum stereo pan magnitude (`0.8` keeps `20%` volume in the opposite ear).
    static let maxPan: Float = 0.8

    /// Computes stereo pan in `[-maxPan, +maxPan]` from a bounding box's horizontal center.
    static func pan(for bbox: BoundingBox, frameWidth: Double) -> Float {
        guard frameWidth > 0 else { return 0 }
        let offset = (bbox.centerX / frameWidth - 0.5) * 2.0
        let clamped = max(-1.0, min(1.0, offset))
        return Float(clamped) * maxPan
    }

    /// Coarse stereo pan for region-level detections without a bounding box (such as braille blocks).
    static func pan(for position: HorizontalPosition) -> Float {
        switch position {
        case .left:   return -0.55
        case .center: return 0.0
        case .right:  return 0.55
        }
    }

    /// Left and right channel amplitude multipliers for `pan` (`-1.0 ... +1.0`).
    ///
    /// Keeps the near ear at full `1.0` navigation volume so traffic noise never masks urgent speech,
    /// while attenuating the opposite ear proportionally (`0.2` at `±maxPan`).
    static func stereoGains(for pan: Float) -> (left: Float, right: Float) {
        let p = max(-1.0, min(1.0, pan))
        let left = min(1.0, 1.0 - p)
        let right = min(1.0, 1.0 + p)
        return (left: left, right: right)
    }

    /// Converts an incoming mono or stereo `AVAudioPCMBuffer` (`Float32`, `Int16`, or `Int32`) into a
    /// 2-channel non-interleaved `Float32` buffer scaled by `stereoGains(for: pan)`.
    static func makePannedStereoBuffer(from source: AVAudioPCMBuffer, pan: Float) -> AVAudioPCMBuffer? {
        let frames = Int(source.frameLength)
        let sampleRate = source.format.sampleRate
        let channels = Int(source.format.channelCount)
        guard frames > 0, sampleRate > 0, channels >= 1 else { return nil }
        guard let stereoFormat = AVAudioFormat(standardFormatWithSampleRate: sampleRate, channels: 2),
              let out = AVAudioPCMBuffer(pcmFormat: stereoFormat, frameCapacity: source.frameCapacity),
              let dstChannels = out.floatChannelData else {
            return nil
        }

        out.frameLength = source.frameLength
        let gains = stereoGains(for: pan)
        let leftDst = dstChannels[0]
        let rightDst = dstChannels[1]
        let isInterleaved = source.format.isInterleaved

        switch source.format.commonFormat {
        case .pcmFormatFloat32:
            guard let src = source.floatChannelData else { return nil }
            if isInterleaved {
                let ptr = src[0]
                for i in 0..<frames {
                    let l = ptr[i * channels]
                    let r = channels > 1 ? ptr[i * channels + 1] : l
                    leftDst[i] = l * gains.left
                    rightDst[i] = r * gains.right
                }
            } else {
                let lSrc = src[0]
                let rSrc = channels > 1 ? src[1] : lSrc
                for i in 0..<frames {
                    leftDst[i] = lSrc[i] * gains.left
                    rightDst[i] = rSrc[i] * gains.right
                }
            }
        case .pcmFormatInt16:
            guard let src = source.int16ChannelData else { return nil }
            let scale: Float = 1.0 / 32768.0
            if isInterleaved {
                let ptr = src[0]
                for i in 0..<frames {
                    let l = Float(ptr[i * channels]) * scale
                    let r = channels > 1 ? Float(ptr[i * channels + 1]) * scale : l
                    leftDst[i] = l * gains.left
                    rightDst[i] = r * gains.right
                }
            } else {
                let lSrc = src[0]
                let rSrc = channels > 1 ? src[1] : lSrc
                for i in 0..<frames {
                    leftDst[i] = Float(lSrc[i]) * scale * gains.left
                    rightDst[i] = Float(rSrc[i]) * scale * gains.right
                }
            }
        case .pcmFormatInt32:
            guard let src = source.int32ChannelData else { return nil }
            let scale: Float = 1.0 / 2_147_483_648.0
            if isInterleaved {
                let ptr = src[0]
                for i in 0..<frames {
                    let l = Float(ptr[i * channels]) * scale
                    let r = channels > 1 ? Float(ptr[i * channels + 1]) * scale : l
                    leftDst[i] = l * gains.left
                    rightDst[i] = r * gains.right
                }
            } else {
                let lSrc = src[0]
                let rSrc = channels > 1 ? src[1] : lSrc
                for i in 0..<frames {
                    leftDst[i] = Float(lSrc[i]) * scale * gains.left
                    rightDst[i] = Float(rSrc[i]) * scale * gains.right
                }
            }
        default:
            return nil
        }

        return out
    }
}

/// Distinct tactile alert levels for live walking hazards (kept separate from OCR search pulses).
nonisolated enum LiveHazardHaptic: Equatable {
    /// Urgent triple-burst stop vibration: obstacle `< 1 m`, head-on / crossing mover collision alert,
    /// or stepping up to a red / flashing-green crosswalk.
    case stopDanger
    /// Crisp two-step caution tap: newly announced `high`/`critical` hazard in view or crosswalk signal change.
    case caution
}

/// Pure, testable cooldown & escalation policy for live walking haptics.
///
/// Prevents constant hand-numbing vibration along cluttered sidewalks by firing only when an
/// actionable spoken warning or stop condition occurs, while allowing an urgent `.stopDanger`
/// escalation to break through a recent `.caution` cooldown immediately.
nonisolated struct LiveHazardHapticPolicy {
    var stopDangerCooldown: TimeInterval = 2.5
    var cautionCooldown: TimeInterval = 4.0

    private var lastStopDangerAt: TimeInterval = -.infinity
    private var lastCautionAt: TimeInterval = -.infinity

    init(stopDangerCooldown: TimeInterval = 2.5, cautionCooldown: TimeInterval = 4.0) {
        self.stopDangerCooldown = stopDangerCooldown
        self.cautionCooldown = cautionCooldown
    }

    mutating func reset() {
        lastStopDangerAt = -.infinity
        lastCautionAt = -.infinity
    }

    /// Evaluates the current live frame and returns a haptic alert to play, or `nil` when quiet/cooling down.
    mutating func evaluate(
        result: LiveSceneResult,
        signalAnnouncement: SignalAnnouncement?,
        now: TimeInterval
    ) -> LiveHazardHaptic? {
        let hasSpokenAlert = !result.voiceGuide.isEmpty
        let isUrgentDropOff = hasSpokenAlert
            && (result.groundDropOff.map { $0.distance < 1.2 || ($0.kind == .stairsDown && $0.distance < 1.8) } ?? false)
            && (result.voiceGuide.contains("계단") || result.voiceGuide.contains("단차"))
        let isUrgentCollision = result.isStopWarning
            || isUrgentDropOff
            || (hasSpokenAlert && result.voiceUrgency == .critical && (result.isInLineApproach || result.withoutCrossing != nil))
        let isRedOrFlashingSignalAlert = signalAnnouncement.map {
            $0.state == .red || $0.state == .flashingGreen
        } ?? false

        if isUrgentCollision || isRedOrFlashingSignalAlert {
            guard now - lastStopDangerAt >= stopDangerCooldown else { return nil }
            lastStopDangerAt = now
            lastCautionAt = now
            return .stopDanger
        }

        let isHighSpokenGuidance = hasSpokenAlert && result.voiceUrgency >= .high
        let isGreenSignalChange = signalAnnouncement != nil
        if isHighSpokenGuidance || isGreenSignalChange {
            guard now - lastCautionAt >= cautionCooldown,
                  now - lastStopDangerAt >= stopDangerCooldown else {
                return nil
            }
            lastCautionAt = now
            return .caution
        }

        return nil
    }
}
