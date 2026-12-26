import AVFoundation
import CoreGraphics
import Foundation

/// Tests stereo spatial-audio panning, PCM stereo buffer conversion (`Float32` and `Int16`),
/// per-sentence scene guidance panning, and live walking hazard haptic cooldown/escalation rules.
func runSpatialAudioAndHapticTests() {
    func box(_ left: Double, _ right: Double) -> BoundingBox {
        BoundingBox(x1: left, y1: 1000, x2: right, y2: 1500)
    }

    // 1. Horizontal bounding-box -> stereo pan mapping (parity with Android SpatialAudioTest.kt)
    expect(abs(SpatialAudio.pan(for: box(440, 640), frameWidth: 1080) - 0) < 1e-6, "spatial pan: centered box sounds from front")
    expect(abs(SpatialAudio.pan(for: box(0, 0), frameWidth: 1080) - (-SpatialAudio.maxPan)) < 1e-6, "spatial pan: left edge caps at -maxPan")
    expect(abs(SpatialAudio.pan(for: box(1080, 1080), frameWidth: 1080) - SpatialAudio.maxPan) < 1e-6, "spatial pan: right edge caps at +maxPan")
    expect(abs(SpatialAudio.pan(for: box(170, 370), frameWidth: 1080) - (-0.4)) < 1e-6, "spatial pan: quarter from left is -0.4")
    expect(SpatialAudio.pan(for: box(0, 100), frameWidth: 0) == 0, "spatial pan: zero frame width defaults to 0")

    // 2. Stereo gain curve: near ear stays at full 1.0 volume; far ear retains 20% at ±maxPan
    let leftGains = SpatialAudio.stereoGains(for: -0.8)
    expect(abs(leftGains.left - 1.0) < 1e-6 && abs(leftGains.right - 0.2) < 1e-6, "stereo gains (-0.8): left=1.0, right=0.2, got \(leftGains)")
    let rightGains = SpatialAudio.stereoGains(for: 0.8)
    expect(abs(rightGains.left - 0.2) < 1e-6 && abs(rightGains.right - 1.0) < 1e-6, "stereo gains (+0.8): left=0.2, right=1.0, got \(rightGains)")
    let centerGains = SpatialAudio.stereoGains(for: 0.0)
    expect(centerGains.left == 1.0 && centerGains.right == 1.0, "stereo gains (0.0): both ears full volume")

    // 3. PCM stereo buffer conversion (`Float32` mono and `Int16` mono -> 2-channel Float32)
    if let monoFloatFmt = AVAudioFormat(standardFormatWithSampleRate: 22_050, channels: 1),
       let monoFloatBuf = AVAudioPCMBuffer(pcmFormat: monoFloatFmt, frameCapacity: 4),
       let ch = monoFloatBuf.floatChannelData?[0] {
        monoFloatBuf.frameLength = 4
        for i in 0..<4 { ch[i] = 0.5 }
        let stereo = SpatialAudio.makePannedStereoBuffer(from: monoFloatBuf, pan: -0.6)
        expect(stereo?.format.channelCount == 2 && stereo?.frameLength == 4, "Float32 PCM -> stereo buffer created")
        if let dst = stereo?.floatChannelData {
            expect(abs(dst[0][0] - 0.5) < 1e-5 && abs(dst[1][0] - 0.2) < 1e-5, "Float32 PCM pan -0.6 scales right channel to 0.2")
        }
    } else {
        expect(false, "could not allocate Float32 test buffer")
    }

    if let monoInt16Fmt = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 24_000, channels: 1, interleaved: true),
       let monoInt16Buf = AVAudioPCMBuffer(pcmFormat: monoInt16Fmt, frameCapacity: 4),
       let ch16 = monoInt16Buf.int16ChannelData?[0] {
        monoInt16Buf.frameLength = 4
        for i in 0..<4 { ch16[i] = 16_384 } // +0.5 full scale
        let stereo16 = SpatialAudio.makePannedStereoBuffer(from: monoInt16Buf, pan: 0.8)
        expect(stereo16?.format.channelCount == 2 && stereo16?.format.commonFormat == .pcmFormatFloat32, "Int16 PCM -> non-interleaved Float32 stereo")
        if let dst = stereo16?.floatChannelData {
            expect(abs(dst[0][0] - 0.1) < 1e-4 && abs(dst[1][0] - 0.5) < 1e-4, "Int16 PCM pan +0.8 scales left=0.1, right=0.5")
        }
    } else {
        expect(false, "could not allocate Int16 test buffer")
    }

    // 4. SceneAnalyzer per-sentence stereo panning (car on right + bollard in center + signal + braille)
    let analyzer = SceneAnalyzer(
        eventTracker: GuidanceEventTracker(
            cooldowns: .init(global: 0, object: 0, situation: 0, signature: 0),
            calmerSpeech: false,
            random: { _ in 0 }
        )
    )
    let frameSize = CGSize(width: 1080, height: 1920)
    let carRight = RawDetection(label: "car", confidence: 0.9, bbox: BoundingBox(x1: 800, y1: 900, x2: 1060, y2: 1400))
    let bollardCenter = RawDetection(label: "bollard", confidence: 0.9, bbox: BoundingBox(x1: 480, y1: 1500, x2: 600, y2: 1800))
    _ = analyzer.analyze([bollardCenter], frameSize: frameSize, now: 10.0)
    var multi = analyzer.analyze([carRight, bollardCenter], frameSize: frameSize, now: 10.2)
    expect(
        multi.sentences.map(\.text).joined(separator: " ") == multi.voiceGuide && multi.sentences.count == 2,
        "scene sentences: joined sentence texts match voiceGuide: \(multi.sentences)"
    )
    if let bollardSentence = multi.sentences.first(where: { $0.text.contains("볼라드") }),
       let carSentence = multi.sentences.first(where: { $0.text.contains("차량") }) {
        expect(abs(bollardSentence.pan) <= 0.05, "scene sentences: centered bollard sounds from front (\(bollardSentence.pan))")
        expect(carSentence.pan > 0.5, "scene sentences: right-side car sounds from right (\(carSentence.pan))")
    } else {
        expect(false, "scene sentences: expected both bollard and car sentences in \(multi.sentences)")
    }

    multi.prependSignalAnnouncement("보행 신호가 빨간불이에요. 기다려 주세요.", pan: -0.35)
    multi.appendSupplementarySentence("오른쪽에 점자블록이 있어요.", pan: SpatialAudio.pan(for: .right))
    expect(
        multi.sentences.count == 4
            && multi.sentences.first?.pan == -0.35
            && multi.sentences.last?.pan == 0.55
            && multi.sentences.map(\.text).joined(separator: " ") == multi.voiceGuide,
        "scene sentences: signal prepend + braille append stay synchronized with voiceGuide"
    )

    // 5. LiveHazardHapticPolicy: follows the walking decision's tone, with cooldowns and stop escalation
    var haptics = LiveHazardHapticPolicy(stopDangerCooldown: 2.5, cautionCooldown: 4.0)
    let bypassDecision = GuidanceDecision(action: .bypassRight, reason: .hazard, subject: "바리케이드")
    let stopDecision = GuidanceDecision(action: .stop, reason: .closeObstacle, subject: "기둥", distance: 0.8)
    expect(haptics.evaluate(decision: .clear, isNewAlert: true, now: 1.0) == nil, "haptics: clear path never vibrates")
    expect(haptics.evaluate(decision: bypassDecision, isNewAlert: false, now: 1.5) == nil, "haptics: no new alert, no vibration")

    expect(haptics.evaluate(decision: bypassDecision, isNewAlert: true, now: 2.0) == .caution, "haptics: caution decision triggers caution tap")
    expect(haptics.evaluate(decision: bypassDecision, isNewAlert: true, now: 3.5) == nil, "haptics: caution respects 4.0s cooldown")

    // Immediate escalation: a stop decision 0.4s after a caution tap MUST break through the caution cooldown!
    expect(
        haptics.evaluate(decision: stopDecision, isNewAlert: true, now: 2.4) == .stopDanger,
        "haptics: stop decision escalates immediately despite recent caution tap"
    )
    expect(
        haptics.evaluate(decision: stopDecision, isNewAlert: true, now: 3.5) == nil,
        "haptics: stopDanger respects its own 2.5s cooldown"
    )
    expect(
        haptics.evaluate(decision: stopDecision, isNewAlert: true, now: 5.0) == .stopDanger,
        "haptics: stopDanger fires again once 2.5s cooldown elapses"
    )

    // Red crosswalk wait is a stop tone; fresh green is a go tone (gentle caution tap); uncertain green is caution.
    haptics.reset()
    let redWait = GuidanceDecision(action: .waitSignal, reason: .redSignal)
    expect(haptics.evaluate(decision: redWait, isNewAlert: true, now: 10.0) == .stopDanger, "haptics: red crosswalk triggers stopDanger")
    let freshGreen = GuidanceDecision(action: .crossWithCare, reason: .freshGreen)
    expect(haptics.evaluate(decision: freshGreen, isNewAlert: true, now: 15.0) == .caution, "haptics: fresh green crosswalk triggers caution tap")
    let uncertainGreen = GuidanceDecision(action: .waitSignal, reason: .uncertainGreen)
    expect(uncertainGreen.tone == .caution, "haptics: green of unknown age is a caution, not a stop")
}
