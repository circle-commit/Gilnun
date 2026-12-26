//
//  PerformanceGovernor.swift
//  Gilnun
//
//  Adapts inference cadence and auxiliary workloads to iPhone thermal pressure and battery state
//  so prolonged outdoor summer walks never push iOS into shutting down the camera session, while
//  keeping core YOLO obstacle/vehicle/signal detection and stop warnings active at every level.
//

import Foundation

nonisolated enum PerformanceLevel: Int, Comparable, CaseIterable, Sendable {
    /// Normal temperature and healthy battery: all models and generative phrasing at full rate.
    case full = 0
    /// Slightly warm (`fair`) or unplugged battery `<= 20%`: gentle cadence trim.
    case warm = 1
    /// Hot (`serious`), iOS Low Power Mode, or unplugged battery `<= 10%`: disable monocular depth
    /// (keeping hardware LiDAR if present), disable live LLM rephrasing, and turn off auto-torch.
    case conserve = 2
    /// Critically hot (`critical`): emergency survival mode — keep core YOLO + crosswalk signal +
    /// LiDAR stop warnings at 2 Hz, pause all auxiliary models, and notify the user once.
    case critical = 3

    static func < (lhs: PerformanceLevel, rhs: PerformanceLevel) -> Bool {
        lhs.rawValue < rhs.rawValue
    }

    var budget: PerformanceBudget {
        switch self {
        case .full:
            return PerformanceBudget(
                level: .full,
                liveAnalysisInterval: 0.20,   // 5.0 Hz
                monocularDepthStride: 2,      // 2.5 Hz
                brailleStride: 1,             // 5.0 Hz (every analyzed frame)
                allowLiveLLM: true,
                ocrMinimumInterval: 0.16,
                allowAutoTorch: true
            )
        case .warm:
            return PerformanceBudget(
                level: .warm,
                liveAnalysisInterval: 0.25,   // 4.0 Hz
                monocularDepthStride: 3,      // ~1.33 Hz
                brailleStride: 2,             // 2.0 Hz
                allowLiveLLM: true,
                ocrMinimumInterval: 0.22,
                allowAutoTorch: true
            )
        case .conserve:
            return PerformanceBudget(
                level: .conserve,
                liveAnalysisInterval: 0.33,   // ~3.0 Hz
                monocularDepthStride: nil,    // Off (hardware LiDAR still used on Pro devices)
                brailleStride: 3,             // ~1.0 Hz
                allowLiveLLM: false,          // Zero-latency NLG templates only
                ocrMinimumInterval: 0.30,
                allowAutoTorch: false
            )
        case .critical:
            return PerformanceBudget(
                level: .critical,
                liveAnalysisInterval: 0.50,   // 2.0 Hz core safety survival rate
                monocularDepthStride: nil,    // Off
                brailleStride: nil,           // Off
                allowLiveLLM: false,          // Zero-latency NLG templates only
                ocrMinimumInterval: 0.45,
                allowAutoTorch: false
            )
        }
    }
}

nonisolated struct PerformanceBudget: Equatable, Sendable {
    let level: PerformanceLevel
    /// Minimum seconds between live YOLO + signal + tracker passes.
    let liveAnalysisInterval: TimeInterval
    /// Run `MonocularDepth` every Nth analyzed live frame; `nil` turns monocular depth off.
    let monocularDepthStride: Int?
    /// Run `BrailleBlockSegmenter` every Nth analyzed live frame; `nil` turns braille off.
    let brailleStride: Int?
    /// Allow async on-device / cloud LLM phrasing (when false, instant NLG templates run instead).
    let allowLiveLLM: Bool
    /// Minimum seconds between OCR frame analyses in text-reading mode.
    let ocrMinimumInterval: TimeInterval
    /// Allow automatic rear LED torch on dark pages in text-reading mode.
    let allowAutoTorch: Bool
}

nonisolated struct PerformanceSignals: Equatable, Sendable {
    var thermalState: ProcessInfo.ThermalState
    var isLowPowerMode: Bool
    /// `0.0 ... 1.0` when known, `nil` on Simulator / macOS / before battery monitoring is ready.
    var batteryLevel: Float?
    var isCharging: Bool

    init(
        thermalState: ProcessInfo.ThermalState = .nominal,
        isLowPowerMode: Bool = false,
        batteryLevel: Float? = nil,
        isCharging: Bool = false
    ) {
        self.thermalState = thermalState
        self.isLowPowerMode = isLowPowerMode
        if let level = batteryLevel, level >= 0.0, level <= 1.0 {
            self.batteryLevel = level
        } else {
            self.batteryLevel = nil
        }
        self.isCharging = isCharging
    }
}

/// Stateful thermal & battery governor with instant upward protection, hysteresis on cooldown
/// recovery, and rate-limited spoken notice when entering `.critical` thermal throttling.
nonisolated struct PerformanceGovernor {
    static let criticalThermalNotice = "기기가 뜨거워져 핵심 위험 안내 위주로 간격을 조금 넓힐게요."

    /// Seconds a cooler/healthier raw level must persist before stepping back up in performance.
    var recoveryHoldSeconds: TimeInterval = 8.0
    /// Minimum seconds between spoken `.critical` overheating notices.
    var criticalNoticeCooldown: TimeInterval = 90.0

    private(set) var currentLevel: PerformanceLevel = .full
    private var coolerCandidateSince: TimeInterval?
    private var lastCriticalNoticeAt: TimeInterval = -.infinity

    init(recoveryHoldSeconds: TimeInterval = 8.0, criticalNoticeCooldown: TimeInterval = 90.0) {
        self.recoveryHoldSeconds = recoveryHoldSeconds
        self.criticalNoticeCooldown = criticalNoticeCooldown
    }

    /// Maps raw OS thermal, Low Power Mode, and battery signals to a target `PerformanceLevel`.
    static func targetLevel(for signals: PerformanceSignals) -> PerformanceLevel {
        let thermalLevel: PerformanceLevel
        switch signals.thermalState {
        case .nominal:
            thermalLevel = .full
        case .fair:
            thermalLevel = .warm
        case .serious:
            thermalLevel = .conserve
        case .critical:
            thermalLevel = .critical
        @unknown default:
            thermalLevel = .conserve
        }

        let powerModeLevel: PerformanceLevel = signals.isLowPowerMode ? .conserve : .full

        let batteryLevel: PerformanceLevel
        if !signals.isCharging, let pct = signals.batteryLevel {
            if pct <= 0.10 {
                batteryLevel = .conserve
            } else if pct <= 0.20 {
                batteryLevel = .warm
            } else {
                batteryLevel = .full
            }
        } else {
            batteryLevel = .full
        }

        return max(thermalLevel, max(powerModeLevel, batteryLevel))
    }

    struct Evaluation: Equatable, Sendable {
        let budget: PerformanceBudget
        let didChangeLevel: Bool
        /// Non-nil only when entering `.critical` outside the notice cooldown window.
        let spokenNotice: String?
    }

    mutating func reset() {
        currentLevel = .full
        coolerCandidateSince = nil
        lastCriticalNoticeAt = -.infinity
    }

    mutating func update(signals: PerformanceSignals, now: TimeInterval) -> Evaluation {
        let target = Self.targetLevel(for: signals)
        let previous = currentLevel

        if target > currentLevel {
            // Protect the device immediately when heat rises or battery drops.
            currentLevel = target
            coolerCandidateSince = nil
        } else if target < currentLevel {
            let since = coolerCandidateSince ?? now
            coolerCandidateSince = since
            if now - since >= recoveryHoldSeconds {
                currentLevel = target
                coolerCandidateSince = nil
            }
        } else {
            coolerCandidateSince = nil
        }

        let changed = (currentLevel != previous)
        var notice: String? = nil
        if changed, currentLevel == .critical, now - lastCriticalNoticeAt >= criticalNoticeCooldown {
            lastCriticalNoticeAt = now
            notice = Self.criticalThermalNotice
        }

        return Evaluation(
            budget: currentLevel.budget,
            didChangeLevel: changed,
            spokenNotice: notice
        )
    }
}
