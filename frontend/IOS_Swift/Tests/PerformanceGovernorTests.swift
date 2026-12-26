import Foundation

func runPerformanceGovernorTests() {
    // 1. Target level mapping across thermal states, Low Power Mode, and battery state
    expect(
        PerformanceGovernor.targetLevel(for: PerformanceSignals()) == .full,
        "governor: nominal + normal power + unknown battery -> full"
    )
    expect(
        PerformanceGovernor.targetLevel(for: PerformanceSignals(thermalState: .fair)) == .warm,
        "governor: fair thermal -> warm"
    )
    expect(
        PerformanceGovernor.targetLevel(for: PerformanceSignals(thermalState: .serious)) == .conserve,
        "governor: serious thermal -> conserve"
    )
    expect(
        PerformanceGovernor.targetLevel(for: PerformanceSignals(thermalState: .critical)) == .critical,
        "governor: critical thermal -> critical"
    )
    expect(
        PerformanceGovernor.targetLevel(for: PerformanceSignals(isLowPowerMode: true)) == .conserve,
        "governor: iOS Low Power Mode -> conserve"
    )
    expect(
        PerformanceGovernor.targetLevel(for: PerformanceSignals(batteryLevel: 0.18, isCharging: false)) == .warm,
        "governor: unplugged 18% battery -> warm"
    )
    expect(
        PerformanceGovernor.targetLevel(for: PerformanceSignals(batteryLevel: 0.09, isCharging: false)) == .conserve,
        "governor: unplugged 9% battery -> conserve"
    )
    expect(
        PerformanceGovernor.targetLevel(for: PerformanceSignals(batteryLevel: 0.06, isCharging: true)) == .full,
        "governor: charging 6% battery with nominal temperature stays full"
    )
    expect(
        PerformanceGovernor.targetLevel(for: PerformanceSignals(batteryLevel: -1.0, isCharging: false)) == .full,
        "governor: unknown battery (-1.0 on Simulator) is ignored"
    )

    // 2. Stage budgets preserve core obstacle detection (>= 2.0 Hz) while shedding auxiliary load first
    let full = PerformanceLevel.full.budget
    let warm = PerformanceLevel.warm.budget
    let conserve = PerformanceLevel.conserve.budget
    let critical = PerformanceLevel.critical.budget

    expect(
        full.liveAnalysisInterval == 0.20
            && full.monocularDepthStride == 2
            && full.brailleStride == 1
            && full.allowLiveLLM
            && full.allowAutoTorch,
        "governor budget: full keeps 5 Hz YOLO, 2.5 Hz depth, 5 Hz braille, LLM, torch"
    )
    expect(
        warm.liveAnalysisInterval == 0.25
            && warm.monocularDepthStride == 3
            && warm.brailleStride == 2
            && warm.allowLiveLLM,
        "governor budget: warm trims cadence to 4 Hz YOLO, stride-3 depth, stride-2 braille"
    )
    expect(
        conserve.liveAnalysisInterval == 0.33
            && conserve.monocularDepthStride == nil
            && conserve.brailleStride == 3
            && !conserve.allowLiveLLM
            && !conserve.allowAutoTorch,
        "governor budget: conserve turns off monocular depth, live LLM, and auto-torch"
    )
    expect(
        critical.liveAnalysisInterval == 0.50
            && critical.monocularDepthStride == nil
            && critical.brailleStride == nil
            && !critical.allowLiveLLM
            && !critical.allowAutoTorch,
        "governor budget: critical keeps 2 Hz core safety detection while turning off depth, braille, LLM, torch"
    )
    for lvl in PerformanceLevel.allCases {
        expect(lvl.budget.liveAnalysisInterval <= 0.50, "governor invariant: core YOLO never drops below 2 Hz (\(lvl))")
    }

    // 3. Instant upward protection, 8s cooldown recovery hysteresis, and 90s critical spoken notice cooldown
    var gov = PerformanceGovernor(recoveryHoldSeconds: 8.0, criticalNoticeCooldown: 90.0)

    let e1 = gov.update(signals: PerformanceSignals(thermalState: .serious), now: 10.0)
    expect(e1.budget.level == .conserve && e1.didChangeLevel && e1.spokenNotice == nil, "governor: escalates to conserve immediately without critical notice")

    let e2 = gov.update(signals: PerformanceSignals(thermalState: .critical), now: 12.0)
    expect(
        e2.budget.level == .critical
            && e2.didChangeLevel
            && e2.spokenNotice == PerformanceGovernor.criticalThermalNotice,
        "governor: escalates to critical immediately and emits spoken notice"
    )

    // Brief cooling (< 8.0 s) must NOT oscillate back up yet
    let e3 = gov.update(signals: PerformanceSignals(thermalState: .fair), now: 15.0)
    expect(e3.budget.level == .critical && !e3.didChangeLevel, "governor: holds critical during brief 3s cool-down")

    let e4 = gov.update(signals: PerformanceSignals(thermalState: .fair), now: 22.9)
    expect(e4.budget.level == .critical, "governor: still holding at 7.9s")

    let e5 = gov.update(signals: PerformanceSignals(thermalState: .fair), now: 23.1)
    expect(e5.budget.level == .warm && e5.didChangeLevel && e5.spokenNotice == nil, "governor: recovers to warm after 8.0s sustained cool-down")

    // Re-entering critical within 90s protects immediately without repeating the spoken notice
    let e6 = gov.update(signals: PerformanceSignals(thermalState: .critical), now: 50.0)
    expect(e6.budget.level == .critical && e6.didChangeLevel && e6.spokenNotice == nil, "governor: suppresses duplicate critical notice inside 90s cooldown")

    // After cooling again and crossing 90s since the first notice (`12.0 + 90.0 = 102.0`), notice speaks again
    _ = gov.update(signals: PerformanceSignals(thermalState: .nominal), now: 60.0)
    _ = gov.update(signals: PerformanceSignals(thermalState: .nominal), now: 69.0)
    expect(gov.currentLevel == .full, "governor: recovered to full")
    let e7 = gov.update(signals: PerformanceSignals(thermalState: .critical), now: 105.0)
    expect(e7.budget.level == .critical && e7.spokenNotice == PerformanceGovernor.criticalThermalNotice, "governor: speaks critical notice again once 90s cooldown has elapsed")
}
