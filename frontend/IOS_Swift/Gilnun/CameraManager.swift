//
//  CameraManager.swift
//  Gilnun
//
//  Created by JoMinHui on 4/10/26.
//

import AVFoundation
import Combine
import CoreImage
import CoreMotion
import UIKit

/// Hardware session, device motion, watchdog, thermal/battery governor, and audio/haptic coordinator.
///
/// Domain pipelines live in dedicated modules:
/// - `LivePerceptionPipeline`: Core ML YOLO + Depth + Signal + Braille + `GuidanceDecision`
/// - `TextReadingCoordinator`: Vision OCR + stability + number confirmation + auto-torch
/// - `SceneQACoordinator`: On-demand AI scene description + zero-setup offline fallback
/// - `FieldFeedbackRecorder`: Rolling ~3s TestFlight false-positive / false-negative flight recorder
final class CameraManager: NSObject, ObservableObject, AVCaptureVideoDataOutputSampleBufferDelegate,
    AVCaptureDataOutputSynchronizerDelegate {
    nonisolated enum ProcessingMode: String, Sendable {
        case liveAnalyzing = "live"
        case textDescription = "text"
    }

    // MARK: - Consolidated Published UI State (1 atomic diff per domain instead of 20+ separate properties)

    @Published var session = AVCaptureSession()
    @Published private(set) var liveState: LiveUIState = .initial
    @Published private(set) var textState: TextUIState = .initial
    @Published private(set) var sceneQAState: SceneQAUIState = .initial()
    @Published private(set) var fieldFeedbackState: FieldFeedbackUIState = .initial(
        isQuickButtonVisible: FieldFeedbackRecorder.isQuickButtonVisible()
    )
    @Published private(set) var voicePreferences: VoiceGuidancePreferences = VoiceGuidanceSettingsStore.current()
    @Published private(set) var isAutoNightTorchEnabled: Bool = LiveNightTorchController.isAutoNightTorchEnabled()
    @Published var isSceneQASettingsPresented = false
    @Published private(set) var performanceLevel: PerformanceLevel = .full
    @Published private(set) var isCameraDenied = false
    @Published private(set) var isCameraRestricted = false
    @Published private(set) var cameraStopMessage: String?
    #if DEBUG
    /// Upright frame rendered by `-GilnunVideoFeed` when running in the iOS Simulator without a camera.
    @Published private(set) var debugPreviewImage: CGImage?
    private var debugVideoFeeder: DebugVideoFeeder?
    private nonisolated let isDebugFeedActiveStorage = Locked<Bool>(false)
    #endif

    static let cameraDeniedMessage = "카메라 권한이 꺼져 있어서 보행 안내도 문자 읽기도 할 수 없어요. 설정 앱의 길눈에서 카메라를 켜 주세요."
    static let cameraRestrictedMessage = "이 기기에서는 카메라 사용이 제한되어 있어서 보행 안내도 문자 읽기도 할 수 없어요."
    private static let cameraStoppedMessage = "카메라가 멈춰서 지금은 안내할 수 없어요."
    private static let cameraUnavailableMessage = "카메라를 열 수 없어서 안내할 수 없어요. 길눈을 닫았다가 다시 열어 주세요."
    private static let modeSwitchHintKey = "modeSwitchHintCount"

    var cameraAccessMessage: String {
        isCameraRestricted ? Self.cameraRestrictedMessage : Self.cameraDeniedMessage
    }

    private nonisolated final class Locked<Value>: @unchecked Sendable {
        private let lock = NSLock()
        private var storage: Value
        init(_ value: Value) { storage = value }
        var value: Value {
            get { lock.withLock { storage } }
            set { lock.withLock { storage = newValue } }
        }
    }

    private nonisolated final class WeakMainTarget<Object: AnyObject>: @unchecked Sendable {
        private let lock = NSLock()
        private weak var target: Object?
        var value: Object? {
            get { lock.withLock { target } }
            set { lock.withLock { target = newValue } }
        }
    }

    // MARK: - Capture & Motion Hardware

    private nonisolated let output = AVCaptureVideoDataOutput()
    private nonisolated let depthOutput = AVCaptureDepthDataOutput()
    private var outputSynchronizer: AVCaptureDataOutputSynchronizer?
    private var videoDevice: AVCaptureDevice?
    private nonisolated let videoFieldOfViewStorage = Locked<Double?>(nil)
    private nonisolated let depthFieldOfViewStorage = Locked<Double?>(nil)

    private let motionManager = CMMotionManager()
    private nonisolated let videoQueue = DispatchQueue(label: "videoQueue")
    private nonisolated let walkingSpeed = WalkingSpeedEstimator()
    private nonisolated let cameraYaw = CameraYawTracker()
    private lazy var motionQueue: OperationQueue = {
        let queue = OperationQueue()
        queue.maxConcurrentOperationCount = 1
        queue.underlyingQueue = videoQueue
        return queue
    }()
    private nonisolated let latestGravityStorage = Locked<(x: Double, y: Double, z: Double)?>(nil)

    // MARK: - Domain Coordinators & Flight Recorders

    private nonisolated let weakSelfBox = WeakMainTarget<CameraManager>()
    private nonisolated let frameClock = FrameClock()
    private nonisolated let livePipeline: LivePerceptionPipeline
    private nonisolated let textCoordinator = TextReadingCoordinator()
    private let sceneQACoordinator = SceneQACoordinator()
    private let voiceRecognizer = VoiceQuestionRecognizer()
    private var frozenVoiceSnapshot: (frame: CIImage, detections: [SceneDetection], liveState: LiveUIState)?
    private nonisolated let fieldRecorder = FieldFeedbackRecorder()
    private nonisolated let traceRecorderStorage = Locked<DebugTraceRecorder?>(nil)
    private var fieldToastDismissTask: Task<Void, Never>?

    private let speechManager = SpeechManager()
    private let hapticManager = HapticFeedbackManager()

    private nonisolated let latestUprightFrameStorage = Locked<CIImage?>(nil)
    private nonisolated let latestLiveDetectionsStorage = Locked<[SceneDetection]>([])
    private nonisolated let performanceBudgetStorage = Locked<PerformanceBudget>(PerformanceLevel.full.budget)
    private var performanceGovernor = PerformanceGovernor()
    private nonisolated let modeStorage = Locked<ProcessingMode>(.liveAnalyzing)
    private nonisolated var currentMode: ProcessingMode {
        get { modeStorage.value }
        set { modeStorage.value = newValue }
    }

    // MARK: - Session Health & Watchdog

    private let sessionQueue = DispatchQueue(label: "sessionQueue")
    private var isSessionConfigured = false
    private var isAwaitingCameraAccess = false
    private var frameWatchdog = FrameWatchdog()
    private var lastWatchedFrameAt = -Double.infinity
    private var watchdogTimer: Timer?
    private var lastSessionRestartAt = -Double.infinity
    private var isSessionRestartScheduled = false
    private var observers: [NSObjectProtocol] = []

    override init() {
        let clock = frameClock
        let targetBox = weakSelfBox
        self.livePipeline = LivePerceptionPipeline(
            onBusyChanged: { isBusy, time in
                clock.setBusy(isBusy, at: time)
            },
            onDetectorUnavailable: { message in
                DispatchQueue.main.async {
                    MainActor.assumeIsolated {
                        targetBox.value?.updateResponse(voiceGuide: message, detectedText: nil, shouldSpeak: true)
                    }
                }
            }
        )
        super.init()
        weakSelfBox.value = self
        UIDevice.current.isBatteryMonitoringEnabled = true
        refreshPerformanceBudget(now: Self.uptime, speakNotice: false)
        refreshFieldFeedbackInventory()
        observeSessionAndApp()
        checkPermissions()
    }

    deinit {
        #if DEBUG
        debugVideoFeeder?.stop()
        #endif
        fieldToastDismissTask?.cancel()
        watchdogTimer?.invalidate()
        let center = NotificationCenter.default
        for observer in observers {
            center.removeObserver(observer)
        }
        motionManager.stopDeviceMotionUpdates()
        let captureSession = session
        sessionQueue.async {
            if captureSession.isRunning {
                captureSession.stopRunning()
            }
        }
    }

    // MARK: - Atomic State Updaters

    private func mutateLiveState(_ transform: (inout LiveUIState) -> Void) {
        var next = liveState
        transform(&next)
        if next != liveState {
            liveState = next
        }
    }

    private func mutateTextState(_ transform: (inout TextUIState) -> Void) {
        var next = textState
        transform(&next)
        if next != textState {
            textState = next
        }
    }

    private func mutateSceneQAState(_ transform: (inout SceneQAUIState) -> Void) {
        var next = sceneQAState
        transform(&next)
        if next != sceneQAState {
            sceneQAState = next
        }
    }

    private func mutateFieldFeedbackState(_ transform: (inout FieldFeedbackUIState) -> Void) {
        var next = fieldFeedbackState
        transform(&next)
        if next != fieldFeedbackState {
            fieldFeedbackState = next
        }
    }

    // MARK: - Mode Switching

    func switchMode(to mode: ProcessingMode) {
        hapticManager.play(.modeChanged)
        setMode(mode)
    }

    func setMode(_ mode: ProcessingMode) {
        if voiceRecognizer.isListening {
            cancelVoiceQuestion()
        }
        currentMode = mode
        textCoordinator.reset()
        setTorch(.off)
        speechManager.clearPendingGuidance()
        latestLiveDetectionsStorage.value = []

        let now = Self.uptime
        let pipeline = livePipeline
        let traceBox = traceRecorderStorage
        let recorder = fieldRecorder
        videoQueue.async {
            pipeline.resetForModeSwitch(now: now)
            traceBox.value?.note("reset", "")
            recorder.resetBuffer()
        }

        switch mode {
        case .liveAnalyzing:
            mutateLiveState { $0.clearPerceptionOverlays(resetDecisionToStarting: true) }
            mutateTextState { $0 = .initial }
            hapticManager.stopRepeatingPulses()
        case .textDescription:
            mutateLiveState { $0.clearPerceptionOverlays(resetDecisionToStarting: false) }
            mutateTextState {
                $0.detectedText = nil
                $0.status = (isCameraDenied || cameraStopMessage != nil) ? .unavailable : .searching
            }
            startOCRPulses(.searching)
        }

        if isCameraDenied {
            announceCameraProblem(cameraAccessMessage)
            return
        }
        guard !isAwaitingCameraAccess else { return }
        announceMode()
    }

    private func announceMode() {
        let message: String
        var hint = ""
        if let cameraStopMessage {
            let mode = currentMode == .liveAnalyzing ? "실시간 보행 안내" : "문자 읽기"
            message = "\(mode) 모드예요. 하지만 \(cameraStopMessage)"
        } else {
            switch currentMode {
            case .liveAnalyzing:
                hint = modeSwitchHint(to: "문자 읽기")
                message = "실시간 보행 안내를 시작합니다." + hint
            case .textDescription:
                hint = modeSwitchHint(to: "실시간 안내", repeatHint: "화면을 한 번 누르면 읽은 문자를 다시 읽습니다.")
                message = "문자 읽기 모드입니다. 카메라를 가까운 문자에 맞춰주세요." + hint
            }
        }
        updateResponse(voiceGuide: message, detectedText: nil, shouldSpeak: true, onHeard: hint.isEmpty ? nil : {
            let defaults = UserDefaults.standard
            defaults.set(defaults.integer(forKey: Self.modeSwitchHintKey) + 1, forKey: Self.modeSwitchHintKey)
        })
    }

    private func modeSwitchHint(to target: String, repeatHint: String? = nil) -> String {
        guard UserDefaults.standard.integer(forKey: Self.modeSwitchHintKey) < 3 else { return "" }
        let gesture = UIAccessibility.isVoiceOverRunning ? "두 손가락으로 두 번 탭하면" : "화면을 두 번 누르면"
        let repeatPart = repeatHint.map { UIAccessibility.isVoiceOverRunning ? "" : " \($0)" } ?? ""
        return " \(gesture) \(target)로 바뀝니다." + repeatPart
    }

    // MARK: - Permissions & Capture Session Setup

    private func checkPermissions() {
        #if DEBUG
        if let debugURL = DebugVideoFeeder.configuredVideoURL() {
            startDebugVideoFeed(url: debugURL)
            return
        }
        #endif
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            setupSession()
        case .notDetermined:
            isAwaitingCameraAccess = true
            AVCaptureDevice.requestAccess(for: .video) { granted in
                DispatchQueue.main.async {
                    MainActor.assumeIsolated {
                        self.isAwaitingCameraAccess = false
                        if granted {
                            self.setupSession()
                            self.announceMode()
                        } else {
                            self.cameraAccessDenied(restricted: false)
                        }
                    }
                }
            }
        case .restricted:
            isCameraDenied = true
            isCameraRestricted = true
            mutateTextState { $0.status = .unavailable }
        default:
            isCameraDenied = true
            mutateTextState { $0.status = .unavailable }
        }
    }

    private func cameraAccessDenied(restricted: Bool) {
        isCameraDenied = true
        isCameraRestricted = restricted
        mutateTextState { $0.status = .unavailable }
        hapticManager.play(.cameraStopped)
        announceCameraProblem(cameraAccessMessage)
    }

    private func announceCameraProblem(_ message: String) {
        hapticManager.stopRepeatingPulses()
        DispatchQueue.main.async {
            MainActor.assumeIsolated { self.hapticManager.stopRepeatingPulses() }
        }
        mutateLiveState { $0.guideText = message }
        speechManager.speakNotice(message, priority: SpeechPriority(urgency: .medium))
    }

    private func startOCRPulses(_ state: OCRHapticPulseState) {
        guard !isCameraDenied, cameraStopMessage == nil else {
            hapticManager.stopRepeatingPulses()
            return
        }
        hapticManager.updateOCRPulseState(state)
    }

    private func setupSession() {
        let lidarCamera = AVCaptureDevice.default(.builtInLiDARDepthCamera, for: .video, position: .back)
        let lidarFormats = lidarCamera.flatMap { Self.depthFormats(of: $0) }
        let camera = lidarFormats != nil ? lidarCamera : AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back)
        guard let device = camera, let input = try? AVCaptureDeviceInput(device: device) else {
            cameraStopMessage = Self.cameraUnavailableMessage
            frameWatchdog.start(now: Self.uptime, stalled: true)
            frameWatchdog.markStalled(now: Self.uptime)
            startWatchdogTimer()
            return
        }
        videoDevice = device

        session.beginConfiguration()
        session.automaticallyConfiguresApplicationAudioSession = false
        if session.canAddInput(input) {
            session.addInput(input)
        }

        output.alwaysDiscardsLateVideoFrames = true
        output.videoSettings = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
        ]
        if session.canAddOutput(output) {
            session.addOutput(output)
        }

        if let lidarFormats, addDepthOutput(for: device, formats: lidarFormats) {
            let synchronizer = AVCaptureDataOutputSynchronizer(dataOutputs: [output, depthOutput])
            synchronizer.setDelegate(self, queue: videoQueue)
            outputSynchronizer = synchronizer
            depthFieldOfViewStorage.value = Double(lidarFormats.video.videoFieldOfView)
        } else {
            output.setSampleBufferDelegate(self, queue: videoQueue)
        }
        let videoFOV = Double(device.activeFormat.videoFieldOfView)
        videoFieldOfViewStorage.value = videoFOV
        let depthFOV = depthFieldOfViewStorage.value
        let dimensions = device.activeFormat.formatDescription.dimensions
        let recorder = DebugTraceRecorder.startIfEnabled(header: [
            "lidar": .bool(outputSynchronizer != nil),
            "fov": .optionalDouble(videoFOV),
            "depthFov": .optionalDouble(depthFOV),
            "format": .array([.int(Int(dimensions.width)), .int(Int(dimensions.height))]),
            "motionInterval": .double(0.1),
            "liveInterval": .double(PerformanceLevel.full.budget.liveAnalysisInterval),
            "stepLength": .double(WalkingSpeedEstimator.stepLength),
            "cameraHeight": .double(EgoMotion(speed: 0, focalLength: 1, pitch: 0).cameraHeight),
        ])
        traceRecorderStorage.value = recorder

        if motionManager.isDeviceMotionAvailable {
            motionManager.deviceMotionUpdateInterval = 0.1
            let traceBox = traceRecorderStorage
            let gravityBox = latestGravityStorage
            let yawTracker = cameraYaw
            let speedTracker = walkingSpeed
            motionManager.startDeviceMotionUpdates(to: motionQueue) { motion, _ in
                guard let motion else { return }
                traceBox.value?.motion(motion)
                gravityBox.value = (x: motion.gravity.x, y: motion.gravity.y, z: motion.gravity.z)
                yawTracker.add(
                    time: motion.timestamp,
                    rotationRate: (x: motion.rotationRate.x, y: motion.rotationRate.y, z: motion.rotationRate.z),
                    gravity: (x: motion.gravity.x, y: motion.gravity.y, z: motion.gravity.z)
                )
                speedTracker.add(
                    time: motion.timestamp,
                    userAcceleration: (x: motion.userAcceleration.x, y: motion.userAcceleration.y, z: motion.userAcceleration.z),
                    gravity: (x: motion.gravity.x, y: motion.gravity.y, z: motion.gravity.z)
                )
            }
        }
        session.commitConfiguration()

        sessionQueue.async { [session] in
            session.startRunning()
        }
        let pipeline = livePipeline
        videoQueue.async {
            pipeline.preloadModels()
        }
        isSessionConfigured = true
        frameWatchdog.start(now: Self.uptime)
        startWatchdogTimer()
    }

    #if DEBUG
    private func startDebugVideoFeed(url: URL) {
        let debugFOV = 62.0
        videoFieldOfViewStorage.value = debugFOV
        isDebugFeedActiveStorage.value = true
        frameWatchdog.stallAfter = 5.0
        traceRecorderStorage.value = DebugTraceRecorder.startIfEnabled(header: [
            "lidar": .bool(false),
            "fov": .optionalDouble(debugFOV),
            "videoFeed": .string(url.lastPathComponent),
            "liveInterval": .double(PerformanceLevel.full.budget.liveAnalysisInterval),
        ])
        let feeder = DebugVideoFeeder(url: url, analysisQueue: videoQueue)
        debugVideoFeeder = feeder
        isSessionConfigured = true

        let pipeline = livePipeline
        let targetBox = weakSelfBox
        videoQueue.async {
            pipeline.warmUpModelsWithDummyFrame()
            NSLog("[GilnunSim] Core ML models warmed up and ready")
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    guard let owner = targetBox.value else { return }
                    owner.frameWatchdog.start(now: Self.uptime)
                    owner.startWatchdogTimer()
                }
            }
            feeder.start(
                onPreviewImage: { cgImage in
                    DispatchQueue.main.async {
                        MainActor.assumeIsolated {
                            targetBox.value?.debugPreviewImage = cgImage
                        }
                    }
                },
                onSampleBuffer: { sampleBuffer in
                    targetBox.value?.handleFrame(sampleBuffer, depthData: nil)
                }
            )
        }
    }
    #endif

    // MARK: - Camera Health & Performance Governor

    private func observeSessionAndApp() {
        let center = NotificationCenter.default
        let traceBox = traceRecorderStorage
        let queue = videoQueue
        observers = [
            center.addObserver(forName: AVCaptureSession.wasInterruptedNotification, object: session, queue: .main) { [weak self] notification in
                let reason = notification.userInfo?[AVCaptureSessionInterruptionReasonKey] as? Int
                MainActor.assumeIsolated { self?.sessionWasInterrupted(reasonValue: reason) }
            },
            center.addObserver(forName: AVCaptureSession.runtimeErrorNotification, object: session, queue: .main) { [weak self] _ in
                MainActor.assumeIsolated { self?.restartSessionIfStopped() }
            },
            center.addObserver(forName: UIApplication.didEnterBackgroundNotification, object: nil, queue: .main) { [weak self] _ in
                MainActor.assumeIsolated {
                    if self?.voiceRecognizer.isListening == true {
                        self?.cancelVoiceQuestion()
                    }
                    self?.setTorch(.off)
                    self?.frameWatchdog.stop()
                    queue.async { traceBox.value?.flush() }
                }
            },
            center.addObserver(forName: UIApplication.willEnterForegroundNotification, object: nil, queue: .main) { [weak self] _ in
                MainActor.assumeIsolated { self?.returnedToForeground() }
            },
            center.addObserver(forName: ProcessInfo.thermalStateDidChangeNotification, object: nil, queue: .main) { [weak self] _ in
                MainActor.assumeIsolated { self?.refreshPerformanceBudget(now: Self.uptime) }
            },
            center.addObserver(forName: Notification.Name.NSProcessInfoPowerStateDidChange, object: nil, queue: .main) { [weak self] _ in
                MainActor.assumeIsolated { self?.refreshPerformanceBudget(now: Self.uptime) }
            },
            center.addObserver(forName: UIDevice.batteryLevelDidChangeNotification, object: nil, queue: .main) { [weak self] _ in
                MainActor.assumeIsolated { self?.refreshPerformanceBudget(now: Self.uptime) }
            },
            center.addObserver(forName: UIDevice.batteryStateDidChangeNotification, object: nil, queue: .main) { [weak self] _ in
                MainActor.assumeIsolated { self?.refreshPerformanceBudget(now: Self.uptime) }
            },
        ]
    }

    private func refreshPerformanceBudget(now: TimeInterval, speakNotice: Bool = true) {
        let info = ProcessInfo.processInfo
        let device = UIDevice.current
        let batteryState = device.batteryState
        let signals = PerformanceSignals(
            thermalState: info.thermalState,
            isLowPowerMode: info.isLowPowerModeEnabled,
            batteryLevel: device.batteryLevel,
            isCharging: batteryState == .charging || batteryState == .full
        )
        let evaluation = performanceGovernor.update(signals: signals, now: now)
        let budget = evaluation.budget
        if performanceBudgetStorage.value != budget {
            performanceBudgetStorage.value = budget
            textCoordinator.setMinimumFrameInterval(budget.ocrMinimumInterval)
            if !budget.allowAutoTorch {
                setTorch(.off)
            }
        }
        if performanceLevel != budget.level {
            performanceLevel = budget.level
        }
        if speakNotice,
           let notice = evaluation.spokenNotice,
           !isCameraDenied,
           cameraStopMessage == nil {
            speechManager.speakNotice(notice, priority: SpeechPriority(urgency: .medium))
        }
    }

    private func startWatchdogTimer() {
        guard watchdogTimer == nil else { return }
        let timer = Timer(timeInterval: 0.5, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated { self?.checkFrames() }
        }
        RunLoop.main.add(timer, forMode: .common)
        watchdogTimer = timer
    }

    private func checkFrames() {
        let now = Self.uptime
        refreshPerformanceBudget(now: now)
        let reading = frameClock.read(now: now)
        if let frameAt = reading.lastFrameAt, frameAt > lastWatchedFrameAt {
            lastWatchedFrameAt = frameAt
            if frameWatchdog.frameArrived(at: frameAt) == .resumed {
                cameraResumed()
            }
        }
        if reading.isBusy {
            frameWatchdog.busy(now: now)
        } else if let loadedAt = reading.busyEndedAt {
            frameWatchdog.busy(now: loadedAt)
        }
        if frameWatchdog.check(now: now) == .stalled {
            cameraStalled(message: cameraStopMessage ?? Self.cameraStoppedMessage)
            restartSessionIfStopped()
        }
    }

    private func sessionWasInterrupted(reasonValue: Int?) {
        let reason = reasonValue.flatMap(AVCaptureSession.InterruptionReason.init(rawValue:))
        guard reason != .videoDeviceNotAvailableInBackground, frameWatchdog.isWatching else { return }
        frameWatchdog.markStalled(now: Self.uptime)
        cameraStalled(message: Self.stopMessage(for: reason))
    }

    private static func stopMessage(for reason: AVCaptureSession.InterruptionReason?) -> String {
        switch reason {
        case .videoDeviceNotAvailableWithMultipleForegroundApps:
            return "화면을 나눠 쓰는 동안에는 카메라를 쓸 수 없어서 안내가 멈췄어요. 길눈을 전체 화면으로 열어 주세요."
        case .videoDeviceNotAvailableDueToSystemPressure:
            return "기기가 뜨거워져서 카메라가 멈췄어요. 지금은 안내할 수 없어요."
        case .videoDeviceInUseByAnotherClient:
            return "다른 앱이 카메라를 쓰고 있어서 안내가 멈췄어요."
        default:
            return cameraStoppedMessage
        }
    }

    private func cameraStalled(message: String) {
        if voiceRecognizer.isListening {
            cancelVoiceQuestion()
        }
        setTorch(.off)
        cameraStopMessage = message
        mutateLiveState { $0.clearPerceptionOverlays(resetDecisionToStarting: true) }
        if currentMode == .textDescription {
            mutateTextState { $0.status = .unavailable }
        }
        let pipeline = livePipeline
        let traceBox = traceRecorderStorage
        videoQueue.async {
            pipeline.resetForCameraStall()
            traceBox.value?.note("reset", "")
        }
        hapticManager.play(.cameraStopped)
        announceCameraProblem(message)
    }

    private func cameraResumed(announce: Bool = true) {
        guard cameraStopMessage != nil else { return }
        cameraStopMessage = nil
        speechManager.withdrawNotices()
        if currentMode == .textDescription {
            mutateTextState { $0.status = .searching }
        }
        guard announce else { return }
        let message = currentMode == .liveAnalyzing
            ? "카메라가 다시 켜졌어요. 주변 안내를 이어 갈게요."
            : "카메라가 다시 켜졌어요. 문자 읽기를 이어 갈게요."
        mutateLiveState { $0.guideText = message }
        speechManager.speakNotice(message, priority: SpeechPriority(urgency: .medium)) { [weak self] in
            guard let self, self.currentMode == .textDescription else { return }
            self.startOCRPulses(.searching)
        }
    }

    private func restartSessionIfStopped() {
        #if DEBUG
        if isDebugFeedActiveStorage.value { return }
        #endif
        guard isSessionConfigured else { return }
        let wait = lastSessionRestartAt + 5 - Self.uptime
        guard wait <= 0 else {
            guard !isSessionRestartScheduled else { return }
            isSessionRestartScheduled = true
            DispatchQueue.main.asyncAfter(deadline: .now() + wait) { [weak self] in
                MainActor.assumeIsolated {
                    guard let self else { return }
                    self.isSessionRestartScheduled = false
                    self.restartSessionIfStopped()
                }
            }
            return
        }
        lastSessionRestartAt = Self.uptime
        sessionQueue.async { [session] in
            if !session.isRunning && !session.isInterrupted {
                session.startRunning()
            }
        }
    }

    private func returnedToForeground() {
        refreshFieldFeedbackInventory()
        if isCameraDenied {
            announceCameraProblem(cameraAccessMessage)
            return
        }
        guard isSessionConfigured || cameraStopMessage != nil else { return }

        frameWatchdog.start(now: Self.uptime, stalled: cameraStopMessage != nil)
        speechManager.clearPendingGuidance()
        let pipeline = livePipeline
        let traceBox = traceRecorderStorage
        videoQueue.async {
            pipeline.resetForForegroundResume()
            traceBox.value?.note("reset", "")
        }
        restartSessionIfStopped()
    }

    private nonisolated static var uptime: TimeInterval {
        ProcessInfo.processInfo.systemUptime
    }

    private static func depthFormats(of device: AVCaptureDevice) -> (video: AVCaptureDevice.Format, depth: AVCaptureDevice.Format)? {
        let candidates = device.formats.filter { format in
            let dimensions = format.formatDescription.dimensions
            let subType = format.formatDescription.mediaSubType.rawValue
            return dimensions.width == 1920 && dimensions.height == 1080
                && (subType == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
                    || subType == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange)
                && !format.supportedDepthDataFormats.isEmpty
        }
        let format = candidates.last {
            !$0.isVideoBinned && $0.formatDescription.mediaSubType.rawValue == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
        } ?? candidates.last {
            $0.formatDescription.mediaSubType.rawValue == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
        } ?? candidates.last
        let depthFormat = format?.supportedDepthDataFormats.last { depthFormat in
            let type = depthFormat.formatDescription.mediaSubType.rawValue
            return type == kCVPixelFormatType_DepthFloat16 || type == kCVPixelFormatType_DepthFloat32
        }
        guard let format, let depthFormat else { return nil }
        return (format, depthFormat)
    }

    private func addDepthOutput(
        for device: AVCaptureDevice,
        formats: (video: AVCaptureDevice.Format, depth: AVCaptureDevice.Format)
    ) -> Bool {
        guard session.canAddOutput(depthOutput) else { return false }
        let (format, depthFormat) = formats
        do {
            try device.lockForConfiguration()
            device.activeFormat = format
            device.activeDepthDataFormat = depthFormat
            device.unlockForConfiguration()
        } catch {
            return false
        }
        depthOutput.isFilteringEnabled = true
        depthOutput.alwaysDiscardsLateDepthData = true
        session.addOutput(depthOutput)
        let depthSize = depthFormat.formatDescription.dimensions
        print("LiDAR depth on: \(depthSize.width)x\(depthSize.height) depth with 1920x1080 video")
        return true
    }

    // MARK: - Nonisolated Frame Ingestion (`videoQueue`)

    nonisolated func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        handleFrame(sampleBuffer, depthData: nil)
    }

    nonisolated func dataOutputSynchronizer(
        _ synchronizer: AVCaptureDataOutputSynchronizer,
        didOutput synchronizedDataCollection: AVCaptureSynchronizedDataCollection
    ) {
        guard let video = synchronizedDataCollection.synchronizedData(for: output) as? AVCaptureSynchronizedSampleBufferData,
              !video.sampleBufferWasDropped else { return }
        let depth = synchronizedDataCollection.synchronizedData(for: depthOutput) as? AVCaptureSynchronizedDepthData
        handleFrame(video.sampleBuffer, depthData: depth?.depthDataWasDropped == false ? depth?.depthData : nil)
    }

    private nonisolated func handleFrame(_ sampleBuffer: CMSampleBuffer, depthData: AVDepthData?) {
        let capturedAt = Self.captureTime(of: sampleBuffer)
        if let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) {
            latestUprightFrameStorage.value = ObjectDetector.uprightFrame(from: pixelBuffer)
        }
        switch currentMode {
        case .liveAnalyzing:
            analyzeLiveFrame(sampleBuffer, depthData: depthData, capturedAt: capturedAt)
        case .textDescription:
            frameClock.frameArrived(at: capturedAt)
            analyzeTextFrame(sampleBuffer)
        }
    }

    private nonisolated static func captureTime(of sampleBuffer: CMSampleBuffer) -> TimeInterval {
        let now = ProcessInfo.processInfo.systemUptime
        let timestamp = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
        guard timestamp.isValid, timestamp.isNumeric else { return now }
        let seconds = CMTimeGetSeconds(timestamp)
        return abs(now - seconds) < 2 ? seconds : now
    }

    // MARK: - Live Walking Mode

    private nonisolated func analyzeLiveFrame(_ sampleBuffer: CMSampleBuffer, depthData: AVDepthData?, capturedAt: TimeInterval) {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else {
            frameClock.frameArrived(at: capturedAt)
            return
        }
        let now = ProcessInfo.processInfo.systemUptime
        let budget = performanceBudgetStorage.value
        let speed = walkingSpeed.speed(at: now)
        let yaw = cameraYaw.yaw(at: capturedAt)

        guard let output = livePipeline.analyzeFrame(
            pixelBuffer: pixelBuffer,
            depthData: depthData,
            capturedAt: capturedAt,
            now: now,
            budget: budget,
            videoFieldOfView: videoFieldOfViewStorage.value,
            depthFieldOfView: depthFieldOfViewStorage.value,
            gravity: latestGravityStorage.value,
            walkingSpeed: speed,
            cameraYaw: yaw,
            traceRecorder: traceRecorderStorage.value,
            fieldRecorder: fieldRecorder
        ) else {
            frameClock.frameArrived(at: capturedAt)
            return
        }

        latestLiveDetectionsStorage.value = output.shownDetections
        publishLiveOutput(output)
    }

    private nonisolated func publishLiveOutput(_ output: LiveFrameOutput) {
        let spoken = output.result.voiceGuide
        let commit = output.commit
        let traceBox = traceRecorderStorage
        let pipeline = livePipeline
        let queue = videoQueue
        let targetBox = weakSelfBox

        let forget: () -> Void = {
            traceBox.value?.note("drop", spoken)
            guard !commit.isEmpty else { return }
            queue.async {
                pipeline.rollback(commit)
            }
        }

        DispatchQueue.main.async {
            MainActor.assumeIsolated {
                guard let owner = targetBox.value else { return }
                owner.applyLiveOutputOnMain(output, forget: forget)
            }
        }
    }

    private func applyLiveOutputOnMain(_ output: LiveFrameOutput, forget: @escaping () -> Void) {
        frameClock.frameArrived(at: output.capturedAt)
        guard currentMode == .liveAnalyzing else { return }

        if let stopMessage = cameraStopMessage {
            let event = frameWatchdog.frameArrived(at: output.capturedAt)
            if event == .resumed {
                lastWatchedFrameAt = max(lastWatchedFrameAt, output.capturedAt)
            }
            guard event == .resumed || !frameWatchdog.isStalled else {
                let stoppedAt = frameWatchdog.stalledSince ?? -.infinity
                if output.hasNewGuide, output.result.voiceUrgency >= .high, stoppedAt - output.capturedAt < 0.5 {
                    if let hazardHaptic = output.hazardHaptic {
                        hapticManager.play(hazardHaptic == .stopDanger ? .liveStopDanger : .liveCaution)
                    }
                    speechManager.speakGuidance(
                        sentences: output.result.sentences,
                        priority: output.result.speechPriority,
                        onDropped: forget
                    )
                    speechManager.speakNotice(stopMessage, priority: SpeechPriority(urgency: .medium))
                } else {
                    forget()
                }
                return
            }
            cameraResumed(announce: !output.hasNewGuide)
        }

        // Safety invariant: an immediate stop danger (`< 1m` obstacle, approaching vehicle, stairs,
        // or red crosswalk signal) always preempts an open voice-question microphone immediately.
        if voiceRecognizer.isListening, output.decision.tone == .stop {
            voiceRecognizer.cancel()
            frozenVoiceSnapshot = nil
            speechManager.resumeAfterVoiceInput()
            mutateSceneQAState {
                $0.isListening = false
                $0.liveTranscript = ""
            }
        }

        if output.nightTorchDecision.didChange {
            applyNightTorchLevel(output.nightTorchDecision.desiredTorchLevel)
            if let torchNotice = output.nightTorchDecision.spokenNotice {
                speechManager.speakNotice(torchNotice, priority: SpeechPriority(urgency: .low))
            }
        }

        // Single consolidated UI state mutation per analyzed frame!
        mutateLiveState { state in
            state.isRunning = true
            if output.hasNewGuide {
                state.guideText = output.result.voiceGuide
            } else if output.shouldClearGuide, !state.guideText.isEmpty {
                state.guideText = ""
            }
            state.direction = output.direction
            state.riskScore = output.displayedRisk
            state.imageSize = output.frameSize
            state.boxes = output.boxes
            state.brailleMask = output.brailleMask
            state.pedestrianSignal = output.activeSignal
            state.dropOff = output.result.groundDropOff
            state.corridorProfile = output.result.corridorProfile
            state.decision = output.decision
        }

        #if DEBUG
        if isDebugFeedActiveStorage.value, let topBox = output.boxes.first {
            NSLog("[GilnunSim] BOX label=%@ risk=%d", topBox.label, topBox.riskScore)
        }
        #endif
        if let hazardHaptic = output.hazardHaptic {
            hapticManager.play(hazardHaptic == .stopDanger ? .liveStopDanger : .liveCaution)
        }
        guard output.hasNewGuide else { return }

        let result = output.result
        let decision = output.decision
        #if DEBUG
        if isDebugFeedActiveStorage.value {
            let panLog = result.sentences.map { String(format: "%+.2f", $0.pan) }.joined(separator: ",")
            NSLog("[GilnunSim] GUIDE risk=%d pan=[%@] text=%@", output.displayedRisk, panLog, result.voiceGuide)
            NSLog(
                "[GilnunSim] DECISION action=%@ reason=%@ tone=%d urgency=%@ stopWarning=%d",
                decision.action.rawValue, decision.reason.rawValue, decision.tone.rawValue,
                result.voiceUrgency.rawValue, result.isStopWarning ? 1 : 0
            )
        }
        #endif

        let narrator = livePipeline.narrator
        if output.allowLiveLLM,
           !result.isStopWarning,
           decision.allowsGenerativeRephrase,
           result.narrationContexts.count == 1,
           result.sentences.count == 1,
           let nCtx = result.narrationContexts.first,
           !nCtx.isStopUrgent,
           narrator.isLiveLLMAvailable {
            let fallbackText = result.voiceGuide
            let pan = result.sentences[0].pan
            let priority = result.speechPriority
            Task { @MainActor [weak self] in
                guard let self, self.currentMode == .liveAnalyzing else {
                    forget()
                    return
                }
                let generated = await narrator.generateAsync(nCtx, decision: decision, fallback: fallbackText)
                guard self.currentMode == .liveAnalyzing else {
                    forget()
                    return
                }
                let spokenText = GuidanceDecisionCopy.conflicts(generated, with: decision) ? fallbackText : generated
                self.mutateLiveState { $0.guideText = spokenText }
                self.speechManager.speakGuidance(
                    sentences: [SpokenSentence(text: spokenText, pan: pan)],
                    priority: priority,
                    onDropped: forget
                )
            }
        } else {
            speechManager.speakGuidance(
                sentences: result.sentences,
                priority: result.speechPriority,
                onDropped: forget
            )
        }
    }

    func speakCurrentLiveSummary() {
        guard currentMode == .liveAnalyzing else { return }
        if isCameraDenied {
            hapticManager.play(.cameraStopped)
            speechManager.speak(cameraAccessMessage)
            return
        }
        if let stopMessage = cameraStopMessage {
            hapticManager.play(.cameraStopped)
            speechManager.speak(stopMessage)
            return
        }
        hapticManager.play(.modeChanged)
        let guide = liveState.guideText
        if !guide.isEmpty, !guide.hasPrefix("실시간 보행 안내") {
            speechManager.speak(guide)
            return
        }
        let summary = (voicePreferences.briefingStyle == .concise)
            ? ConciseBriefingFormatter.decisionSummary(liveState.decision)
            : GuidanceDecisionCopy.spokenSummary(for: liveState.decision)
        speechManager.speak(summary)
    }

    func setVoiceSpeechRate(_ rate: VoiceSpeechRatePreset) {
        VoiceGuidanceSettingsStore.setSpeechRate(rate)
        let updated = VoiceGuidanceSettingsStore.current()
        voicePreferences = updated
        hapticManager.play(.modeChanged)
        speechManager.speak(updated.briefingStyle.previewUtterance(rate: updated.speechRate))
    }

    func setVoiceBriefingStyle(_ style: VoiceBriefingStyle) {
        VoiceGuidanceSettingsStore.setBriefingStyle(style)
        let updated = VoiceGuidanceSettingsStore.current()
        voicePreferences = updated
        hapticManager.play(.modeChanged)
        speechManager.speak(updated.briefingStyle.previewUtterance(rate: updated.speechRate))
    }

    func setAutoNightTorchEnabled(_ enabled: Bool) {
        LiveNightTorchController.setAutoNightTorchEnabled(enabled)
        isAutoNightTorchEnabled = enabled
        if !enabled && currentMode == .liveAnalyzing {
            setTorch(.off)
        }
        hapticManager.play(.modeChanged)
        let message = enabled ? "야간 보행 자동 보조등을 켰습니다." : "야간 보행 자동 보조등을 껐습니다."
        speechManager.speak(message)
    }

    private func applyNightTorchLevel(_ level: Float?) {
        guard let device = videoDevice, device.hasTorch else { return }
        if let level, level > 0 {
            let clamped = min(max(level, 0.05), AVCaptureDevice.maxAvailableTorchLevel)
            guard (try? device.lockForConfiguration()) != nil else { return }
            _ = try? device.setTorchModeOn(level: clamped)
            device.unlockForConfiguration()
        } else if device.torchMode != .off {
            setTorch(.off)
        }
    }

    // MARK: - Text Reading Mode (OCR)

    private nonisolated func analyzeTextFrame(_ sampleBuffer: CMSampleBuffer) {
        let modeBox = modeStorage
        let budgetBox = performanceBudgetStorage
        let targetBox = weakSelfBox

        textCoordinator.analyze(
            sampleBuffer: sampleBuffer,
            isTextModeActive: {
                modeBox.value == .textDescription
            },
            allowAutoTorch: {
                budgetBox.value.allowAutoTorch
            },
            onStatusChanged: { status in
                DispatchQueue.main.async {
                    MainActor.assumeIsolated {
                        targetBox.value?.applyLiveOCRStatusOnMain(status)
                    }
                }
            },
            onSpeakHint: { hint in
                DispatchQueue.main.async {
                    MainActor.assumeIsolated {
                        targetBox.value?.speakTextModeHintOnMain(hint)
                    }
                }
            },
            onRequestTorchOn: {
                DispatchQueue.main.async {
                    MainActor.assumeIsolated {
                        guard let owner = targetBox.value,
                              owner.currentMode == .textDescription,
                              let device = owner.videoDevice,
                              device.hasTorch,
                              device.torchMode == .off else { return }
                        owner.setTorch(.on)
                        owner.speakTextModeHintOnMain("어두워서 불을 켰어요.")
                    }
                }
                return false
            },
            onStopSearchPulses: {
                DispatchQueue.main.async {
                    MainActor.assumeIsolated {
                        targetBox.value?.hapticManager.stopRepeatingPulses()
                    }
                }
            },
            onReadReady: { detectedText, notes in
                DispatchQueue.main.async {
                    MainActor.assumeIsolated {
                        targetBox.value?.commitReadTextOnMain(detectedText, notes: notes)
                    }
                }
            }
        )
    }

    private func speakTextModeHintOnMain(_ text: String) {
        guard currentMode == .textDescription, cameraStopMessage == nil, !isCameraDenied else { return }
        speechManager.speakGuidance(text, urgency: .low)
    }

    private func setTorch(_ mode: AVCaptureDevice.TorchMode) {
        guard let device = videoDevice, device.hasTorch, device.torchMode != mode,
              (try? device.lockForConfiguration()) != nil else { return }
        device.torchMode = mode
        device.unlockForConfiguration()
    }

    func repeatLastText() {
        guard currentMode == .textDescription else { return }
        hapticManager.stopRepeatingPulses()
        let currentText = textState.detectedText.flatMap { $0.isEmpty ? nil : $0 } ?? "아직 읽은 문자가 없습니다."
        speechManager.speak(currentText, onFinish: { [weak self] in
            guard let self, self.currentMode == .textDescription else { return }
            self.startOCRPulses(.searching)
        })
    }

    private func commitReadTextOnMain(_ detectedText: String, notes: String = "") {
        guard currentMode == .textDescription, cameraStopMessage == nil, !isCameraDenied else { return }
        let voiceGuide = TextReadingCoordinator.formatSpokenGuide(detectedText: detectedText, notes: notes)
        let shouldSpeak = textCoordinator.shouldSpeakConfirmedText(detectedText, notes: notes)
        if shouldSpeak {
            hapticManager.stopRepeatingPulses()
            hapticManager.play(.readableTextConfirmed)
        }
        updateResponse(voiceGuide: voiceGuide, detectedText: detectedText, shouldSpeak: shouldSpeak)
        mutateTextState { $0.status = .coolingDown }
        if !shouldSpeak {
            startOCRPulses(.searching)
        }
    }

    private func updateResponse(voiceGuide: String, detectedText: String?, shouldSpeak: Bool, onHeard: (() -> Void)? = nil) {
        mutateLiveState { $0.guideText = voiceGuide }
        mutateTextState { $0.detectedText = detectedText }

        guard shouldSpeak else { return }
        hapticManager.stopRepeatingPulses()
        speechManager.speak(voiceGuide, onFinish: { [weak self] in
            guard let self, self.currentMode == .textDescription else { return }
            self.startOCRPulses(.searching)
        }, onHeard: onHeard)
    }

    private func applyLiveOCRStatusOnMain(_ status: LiveOCRStatus) {
        guard currentMode == .textDescription, cameraStopMessage == nil, !isCameraDenied else { return }
        mutateTextState { $0.status = status }
        if textState.detectedText == nil || textState.detectedText?.isEmpty == true {
            mutateLiveState { $0.guideText = status.rawValue }
        }
        switch status {
        case .searching, .coolingDown:
            startOCRPulses(.searching)
        case .detected:
            startOCRPulses(.detected)
        case .stabilizing:
            startOCRPulses(.stabilizing)
        case .reading, .unavailable:
            hapticManager.stopRepeatingPulses()
        }
    }

    // MARK: - On-Demand AI Scene Description

    func refreshSceneQAConnectionBadge() {
        mutateSceneQAState { sceneQACoordinator.refreshConnection(into: &$0) }
    }

    func dismissSceneDescription() {
        mutateSceneQAState { $0.latestAnswer = nil }
    }

    func repeatSceneDescription() {
        guard let answer = sceneQAState.latestAnswer, !answer.isEmpty else { return }
        hapticManager.play(.modeChanged)
        speechManager.speak(answer)
    }

    func requestSceneDescription(
        question: String? = nil,
        frozenContext: (frame: CIImage, detections: [SceneDetection], liveState: LiveUIState)? = nil,
        preambleNotice: String? = nil
    ) {
        var working = sceneQAState
        let pipeline = livePipeline
        let queue = videoQueue
        let snapshot = frozenContext?.frame ?? latestUprightFrameStorage.value
        let cachedDetections = frozenContext?.detections ?? latestLiveDetectionsStorage.value
        let activeLive = frozenContext?.liveState ?? liveState

        #if DEBUG
        if isDebugFeedActiveStorage.value, let q = question, !q.isEmpty {
            NSLog("[GilnunSim] ASK question=%@", q)
        }
        #endif

        sceneQACoordinator.requestDescription(
            question: question,
            state: &working,
            isCameraDenied: isCameraDenied,
            cameraAccessMessage: cameraAccessMessage,
            cameraStopMessage: cameraStopMessage,
            snapshot: snapshot,
            cachedDetections: cachedDetections,
            liveState: activeLive,
            preambleNotice: preambleNotice,
            detectOnDemand: { image, completion in
                queue.async {
                    let detections = pipeline.detectSnapshot(image)
                    completion(detections)
                }
            },
            onStateUpdate: { [weak self] updated, openSettings in
                guard let self else { return }
                self.mutateSceneQAState { $0 = updated }
                #if DEBUG
                if self.isDebugFeedActiveStorage.value, let ans = updated.latestAnswer {
                    NSLog("[GilnunSim] ANSWER question=%@ text=%@", updated.lastAskedQuestion ?? "", ans)
                }
                #endif
                if openSettings {
                    self.isSceneQASettingsPresented = true
                }
            },
            onFeedback: { [weak self] kind, speech in
                guard let self else { return }
                switch kind {
                case .tapAcknowledge:
                    self.hapticManager.play(.modeChanged)
                case .success:
                    self.hapticManager.play(.readableTextConfirmed)
                case .failure:
                    self.hapticManager.play(.ocrFailed)
                case .cameraUnavailable:
                    self.hapticManager.play(.cameraStopped)
                }
                self.speechManager.speak(speech)
            }
        )
        mutateSceneQAState { $0 = working }
    }

    // MARK: - Push-to-Talk & Hands-Free Spoken Scene Questions

    func beginVoiceQuestion(isHoldingButton: Bool) {
        if voiceRecognizer.isListening {
            finishVoiceQuestion()
            return
        }
        if sceneQAState.isLoading {
            hapticManager.play(.modeChanged)
            speechManager.speak("지금 앞 장면을 분석하고 있어요. 잠시만 기다려 주세요.")
            return
        }
        if isCameraDenied {
            hapticManager.play(.cameraStopped)
            mutateSceneQAState { $0.latestAnswer = cameraAccessMessage }
            speechManager.speak(cameraAccessMessage)
            return
        }
        if let stopMessage = cameraStopMessage {
            hapticManager.play(.cameraStopped)
            mutateSceneQAState { $0.latestAnswer = stopMessage }
            speechManager.speak(stopMessage)
            return
        }

        // Freeze the upright camera frame at the exact moment the user starts pressing `질문`
        // so natural hand movement while speaking never blurs or drops the target out of view.
        if let snap = latestUprightFrameStorage.value {
            frozenVoiceSnapshot = (snap, latestLiveDetectionsStorage.value, liveState)
        } else {
            frozenVoiceSnapshot = nil
        }

        hapticManager.stopRepeatingPulses()
        hapticManager.play(.modeChanged)
        speechManager.pauseForVoiceInput()

        mutateSceneQAState {
            $0.isListening = true
            $0.liveTranscript = ""
            $0.lastAskedQuestion = nil
            $0.latestAnswer = nil
        }

        voiceRecognizer.startListening(
            isHoldingButton: isHoldingButton,
            onListeningStarted: { [weak self] in
                self?.hapticManager.play(.modeChanged)
            },
            onTranscriptUpdate: { [weak self] transcript in
                self?.mutateSceneQAState { $0.liveTranscript = transcript }
            },
            onCompletion: { [weak self] outcome in
                guard let self else { return }
                let captured = self.frozenVoiceSnapshot
                self.frozenVoiceSnapshot = nil
                self.speechManager.resumeAfterVoiceInput()

                switch outcome {
                case .recognizedQuestion(let question):
                    self.mutateSceneQAState {
                        $0.isListening = false
                        $0.liveTranscript = ""
                    }
                    self.requestSceneDescription(question: question, frozenContext: captured)

                case .emptySpeechFallback:
                    self.mutateSceneQAState {
                        $0.isListening = false
                        $0.liveTranscript = ""
                    }
                    self.requestSceneDescription(question: nil, frozenContext: captured)

                case .permissionFallback(let permError):
                    self.mutateSceneQAState {
                        $0.isListening = false
                        $0.liveTranscript = ""
                    }
                    self.requestSceneDescription(
                        question: nil,
                        frozenContext: captured,
                        preambleNotice: permError.koreanFallbackNotice
                    )

                case .cancelled:
                    self.mutateSceneQAState {
                        $0.isListening = false
                        $0.liveTranscript = ""
                    }
                    if self.currentMode == .textDescription {
                        self.startOCRPulses(.searching)
                    }
                }
            }
        )
    }

    func endVoiceQuestionHold() {
        voiceRecognizer.handleButtonReleased()
    }

    func finishVoiceQuestion() {
        voiceRecognizer.finishNow()
    }

    func cancelVoiceQuestion() {
        guard voiceRecognizer.isListening || sceneQAState.isListening else { return }
        voiceRecognizer.cancel()
        frozenVoiceSnapshot = nil
        speechManager.resumeAfterVoiceInput()
        mutateSceneQAState {
            $0.isListening = false
            $0.liveTranscript = ""
        }
        if currentMode == .textDescription {
            startOCRPulses(.searching)
        }
    }

    // MARK: - TestFlight Outdoor False-Positive / False-Negative Capture

    func refreshFieldFeedbackInventory() {
        let recorder = fieldRecorder
        Task.detached(priority: .utility) { [weak self] in
            let inv = recorder.inventory()
            await MainActor.run { [weak self] in
                self?.mutateFieldFeedbackState { $0.apply(inventory: inv) }
            }
        }
    }

    func setFieldQuickButtonVisible(_ visible: Bool) {
        FieldFeedbackRecorder.setQuickButtonVisible(visible)
        mutateFieldFeedbackState { $0.isQuickButtonVisible = visible }
    }

    func captureFieldReport(tag: FieldReportTag = .general) {
        if isCameraDenied {
            hapticManager.play(.cameraStopped)
            speechManager.speak(cameraAccessMessage)
            return
        }
        if let stopMessage = cameraStopMessage {
            hapticManager.play(.cameraStopped)
            speechManager.speak(stopMessage)
            return
        }

        let snapshot = latestUprightFrameStorage.value
        let modeName = currentMode.rawValue
        let guide = liveState.guideText
        let recorder = fieldRecorder
        let now = Self.uptime

        hapticManager.play(.modeChanged)
        Task.detached(priority: .userInitiated) { [weak self] in
            let manifest = recorder.captureReport(
                tag: tag,
                mode: modeName,
                latestGuide: guide,
                fallbackSnapshot: snapshot,
                now: now
            )
            let inv = recorder.inventory()
            await MainActor.run { [weak self] in
                guard let self else { return }
                guard let manifest else {
                    self.hapticManager.play(.ocrFailed)
                    self.speechManager.speakGuidance("아직 저장할 카메라 장면이 준비되지 않았어요.", urgency: .low)
                    return
                }
                self.mutateFieldFeedbackState {
                    $0.apply(inventory: inv)
                    $0.recentToastReportID = manifest.reportID
                    $0.recentToastTag = manifest.tag
                }
                self.speechManager.speakGuidance(tag.spokenConfirmation, urgency: .low)
                self.scheduleFieldToastAutoDismiss(for: manifest.reportID)
            }
        }
    }

    func retagRecentFieldReport(_ tag: FieldReportTag) {
        guard let reportID = fieldFeedbackState.recentToastReportID else { return }
        let recorder = fieldRecorder
        hapticManager.play(.modeChanged)
        Task.detached(priority: .userInitiated) { [weak self] in
            let ok = recorder.updateTag(reportID: reportID, to: tag)
            let inv = recorder.inventory()
            await MainActor.run { [weak self] in
                guard let self, ok else { return }
                self.mutateFieldFeedbackState {
                    $0.apply(inventory: inv)
                    if $0.recentToastReportID == reportID {
                        $0.recentToastTag = tag
                    }
                }
                self.speechManager.speakGuidance(tag.spokenConfirmation, urgency: .low)
                self.scheduleFieldToastAutoDismiss(for: reportID, delaySeconds: 2.2)
            }
        }
    }

    func dismissFieldReportToast() {
        fieldToastDismissTask?.cancel()
        mutateFieldFeedbackState {
            $0.recentToastReportID = nil
            $0.recentToastTag = nil
        }
    }

    func clearAllFieldReports() {
        fieldRecorder.clearAllReports()
        fieldToastDismissTask?.cancel()
        mutateFieldFeedbackState {
            $0.apply(inventory: .empty)
            $0.recentToastReportID = nil
            $0.recentToastTag = nil
        }
    }

    func exportFieldReportsArchive() throws -> URL {
        try fieldRecorder.exportTarArchive()
    }

    private func scheduleFieldToastAutoDismiss(for reportID: String, delaySeconds: Double = 4.8) {
        fieldToastDismissTask?.cancel()
        fieldToastDismissTask = Task { @MainActor [weak self] in
            try? await Task.sleep(nanoseconds: UInt64(delaySeconds * 1_000_000_000))
            guard !Task.isCancelled, let self else { return }
            if self.fieldFeedbackState.recentToastReportID == reportID {
                self.mutateFieldFeedbackState {
                    $0.recentToastReportID = nil
                    $0.recentToastTag = nil
                }
            }
        }
    }
}
