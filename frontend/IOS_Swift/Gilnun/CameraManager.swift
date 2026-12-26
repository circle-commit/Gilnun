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

final class CameraManager: NSObject, ObservableObject, AVCaptureVideoDataOutputSampleBufferDelegate,
    AVCaptureDataOutputSynchronizerDelegate {
    enum ProcessingMode: String {
        case liveAnalyzing = "live"
        case textDescription = "text"
    }

    @Published var session = AVCaptureSession()
    @Published var latestGuide = "실시간 안내 모드가 준비되었습니다."
    @Published var latestDetectedText: String?
    @Published var liveOCRStatus: LiveOCRStatus = .searching
    @Published var latestLiveDirection = "center"
    @Published var latestLiveRiskScore = 0
    @Published var liveBoxes: [LiveGuidanceBox] = []
    @Published var liveImageSize: CGSize = .zero
    /// Braille guide blocks in the latest live frame, highlighted for low-vision users.
    @Published var brailleMask: BrailleMask = .empty
    /// Confirmed pedestrian signal state across the street, nil when no signal is tracked.
    @Published var pedestrianSignal: ActivePedestrianSignal?
    /// Downward step, curb drop, or descending staircase detected ahead by LiDAR.
    @Published var activeDropOff: GroundDropOff?
    /// Dense monocular/fused depth safe bypass corridor & unclassified wall/door/dark obstacle.
    @Published var activeCorridorProfile: DepthCorridorProfile?
    /// Structured walking decision (stop / wait / bypass / slow down / cross / proceed) for the screen.
    @Published var liveDecision: GuidanceDecision = .starting
    /// Current thermal & battery adaptation stage (`.full`, `.warm`, `.conserve`, `.critical`).
    @Published var performanceLevel: PerformanceLevel = .full
    @Published var activeBypassDirection: BypassDirection = .straight
    @Published var activeUnclassifiedBarrier: UnclassifiedBarrier?
    /// True once live frames are actually being analyzed (false while the camera starts).
    @Published var isLiveAnalysisRunning = false
    /// The camera cannot be used at all: access was denied, or is restricted on this device.
    @Published var isCameraDenied = false
    /// Restricted (Screen Time or device management): Settings cannot switch it on.
    @Published var isCameraRestricted = false
    /// Why the camera stopped, shown and spoken until frames come back; nil while it works.
    @Published var cameraStopMessage: String?
    /// On-demand Gemini AI scene description state ("길게 눌러 장면 설명 듣기").
    @Published var isSceneQALoading = false
    @Published var latestSceneQAAnswer: String?
    @Published var sceneQAConnectionBadge: String = SceneQAClient.currentMode().badgeText
    @Published var isSceneQASetupRecommended = (SceneQAClient.currentMode() == .needsSetup)
    @Published var isSceneQASettingsPresented = false
    private var hasAnnouncedSceneQASetupTip = false
    #if DEBUG
    /// Upright frame rendered by `-GilnunVideoFeed` when running in the iOS Simulator without a camera.
    @Published var debugPreviewImage: CGImage?
    private var debugVideoFeeder: DebugVideoFeeder?
    #endif

    static let cameraDeniedMessage = "카메라 권한이 꺼져 있어서 보행 안내도 문자 읽기도 할 수 없어요. 설정 앱의 길눈에서 카메라를 켜 주세요."
    static let cameraRestrictedMessage = "이 기기에서는 카메라 사용이 제한되어 있어서 보행 안내도 문자 읽기도 할 수 없어요."
    private static let cameraStoppedMessage = "카메라가 멈춰서 지금은 안내할 수 없어요."
    private static let cameraUnavailableMessage = "카메라를 열 수 없어서 안내할 수 없어요. 길눈을 닫았다가 다시 열어 주세요."
    private static let modeSwitchHintKey = "modeSwitchHintCount"

    var cameraAccessMessage: String {
        isCameraRestricted ? Self.cameraRestrictedMessage : Self.cameraDeniedMessage
    }

    /// Every detection is visualized (classic detector-style overlay). Set above 0 to
    /// hide low-risk objects again.
    private static let liveBoxMinRisk = 0
    /// Only the most important object is highlighted, so low-vision users see one clear
    /// target instead of a cluttered detector overlay.
    private static let liveBoxMaxCount = 1

    private let output = AVCaptureVideoDataOutput()
    /// LiDAR depth for each video frame on iPhone Pro models; frames arrive in pairs
    /// through `outputSynchronizer`. Other iPhones use the video output alone.
    private let depthOutput = AVCaptureDepthDataOutput()
    private var outputSynchronizer: AVCaptureDataOutputSynchronizer?
    /// The depth format's field of view, for depth frames without camera calibration.
    private var depthFieldOfView: Double?
    /// Gravity tells which depth points are ground and which stand in the path.
    private let motionManager = CMMotionManager()
    private let videoQueue = DispatchQueue(label: "videoQueue")
    /// Step counting from device motion (no permission prompt), so the approach tracker can take
    /// the user's own walking out of the box growth. Fed and read on `videoQueue` only.
    private let walkingSpeed = WalkingSpeedEstimator()
    /// The camera's turn about the vertical, so the tracker can find the walking direction when
    /// the phone is not held straight ahead. Fed and read on `videoQueue` only.
    private let cameraYaw = CameraYawTracker()
    private lazy var motionQueue: OperationQueue = {
        let queue = OperationQueue()
        queue.maxConcurrentOperationCount = 1
        queue.underlyingQueue = videoQueue
        return queue
    }()
    /// The video format's horizontal field of view (sensor orientation) in degrees: the long
    /// side of the 1920x1080 frame, which is the upright frame's height.
    private var videoFieldOfView: Double?
    /// The latest device-motion gravity, set on `videoQueue` by the motion handler.
    private var latestGravity: (x: Double, y: Double, z: Double)?
    /// Field-test trace, nil unless turned on with the `-GilnunDebugTrace YES` launch argument.
    /// Set once in `setupSession`, before any frame or motion sample arrives.
    private var traceRecorder: DebugTraceRecorder?
    private let frameAnalyzer = OCRFrameAnalyzer()
    private let stabilityTracker = TextStabilityTracker()
    private let duplicateSuppressor = DuplicateTextSuppressor()
    private nonisolated final class Locked<Value>: @unchecked Sendable {
        private let lock = NSLock()
        private var storage: Value
        init(_ value: Value) { storage = value }
        var value: Value {
            get { lock.withLock { storage } }
            set { lock.withLock { storage = newValue } }
        }
    }

    private let speechManager = SpeechManager()
    private let hapticManager = HapticFeedbackManager()
    private let sceneQAClient = SceneQAClient()
    private let sceneQAImageContext = CIContext(options: [.cacheIntermediates: false])
    private let latestUprightFrameStorage = Locked<CIImage?>(nil)
    private let latestLiveDetectionsStorage = Locked<[SceneDetection]>([])
    private let performanceBudgetStorage = Locked<PerformanceBudget>(PerformanceLevel.full.budget)
    private var performanceGovernor = PerformanceGovernor()
    private let modeStorage = Locked<ProcessingMode>(.liveAnalyzing)
    private nonisolated var currentMode: ProcessingMode {
        get { modeStorage.value }
        set { modeStorage.value = newValue }
    }
    private var lastFullOCRRequestDate: Date = .distantPast
    private let fullOCRCooldown: TimeInterval = 3.0
    private var videoDevice: AVCaptureDevice?
    /// Frames this dark mean auto exposure has run out, so text mode lights the page.
    private static let darkBrightness = 45.0
    /// Consecutive dark text-mode frames; only touched by the OCR analyzer's callbacks.
    private var darkFrameCount = 0
    /// The first of two close reads; digits are spoken only when the next frame reads the same.
    /// Only touched by the OCR analyzer's callbacks.
    private var pendingDetail: (read: DetailRead, date: Date)?

    // Live mode runs entirely on the video queue; these are only touched there.
    private let sceneAnalyzer = SceneAnalyzer(useGenerativeNarration: true)
    private var objectDetector: ObjectDetector?
    private var objectDetectorFailed = false
    private var monocularDepthEstimator: MonocularDepthEstimator?
    private var monocularDepthFailed = false
    private var latestMonocularField: MonocularDepthField?
    private var monocularScaleEMA: Double = 1.10
    private var liveFrameCounter: Int = 0
    private var brailleSegmenter: BrailleBlockSegmenter?
    private var brailleSegmenterFailed = false
    private var latestBrailleMask: BrailleMask = .empty
    private let brailleTracker = BrailleBlockTracker()
    private let signalTracker = PedestrianSignalTracker()
    private var hazardHapticPolicy = LiveHazardHapticPolicy()
    /// The one walking decision per frame that colors the screen and picks the vibration. Video queue only.
    private var decisionStabilizer = GuidanceDecisionStabilizer()
    private var lastSignalRect: CGRect?
    private var lastSignalSeenAt: TimeInterval = -.infinity
    private var lastLiveAnalysisTime: TimeInterval = 0
    private var loggedFirstDepthFrame = false
    private var lastLiveGuideTime: TimeInterval = 0
    /// About five detector runs per second: fast enough to track approaching objects.
    private let liveAnalysisInterval: TimeInterval = 0.2
    /// How long a spoken live message stays on the guidance card.
    private let liveGuideDisplayDuration: TimeInterval = 3.0
    /// A higher risk stays on screen this long after it was last seen, so the danger
    /// edge and card don't flicker when a score hovers around a threshold.
    private let riskDisplayHold: TimeInterval = 1.5
    private var displayedRiskScore = 0
    private var displayedRiskTime: TimeInterval = 0

    // Camera health, on the main thread. Silence must never stand for a clear path, so a
    // camera that stops (or is not allowed) is said out loud.
    private let sessionQueue = DispatchQueue(label: "sessionQueue")
    private var isSessionConfigured = false
    /// The system is asking for camera access; the mode is announced once it is granted.
    private var isAwaitingCameraAccess = false
    private var frameWatchdog = FrameWatchdog()
    /// Written on the video queue for every frame.
    private let frameClock = FrameClock()
    private var lastWatchedFrameAt = -Double.infinity
    private var watchdogTimer: Timer?
    private var lastSessionRestartAt = -Double.infinity
    private var isSessionRestartScheduled = false
    private var observers: [NSObjectProtocol] = []

    override init() {
        super.init()
        UIDevice.current.isBatteryMonitoringEnabled = true
        refreshPerformanceBudget(now: Self.uptime, speakNotice: false)
        observeSessionAndApp()
        checkPermissions()
    }

    deinit {
        #if DEBUG
        debugVideoFeeder?.stop()
        #endif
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

    /// A mode change the user asked for (button, double tap or Magic Tap): confirm it with a haptic.
    func switchMode(to mode: ProcessingMode) {
        hapticManager.play(.modeChanged)
        setMode(mode)
    }

    func setMode(_ mode: ProcessingMode) {
        currentMode = mode
        stabilityTracker.reset()
        frameAnalyzer.reset { [weak self] in
            self?.darkFrameCount = 0
            self?.pendingDetail = nil
        }
        // Text mode turns it back on if the page is still dark.
        setTorch(.off)
        speechManager.clearPendingGuidance()
        videoQueue.async {
            self.sceneAnalyzer.reset()
            self.traceRecorder?.note("reset", "")
            self.brailleTracker.reset()
            self.latestBrailleMask = .empty
            self.signalTracker.reset()
            self.hazardHapticPolicy.reset()
            self.decisionStabilizer.reset()
            self.latestMonocularField = nil
            self.monocularScaleEMA = 1.10
            self.liveFrameCounter = 0
            self.lastSignalRect = nil
            self.lastSignalSeenAt = -.infinity
            self.lastLiveGuideTime = ProcessInfo.processInfo.systemUptime
            self.displayedRiskScore = 0
        }

        switch mode {
        case .liveAnalyzing:
            isLiveAnalysisRunning = false
            latestDetectedText = nil
            liveOCRStatus = .searching
            latestLiveDirection = "center"
            latestLiveRiskScore = 0
            liveBoxes = []
            latestLiveDetectionsStorage.value = []
            brailleMask = .empty
            pedestrianSignal = nil
            activeDropOff = nil
            activeCorridorProfile = nil
            liveDecision = .starting
            activeBypassDirection = .straight
            activeUnclassifiedBarrier = nil
            hapticManager.stopRepeatingPulses()
        case .textDescription:
            latestDetectedText = nil
            liveOCRStatus = isCameraDenied || cameraStopMessage != nil ? .unavailable : .searching
            latestLiveDirection = "center"
            latestLiveRiskScore = 0
            liveBoxes = []
            latestLiveDetectionsStorage.value = []
            brailleMask = .empty
            pedestrianSignal = nil
            activeDropOff = nil
            activeCorridorProfile = nil
            activeBypassDirection = .straight
            activeUnclassifiedBarrier = nil
            startOCRPulses(.searching)
        }

        if isCameraDenied {
            // Nothing works without the camera: say why every time the user tries.
            announceCameraProblem(cameraAccessMessage)
            return
        }
        guard !isAwaitingCameraAccess else { return }
        announceMode()
    }

    /// Always announce the mode: users who can't see the screen need to hear which one is on.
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
        // A hint cut off by an urgent warning does not count as one of the few times it is given.
        updateResponse(voiceGuide: message, detectedText: nil, shouldSpeak: true, onHeard: hint.isEmpty ? nil : {
            let defaults = UserDefaults.standard
            defaults.set(defaults.integer(forKey: Self.modeSwitchHintKey) + 1, forKey: Self.modeSwitchHintKey)
        })
    }

    /// Explains the switch gesture in the first few mode announcements, until it has likely been learned.
    private func modeSwitchHint(to target: String, repeatHint: String? = nil) -> String {
        guard UserDefaults.standard.integer(forKey: Self.modeSwitchHintKey) < 3 else { return "" }

        let gesture = UIAccessibility.isVoiceOverRunning ? "두 손가락으로 두 번 탭하면" : "화면을 두 번 누르면"
        // VoiceOver users repeat from the text card, which VoiceOver describes itself.
        let repeatPart = repeatHint.map { UIAccessibility.isVoiceOverRunning ? "" : " \($0)" } ?? ""
        return " \(gesture) \(target)로 바뀝니다." + repeatPart
    }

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
                    self.isAwaitingCameraAccess = false
                    if granted {
                        self.setupSession()
                        self.announceMode()
                    } else {
                        self.cameraAccessDenied(restricted: false)
                    }
                }
            }
        case .restricted:
            // ContentView's first setMode says so.
            isCameraDenied = true
            isCameraRestricted = true
            liveOCRStatus = .unavailable
        default:
            isCameraDenied = true
            liveOCRStatus = .unavailable
        }
    }

    private func cameraAccessDenied(restricted: Bool) {
        isCameraDenied = true
        isCameraRestricted = restricted
        liveOCRStatus = .unavailable
        hapticManager.play(.cameraStopped)
        announceCameraProblem(cameraAccessMessage)
    }

    /// Says why no guidance comes, and stops the OCR search pulses that would suggest otherwise.
    /// A status notice: it waits for a more urgent warning to finish instead of cutting it off.
    private func announceCameraProblem(_ message: String) {
        hapticManager.stopRepeatingPulses()
        // A pulse update queued just before must not start them again.
        DispatchQueue.main.async { self.hapticManager.stopRepeatingPulses() }
        latestGuide = message
        speechManager.speakNotice(message, priority: SpeechPriority(urgency: .medium))
    }

    /// OCR search pulses, unless the camera is unusable: they would suggest the app is looking.
    private func startOCRPulses(_ state: OCRHapticPulseState) {
        guard !isCameraDenied, cameraStopMessage == nil else {
            hapticManager.stopRepeatingPulses()
            return
        }
        hapticManager.updateOCRPulseState(state)
    }

    private func setupSession() {
        // The LiDAR camera streams the same wide-camera video plus depth (iPhone 12 Pro and later Pro models).
        let lidarCamera = AVCaptureDevice.default(.builtInLiDARDepthCamera, for: .video, position: .back)
        let lidarFormats = lidarCamera.flatMap { Self.depthFormats(of: $0) }
        let camera = lidarFormats != nil ? lidarCamera : AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back)
        guard let device = camera, let input = try? AVCaptureDeviceInput(device: device) else {
            // No frames will ever come. The mode announcement says so, and the watchdog
            // repeats it every 15 s, as for any stopped camera.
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
            depthFieldOfView = Double(lidarFormats.video.videoFieldOfView)
        } else {
            output.setSampleBufferDelegate(self, queue: videoQueue)
        }
        videoFieldOfView = Double(device.activeFormat.videoFieldOfView)
        let dimensions = device.activeFormat.formatDescription.dimensions
        traceRecorder = DebugTraceRecorder.startIfEnabled(header: [
            "lidar": .bool(outputSynchronizer != nil),
            "fov": .optionalDouble(videoFieldOfView),
            "depthFov": .optionalDouble(depthFieldOfView),
            "format": .array([.int(Int(dimensions.width)), .int(Int(dimensions.height))]),
            "motionInterval": .double(0.1),
            "liveInterval": .double(liveAnalysisInterval),
            "stepLength": .double(WalkingSpeedEstimator.stepLength),
            "cameraHeight": .double(EgoMotion(speed: 0, focalLength: 1, pitch: 0).cameraHeight),
        ])
        // Gravity for the depth obstacle check and the camera pitch; vertical acceleration for
        // step counting. Device motion needs no permission, on every iPhone.
        if motionManager.isDeviceMotionAvailable {
            motionManager.deviceMotionUpdateInterval = 0.1
            motionManager.startDeviceMotionUpdates(to: motionQueue) { [weak self] motion, _ in
                guard let self, let motion else { return }
                traceRecorder?.motion(motion)
                latestGravity = (x: motion.gravity.x, y: motion.gravity.y, z: motion.gravity.z)
                cameraYaw.add(
                    time: motion.timestamp,
                    rotationRate: (x: motion.rotationRate.x, y: motion.rotationRate.y, z: motion.rotationRate.z),
                    gravity: (x: motion.gravity.x, y: motion.gravity.y, z: motion.gravity.z)
                )
                walkingSpeed.add(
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
        // Warm Core ML models on `videoQueue` while the camera hardware starts up, so the first
        // live frame does not block motion/yaw integration for seconds.
        videoQueue.async { [weak self] in
            _ = self?.loadObjectDetectorIfNeeded()
            _ = self?.loadMonocularDepthIfNeeded()
            _ = self?.loadBrailleSegmenterIfNeeded()
        }
        isSessionConfigured = true
        frameWatchdog.start(now: Self.uptime)
        startWatchdogTimer()
    }

    #if DEBUG
    private func startDebugVideoFeed(url: URL) {
        videoFieldOfView = 62.0
        // Simulator CPU lacks hardware ANE acceleration, so give Core ML extra headroom.
        frameWatchdog.stallAfter = 5.0
        traceRecorder = DebugTraceRecorder.startIfEnabled(header: [
            "lidar": .bool(false),
            "fov": .optionalDouble(videoFieldOfView),
            "videoFeed": .string(url.lastPathComponent),
            "liveInterval": .double(liveAnalysisInterval),
        ])
        let feeder = DebugVideoFeeder(url: url, analysisQueue: videoQueue)
        debugVideoFeeder = feeder
        isSessionConfigured = true

        videoQueue.async { [weak self] in
            self?.perform(#selector(Self.debugWarmUpModels))
            DispatchQueue.main.async {
                guard let self else { return }
                self.frameWatchdog.start(now: Self.uptime)
                self.startWatchdogTimer()
            }
            feeder.start(
                onPreviewImage: { [weak self] cgImage in
                    DispatchQueue.main.async {
                        self?.debugPreviewImage = cgImage
                    }
                },
                onSampleBuffer: { [weak self] sampleBuffer in
                    self?.perform(#selector(Self.debugReceiveSampleBuffer(_:)), with: sampleBuffer)
                }
            )
        }
    }

    @objc private func debugWarmUpModels() {
        let detector = loadObjectDetectorIfNeeded()
        let monoDepth = loadMonocularDepthIfNeeded()
        let segmenter = loadBrailleSegmenterIfNeeded()
        let dummy = CIImage(color: .black).cropped(to: CGRect(x: 0, y: 0, width: 540, height: 960))
        _ = try? detector?.detect(in: dummy)
        _ = try? monoDepth?.estimate(in: dummy)
        _ = try? segmenter?.segment(in: dummy)
        NSLog("[GilnunSim] Core ML models warmed up and ready")
    }

    @objc private func debugReceiveSampleBuffer(_ sampleBuffer: AnyObject) {
        let buffer = sampleBuffer as! CMSampleBuffer
        handleFrame(buffer, depthData: nil)
    }
    #endif

    // MARK: - Camera health

    private func observeSessionAndApp() {
        let center = NotificationCenter.default
        observers = [
            center.addObserver(forName: AVCaptureSession.wasInterruptedNotification, object: session, queue: .main) { [weak self] notification in
                let reason = notification.userInfo?[AVCaptureSessionInterruptionReasonKey] as? Int
                MainActor.assumeIsolated { self?.sessionWasInterrupted(reasonValue: reason) }
            },
            center.addObserver(forName: AVCaptureSession.runtimeErrorNotification, object: session, queue: .main) { [weak self] _ in
                // A media services reset and other runtime errors leave the session stopped.
                MainActor.assumeIsolated { self?.restartSessionIfStopped() }
            },
            center.addObserver(forName: UIApplication.didEnterBackgroundNotification, object: nil, queue: .main) { [weak self] _ in
                // The camera stops in the background; that is expected, not a failure.
                MainActor.assumeIsolated {
                    self?.frameWatchdog.stop()
                    self?.videoQueue.async { self?.traceRecorder?.flush() }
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
            frameAnalyzer.setMinimumFrameInterval(budget.ocrMinimumInterval)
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

    /// Twice a second: says so when camera frames stop, when they come back, and updates thermal/battery pacing.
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
        // A model loading on the capture queue holds frames up without anything being wrong.
        // Its end keeps the camera counted as working, but it is not a frame.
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
        // Leaving the app stops the camera too; there is nobody to tell then.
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
        cameraStopMessage = message
        // The frozen preview keeps its last boxes and danger edge; they no longer mean anything.
        isLiveAnalysisRunning = false
        latestLiveRiskScore = 0
        liveBoxes = []
        brailleMask = .empty
        pedestrianSignal = nil
        activeDropOff = nil
        activeCorridorProfile = nil
        liveDecision = .starting
        if currentMode == .textDescription {
            liveOCRStatus = .unavailable
        }
        // What was seen before the stop may have moved by the time frames return: the trackers
        // start afresh now, so the first frames after the stop are not held up. Guidance still
        // waiting to be spoken is kept: the obstacle it warns about is still there.
        videoQueue.async {
            self.sceneAnalyzer.reset()
            self.traceRecorder?.note("reset", "")
            self.brailleTracker.reset()
            self.latestBrailleMask = .empty
            self.signalTracker.reset()
            self.hazardHapticPolicy.reset()
            self.decisionStabilizer.reset()
            self.lastSignalRect = nil
            self.lastSignalSeenAt = -.infinity
        }
        hapticManager.play(.cameraStopped)
        announceCameraProblem(message)
    }

    /// - Parameter announce: false when the first frame back has guidance of its own to speak:
    ///   that tells the user the camera works, and the notice would only be cut off by it.
    private func cameraResumed(announce: Bool = true) {
        guard cameraStopMessage != nil else { return }

        cameraStopMessage = nil
        // A stop notice still waiting (or still being spoken) no longer holds.
        speechManager.withdrawNotices()
        if currentMode == .textDescription {
            liveOCRStatus = .searching
        }
        guard announce else { return }
        let message = currentMode == .liveAnalyzing
            ? "카메라가 다시 켜졌어요. 주변 안내를 이어 갈게요."
            : "카메라가 다시 켜졌어요. 문자 읽기를 이어 갈게요."
        latestGuide = message
        // A notice: a warning from the first frames back cuts it off, and calmer guidance waits.
        speechManager.speakNotice(message, priority: SpeechPriority(urgency: .medium)) { [weak self] in
            guard let self, self.currentMode == .textDescription else { return }
            self.startOCRPulses(.searching)
        }
    }

    /// Starts the session again when a runtime error (such as a media services reset) left it
    /// stopped. An interrupted session restarts by itself once the interruption ends. Tries at
    /// most every 5 s; a try that comes too soon is kept for later instead of being lost.
    private func restartSessionIfStopped() {
        guard isSessionConfigured else { return }

        let wait = lastSessionRestartAt + 5 - Self.uptime
        guard wait <= 0 else {
            guard !isSessionRestartScheduled else { return }
            isSessionRestartScheduled = true
            DispatchQueue.main.asyncAfter(deadline: .now() + wait) { [weak self] in
                guard let self else { return }
                self.isSessionRestartScheduled = false
                self.restartSessionIfStopped()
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
        if isCameraDenied {
            // Still off (changing it in Settings restarts the app): say so again.
            announceCameraProblem(cameraAccessMessage)
            return
        }
        guard isSessionConfigured || cameraStopMessage != nil else { return }

        // A stop the user was told about stays announced until frames actually come back.
        frameWatchdog.start(now: Self.uptime, stalled: cameraStopMessage != nil)
        speechManager.clearPendingGuidance()
        // Cooldowns run on uptime, which stands still while the phone sleeps: start fresh.
        videoQueue.async {
            self.sceneAnalyzer.reset()
            self.traceRecorder?.note("reset", "")
            self.brailleTracker.reset()
            self.latestBrailleMask = .empty
            self.decisionStabilizer.reset()
        }
        restartSessionIfStopped()
    }

    private static var uptime: TimeInterval {
        ProcessInfo.processInfo.systemUptime
    }

    /// The LiDAR camera's 1920x1080 video format and its depth format. 1920x1080 is what the
    /// wide camera streams by default, so detection and the preview see the same frames as
    /// on iPhones without LiDAR.
    private static func depthFormats(of device: AVCaptureDevice) -> (video: AVCaptureDevice.Format, depth: AVCaptureDevice.Format)? {
        let candidates = device.formats.filter { format in
            let dimensions = format.formatDescription.dimensions
            let subType = format.formatDescription.mediaSubType.rawValue
            return dimensions.width == 1920 && dimensions.height == 1080
                && (subType == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
                    || subType == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange)
                && !format.supportedDepthDataFormats.isEmpty
        }
        // Prefer unbinned full-range 1080p where available (12MP sensors), falling back cleanly
        // to 2x2 pixel-binned 1080p formats on 48MP Quad-Bayer sensors (iPhone 14/15/16 Pro).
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

        // Filtering fills small holes in the LiDAR map, which keeps per-object readings stable.
        depthOutput.isFilteringEnabled = true
        depthOutput.alwaysDiscardsLateDepthData = true
        session.addOutput(depthOutput)
        let depthSize = depthFormat.formatDescription.dimensions
        print("LiDAR depth on: \(depthSize.width)x\(depthSize.height) depth with 1920x1080 video")
        return true
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        handleFrame(sampleBuffer, depthData: nil)
    }

    func dataOutputSynchronizer(
        _ synchronizer: AVCaptureDataOutputSynchronizer,
        didOutput synchronizedDataCollection: AVCaptureSynchronizedDataCollection
    ) {
        guard let video = synchronizedDataCollection.synchronizedData(for: output) as? AVCaptureSynchronizedSampleBufferData,
              !video.sampleBufferWasDropped else { return }

        let depth = synchronizedDataCollection.synchronizedData(for: depthOutput) as? AVCaptureSynchronizedDepthData
        handleFrame(video.sampleBuffer, depthData: depth?.depthDataWasDropped == false ? depth?.depthData : nil)
    }

    private func handleFrame(_ sampleBuffer: CMSampleBuffer, depthData: AVDepthData?) {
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

    /// When the frame was captured, on the uptime clock. Capture timestamps run on the host
    /// clock, which uptime also reads; a frame delivered late is still dated by its capture.
    private nonisolated static func captureTime(of sampleBuffer: CMSampleBuffer) -> TimeInterval {
        let now = ProcessInfo.processInfo.systemUptime
        let timestamp = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
        guard timestamp.isValid, timestamp.isNumeric else { return now }
        let seconds = CMTimeGetSeconds(timestamp)
        return abs(now - seconds) < 2 ? seconds : now
    }

    // MARK: - Live guidance (on-device YOLO)

    private func analyzeLiveFrame(_ sampleBuffer: CMSampleBuffer, depthData: AVDepthData?, capturedAt: TimeInterval) {
        var published = false
        defer {
            if !published {
                frameClock.frameArrived(at: capturedAt)
            }
        }
        let now = ProcessInfo.processInfo.systemUptime
        let budget = performanceBudgetStorage.value
        guard now - lastLiveAnalysisTime >= budget.liveAnalysisInterval else { return }
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        lastLiveAnalysisTime = now

        // Loaded on the first live frame (off the main thread); the model is bundled with the app.
        guard let detector = loadObjectDetectorIfNeeded() else { return }

        let frame = ObjectDetector.uprightFrame(from: pixelBuffer)
        let frameSize = frame.extent.size
        let detections: [RawDetection]
        do {
            detections = try detector.detect(in: frame)
        } catch {
            // Skip this frame; the next one retries.
            return
        }

        let rawLiDAR = depthData.flatMap { DepthMap(depthData: $0, horizontalFieldOfView: depthFieldOfView) }
        let hasHardwareLiDAR = (rawLiDAR != nil)
        let gravity = latestGravity
        if let rawLiDAR, !loggedFirstDepthFrame {
            loggedFirstDepthFrame = true
            let center = BoundingBox(x1: frameSize.width * 0.4, y1: frameSize.height * 0.4, x2: frameSize.width * 0.6, y2: frameSize.height * 0.6)
            let centerDistance = rawLiDAR.distance(to: center, uprightFrameSize: frameSize).map { "\($0) m" } ?? "no reading"
            let source = depthData?.cameraCalibrationData != nil ? "calibration" : "field of view"
            print("LiDAR first depth frame: \(rawLiDAR.width)x\(rawLiDAR.height), screen center \(centerDistance), intrinsics from \(source): \(String(describing: rawLiDAR.intrinsics)), gravity \(String(describing: gravity))")
        }

        // Scale ANE Monocular Depth (`Depth Anything V2 Small`) according to `PerformanceGovernor`
        // (2.5 Hz normal -> ~1.33 Hz warm -> off under serious heat / Low Power Mode / critical heat).
        liveFrameCounter &+= 1
        if let depthStride = budget.monocularDepthStride {
            if latestMonocularField == nil || (liveFrameCounter - 1) % depthStride == 0 {
                if let mono = loadMonocularDepthIfNeeded(),
                   let estimated = try? mono.estimate(in: frame) {
                    latestMonocularField = estimated
                }
            }
        } else {
            latestMonocularField = nil
        }

        let effectiveDepth: DepthMap?
        if let monoField = latestMonocularField {
            let calibrated = monoField.calibratedDepthMap(
                fusing: rawLiDAR,
                gravity: gravity,
                verticalFOVDegrees: videoFieldOfView ?? 62.0,
                scaleEMA: &monocularScaleEMA
            )
            effectiveDepth = calibrated.depthMap
        } else {
            effectiveDepth = rawLiDAR
        }

        // Focal length in upright pixels from the video field of view (across the frame's long side).
        let focalLength = videoFieldOfView.flatMap { fov -> Double? in
            fov > 0 ? Double(frameSize.height) / 2 / tan(fov * .pi / 360) : nil
        }
        let speed = walkingSpeed.speed(at: now)
        // At the moment the frame was taken: the phone keeps turning while it is analyzed.
        let yaw = cameraYaw.yaw(at: capturedAt)
        var result = sceneAnalyzer.analyze(
            detections,
            frameSize: frameSize,
            now: now,
            depth: effectiveDepth,
            depthIsHardwareLiDAR: hasHardwareLiDAR,
            monocularField: latestMonocularField,
            monocularScale: monocularScaleEMA,
            gravity: gravity,
            walkingSpeed: speed,
            focalLength: focalLength,
            cameraYaw: yaw
        )

        // Pedestrian crosswalk signal (vertical red/green housing ahead): critical collision/stop
        // warnings speak first without delay; otherwise a signal state change leads the announcement.
        let mainSignal = PedestrianSignalReader.mainSignal(
            in: detections,
            frameWidth: Double(frameSize.width),
            frameHeight: Double(frameSize.height)
        )
        let lamp = mainSignal.map {
            PedestrianSignalReader.read(in: frame, box: $0.bbox, context: detector.context, colorSpace: detector.colorSpace)
        }
        let canSpeakSignal = !result.isStopWarning && result.voiceUrgency < .critical
        let signalPan = mainSignal.map { SpatialAudio.pan(for: $0.bbox, frameWidth: Double(frameSize.width)) } ?? 0
        var signalCommit: PedestrianSignalTracker.Commit?
        let signalNews = signalTracker.update(lamp: lamp, now: now, canSpeak: canSpeakSignal)
        if let signalNews {
            result.prependSignalAnnouncement(signalNews.message, pan: signalPan)
            signalCommit = signalTracker.lastCommit
        }
        if let mainSignal {
            lastSignalRect = normalizedRect(for: mainSignal.bbox, imageSize: frameSize)
            lastSignalSeenAt = now
        }
        let activeSignal: ActivePedestrianSignal? = {
            guard let visual = signalTracker.visualState,
                  let rect = lastSignalRect,
                  now - lastSignalSeenAt <= riskDisplayHold else {
                return nil
            }
            return ActivePedestrianSignal(state: visual, rect: rect)
        }()

        // Supplementary braille segmentation: paced by `PerformanceGovernor` (every frame -> 2nd -> 3rd -> off).
        let brailleMask: BrailleMask
        var ranBrailleThisFrame = false
        if let brailleStride = budget.brailleStride {
            if (liveFrameCounter - 1) % brailleStride == 0 {
                latestBrailleMask = (try? loadBrailleSegmenterIfNeeded()?.segment(in: frame)) ?? .empty
                ranBrailleThisFrame = true
            }
            brailleMask = latestBrailleMask
        } else {
            if latestBrailleMask != .empty {
                latestBrailleMask = .empty
                brailleTracker.reset()
            }
            brailleMask = .empty
        }
        // Urgent warnings go first; the braille sentence waits for a calmer frame.
        let canSpeakBraille = result.voiceGuide.isEmpty || result.voiceUrgency < .high
        var brailleCommit: BrailleBlockTracker.Commit?
        if ranBrailleThisFrame,
           let message = brailleTracker.update(brailleMask, now: now, canSpeak: canSpeakBraille) {
            let braillePan = BrailleBlockTracker.position(of: brailleMask).map(SpatialAudio.pan(for:)) ?? 0
            result.appendSupplementarySentence(message, pan: braillePan)
            brailleCommit = brailleTracker.lastCommit
        }
        let rawDecision = GuidanceDecisionResolver.resolve(
            GuidanceDecisionInput(result: result, signal: activeSignal?.state)
        )
        let previousTone = decisionStabilizer.current.tone
        let decision = decisionStabilizer.update(rawDecision, now: now)
        let escalated = decision.tone > previousTone && decision.tone >= .caution
        let isNewAlert = (!result.voiceGuide.isEmpty && result.voiceUrgency >= .high)
            || signalNews != nil
            || escalated
        let hazardHaptic = hazardHapticPolicy.evaluate(decision: decision, isNewAlert: isNewAlert, now: now)
        if let traceRecorder {
            traceRecorder.frame(
                now: now, capturedAt: capturedAt, frameSize: frameSize, detections: detections,
                distances: detections.map { effectiveDepth?.distance(to: $0.bbox, uprightFrameSize: frameSize) },
                hasDepth: effectiveDepth != nil, gravity: gravity, walkingSpeed: speed, focalLength: focalLength, cameraYaw: yaw,
                result: result, spoken: result.voiceGuide
            )
        }
        published = true
        publishLiveResult(
            result,
            brailleMask: brailleMask,
            brailleCommit: brailleCommit,
            activeSignal: activeSignal,
            signalCommit: signalCommit,
            hazardHaptic: hazardHaptic,
            decision: decision,
            allowLiveLLM: budget.allowLiveLLM,
            frameSize: frameSize,
            now: now,
            capturedAt: capturedAt
        )
    }

    private func loadMonocularDepthIfNeeded() -> MonocularDepthEstimator? {
        if let monocularDepthEstimator {
            return monocularDepthEstimator
        }
        guard !monocularDepthFailed else { return nil }

        frameClock.setBusy(true, at: ProcessInfo.processInfo.systemUptime)
        defer { frameClock.setBusy(false, at: ProcessInfo.processInfo.systemUptime) }
        do {
            monocularDepthEstimator = try MonocularDepthEstimator()
        } catch {
            monocularDepthFailed = true
            print("Monocular depth estimator unavailable: \(error)")
        }
        return monocularDepthEstimator
    }

    private func loadBrailleSegmenterIfNeeded() -> BrailleBlockSegmenter? {
        if let brailleSegmenter {
            return brailleSegmenter
        }
        guard !brailleSegmenterFailed else { return nil }

        frameClock.setBusy(true, at: ProcessInfo.processInfo.systemUptime)
        defer { frameClock.setBusy(false, at: ProcessInfo.processInfo.systemUptime) }
        do {
            brailleSegmenter = try BrailleBlockSegmenter()
        } catch {
            brailleSegmenterFailed = true
            print("Braille block segmenter unavailable: \(error)")
        }
        return brailleSegmenter
    }

    private func loadObjectDetectorIfNeeded() -> ObjectDetector? {
        if let objectDetector {
            return objectDetector
        }
        guard !objectDetectorFailed else { return nil }

        // The first load can take seconds and holds up the frames; they are not missing.
        frameClock.setBusy(true, at: ProcessInfo.processInfo.systemUptime)
        defer { frameClock.setBusy(false, at: ProcessInfo.processInfo.systemUptime) }
        do {
            let detector = try ObjectDetector()
            objectDetector = detector
            return detector
        } catch {
            objectDetectorFailed = true
            print("Object detector unavailable: \(error)")
            updateResponse(voiceGuide: "비전 모델을 사용할 수 없습니다.", detectedText: nil, shouldSpeak: true)
            return nil
        }
    }

    private func publishLiveResult(
        _ result: LiveSceneResult,
        brailleMask: BrailleMask,
        brailleCommit: BrailleBlockTracker.Commit?,
        activeSignal: ActivePedestrianSignal?,
        signalCommit: PedestrianSignalTracker.Commit?,
        hazardHaptic: LiveHazardHaptic?,
        decision: GuidanceDecision,
        allowLiveLLM: Bool,
        frameSize: CGSize,
        now: TimeInterval,
        capturedAt: TimeInterval
    ) {
        let hasNewGuide = !result.voiceGuide.isEmpty
        if hasNewGuide {
            lastLiveGuideTime = now
        }
        let shouldClearGuide = !hasNewGuide && now - lastLiveGuideTime > liveGuideDisplayDuration
        // Ranked by what is shown, so a capped object beside the path never hides one in it.
        let shown = stableSorted(result.detections) { GuidanceRules.displayRisk($0) > GuidanceRules.displayRisk($1) }
        latestLiveDetectionsStorage.value = shown
        var boxes = makeLiveBoxes(from: shown, imageSize: frameSize)
        // If no higher-risk obstacle box is highlighted, highlight the tracked pedestrian signal in the reticle.
        if let activeSignal, boxes.first.map({ $0.riskScore < max(55, activeSignal.state.minimumDisplayRisk) }) ?? true {
            let sigRisk = max(55, activeSignal.state.minimumDisplayRisk)
            boxes = [
                LiveGuidanceBox(
                    rect: activeSignal.rect,
                    riskScore: sigRisk,
                    label: activeSignal.state.badgeText,
                    positionLabel: "정면",
                    distanceText: nil
                ),
            ]
        }
        let primaryDetection = shown.first
        // A close obstacle shows as a warning (within 1.5 m) or danger (within 1 m);
        // an unclassified monocular barrier (wall, glass door, dark obstacle) also raises risk;
        // a red or flashing pedestrian signal raises the display floor so it never shows as CLEAR.
        let obstacleRisk = result.closeObstacle.map { $0.distance < 1.0 ? 90 : 70 } ?? 0
        let barrierRisk = result.corridorProfile?.unclassifiedBarrier.map { $0.distanceMeters < 1.15 ? 88 : 68 } ?? 0
        let dropOffRisk = result.groundDropOff?.displayRisk ?? 0
        let signalRisk = activeSignal?.state.minimumDisplayRisk ?? 0
        let riskScore = max(
            max(primaryDetection.map(GuidanceRules.displayRisk) ?? 0, max(obstacleRisk, barrierRisk)),
            max(signalRisk, dropOffRisk)
        )
        if riskScore >= displayedRiskScore || now - displayedRiskTime > riskDisplayHold {
            displayedRiskScore = riskScore
            displayedRiskTime = now
        }
        let displayedRisk = displayedRiskScore

        // Never heard: the trackers choose it again on a later frame if it still holds.
        let token = result.speechToken
        let spoken = result.voiceGuide
        let forget = {
            self.traceRecorder?.note("drop", spoken)
            guard token != nil || brailleCommit != nil || signalCommit != nil else { return }
            self.videoQueue.async {
                if let token {
                    self.sceneAnalyzer.forget(token)
                }
                if let brailleCommit {
                    self.brailleTracker.rollback(brailleCommit)
                }
                if let signalCommit {
                    self.signalTracker.rollback(signalCommit)
                }
            }
        }

        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            self.frameClock.frameArrived(at: capturedAt)
            guard self.currentMode == .liveAnalyzing else { return }

            if let stopMessage = self.cameraStopMessage {
                // One captured after the stop means the camera is back.
                let event = self.frameWatchdog.frameArrived(at: capturedAt)
                if event == .resumed {
                    self.lastWatchedFrameAt = max(self.lastWatchedFrameAt, capturedAt)
                }
                guard event == .resumed || !self.frameWatchdog.isStalled else {
                    // Captured before the stop: it says nothing about now. But an urgent warning
                    // from just before an interruption still describes what is in front of the
                    // user; it is said, and the stop notice again after it.
                    let stoppedAt = self.frameWatchdog.stalledSince ?? -.infinity
                    if hasNewGuide, result.voiceUrgency >= .high, stoppedAt - capturedAt < 0.5 {
                        if let hazardHaptic {
                            self.hapticManager.play(hazardHaptic == .stopDanger ? .liveStopDanger : .liveCaution)
                        }
                        self.speechManager.speakGuidance(
                            sentences: result.sentences,
                            priority: result.speechPriority,
                            onDropped: forget
                        )
                        self.speechManager.speakNotice(stopMessage, priority: SpeechPriority(urgency: .medium))
                    } else {
                        forget()
                    }
                    return
                }
                self.cameraResumed(announce: !hasNewGuide)
            }

            if !self.isLiveAnalysisRunning {
                self.isLiveAnalysisRunning = true
            }
            if hasNewGuide {
                self.latestGuide = result.voiceGuide
            } else if shouldClearGuide && !self.latestGuide.isEmpty {
                self.latestGuide = ""
            }
            self.latestLiveDirection = primaryDetection?.position.rawValue ?? "center"
            self.latestLiveRiskScore = displayedRisk
            self.liveImageSize = frameSize
            self.liveBoxes = boxes
            if self.brailleMask != brailleMask {
                self.brailleMask = brailleMask
            }
            if self.pedestrianSignal != activeSignal {
                self.pedestrianSignal = activeSignal
            }
            if self.activeDropOff != result.groundDropOff {
                self.activeDropOff = result.groundDropOff
            }
            if self.activeCorridorProfile != result.corridorProfile {
                self.activeCorridorProfile = result.corridorProfile
            }
            let nextBypass = result.corridorProfile?.safeBypass ?? .straight
            if self.activeBypassDirection != nextBypass {
                self.activeBypassDirection = nextBypass
            }
            let nextBarrier = result.corridorProfile?.unclassifiedBarrier
            if self.activeUnclassifiedBarrier != nextBarrier {
                self.activeUnclassifiedBarrier = nextBarrier
            }
            if self.liveDecision != decision {
                self.liveDecision = decision
            }

            #if DEBUG
            if self.debugVideoFeeder != nil, let topBox = boxes.first {
                NSLog("[GilnunSim] BOX label=%@ risk=%d", topBox.label, topBox.riskScore)
            }
            #endif
            if let hazardHaptic {
                self.hapticManager.play(hazardHaptic == .stopDanger ? .liveStopDanger : .liveCaution)
            }
            guard hasNewGuide else { return }
            #if DEBUG
            if self.debugVideoFeeder != nil {
                let panLog = result.sentences.map { String(format: "%+.2f", $0.pan) }.joined(separator: ",")
                NSLog("[GilnunSim] GUIDE risk=%d pan=[%@] text=%@", displayedRisk, panLog, result.voiceGuide)
                NSLog(
                    "[GilnunSim] DECISION action=%@ reason=%@ tone=%d urgency=%@ stopWarning=%d",
                    decision.action.rawValue, decision.reason.rawValue, decision.tone.rawValue,
                    result.voiceUrgency.rawValue, result.isStopWarning ? 1 : 0
                )
            }
            #endif

            // If Apple On-Device FoundationModels LLM (or Personal BYOK Gemini Flash-Lite) is available
            // and this is a non-stop single-event guidance update, dynamically rephrase via LLM within
            // the hard <= 420 ms deadline; otherwise speak the contextual NLG sentence immediately.
            let narrator = self.sceneAnalyzer.narrator
            if allowLiveLLM,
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
                    // The generated wording may not contradict the decision the screen and haptics show.
                    let spokenText = GuidanceDecisionCopy.conflicts(generated, with: decision) ? fallbackText : generated
                    self.latestGuide = spokenText
                    self.speechManager.speakGuidance(
                        sentences: [SpokenSentence(text: spokenText, pan: pan)],
                        priority: priority,
                        onDropped: forget
                    )
                }
            } else {
                self.speechManager.speakGuidance(
                    sentences: result.sentences,
                    priority: result.speechPriority,
                    onDropped: forget
                )
            }
        }
    }

    /// Builds bounding boxes for the highest-risk detections only.
    ///
    /// - Detections arrive sorted by guidance priority (risk score first).
    /// - Nothing is drawn unless at least one object reaches `liveBoxMinRisk`, so a
    ///   calm scene keeps the camera preview clean.
    /// - At most `liveBoxMaxCount` boxes are returned (the top objects), each carrying
    ///   its own risk score so the UI can color it independently.
    private func makeLiveBoxes(from detections: [SceneDetection], imageSize: CGSize) -> [LiveGuidanceBox] {
        guard imageSize.width > 0, imageSize.height > 0 else { return [] }

        return detections
            .filter { $0.riskScore >= Self.liveBoxMinRisk }
            .prefix(Self.liveBoxMaxCount)
            .map { detection in
                LiveGuidanceBox(
                    rect: normalizedRect(for: detection.bbox, imageSize: imageSize),
                    riskScore: GuidanceRules.displayRisk(detection),
                    label: detection.koreanLabel,
                    positionLabel: detection.position.koreanName,
                    distanceText: detection.distanceMeters.map { String(format: "%.1fm", $0) }
                )
            }
    }

    /// Converts a detector bounding box (upright frame pixels) into a normalized
    /// (0...1) rect in the portrait space the camera preview is rendered in.
    private func normalizedRect(for bbox: BoundingBox, imageSize: CGSize) -> CGRect {
        CGRect(
            x: bbox.x1 / imageSize.width,
            y: bbox.y1 / imageSize.height,
            width: (bbox.x2 - bbox.x1) / imageSize.width,
            height: (bbox.y2 - bbox.y1) / imageSize.height
        )
    }

    // MARK: - Text reading (on-device Vision OCR)

    private func analyzeTextFrame(_ sampleBuffer: CMSampleBuffer) {
        frameAnalyzer.analyze(sampleBuffer: sampleBuffer) { [weak self] analysis in
            guard let self else { return }

            if let first = self.pendingDetail {
                self.pendingDetail = nil
                // A read left over from before a mode switch is stale.
                if self.currentMode == .textDescription, analysis.timestamp.timeIntervalSince(first.date) < 1 {
                    let second = self.frameAnalyzer.readDetail(analysis) ?? DetailRead(lines: [], missedLines: 0, droppedNumberLines: 0)
                    self.speakDetail(first.read.confirmed(by: second))
                    return
                }
            }

            let decision = self.stabilityTracker.update(with: analysis)
            self.updateLiveOCRStatus(decision.status)
            if let hint = decision.hint {
                self.speakTextModeHint(hint.rawValue)
            }
            self.lightUpIfDark(analysis)

            guard decision.shouldRunFullOCR else { return }
            guard self.currentMode == .textDescription else { return }
            guard Date().timeIntervalSince(self.lastFullOCRRequestDate) >= self.fullOCRCooldown else {
                self.updateLiveOCRStatus(.coolingDown)
                return
            }

            self.lastFullOCRRequestDate = Date()
            self.hapticManager.stopRepeatingPulses()
            if let detail = self.frameAnalyzer.readDetail(analysis), !detail.lines.isEmpty || detail.droppedNumberLines > 0 {
                self.pendingDetail = (detail, analysis.timestamp)
            } else {
                self.readText(analysis.readableText)
            }
        }
    }

    // shortcut: the torch stays on until the mode changes, since a lit page always looks bright;
    // turn it off by exposure (ISO) if users find it wasteful.
    private func lightUpIfDark(_ analysis: OCRFrameAnalysis) {
        guard performanceBudgetStorage.value.allowAutoTorch else {
            darkFrameCount = 0
            return
        }
        darkFrameCount = analysis.brightness < Self.darkBrightness ? darkFrameCount + 1 : 0
        guard darkFrameCount >= 5, currentMode == .textDescription,
              let device = videoDevice, device.hasTorch, device.torchMode == .off else { return }

        setTorch(.on)
        speakTextModeHint("어두워서 불을 켰어요.")
    }

    /// Low-urgency text-mode speech from an OCR callback; dropped once the camera has stopped,
    /// since it describes a frame from before the stop.
    private func speakTextModeHint(_ text: String) {
        DispatchQueue.main.async {
            guard self.currentMode == .textDescription, self.cameraStopMessage == nil, !self.isCameraDenied else { return }
            self.speechManager.speakGuidance(text, urgency: .low)
        }
    }

    private func setTorch(_ mode: AVCaptureDevice.TorchMode) {
        guard let device = videoDevice, device.hasTorch, device.torchMode != mode,
              (try? device.lockForConfiguration()) != nil else { return }
        device.torchMode = mode
        device.unlockForConfiguration()
    }

    /// Reads the last text again, even though it was already spoken.
    func repeatLastText() {
        guard currentMode == .textDescription else { return }
        hapticManager.stopRepeatingPulses()
        speechManager.speak(latestDetectedText.flatMap { $0.isEmpty ? nil : $0 } ?? "아직 읽은 문자가 없습니다.", onFinish: { [weak self] in
            guard let self, self.currentMode == .textDescription else { return }
            self.startOCRPulses(.searching)
        })
    }

    private func speakDetail(_ read: DetailRead) {
        var notes: [String] = []
        if read.droppedNumberLines > 0 {
            notes.append(read.lines.isEmpty
                ? "숫자가 있는 글자를 확실히 읽지 못했습니다. 휴대폰을 움직이지 말고 다시 비춰 주세요."
                : "숫자가 확실하지 않은 줄은 빼고 읽었습니다.")
        }
        if read.missedLines > 0 {
            notes.append("일부 글자는 읽지 못했습니다.")
        }
        readText(read.lines.joined(separator: " "), notes: notes.joined(separator: " "))
    }

    private func readText(_ detectedText: String, notes: String = "") {
        // Only the text itself: the mode was announced when it started.
        let voiceGuide = detectedText.isEmpty && notes.isEmpty
            ? "현재 화면에서 읽을 수 있는 문자를 찾지 못했습니다."
            : [detectedText, notes].filter { !$0.isEmpty }.joined(separator: " ")

        DispatchQueue.main.async {
            // A read that finished after the camera stopped describes a frame from before it,
            // and must not talk over the notice that says so.
            guard self.currentMode == .textDescription, self.cameraStopMessage == nil, !self.isCameraDenied else { return }

            // Recorded as read only now that it will be spoken: a dropped read would otherwise
            // count as a duplicate of itself and never be read aloud.
            let shouldSpeak = detectedText.isEmpty ? !notes.isEmpty : self.duplicateSuppressor.shouldSpeak(detectedText)
            if shouldSpeak {
                self.hapticManager.stopRepeatingPulses()
                self.hapticManager.play(.readableTextConfirmed)
            }
            self.updateResponse(voiceGuide: voiceGuide, detectedText: detectedText, shouldSpeak: shouldSpeak)

            self.liveOCRStatus = .coolingDown
            if !shouldSpeak {
                self.startOCRPulses(.searching)
            }
        }
    }

    private func updateResponse(voiceGuide: String, detectedText: String?, shouldSpeak: Bool, onHeard: (() -> Void)? = nil) {
        if Thread.isMainThread {
            latestGuide = voiceGuide
            latestDetectedText = detectedText
        } else {
            DispatchQueue.main.async {
                self.latestGuide = voiceGuide
                self.latestDetectedText = detectedText
            }
        }

        guard shouldSpeak else { return }
        hapticManager.stopRepeatingPulses()
        speechManager.speak(voiceGuide, onFinish: { [weak self] in
            guard let self else { return }
            guard self.currentMode == .textDescription else { return }
            self.startOCRPulses(.searching)
        }, onHeard: onHeard)
    }

    private func updateLiveOCRStatus(_ status: LiveOCRStatus) {
        DispatchQueue.main.async {
            guard self.currentMode == .textDescription, self.cameraStopMessage == nil, !self.isCameraDenied else { return }

            if self.liveOCRStatus != status {
                self.liveOCRStatus = status
            }

            if self.latestDetectedText == nil || self.latestDetectedText?.isEmpty == true {
                self.latestGuide = status.rawValue
            }

            switch status {
            case .searching, .coolingDown:
                self.startOCRPulses(.searching)
            case .detected:
                self.startOCRPulses(.detected)
            case .stabilizing:
                self.startOCRPulses(.stabilizing)
            case .reading, .unavailable:
                self.hapticManager.stopRepeatingPulses()
            }
        }
    }

    /// Speaks the active live guidance or currently highlighted detection when the user taps the live card.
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
        if !latestGuide.isEmpty, !latestGuide.hasPrefix("실시간 보행 안내") {
            speechManager.speak(latestGuide)
            return
        }
        speechManager.speak(GuidanceDecisionCopy.spokenSummary(for: liveDecision))
    }

    // MARK: - On-Demand Gemini Scene Description ("길게 눌러 장면 설명 듣기")

    func refreshSceneQAConnectionBadge() {
        let mode = SceneQAClient.currentMode()
        sceneQAConnectionBadge = mode.badgeText
        isSceneQASetupRecommended = (mode == .needsSetup)
    }

    func dismissSceneDescription() {
        latestSceneQAAnswer = nil
    }

    func repeatSceneDescription() {
        guard let answer = latestSceneQAAnswer, !answer.isEmpty else { return }
        hapticManager.play(.modeChanged)
        speechManager.speak(answer)
    }

    func requestSceneDescription(question: String? = nil) {
        if isSceneQALoading {
            hapticManager.play(.modeChanged)
            speechManager.speak("지금 앞 장면을 분석하고 있어요. 잠시만 기다려 주세요.")
            return
        }
        guard !isCameraDenied else {
            hapticManager.play(.cameraStopped)
            latestSceneQAAnswer = cameraAccessMessage
            speechManager.speak(cameraAccessMessage)
            return
        }
        if let stopMessage = cameraStopMessage {
            hapticManager.play(.cameraStopped)
            latestSceneQAAnswer = stopMessage
            speechManager.speak(stopMessage)
            return
        }

        let mode = SceneQAClient.currentMode()
        sceneQAConnectionBadge = mode.badgeText
        isSceneQASetupRecommended = (mode == .needsSetup)

        guard let snapshot = latestUprightFrameStorage.value else {
            let unavailable = SceneQAClientError.frameUnavailable.koreanMessage
            hapticManager.play(.ocrFailed)
            latestSceneQAAnswer = unavailable
            speechManager.speak(unavailable)
            return
        }

        let cachedDetections = latestLiveDetectionsStorage.value
        let signalState = pedestrianSignal?.state
        let dropOff = activeDropOff
        let hasBraille = brailleMask.cells.contains(true)
        let baseHint = currentOnDeviceSensorHint()

        isSceneQALoading = true
        hapticManager.play(.modeChanged)

        // Zero-setup offline mode: immediately summarize all detected objects + Korean sign OCR
        // on-device so the button works out of the box, and surface a one-tap Gemini key CTA.
        if mode == .needsSetup {
            let shouldIncludeTip = !hasAnnouncedSceneQASetupTip
            hasAnnouncedSceneQASetupTip = true
            speechManager.speak("앞 장면을 확인하고 있어요.")
            let ciContext = sceneQAImageContext
            let analyzeOnVideoQueue: (@escaping @Sendable ([SceneDetection]) -> Void) -> Void = { [weak self] done in
                guard let self else {
                    done(cachedDetections)
                    return
                }
                if !cachedDetections.isEmpty {
                    done(cachedDetections)
                    return
                }
                self.videoQueue.async { [weak self] in
                    guard let self, let detector = self.loadObjectDetectorIfNeeded(),
                          let raws = try? detector.detect(in: snapshot) else {
                        done([])
                        return
                    }
                    let frameSize = snapshot.extent.size
                    let fw = max(1.0, Double(frameSize.width))
                    let fh = max(1.0, Double(frameSize.height))
                    let fa = fw * fh
                    let mapped = raws.compactMap { raw -> SceneDetection? in
                        let area = min(1.0, raw.bbox.area / fa)
                        guard area >= 0.008 else { return nil }
                        return SceneDetection(
                            label: raw.label,
                            koreanLabel: SceneAnalyzer.koreanLabels[raw.label] ?? raw.label,
                            confidence: raw.confidence,
                            bbox: raw.bbox,
                            frameWidth: fw,
                            position: HorizontalPosition(centerX: raw.bbox.centerX, frameWidth: fw),
                            areaRatio: area,
                            verticalRatio: max(0, min(1, raw.bbox.y2 / fh)),
                            distanceMeters: nil
                        )
                    }
                    done(GuidanceRules.enrichAndPrioritize(mapped))
                }
            }

            analyzeOnVideoQueue { [weak self] detections in
                Task.detached(priority: .userInitiated) { [weak self] in
                    let signTexts = OnDeviceSceneSummarizer.recognizeSignTexts(in: snapshot, context: ciContext)
                    let summary = OnDeviceSceneSummarizer.summarize(
                        detections: detections,
                        signalState: signalState,
                        dropOff: dropOff,
                        hasBraille: hasBraille,
                        signTexts: signTexts,
                        includeSetupTip: shouldIncludeTip
                    )
                    await MainActor.run { [weak self] in
                        guard let self else { return }
                        self.isSceneQALoading = false
                        self.latestSceneQAAnswer = summary
                        self.sceneQAConnectionBadge = "온디바이스 요약 · AI 키 미연결"
                        self.isSceneQASetupRecommended = true
                        self.hapticManager.play(.readableTextConfirmed)
                        self.speechManager.speak(summary)
                    }
                }
            }
            return
        }

        speechManager.speak("앞 장면을 AI로 분석하고 있어요.")

        let client = sceneQAClient
        let ciContext = sceneQAImageContext
        Task.detached(priority: .userInitiated) { [weak self] in
            let signTexts = OnDeviceSceneSummarizer.recognizeSignTexts(in: snapshot, context: ciContext)
            let enrichedHint: String? = {
                var parts: [String] = []
                if let baseHint, !baseHint.isEmpty {
                    parts.append(baseHint)
                }
                if !signTexts.isEmpty {
                    parts.append("화면 인식 글자: \(signTexts.joined(separator: ", "))")
                }
                return parts.isEmpty ? nil : parts.joined(separator: " / ")
            }()

            guard let jpeg = SceneQAImageEncoder.encodeJPEG(frame: snapshot, context: ciContext) else {
                await MainActor.run { [weak self] in
                    guard let self else { return }
                    self.isSceneQALoading = false
                    let msg = SceneQAClientError.frameUnavailable.koreanMessage
                    self.latestSceneQAAnswer = msg
                    self.hapticManager.play(.ocrFailed)
                    self.speechManager.speak(msg)
                }
                return
            }

            do {
                let result = try await client.describeScene(
                    jpegData: jpeg,
                    question: question,
                    detectorHint: enrichedHint
                )
                await MainActor.run { [weak self] in
                    guard let self else { return }
                    self.isSceneQALoading = false
                    self.latestSceneQAAnswer = result.answer
                    self.sceneQAConnectionBadge = result.quotaSummaryBadge
                    self.isSceneQASetupRecommended = false
                    self.hapticManager.play(.readableTextConfirmed)
                    self.speechManager.speak(result.answer)
                }
            } catch let error as SceneQAClientError {
                let offlineFallback = OnDeviceSceneSummarizer.summarize(
                    detections: cachedDetections,
                    signalState: signalState,
                    dropOff: dropOff,
                    hasBraille: hasBraille,
                    signTexts: signTexts,
                    includeSetupTip: false
                )
                await MainActor.run { [weak self] in
                    guard let self else { return }
                    self.isSceneQALoading = false
                    if error == .notConfigured {
                        self.isSceneQASetupRecommended = true
                        self.isSceneQASettingsPresented = true
                        self.latestSceneQAAnswer = error.koreanMessage
                        self.hapticManager.play(.ocrFailed)
                        self.speechManager.speak(error.koreanMessage)
                    } else {
                        let combined = "\(error.koreanMessage) 온디바이스 요약: \(offlineFallback)"
                        self.latestSceneQAAnswer = combined
                        self.hapticManager.play(.ocrFailed)
                        self.speechManager.speak(combined)
                    }
                }
            } catch {
                let offlineFallback = OnDeviceSceneSummarizer.summarize(
                    detections: cachedDetections,
                    signalState: signalState,
                    dropOff: dropOff,
                    hasBraille: hasBraille,
                    signTexts: signTexts,
                    includeSetupTip: false
                )
                let fallback = "네트워크가 불안정해 온디바이스 요약으로 안내할게요. \(offlineFallback)"
                await MainActor.run { [weak self] in
                    guard let self else { return }
                    self.isSceneQALoading = false
                    self.latestSceneQAAnswer = fallback
                    self.hapticManager.play(.ocrFailed)
                    self.speechManager.speak(fallback)
                }
            }
        }
    }

    private func currentOnDeviceSensorHint() -> String? {
        var parts: [String] = []
        if let dropOff = activeDropOff {
            parts.append(String(format: "%@ 약 %.1fm", dropOff.heroHeadline, dropOff.distance))
        }
        if let signal = pedestrianSignal {
            parts.append("보행 신호: \(signal.state.heroHeadline)")
        }
        if let box = liveBoxes.first {
            let info = [box.positionLabel, box.label, box.distanceText].compactMap { $0 }.joined(separator: " ")
            if !info.isEmpty {
                parts.append("온디바이스 주요 감지: \(info)")
            }
        }
        return parts.isEmpty ? nil : parts.joined(separator: ", ")
    }
}
