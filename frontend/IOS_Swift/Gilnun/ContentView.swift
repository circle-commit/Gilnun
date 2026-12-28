//
//  ContentView.swift
//  Gilnun — Pure Monochrome editorial assistive UI with refined situational semantic accents
//

import SwiftUI
import UIKit

// MARK: - Enums
private enum AppMode: String, CaseIterable {
    case live = "보행"
    case ocr  = "문자"

    var accessibilityLabel: String {
        self == .live ? "실시간 보행 안내" : "문자 읽기"
    }

    var processingMode: CameraManager.ProcessingMode {
        self == .live ? .liveAnalyzing : .textDescription
    }
}

/// Matte monochrome base palette + single active situational accent color (never competing neon blocks).
private enum MonoTheme {
    static let obsidian      = Color(red: 0.035, green: 0.035, blue: 0.043) // #09090B
    static let elevatedBlack = Color(red: 0.082, green: 0.082, blue: 0.098) // #151519
    static let pureWhite     = Color.white                                  // #FFFFFF
    static let secondaryInk  = Color.white.opacity(0.58)
    static let subheadlineInk = Color.white.opacity(0.70)
    static let mutedInk      = Color.white.opacity(0.36)
    static let hairline      = Color.white.opacity(0.11)
    static let capsuleBorder = Color.white.opacity(0.22)

    // Refined semantic accents (Apple Dark Mode / Braun signal tones)
    static let calmEmerald   = Color(red: 0.196, green: 0.843, blue: 0.294) // #32D74B
    static let cautionAmber  = Color(red: 1.000, green: 0.722, blue: 0.000) // #FFB800
    static let stopCoralRed  = Color(red: 1.000, green: 0.271, blue: 0.227) // #FF453A
}

/// Pure presentation mapping of `GuidanceDecision.Tone` (never reads Korean sentence text).
private enum SituationTone {
    case calm        // Clear path ahead — quiet emerald dot & subtle hairline
    case walkSignal  // Confirmed green pedestrian crosswalk signal — emerald pill & focus
    case caution     // Obstacle ahead / bypass guidance / uncertain signal — warm amber pill & focus
    case stop        // Immediate stop / red or flashing signal / stairs or curb drop-off — signal coral-red pill & focus

    init(decisionTone: GuidanceDecision.Tone) {
        switch decisionTone {
        case .calm:    self = .calm
        case .go:      self = .walkSignal
        case .caution: self = .caution
        case .stop:    self = .stop
        }
    }

    var accent: Color {
        switch self {
        case .calm, .walkSignal: return MonoTheme.calmEmerald
        case .caution:           return MonoTheme.cautionAmber
        case .stop:              return MonoTheme.stopCoralRed
        }
    }

    var badgeInk: Color {
        switch self {
        case .stop:              return MonoTheme.pureWhite
        case .calm, .walkSignal, .caution: return MonoTheme.obsidian
        }
    }

    var topLineOpacity: Double {
        switch self {
        case .calm:       return 0.34
        case .walkSignal: return 0.78
        case .caution:    return 0.85
        case .stop:       return 0.92
        }
    }

    var topLineHeight: CGFloat {
        self == .calm ? 1.0 : 1.5
    }

    var ambientWashOpacity: Double {
        switch self {
        case .calm:       return 0.05
        case .walkSignal: return 0.11
        case .caution:    return 0.12
        case .stop:       return 0.16
        }
    }

    var reticleOpacity: Double {
        switch self {
        case .calm:       return 0.0
        case .walkSignal: return 0.85
        case .caution:    return 0.88
        case .stop:       return 0.94
        }
    }
}

// MARK: - Tactile Press Feedback
private struct MonoPressButtonStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .scaleEffect(configuration.isPressed ? 0.96 : 1.0)
            .opacity(configuration.isPressed ? 0.72 : 1.0)
            .animation(.easeOut(duration: 0.10), value: configuration.isPressed)
    }
}

// MARK: - Root View
struct ContentView: View {
    @StateObject private var cam = CameraManager()
    @ObservedObject private var shortcutRouter = ShortcutRouter.shared
    @State private var mode: AppMode = .live
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.openURL) private var openURL

    private var situationTone: SituationTone {
        if cam.isCameraDenied {
            return .stop
        }
        if cam.cameraStopMessage != nil {
            return .caution
        }
        return SituationTone(decisionTone: cam.liveState.decision.tone)
    }

    var body: some View {
        GeometryReader { safeGeo in
            let safeTop = max(safeGeo.safeAreaInsets.top, 48)
            let safeBottom = max(safeGeo.safeAreaInsets.bottom, 14)

            GeometryReader { geo in
                let viewportRatio: CGFloat = (mode == .ocr) ? 0.28 : 0.62
                let viewportHeight = round(geo.size.height * viewportRatio)
                let panelHeight = max(0, geo.size.height - viewportHeight)

                VStack(spacing: 0) {
                    cameraViewport(
                        width: geo.size.width,
                        height: viewportHeight,
                        safeTop: safeTop
                    )

                    if mode == .ocr {
                        ocrBottomPanel(
                            width: geo.size.width,
                            height: panelHeight,
                            safeBottom: safeBottom
                        )
                    } else {
                        liveBottomPanel(
                            width: geo.size.width,
                            height: panelHeight,
                            safeBottom: safeBottom
                        )
                    }
                }
            }
            .ignoresSafeArea()
        }
        .background(MonoTheme.obsidian)
        .accessibilityAction(.magicTap) { toggleMode() }
        .accessibilityAction(named: "음성으로 장면 질문하기") { cam.beginVoiceQuestion(isHoldingButton: false) }
        .accessibilityAction(named: "AI 장면 설명 듣기") { cam.requestSceneDescription() }
        .accessibilityAction(named: "현장 오탐·미탐 캡처") { cam.captureFieldReport() }
        .accessibilityAction(named: "길눈 설정") { cam.isSceneQASettingsPresented = true }
        .sheet(isPresented: $cam.isSceneQASettingsPresented) {
            SceneQASettingsSheet(cam: cam) {
                cam.refreshSceneQAConnectionBadge()
            }
        }
        .preferredColorScheme(.dark)
        .onAppear { handleAppear() }
        .onChange(of: shortcutRouter.sequence) { _, _ in
            if let command = shortcutRouter.consumePending() {
                applyShortcut(command, isColdStart: false)
            }
        }
    }

    /// Sibling background gesture layer placed BEHIND interactive buttons so button taps fire immediately.
    private var backgroundGestureSurface: some View {
        Color.clear
            .contentShape(Rectangle())
            .onTapGesture(count: 2) {
                toggleMode()
            }
            .onTapGesture(count: 1) {
                if mode == .ocr, !cam.isCameraDenied {
                    cam.repeatLastText()
                } else if mode == .live, !cam.isCameraDenied {
                    cam.speakCurrentLiveSummary()
                }
            }
            .onLongPressGesture(minimumDuration: 0.6) {
                cam.requestSceneDescription()
            }
            .accessibilityHidden(true)
    }

    private func handleAppear() {
        if let command = shortcutRouter.consumePending() {
            applyShortcut(command, isColdStart: true)
        } else {
            cam.setMode(mode.processingMode)
        }
    }

    private func applyShortcut(_ command: ShortcutCommand, isColdStart: Bool) {
        switch command {
        case .startLive:
            if isColdStart {
                mode = .live
                cam.setMode(AppMode.live.processingMode)
            } else if mode != .live {
                selectMode(.live)
            } else {
                cam.setMode(AppMode.live.processingMode)
            }
        case .startOCR:
            if isColdStart {
                mode = .ocr
                cam.setMode(AppMode.ocr.processingMode)
            } else if mode != .ocr {
                selectMode(.ocr)
            } else {
                cam.setMode(AppMode.ocr.processingMode)
            }
        case .toggleMode:
            if isColdStart {
                mode = .live
                cam.setMode(AppMode.live.processingMode)
            } else {
                toggleMode()
            }
        case .repeatLastText:
            if mode != .ocr {
                mode = .ocr
                cam.setMode(AppMode.ocr.processingMode)
            }
            if !cam.isCameraDenied {
                cam.repeatLastText()
            }
        case .describeScene:
            if isColdStart {
                cam.setMode(mode.processingMode)
                let delay = SceneQAClient.currentMode() == .needsSetup ? 0.25 : 0.9
                DispatchQueue.main.asyncAfter(deadline: .now() + delay) {
                    cam.requestSceneDescription()
                }
            } else {
                cam.requestSceneDescription()
            }
        case .voiceAskScene:
            if isColdStart {
                cam.setMode(mode.processingMode)
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.6) {
                    cam.beginVoiceQuestion(isHoldingButton: false)
                }
            } else {
                cam.beginVoiceQuestion(isHoldingButton: false)
            }
        case .askSceneQuestion(let question):
            if isColdStart {
                cam.setMode(mode.processingMode)
                let delay = SceneQAClient.currentMode() == .needsSetup ? 0.35 : 0.9
                DispatchQueue.main.asyncAfter(deadline: .now() + delay) {
                    cam.requestSceneDescription(question: question)
                }
            } else {
                cam.requestSceneDescription(question: question)
            }
        case .captureFieldReport:
            if isColdStart {
                cam.setMode(mode.processingMode)
                DispatchQueue.main.asyncAfter(deadline: .now() + 1.0) {
                    cam.captureFieldReport()
                }
            } else {
                cam.captureFieldReport()
            }
        }
    }

    private func toggleMode() {
        selectMode(mode == .live ? .ocr : .live)
    }

    private func selectMode(_ next: AppMode) {
        guard next != mode else { return }
        withAnimation(reduceMotion ? nil : .snappy(duration: 0.22)) {
            mode = next
        }
        cam.switchMode(to: next.processingMode)
    }

    // MARK: - Camera Feed
    @ViewBuilder
    private func cameraFeedView(width: CGFloat, height: CGFloat) -> some View {
        #if DEBUG
        if let debugImage = cam.debugPreviewImage {
            Image(decorative: debugImage, scale: 1.0)
                .resizable()
                .scaledToFill()
                .frame(width: width, height: height)
                .clipped()
                .allowsHitTesting(false)
                .accessibilityHidden(true)
        } else {
            CameraPreview(session: cam.session)
                .frame(width: width, height: height)
                .clipped()
                .allowsHitTesting(false)
                .accessibilityHidden(true)
        }
        #else
        CameraPreview(session: cam.session)
            .frame(width: width, height: height)
            .clipped()
            .allowsHitTesting(false)
            .accessibilityHidden(true)
        #endif
    }

    // MARK: - Clean Editorial Camera Viewfinder
    @ViewBuilder
    private func cameraViewport(width: CGFloat, height: CGFloat, safeTop: CGFloat) -> some View {
        let tone = situationTone
        let live = cam.liveState
        let field = cam.fieldFeedbackState

        ZStack {
            Color.black
            cameraFeedView(width: width, height: height)
            TopScrim()

            if mode == .live {
                BrailleOverlay(
                    mask: live.brailleMask,
                    imageSize: live.imageSize,
                    tint: Color.white.opacity(0.20)
                )

                if tone != .calm {
                    MonoFocusReticleOverlay(
                        boxes: live.boxes,
                        imageSize: live.imageSize,
                        color: tone.accent.opacity(tone.reticleOpacity),
                        lineWidth: tone == .stop ? 1.85 : 1.5,
                        topInset: safeTop + 10
                    )
                }
            }

            ViewfinderFrameMarks(topInset: safeTop + 54)

            // Background gesture layer sits strictly behind top controls.
            backgroundGestureSurface

            VStack(spacing: 8) {
                HStack(spacing: 10) {
                    if field.isQuickButtonVisible {
                        Button {
                            cam.captureFieldReport()
                        } label: {
                            Image(systemName: "flag")
                                .font(.system(size: 13, weight: .medium))
                                .foregroundStyle(Color.white.opacity(0.86))
                                .frame(width: 36, height: 36)
                                .background(MonoTheme.obsidian.opacity(0.56), in: Circle())
                                .overlay(
                                    Circle()
                                        .strokeBorder(MonoTheme.hairline, lineWidth: 1)
                                )
                                .frame(width: 46, height: 46)
                                .contentShape(Rectangle())
                        }
                        .buttonStyle(MonoPressButtonStyle())
                        .accessibilityLabel("현장 오탐·미탐 캡처")
                        .accessibilityHint("직전 3초간의 보행 화면과 판단 기록을 저장합니다.")
                    }

                    Spacer()

                    Button {
                        cam.isSceneQASettingsPresented = true
                    } label: {
                        Image(systemName: "slider.horizontal.3")
                            .font(.system(size: 14, weight: .medium))
                            .foregroundStyle(Color.white.opacity(0.86))
                            .frame(width: 36, height: 36)
                            .background(MonoTheme.obsidian.opacity(0.56), in: Circle())
                            .overlay(
                                Circle()
                                    .strokeBorder(MonoTheme.hairline, lineWidth: 1)
                            )
                            .frame(width: 46, height: 46)
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(MonoPressButtonStyle())
                    .accessibilityLabel("길눈 설정 (\(cam.sceneQAState.connectionBadge))")
                }
                .padding(.top, safeTop + 2)
                .padding(.horizontal, 14)

                if field.recentToastReportID != nil {
                    fieldCaptureToastBar(selectedTag: field.recentToastTag ?? .general)
                        .padding(.horizontal, 18)
                        .transition(.opacity)
                }

                Spacer(minLength: 0)
            }
        }
        .frame(width: width, height: height)
        .clipped()
    }

    /// Quiet auto-dismissing monochrome tag bar shown for ~4.8s right after a 1-tap field capture.
    private func fieldCaptureToastBar(selectedTag: FieldReportTag) -> some View {
        HStack(spacing: 8) {
            Text("3초 장면 저장됨")
                .font(.system(size: 12, weight: .semibold))
                .foregroundStyle(MonoTheme.pureWhite)

            Spacer(minLength: 4)

            fieldTagPill(.falsePositive, selectedTag: selectedTag)
            fieldTagPill(.falseNegative, selectedTag: selectedTag)

            Button {
                cam.dismissFieldReportToast()
            } label: {
                Image(systemName: "xmark")
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(MonoTheme.secondaryInk)
                    .frame(width: 26, height: 26)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel("캡처 알림 닫기")
        }
        .padding(.leading, 13)
        .padding(.trailing, 8)
        .padding(.vertical, 6)
        .background(MonoTheme.obsidian.opacity(0.88), in: Capsule())
        .overlay(
            Capsule()
                .strokeBorder(MonoTheme.capsuleBorder, lineWidth: 1)
        )
    }

    private func fieldTagPill(_ tag: FieldReportTag, selectedTag: FieldReportTag) -> some View {
        let isSelected = (tag == selectedTag)
        return Button {
            cam.retagRecentFieldReport(tag)
        } label: {
            Text(tag.koreanBadge)
                .font(.system(size: 12, weight: .semibold))
                .foregroundStyle(isSelected ? MonoTheme.obsidian : MonoTheme.pureWhite)
                .padding(.horizontal, 10)
                .padding(.vertical, 4)
                .background(
                    isSelected ? MonoTheme.pureWhite : Color.white.opacity(0.10),
                    in: Capsule()
                )
        }
        .buttonStyle(MonoPressButtonStyle())
        .accessibilityLabel("\(tag.koreanTitle)으로 분류")
    }

    // MARK: - Live Mode: Matte Obsidian Editorial Panel + Situational Semantic Accent (38%)
    @ViewBuilder
    private func liveBottomPanel(width: CGFloat, height: CGFloat, safeBottom: CGFloat) -> some View {
        let tone = situationTone
        let copy = liveHeroCopy
        let badge = liveStatusBadge
        let meta = liveMetadataLine
        let qa = cam.sceneQAState
        let showingSceneQA = qa.isListening || qa.isLoading || qa.latestAnswer != nil

        VStack(alignment: .leading, spacing: 0) {
            Rectangle()
                .fill(tone.accent.opacity(tone.topLineOpacity))
                .frame(height: tone.topLineHeight)

            ZStack(alignment: .top) {
                LinearGradient(
                    colors: [tone.accent.opacity(tone.ambientWashOpacity), .clear],
                    startPoint: .top,
                    endPoint: .bottom
                )
                .frame(height: 82)
                .allowsHitTesting(false)

                backgroundGestureSurface

                VStack(alignment: .leading, spacing: 0) {
                    if showingSceneQA {
                        ScrollView(.vertical, showsIndicators: false) {
                            VStack(alignment: .leading, spacing: 12) {
                                metadataRow(tone: tone, badge: badge, text: meta)

                                Text(copy.headline)
                                    .font(.system(size: 24, weight: .bold))
                                    .tracking(-0.5)
                                    .foregroundStyle(MonoTheme.pureWhite)
                                    .lineLimit(2)
                                    .minimumScaleFactor(0.75)

                                sceneQAResultCard
                            }
                            .padding(.top, 18)
                            .padding(.bottom, 12)
                        }
                    } else {
                        Spacer(minLength: 10)

                        metadataRow(tone: tone, badge: badge, text: meta)
                            .allowsHitTesting(false)

                        Text(copy.headline)
                            .font(.system(size: 30, weight: .bold))
                            .tracking(-0.7)
                            .foregroundStyle(MonoTheme.pureWhite)
                            .lineLimit(2)
                            .minimumScaleFactor(0.70)
                            .fixedSize(horizontal: false, vertical: true)
                            .padding(.top, 10)
                            .allowsHitTesting(false)

                        if !copy.sub.isEmpty {
                            Text(copy.sub)
                                .font(.system(size: 16, weight: .medium))
                                .tracking(-0.2)
                                .foregroundStyle(MonoTheme.subheadlineInk)
                                .lineLimit(2)
                                .minimumScaleFactor(0.82)
                                .padding(.top, 6)
                                .allowsHitTesting(false)
                        }

                        if cam.isCameraDenied, !cam.isCameraRestricted {
                            settingsPermissionButton
                                .padding(.top, 14)
                        }

                        Spacer(minLength: 10)
                    }
                }
                .padding(.horizontal, 24)
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .leading)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .transaction { $0.animation = nil }
            .accessibilityElement(children: .contain)

            bottomNavigationBar(safeBottom: safeBottom)
        }
        .frame(width: width, height: height)
        .background(MonoTheme.obsidian, ignoresSafeAreaEdges: .bottom)
    }

    @ViewBuilder
    private func metadataRow(tone: SituationTone, badge: String?, text: String) -> some View {
        HStack(spacing: 8) {
            if let badge {
                Text(badge)
                    .font(.system(size: 12, weight: .bold))
                    .foregroundStyle(tone.badgeInk)
                    .padding(.horizontal, 8.5)
                    .padding(.vertical, 3)
                    .background(tone.accent, in: Capsule())
            } else {
                Circle()
                    .fill(tone.accent)
                    .frame(width: 6.5, height: 6.5)
            }

            Text(text)
                .font(.system(size: 14, weight: .medium).monospacedDigit())
                .foregroundStyle(MonoTheme.secondaryInk)
                .lineLimit(1)
        }
    }

    // MARK: - OCR Mode: Cohesive Pure Monochrome Reader (72%)
    @ViewBuilder
    private func ocrBottomPanel(width: CGFloat, height: CGFloat, safeBottom: CGFloat) -> some View {
        let ocr = cam.textState
        let qa = cam.sceneQAState
        let hasText = (ocr.detectedText?.isEmpty == false)
        let mainOCRText: String = {
            if cam.isCameraDenied { return cam.cameraAccessMessage }
            if let stop = cam.cameraStopMessage { return stop }
            return hasText ? (ocr.detectedText ?? "") : ocr.status.rawValue
        }()

        VStack(alignment: .leading, spacing: 0) {
            Rectangle()
                .fill(cam.isCameraDenied ? MonoTheme.stopCoralRed.opacity(0.85) : MonoTheme.hairline)
                .frame(height: cam.isCameraDenied ? 1.5 : 1)

            VStack(alignment: .leading, spacing: 14) {
                HStack(alignment: .center, spacing: 8) {
                    if cam.isCameraDenied {
                        Text("권한 필요")
                            .font(.system(size: 12, weight: .bold))
                            .foregroundStyle(MonoTheme.pureWhite)
                            .padding(.horizontal, 8.5)
                            .padding(.vertical, 3)
                            .background(MonoTheme.stopCoralRed, in: Capsule())
                    } else if hasText {
                        Circle()
                            .fill(MonoTheme.calmEmerald)
                            .frame(width: 6.5, height: 6.5)
                    }

                    Text(cam.isCameraDenied
                         ? "카메라 권한 안내"
                         : (hasText ? "인식된 문자" : "카메라를 글씨에 맞춰 주세요"))
                        .font(.system(size: 13, weight: .medium))
                        .foregroundStyle(MonoTheme.secondaryInk)

                    Spacer()

                    if !cam.isCameraDenied {
                        Button {
                            cam.repeatLastText()
                        } label: {
                            HStack(spacing: 5) {
                                Image(systemName: "speaker.wave.2")
                                    .font(.system(size: 12, weight: .semibold))
                                Text("다시 듣기")
                                    .font(.system(size: 13, weight: .medium))
                            }
                            .foregroundStyle(MonoTheme.pureWhite)
                            .padding(.horizontal, 12)
                            .frame(height: 34)
                            .overlay(
                                Capsule()
                                    .strokeBorder(MonoTheme.capsuleBorder, lineWidth: 1)
                            )
                            .contentShape(Capsule())
                        }
                        .buttonStyle(MonoPressButtonStyle())
                        .accessibilityLabel("읽은 문자 다시 듣기")
                        .accessibilityHint("마지막으로 읽은 문자를 음성으로 다시 들려줍니다.")
                    }
                }
                .padding(.top, 18)

                ScrollView(.vertical, showsIndicators: true) {
                    VStack(alignment: .leading, spacing: 16) {
                        Text(mainOCRText)
                            .font(.system(size: hasText ? 28 : 22, weight: hasText ? .bold : .semibold))
                            .tracking(-0.5)
                            .lineSpacing(5)
                            .foregroundStyle(hasText ? MonoTheme.pureWhite : MonoTheme.subheadlineInk)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .contentShape(Rectangle())
                            .onTapGesture(count: 2) {
                                toggleMode()
                            }
                            .onTapGesture(count: 1) {
                                if !cam.isCameraDenied {
                                    cam.repeatLastText()
                                }
                            }
                            .onLongPressGesture(minimumDuration: 0.6) {
                                cam.requestSceneDescription()
                            }

                        if qa.isListening || qa.isLoading || qa.latestAnswer != nil {
                            sceneQAResultCard
                        }

                        if cam.isCameraDenied, !cam.isCameraRestricted {
                            settingsPermissionButton
                        }
                    }
                    .padding(.vertical, 6)
                }
            }
            .padding(.horizontal, 24)
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .leading)
            .accessibilityElement(children: .contain)
            .accessibilityLabel(hasText ? "읽은 문자: \(mainOCRText)" : mainOCRText)
            .accessibilityHint(hasText ? "두 번 탭하면 다시 읽습니다." : "")

            bottomNavigationBar(safeBottom: safeBottom)
        }
        .frame(width: width, height: height)
        .background(MonoTheme.obsidian, ignoresSafeAreaEdges: .bottom)
    }

    // MARK: - Minimal Hairline Bottom Bar (`보행` · `문자` + `질문` PTT/Tap Capsule — Always Pure Monochrome)
    private func bottomNavigationBar(safeBottom: CGFloat) -> some View {
        let qa = cam.sceneQAState
        return VStack(spacing: 0) {
            Rectangle()
                .fill(MonoTheme.hairline)
                .frame(height: 1)

            HStack(alignment: .center, spacing: 0) {
                HStack(spacing: 6) {
                    modeTabButton(for: .live)
                    modeTabButton(for: .ocr)
                }

                Spacer(minLength: 12)

                VoiceAskCapsuleButton(
                    isListening: qa.isListening,
                    isLoading: qa.isLoading,
                    onShortTap: {
                        cam.requestSceneDescription()
                    },
                    onTapWhileListening: {
                        cam.finishVoiceQuestion()
                    },
                    onHoldBegan: {
                        cam.beginVoiceQuestion(isHoldingButton: true)
                    },
                    onHoldEnded: {
                        cam.endVoiceQuestionHold()
                    },
                    onStartHandsFree: {
                        cam.beginVoiceQuestion(isHoldingButton: false)
                    }
                )
            }
            .padding(.horizontal, 24)
            .padding(.top, 6)
            .padding(.bottom, max(10, safeBottom))
        }
        .background(MonoTheme.obsidian, ignoresSafeAreaEdges: .bottom)
    }

    private func modeTabButton(for item: AppMode) -> some View {
        let isSelected = mode == item
        return Button {
            selectMode(item)
        } label: {
            VStack(spacing: 5) {
                Text(item.rawValue)
                    .font(.system(size: 16, weight: isSelected ? .semibold : .medium))
                    .foregroundStyle(isSelected ? MonoTheme.pureWhite : MonoTheme.mutedInk)

                Rectangle()
                    .fill(isSelected ? MonoTheme.pureWhite : Color.clear)
                    .frame(width: 18, height: 1.5)
            }
            .padding(.horizontal, 10)
            .frame(minWidth: 54, minHeight: 48)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(item.accessibilityLabel)
        .accessibilityHint("두 손가락으로 두 번 탭해도 모드를 바꿀 수 있습니다.")
        .accessibilityAddTraits(isSelected ? .isSelected : [])
    }

    private var settingsPermissionButton: some View {
        Button {
            if let url = URL(string: UIApplication.openSettingsURLString) {
                openURL(url)
            }
        } label: {
            HStack {
                Text("설정에서 카메라 켜기")
                    .font(.system(size: 15, weight: .semibold))
                Spacer()
                Image(systemName: "arrow.up.right")
                    .font(.system(size: 13, weight: .semibold))
            }
            .foregroundStyle(MonoTheme.obsidian)
            .padding(.horizontal, 16)
            .frame(maxWidth: .infinity, minHeight: 46)
            .background(MonoTheme.pureWhite, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        }
        .buttonStyle(MonoPressButtonStyle())
        .accessibilityHint("설정 앱에서 길눈의 카메라 권한을 켤 수 있습니다.")
    }

    // MARK: - Monochrome AI Scene Description & Live Voice Transcript Drawer
    @ViewBuilder
    private var sceneQAResultCard: some View {
        let qa = cam.sceneQAState
        VStack(alignment: .leading, spacing: 8) {
            if qa.isListening {
                HStack(spacing: 8) {
                    Circle()
                        .fill(MonoTheme.pureWhite)
                        .frame(width: 7, height: 7)

                    Text("음성 질문 듣는 중 · 말씀 후 손을 떼세요")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(MonoTheme.pureWhite)

                    Spacer()

                    Button {
                        cam.finishVoiceQuestion()
                    } label: {
                        Text("전송")
                            .font(.system(size: 12, weight: .semibold))
                            .foregroundStyle(MonoTheme.obsidian)
                            .padding(.horizontal, 10)
                            .padding(.vertical, 4)
                            .background(MonoTheme.pureWhite, in: Capsule())
                    }
                    .buttonStyle(MonoPressButtonStyle())
                    .accessibilityLabel("음성 질문 지금 전송")

                    Button {
                        cam.cancelVoiceQuestion()
                    } label: {
                        Image(systemName: "xmark")
                            .font(.system(size: 13, weight: .medium))
                            .foregroundStyle(MonoTheme.secondaryInk)
                            .frame(width: 32, height: 32)
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(MonoPressButtonStyle())
                    .accessibilityLabel("음성 질문 취소")
                }

                Text(qa.liveTranscript.isEmpty ? "무엇이 궁금하신지 말씀해 주세요…" : "“\(qa.liveTranscript)”")
                    .font(.system(size: 17, weight: .semibold))
                    .lineSpacing(3)
                    .foregroundStyle(qa.liveTranscript.isEmpty ? MonoTheme.subheadlineInk : MonoTheme.pureWhite)
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(.top, 2)
            } else {
                HStack(spacing: 8) {
                    Text(qa.isLoading ? "장면 분석 중" : "장면 답변 · \(qa.connectionBadge)")
                        .font(.system(size: 12, weight: .medium))
                        .foregroundStyle(MonoTheme.secondaryInk)

                    Spacer()

                    if !qa.isLoading, qa.latestAnswer != nil {
                        Button {
                            cam.beginVoiceQuestion(isHoldingButton: false)
                        } label: {
                            Image(systemName: "mic")
                                .font(.system(size: 13, weight: .medium))
                                .foregroundStyle(MonoTheme.pureWhite)
                                .frame(width: 34, height: 34)
                                .contentShape(Rectangle())
                        }
                        .buttonStyle(MonoPressButtonStyle())
                        .accessibilityLabel("음성으로 추가 질문하기")

                        Button {
                            cam.repeatSceneDescription()
                        } label: {
                            Image(systemName: "speaker.wave.2")
                                .font(.system(size: 13, weight: .medium))
                                .foregroundStyle(MonoTheme.pureWhite)
                                .frame(width: 34, height: 34)
                                .contentShape(Rectangle())
                        }
                        .buttonStyle(MonoPressButtonStyle())
                        .accessibilityLabel("AI 장면 설명 다시 듣기")

                        Button {
                            cam.dismissSceneDescription()
                        } label: {
                            Image(systemName: "xmark")
                                .font(.system(size: 13, weight: .medium))
                                .foregroundStyle(MonoTheme.secondaryInk)
                                .frame(width: 34, height: 34)
                                .contentShape(Rectangle())
                        }
                        .buttonStyle(MonoPressButtonStyle())
                        .accessibilityLabel("AI 장면 설명 닫기")
                    }
                }

                if let asked = qa.lastAskedQuestion, !asked.isEmpty {
                    Text("질문 · “\(asked)”")
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(MonoTheme.subheadlineInk)
                        .lineLimit(2)
                }

                Text(qa.isLoading ? "앞 장면을 읽고 있습니다…" : (qa.latestAnswer ?? ""))
                    .font(.system(size: 15, weight: .medium))
                    .lineSpacing(3)
                    .foregroundStyle(MonoTheme.pureWhite)
                    .fixedSize(horizontal: false, vertical: true)

                if !qa.isLoading, qa.isSetupRecommended {
                    Button {
                        cam.isSceneQASettingsPresented = true
                    } label: {
                        HStack(spacing: 6) {
                            Text("개인 Gemini 키 연결")
                                .font(.system(size: 13, weight: .medium))
                            Spacer()
                            Image(systemName: "chevron.right")
                                .font(.system(size: 11, weight: .semibold))
                        }
                        .foregroundStyle(MonoTheme.subheadlineInk)
                        .padding(.top, 4)
                        .frame(minHeight: 34)
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(MonoPressButtonStyle())
                }
            }
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .fill(MonoTheme.elevatedBlack)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .strokeBorder(qa.isListening ? MonoTheme.pureWhite.opacity(0.42) : MonoTheme.hairline, lineWidth: 1)
        )
    }

    // MARK: - Pure Presentation Mapping of `GuidanceDecision`
    private var liveStatusBadge: String? {
        if cam.isCameraDenied {
            return "권한 필요"
        }
        if cam.cameraStopMessage != nil {
            return "일시 정지"
        }
        return GuidanceDecisionCopy.badge(for: cam.liveState.decision)
    }

    private var liveMetadataLine: String {
        if cam.isCameraDenied {
            return cam.isCameraRestricted ? "기기 카메라 제한됨" : "카메라 접근 꺼짐"
        }
        if cam.cameraStopMessage != nil {
            return "카메라 세션 대기 중"
        }
        let base = GuidanceDecisionCopy.metadata(for: cam.liveState.decision)
        if cam.performanceLevel == .critical, cam.liveState.decision.tone == .calm {
            return "\(base) · 발열 절전"
        }
        return base
    }

    private var liveHeroCopy: (headline: String, sub: String) {
        if cam.isCameraDenied {
            return (
                cam.isCameraRestricted ? "카메라 사용이 제한되어 있습니다" : "카메라 권한을 켜 주세요",
                cam.cameraAccessMessage
            )
        }
        if let stop = cam.cameraStopMessage {
            return ("카메라가 잠시 멈췄습니다", stop)
        }

        let decision = cam.liveState.decision
        let headline = GuidanceDecisionCopy.headline(for: decision)
        let guide = cam.liveState.guideText.trimmingCharacters(in: .whitespacesAndNewlines)
        let hasLiveExplanation = !guide.isEmpty && !guide.hasPrefix("실시간 보행 안내")

        if decision.tone == .calm {
            return (headline, hasLiveExplanation ? guide : "")
        }

        if hasLiveExplanation {
            return (headline, guide)
        }
        return (headline, GuidanceDecisionCopy.steadyDetail(for: decision))
    }
}

// MARK: - Dual Tap (Instant Summary) + Hold-to-Talk (Spoken Question) Monochrome Capsule
private struct VoiceAskCapsuleButton: View {
    let isListening: Bool
    let isLoading: Bool
    let onShortTap: () -> Void
    let onTapWhileListening: () -> Void
    let onHoldBegan: () -> Void
    let onHoldEnded: () -> Void
    let onStartHandsFree: () -> Void

    @State private var isTouching = false
    @State private var didTriggerHold = false
    @State private var holdTimerTask: Task<Void, Never>?

    private static let holdThresholdNanoseconds: UInt64 = 320_000_000 // 0.32s

    var body: some View {
        HStack(spacing: 6) {
            if isLoading {
                ProgressView()
                    .controlSize(.small)
                    .tint(MonoTheme.pureWhite)
            } else if isListening {
                Image(systemName: "mic.fill")
                    .font(.system(size: 12, weight: .bold))
            } else {
                Image(systemName: "waveform")
                    .font(.system(size: 13, weight: .semibold))
            }

            Text(buttonTitle)
                .font(.system(size: 14, weight: isListening ? .bold : .medium))
        }
        .foregroundStyle(isListening ? MonoTheme.obsidian : MonoTheme.pureWhite)
        .padding(.horizontal, 14)
        .frame(height: 36)
        .background(
            Capsule()
                .fill(isListening ? MonoTheme.pureWhite : Color.clear)
        )
        .overlay(
            Capsule()
                .strokeBorder(isListening ? MonoTheme.pureWhite : MonoTheme.capsuleBorder, lineWidth: 1)
        )
        .frame(minHeight: 48)
        .contentShape(Rectangle())
        .scaleEffect(isTouching ? 0.95 : 1.0)
        .opacity(isTouching && !isListening ? 0.76 : 1.0)
        .animation(.easeOut(duration: 0.10), value: isTouching)
        .gesture(
            DragGesture(minimumDistance: 0)
                .onChanged { _ in
                    guard !isTouching else { return }
                    isTouching = true
                    didTriggerHold = false
                    guard !isListening, !isLoading else { return }
                    holdTimerTask?.cancel()
                    holdTimerTask = Task { @MainActor in
                        try? await Task.sleep(nanoseconds: Self.holdThresholdNanoseconds)
                        guard !Task.isCancelled, isTouching else { return }
                        didTriggerHold = true
                        onHoldBegan()
                    }
                }
                .onEnded { _ in
                    holdTimerTask?.cancel()
                    holdTimerTask = nil
                    let triggeredHold = didTriggerHold
                    isTouching = false
                    didTriggerHold = false

                    if triggeredHold {
                        onHoldEnded()
                    } else if isListening {
                        onTapWhileListening()
                    } else {
                        onShortTap()
                    }
                }
        )
        .onDisappear {
            holdTimerTask?.cancel()
            holdTimerTask = nil
            isTouching = false
        }
        .accessibilityElement(children: .ignore)
        .accessibilityAddTraits(.isButton)
        .accessibilityLabel(isListening ? "음성 질문 듣는 중, 탭하여 전송" : "질문 및 앞 장면 설명")
        .accessibilityHint("짧게 두 번 탭하면 앞 장면을 바로 요약하고, 로터 동작의 음성으로 질문하기를 선택하거나 길게 누르면 말로 질문할 수 있습니다.")
        .accessibilityAction {
            if isListening {
                onTapWhileListening()
            } else {
                onShortTap()
            }
        }
        .accessibilityAction(named: "음성으로 질문하기") {
            onStartHandsFree()
        }
    }

    private var buttonTitle: String {
        if isLoading { return "분석 중" }
        if isListening { return "듣는 중" }
        return "질문"
    }
}

// MARK: - Subtle Status-Bar Top Scrim
private struct TopScrim: View {
    var body: some View {
        VStack(spacing: 0) {
            LinearGradient(colors: [.black.opacity(0.45), .clear], startPoint: .top, endPoint: .bottom)
                .frame(height: 92)
            Spacer(minLength: 0)
        }
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }
}

// MARK: - Architectural 1pt Viewfinder Corner Marks
private struct ViewfinderFrameMarks: View {
    let topInset: CGFloat

    var body: some View {
        GeometryReader { geo in
            Canvas { ctx, size in
                let arm: CGFloat = 12
                let xMin: CGFloat = 18
                let xMax: CGFloat = max(xMin + arm * 2, size.width - 18)
                let yMin: CGFloat = min(topInset, max(12, size.height - 28))
                let yMax: CGFloat = max(yMin + arm, size.height - 16)

                var p = Path()
                p.move(to: CGPoint(x: xMin, y: yMin + arm))
                p.addLine(to: CGPoint(x: xMin, y: yMin))
                p.addLine(to: CGPoint(x: xMin + arm, y: yMin))

                p.move(to: CGPoint(x: xMax - arm, y: yMin))
                p.addLine(to: CGPoint(x: xMax, y: yMin))
                p.addLine(to: CGPoint(x: xMax, y: yMin + arm))

                p.move(to: CGPoint(x: xMin, y: yMax - arm))
                p.addLine(to: CGPoint(x: xMin, y: yMax))
                p.addLine(to: CGPoint(x: xMin + arm, y: yMax))

                p.move(to: CGPoint(x: xMax - arm, y: yMax))
                p.addLine(to: CGPoint(x: xMax, y: yMax))
                p.addLine(to: CGPoint(x: xMax, y: yMax - arm))

                ctx.stroke(p, with: .color(.white.opacity(0.26)), style: StrokeStyle(lineWidth: 1))
            }
        }
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }
}

// MARK: - Subtle Monochrome Braille Path Highlight
private struct BrailleOverlay: View {
    let mask: BrailleMask
    let imageSize: CGSize
    var tint: Color

    var body: some View {
        Canvas { context, size in
            var path = Path()
            let cellWidth = 1 / CGFloat(BrailleMask.columns)
            let cellHeight = 1 / CGFloat(BrailleMask.rows)
            for row in 0..<BrailleMask.rows {
                var column = 0
                while column < BrailleMask.columns {
                    guard mask[column, row] else { column += 1; continue }
                    let start = column
                    while column < BrailleMask.columns, mask[column, row] { column += 1 }
                    let cells = CGRect(
                        x: CGFloat(start) * cellWidth,
                        y: CGFloat(row) * cellHeight,
                        width: CGFloat(column - start) * cellWidth,
                        height: cellHeight
                    )
                    path.addRect(aspectFillRect(cells, image: imageSize, view: size))
                }
            }
            context.fill(path, with: .color(tint))
        }
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }
}

private func aspectFillRect(_ n: CGRect, image imageSize: CGSize, view: CGSize) -> CGRect {
    guard imageSize.width > 0, imageSize.height > 0 else { return .zero }
    let scale = max(view.width / imageSize.width, view.height / imageSize.height)
    let dispW = imageSize.width * scale
    let dispH = imageSize.height * scale
    let offX = (view.width - dispW) / 2
    let offY = (view.height - dispH) / 2
    return CGRect(
        x: offX + n.minX * dispW,
        y: offY + n.minY * dispH,
        width: n.width * dispW,
        height: n.height * dispH
    )
}

// MARK: - Minimal Situational-Tinted Focus Reticle (No Text Stickers)
private struct MonoFocusReticleOverlay: View {
    let boxes: [LiveGuidanceBox]
    let imageSize: CGSize
    let color: Color
    let lineWidth: CGFloat
    let topInset: CGFloat

    var body: some View {
        GeometryReader { geo in
            let safeBounds = CGRect(
                x: 8,
                y: min(topInset, max(0, geo.size.height - 20)),
                width: max(0, geo.size.width - 16),
                height: max(0, geo.size.height - topInset - 8)
            )
            Canvas { ctx, _ in
                guard let box = boxes.first else { return }
                let r = aspectFillRect(box.rect, image: imageSize, view: geo.size).intersection(safeBounds)
                guard !r.isNull, r.width > 18, r.height > 18 else { return }

                let arm = min(16.0, min(r.width, r.height) * 0.28)
                var p = Path()
                p.move(to: CGPoint(x: r.minX, y: r.minY + arm))
                p.addLine(to: CGPoint(x: r.minX, y: r.minY))
                p.addLine(to: CGPoint(x: r.minX + arm, y: r.minY))

                p.move(to: CGPoint(x: r.maxX - arm, y: yMinClamp(r)))
                p.addLine(to: CGPoint(x: r.maxX, y: r.minY))
                p.addLine(to: CGPoint(x: r.maxX, y: r.minY + arm))

                p.move(to: CGPoint(x: r.minX, y: r.maxY - arm))
                p.addLine(to: CGPoint(x: r.minX, y: r.maxY))
                p.addLine(to: CGPoint(x: r.minX + arm, y: r.maxY))

                p.move(to: CGPoint(x: r.maxX - arm, y: r.maxY))
                p.addLine(to: CGPoint(x: r.maxX, y: r.maxY))
                p.addLine(to: CGPoint(x: r.maxX, y: r.maxY - arm))

                ctx.stroke(
                    p,
                    with: .color(color),
                    style: StrokeStyle(lineWidth: lineWidth, lineCap: .square)
                )
            }
        }
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }

    private func yMinClamp(_ r: CGRect) -> CGFloat {
        r.minY
    }
}

// MARK: - Preview
#Preview("길눈 Pure 모노크롬 + 시맨틱 포인트") {
    ContentView()
}
