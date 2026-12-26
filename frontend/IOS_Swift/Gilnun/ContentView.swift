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
        return SituationTone(decisionTone: cam.liveDecision.tone)
    }

    var body: some View {
        // Outer GeometryReader captures hardware safe-area insets before `.ignoresSafeArea()`.
        GeometryReader { safeGeo in
            let safeTop = max(safeGeo.safeAreaInsets.top, 48)
            let safeBottom = max(safeGeo.safeAreaInsets.bottom, 14)

            GeometryReader { geo in
                let viewportRatio: CGFloat = (mode == .ocr) ? 0.28 : 0.62
                let viewportHeight = round(geo.size.height * viewportRatio)
                let panelHeight = max(0, geo.size.height - viewportHeight)

                VStack(spacing: 0) {
                    // Single persistent CameraPreview across Live (62%) and OCR (28%) modes
                    // so AVCaptureSession's video preview connection never drops on mode switches.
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
        .accessibilityAction(named: "AI 장면 설명 듣기") { cam.requestSceneDescription() }
        .accessibilityAction(named: "AI 장면 설명 설정") { cam.isSceneQASettingsPresented = true }
        .sheet(isPresented: $cam.isSceneQASettingsPresented) {
            SceneQASettingsSheet {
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

        ZStack {
            Color.black
            cameraFeedView(width: width, height: height)
            TopScrim()

            if mode == .live {
                // Subtle monochrome luminous highlight on worn braille guide blocks.
                BrailleOverlay(
                    mask: cam.brailleMask,
                    imageSize: cam.liveImageSize,
                    tint: Color.white.opacity(0.20)
                )

                // Restrained hairline focus mark tinted in the single situational accent color.
                if tone != .calm {
                    MonoFocusReticleOverlay(
                        boxes: cam.liveBoxes,
                        imageSize: cam.liveImageSize,
                        color: tone.accent.opacity(tone.reticleOpacity),
                        lineWidth: tone == .stop ? 1.85 : 1.5,
                        topInset: safeTop + 10
                    )
                }
            }

            // Minimal Leica-style 1pt viewfinder corner hairlines
            ViewfinderFrameMarks(topInset: safeTop + 14)

            // Background gesture layer sits strictly behind the top-right settings control.
            backgroundGestureSurface

            // Single understated monochrome settings icon at top-right
            VStack {
                HStack {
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
                    .accessibilityLabel("AI 장면 설명 설정 (\(cam.sceneQAConnectionBadge))")
                }
                .padding(.top, safeTop + 2)
                .padding(.trailing, 14)

                Spacer(minLength: 0)
            }
        }
        .frame(width: width, height: height)
        .clipped()
    }

    // MARK: - Live Mode: Matte Obsidian Editorial Panel + Situational Semantic Accent (38%)
    @ViewBuilder
    private func liveBottomPanel(width: CGFloat, height: CGFloat, safeBottom: CGFloat) -> some View {
        let tone = situationTone
        let copy = liveHeroCopy
        let badge = liveStatusBadge
        let meta = liveMetadataLine
        let showingSceneQA = cam.isSceneQALoading || cam.latestSceneQAAnswer != nil

        VStack(alignment: .leading, spacing: 0) {
            // Situational top accent hairline (1pt quiet emerald in calm, 1.5pt amber/coral when active)
            Rectangle()
                .fill(tone.accent.opacity(tone.topLineOpacity))
                .frame(height: tone.topLineHeight)

            ZStack(alignment: .top) {
                // Subtle ambient top wash fading cleanly into deep matte obsidian (#09090B)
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
        let hasText = (cam.latestDetectedText?.isEmpty == false)
        let mainOCRText: String = {
            if cam.isCameraDenied { return cam.cameraAccessMessage }
            if let stop = cam.cameraStopMessage { return stop }
            return hasText ? (cam.latestDetectedText ?? "") : cam.liveOCRStatus.rawValue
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

                        if cam.isSceneQALoading || cam.latestSceneQAAnswer != nil {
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

    // MARK: - Minimal Hairline Bottom Bar (`보행` · `문자` + `질문` Capsule — Always Pure Monochrome)
    private func bottomNavigationBar(safeBottom: CGFloat) -> some View {
        VStack(spacing: 0) {
            Rectangle()
                .fill(MonoTheme.hairline)
                .frame(height: 1)

            HStack(alignment: .center, spacing: 0) {
                HStack(spacing: 6) {
                    modeTabButton(for: .live)
                    modeTabButton(for: .ocr)
                }

                Spacer(minLength: 12)

                Button {
                    cam.requestSceneDescription()
                } label: {
                    HStack(spacing: 6) {
                        if cam.isSceneQALoading {
                            ProgressView()
                                .controlSize(.small)
                                .tint(MonoTheme.pureWhite)
                        } else {
                            Image(systemName: "waveform")
                                .font(.system(size: 13, weight: .semibold))
                        }
                        Text(cam.isSceneQALoading ? "분석 중" : "질문")
                            .font(.system(size: 14, weight: .medium))
                    }
                    .foregroundStyle(MonoTheme.pureWhite)
                    .padding(.horizontal, 14)
                    .frame(height: 36)
                    .overlay(
                        Capsule()
                            .strokeBorder(MonoTheme.capsuleBorder, lineWidth: 1)
                    )
                    .frame(minHeight: 48)
                    .contentShape(Rectangle())
                }
                .buttonStyle(MonoPressButtonStyle())
                .accessibilityLabel("AI 장면 설명 듣기")
                .accessibilityHint("현재 앞 장면과 표지판 글자를 분석해 음성으로 설명합니다. 화면 어디든 길게 눌러도 실행됩니다.")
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

    // MARK: - Monochrome AI Scene Description Drawer
    @ViewBuilder
    private var sceneQAResultCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                Text(cam.isSceneQALoading ? "장면 분석 중" : "장면 설명 · \(cam.sceneQAConnectionBadge)")
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(MonoTheme.secondaryInk)

                Spacer()

                if !cam.isSceneQALoading, cam.latestSceneQAAnswer != nil {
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

            Text(cam.isSceneQALoading ? "앞 장면을 읽고 있습니다…" : (cam.latestSceneQAAnswer ?? ""))
                .font(.system(size: 15, weight: .medium))
                .lineSpacing(3)
                .foregroundStyle(MonoTheme.pureWhite)
                .fixedSize(horizontal: false, vertical: true)

            if !cam.isSceneQALoading, cam.isSceneQASetupRecommended {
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
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .fill(MonoTheme.elevatedBlack)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .strokeBorder(MonoTheme.hairline, lineWidth: 1)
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
        return GuidanceDecisionCopy.badge(for: cam.liveDecision)
    }

    private var liveMetadataLine: String {
        if cam.isCameraDenied {
            return cam.isCameraRestricted ? "기기 카메라 제한됨" : "카메라 접근 꺼짐"
        }
        if cam.cameraStopMessage != nil {
            return "카메라 세션 대기 중"
        }
        let base = GuidanceDecisionCopy.metadata(for: cam.liveDecision)
        if cam.performanceLevel == .critical, cam.liveDecision.tone == .calm {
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

        let decision = cam.liveDecision
        let headline = GuidanceDecisionCopy.headline(for: decision)
        let guide = cam.latestGuide.trimmingCharacters(in: .whitespacesAndNewlines)
        let hasLiveExplanation = !guide.isEmpty && !guide.hasPrefix("실시간 보행 안내")

        if decision.tone == .calm {
            // Keep clear-path state tranquil; only show supplementary braille guide if one was just spoken.
            return (headline, hasLiveExplanation ? guide : "")
        }

        if hasLiveExplanation {
            return (headline, guide)
        }
        return (headline, GuidanceDecisionCopy.steadyDetail(for: decision))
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
