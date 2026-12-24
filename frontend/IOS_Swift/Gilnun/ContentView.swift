//
//  ContentView.swift
//  Gilnun — high-contrast color-block assistive UI for low-vision & blind pedestrians
//

import SwiftUI
import UIKit

// MARK: - Enums
private enum AppMode: String, CaseIterable {
    case live = "실시간 보행"
    case ocr  = "문자 읽기"

    var accessibilityLabel: String {
        self == .live ? "실시간 보행 안내" : "문자 읽기"
    }

    var processingMode: CameraManager.ProcessingMode {
        self == .live ? .liveAnalyzing : .textDescription
    }
}

/// How urgent the current guidance is. Shown with a full-bleed surface color, a shape icon,
/// and a bold Korean stamp so it never depends on color alone.
private enum Severity {
    case calm, warning, danger

    init(riskScore: Int) {
        if riskScore >= 85 {
            self = .danger
        } else if riskScore >= 55 {
            self = .warning
        } else {
            self = .calm
        }
    }

    static let vermilion = Color(red: 1.00, green: 0.27, blue: 0.10) // #FF451A
    static let acidLime  = Color(red: 0.85, green: 1.00, blue: 0.22) // #D9FF38
    static let warmStone = Color(red: 0.94, green: 0.92, blue: 0.88) // #F0EBE0
    static let pureBlack = Color(red: 0.03, green: 0.03, blue: 0.03) // #080808

    var surface: Color {
        switch self {
        case .danger:  return Self.vermilion
        case .warning: return Self.acidLime
        case .calm:    return Self.warmStone
        }
    }

    var ink: Color {
        self == .danger ? .white : Self.pureBlack
    }

    var reticleColor: Color {
        switch self {
        case .danger:  return Self.vermilion
        case .warning: return Self.acidLime
        case .calm:    return .white
        }
    }

    var stamp: String {
        switch self {
        case .danger:  return "● 긴급 위험 경고"
        case .warning: return "▲ 전방 주의 안내"
        case .calm:    return "■ 직진 보행 안전"
        }
    }
}

// MARK: - Tactile Button Style (instant visual press feedback for low-vision users)
private struct TactilePillButtonStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .scaleEffect(configuration.isPressed ? 0.96 : 1.0)
            .opacity(configuration.isPressed ? 0.78 : 1.0)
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

    private var severity: Severity {
        Severity(riskScore: cam.latestLiveRiskScore)
    }

    private var primaryBox: LiveGuidanceBox? {
        mode == .live ? cam.liveBoxes.first : nil
    }

    private var statusText: String {
        if cam.isCameraDenied {
            return cam.isCameraRestricted ? "카메라 제한됨" : "카메라 권한 필요"
        }
        if cam.cameraStopMessage != nil {
            return "카메라 멈춤"
        }
        switch mode {
        case .live: return cam.isLiveAnalysisRunning ? "주변을 살피는 중" : "카메라 준비 중"
        case .ocr:  return cam.liveOCRStatus.rawValue
        }
    }

    var body: some View {
        // Outer GeometryReader captures real hardware safe-area insets (Dynamic Island & Home
        // Indicator) before the inner viewport expands edge-to-edge with `.ignoresSafeArea()`.
        GeometryReader { safeGeo in
            let safeTop = max(safeGeo.safeAreaInsets.top, 48)
            let safeBottom = max(safeGeo.safeAreaInsets.bottom, 14)

            GeometryReader { geo in
                let viewportHeight = round(geo.size.height * (mode == .ocr ? 0.25 : 0.46))
                let panelHeight = max(0, geo.size.height - viewportHeight)

                VStack(spacing: 0) {
                    // Keep a single persistent CameraPreview instance across Live (46%) and OCR (25%)
                    // modes so AVCaptureSession's single video preview connection is never contested
                    // or dropped during animated mode transitions.
                    cameraViewport(width: geo.size.width, height: viewportHeight, safeTop: safeTop)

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

    /// Background gesture surface placed BEHIND interactive buttons so single taps on `Button`s
    /// (such as `✨ AI 장면 설명` or `🔑`) fire immediately with zero parent-gesture interception.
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
                // On cold start from Action Button toggle, start in default live guidance mode.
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

    // MARK: - Camera Viewport (1:1 aspect-fill coordinate space with overlays)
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

    // MARK: - Persistent Top Camera Viewport (Live 46% / OCR 25%)
    @ViewBuilder
    private func cameraViewport(width: CGFloat, height: CGFloat, safeTop: CGFloat) -> some View {
        ZStack {
            Color.black
            cameraFeedView(width: width, height: height)
            TopScrim()

            if mode == .live {
                BrailleOverlay(
                    mask: cam.brailleMask,
                    imageSize: cam.liveImageSize,
                    tint: Severity.acidLime.opacity(0.55)
                )

                BrutalistReticleOverlay(
                    boxes: cam.liveBoxes,
                    imageSize: cam.liveImageSize
                )
            } else {
                VStack(spacing: 0) {
                    HStack {
                        Text("OCR VIEWFINDER")
                            .font(.system(.caption, design: .monospaced).weight(.black))
                            .padding(.horizontal, 10)
                            .padding(.vertical, 5)
                            .background(Severity.pureBlack, ignoresSafeAreaEdges: [])
                            .foregroundStyle(Severity.acidLime)
                        Spacer()
                        Text(statusText)
                            .font(.caption.weight(.bold))
                            .padding(.horizontal, 10)
                            .padding(.vertical, 5)
                            .background(Severity.pureBlack.opacity(0.84), ignoresSafeAreaEdges: [])
                            .foregroundStyle(Color.white)
                    }
                    .padding(.top, safeTop + 6)
                    .padding(.horizontal, 16)
                    Spacer(minLength: 0)
                }
                .allowsHitTesting(false)
                .accessibilityHidden(true)
            }

            // Background tap / double-tap / long-press surface sits BELOW the AI buttons so
            // button taps never compete with background gestures.
            backgroundGestureSurface

            // Thumb-reachable 46pt AI Scene QA & Key Settings controls at the bottom-right of
            // the camera viewport — completely clear of the Dynamic Island & Control Center zone.
            VStack {
                Spacer(minLength: 0)
                HStack(spacing: 10) {
                    Spacer()
                    Button {
                        cam.requestSceneDescription()
                    } label: {
                        HStack(spacing: 6) {
                            Image(systemName: cam.isSceneQALoading ? "hourglass" : "sparkles")
                                .font(.subheadline.weight(.black))
                            Text(cam.isSceneQALoading ? "AI 분석 중…" : "AI 장면 설명")
                                .font(.subheadline.weight(.black))
                        }
                        .foregroundStyle(Severity.pureBlack)
                        .padding(.horizontal, 16)
                        .frame(minHeight: 46)
                        .background(Severity.acidLime, ignoresSafeAreaEdges: [])
                        .overlay(
                            Rectangle()
                                .strokeBorder(Severity.pureBlack, lineWidth: 2)
                        )
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(TactilePillButtonStyle())
                    .accessibilityLabel("AI 장면 설명 듣기")
                    .accessibilityHint("현재 앞 장면과 표지판 글자를 분석해 음성으로 설명해 줍니다. 화면 어디든 길게 눌러도 실행돼요.")

                    Button {
                        cam.isSceneQASettingsPresented = true
                    } label: {
                        Image(systemName: "key.fill")
                            .font(.subheadline.weight(.black))
                            .foregroundStyle(cam.isSceneQASetupRecommended ? Severity.acidLime : Color.white)
                            .frame(width: 46, height: 46)
                            .background(Severity.pureBlack.opacity(0.92), ignoresSafeAreaEdges: [])
                            .overlay(
                                Rectangle()
                                    .strokeBorder(Severity.acidLime.opacity(cam.isSceneQASetupRecommended ? 0.9 : 0.35), lineWidth: 2)
                            )
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(TactilePillButtonStyle())
                    .accessibilityLabel("AI 장면 설명 설정 (\(cam.sceneQAConnectionBadge))")
                }
                .padding(.horizontal, 14)
                .padding(.bottom, 12)
            }
        }
        .frame(width: width, height: height)
        .clipped()
        .overlay(alignment: .bottom) {
            Rectangle()
                .fill(Severity.pureBlack)
                .frame(height: 3)
        }
    }

    // MARK: - Live Mode: Bottom Full-Bleed Color Block (54%)
    @ViewBuilder
    private func liveBottomPanel(width: CGFloat, height: CGFloat, safeBottom: CGFloat) -> some View {
        let effectiveSurface: Color = cam.isCameraDenied
            ? Severity.vermilion
            : (cam.cameraStopMessage != nil ? Severity.acidLime : severity.surface)
        let effectiveInk: Color = cam.isCameraDenied
            ? .white
            : (cam.cameraStopMessage != nil ? Severity.pureBlack : severity.ink)
        let copy = liveHeroCopy

        VStack(alignment: .leading, spacing: 0) {
            // 1. Structural Meta Bar (2pt solid rule)
            HStack(alignment: .center, spacing: 12) {
                Text(liveStateStamp)
                    .font(.subheadline.weight(.black))
                    .tracking(0.4)
                Spacer(minLength: 8)
                Text(liveMetricBadge)
                    .font(.system(.subheadline, design: .monospaced).weight(.black))
                    .padding(.horizontal, 10)
                    .padding(.vertical, 4)
                    .background(effectiveInk.opacity(0.12), ignoresSafeAreaEdges: [])
            }
            .foregroundStyle(effectiveInk)
            .padding(.horizontal, 20)
            .padding(.vertical, 14)
            .overlay(alignment: .bottom) {
                Rectangle()
                    .fill(effectiveInk.opacity(0.26))
                    .frame(height: 2)
            }

            // 2. Massive Hero Typography Zone (+ Drop-Off / Pedestrian signal pill & Settings button)
            ZStack {
                backgroundGestureSurface

                VStack(alignment: .leading, spacing: 10) {
                    Spacer(minLength: 4)

                    if let dropOff = cam.activeDropOff, !cam.isCameraDenied, cam.cameraStopMessage == nil {
                        Text(dropOff.badgeText)
                            .font(.subheadline.weight(.black))
                            .tracking(0.4)
                            .foregroundStyle(effectiveSurface)
                            .padding(.horizontal, 12)
                            .padding(.vertical, 6)
                            .background(effectiveInk, ignoresSafeAreaEdges: [])
                            .allowsHitTesting(false)
                            .accessibilityLabel("전방 지면 경고: \(dropOff.heroHeadline)")
                    } else if let signal = cam.pedestrianSignal, !cam.isCameraDenied, cam.cameraStopMessage == nil {
                        Text(signal.state.badgeText)
                            .font(.subheadline.weight(.black))
                            .tracking(0.4)
                            .foregroundStyle(effectiveSurface)
                            .padding(.horizontal, 12)
                            .padding(.vertical, 6)
                            .background(effectiveInk, ignoresSafeAreaEdges: [])
                            .allowsHitTesting(false)
                            .accessibilityLabel("보행 신호 상태: \(signal.state.heroHeadline)")
                    } else if severity != .calm,
                              let bypassBadge = cam.activeBypassDirection.badgeText,
                              !cam.isCameraDenied,
                              cam.cameraStopMessage == nil {
                        Text(bypassBadge)
                            .font(.subheadline.weight(.black))
                            .tracking(0.4)
                            .foregroundStyle(effectiveSurface)
                            .padding(.horizontal, 12)
                            .padding(.vertical, 6)
                            .background(effectiveInk, ignoresSafeAreaEdges: [])
                            .allowsHitTesting(false)
                            .accessibilityLabel("추천 회피 통로: \(bypassBadge)")
                    }

                    Text(copy.giant)
                        .font(.system(size: 44, weight: .black))
                        .foregroundStyle(effectiveInk)
                        .lineLimit(2)
                        .minimumScaleFactor(0.62)
                        .fixedSize(horizontal: false, vertical: true)
                        .allowsHitTesting(false)

                    if !copy.sub.isEmpty {
                        Text(copy.sub)
                            .font(.title3.weight(.heavy))
                            .foregroundStyle(effectiveInk.opacity(0.90))
                            .lineLimit(3)
                            .minimumScaleFactor(0.75)
                            .allowsHitTesting(false)
                    }

                    if cam.isSceneQALoading || cam.latestSceneQAAnswer != nil {
                        sceneQAResultCard
                            .padding(.top, 4)
                    }

                    if cam.isCameraDenied, !cam.isCameraRestricted {
                        settingsButton(ink: Severity.pureBlack, fill: .white)
                            .padding(.top, 6)
                    }

                    Spacer(minLength: 4)
                }
                .padding(.horizontal, 20)
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .leading)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .transaction { $0.animation = nil }
            .accessibilityElement(children: .contain)

            // 3. Full-Width Solid Black Mode Command Strip
            modeCommandBar(safeBottom: safeBottom)
        }
        .frame(width: width, height: height)
        .background(effectiveSurface, ignoresSafeAreaEdges: .bottom)
    }

    // MARK: - OCR Mode: Inverted Dual-Contrast Bottom Panel (75%)
    @ViewBuilder
    private func ocrBottomPanel(width: CGFloat, height: CGFloat, safeBottom: CGFloat) -> some View {
        let hasText = (cam.latestDetectedText?.isEmpty == false)
        let mainOCRText: String = {
            if cam.isCameraDenied { return cam.cameraAccessMessage }
            if let stop = cam.cameraStopMessage { return stop }
            return hasText ? (cam.latestDetectedText ?? "") : cam.liveOCRStatus.rawValue
        }()

        VStack(spacing: 0) {
            // Middle Pure White Block (#FFFFFF) + Pure Black Giant Typography (#080808)
            VStack(alignment: .leading, spacing: 12) {
                HStack {
                    Text(cam.isCameraDenied
                         ? "카메라 권한 안내"
                         : (hasText ? "인식된 문자 · 탭하여 다시 듣기" : "카메라로 글씨를 비춰 주세요"))
                        .font(.caption.weight(.black))
                        .tracking(0.6)
                        .foregroundStyle(Color.black.opacity(0.58))
                    Spacer()
                    Text("고대비 리더")
                        .font(.caption2.weight(.black))
                        .padding(.horizontal, 8)
                        .padding(.vertical, 3)
                        .background(Severity.pureBlack, ignoresSafeAreaEdges: [])
                        .foregroundStyle(Color.white)
                }

                ScrollView(.vertical, showsIndicators: true) {
                    VStack(alignment: .leading, spacing: 14) {
                        Text(mainOCRText)
                            .font(.system(size: hasText ? 34 : 28, weight: .black))
                            .foregroundStyle(Severity.pureBlack)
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
                            settingsButton(ink: .white, fill: Severity.pureBlack)
                        }
                    }
                    .padding(.vertical, 8)
                }
            }
            .padding(22)
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .leading)
            .background(Color.white, ignoresSafeAreaEdges: [])
            .accessibilityElement(children: .contain)
            .accessibilityLabel(hasText ? "읽은 문자: \(mainOCRText)" : mainOCRText)
            .accessibilityHint(hasText ? "두 번 탭하면 다시 읽어요." : "")

            // Bottom Pure Black Block (#080808) + Giant Acid-Lime Repeat CTA + Mode Switch Bar
            VStack(spacing: 0) {
                if !cam.isCameraDenied {
                    Button {
                        cam.repeatLastText()
                    } label: {
                        HStack {
                            VStack(alignment: .leading, spacing: 3) {
                                Text("● 음성 낭독 컨트롤")
                                    .font(.caption.weight(.black))
                                    .foregroundStyle(Color.white.opacity(0.68))
                                Text("다시 듣기 ↻")
                                    .font(.system(size: 28, weight: .black))
                                    .foregroundStyle(Severity.acidLime)
                            }
                            Spacer()
                            Image(systemName: "speaker.wave.3.fill")
                                .font(.title2.weight(.black))
                                .foregroundStyle(Severity.pureBlack)
                                .frame(width: 52, height: 52)
                                .background(Severity.acidLime, ignoresSafeAreaEdges: [])
                        }
                        .padding(.horizontal, 20)
                        .padding(.vertical, 14)
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("읽은 문자 다시 듣기")
                    .accessibilityHint("마지막으로 읽은 문자를 음성으로 다시 들려줘요.")

                    Rectangle()
                        .fill(Color.white.opacity(0.18))
                        .frame(height: 1.5)
                }

                modeCommandBar(safeBottom: safeBottom)
            }
            .frame(width: width)
            .background(Severity.pureBlack, ignoresSafeAreaEdges: .bottom)
        }
        .frame(width: width, height: height)
    }

    // MARK: - Shared Tactile Mode Bar & Settings CTA
    private func modeCommandBar(safeBottom: CGFloat) -> some View {
        HStack(spacing: 0) {
            modeButton(for: .live)

            Rectangle()
                .fill(Color.white.opacity(0.22))
                .frame(width: 1.5, height: 34)

            modeButton(for: .ocr)
        }
        .padding(.bottom, max(10, safeBottom))
        .background(Severity.pureBlack, ignoresSafeAreaEdges: .bottom)
    }

    private func modeButton(for item: AppMode) -> some View {
        let isSelected = mode == item
        return Button {
            selectMode(item)
        } label: {
            HStack(spacing: 8) {
                if isSelected {
                    Circle()
                        .fill(Severity.acidLime)
                        .frame(width: 9, height: 9)
                }
                Text(item.rawValue)
                    .font(.headline.weight(.black))
                if !isSelected {
                    Image(systemName: item == .ocr ? "arrow.right" : "arrow.left")
                        .font(.subheadline.weight(.black))
                }
            }
            .foregroundStyle(isSelected ? Severity.acidLime : Color.white)
            .frame(maxWidth: .infinity, minHeight: 58)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(item.accessibilityLabel)
        .accessibilityHint("두 손가락으로 두 번 탭해도 모드를 바꿀 수 있어요.")
        .accessibilityAddTraits(isSelected ? .isSelected : [])
    }

    private func settingsButton(ink: Color, fill: Color) -> some View {
        Button {
            if let url = URL(string: UIApplication.openSettingsURLString) {
                openURL(url)
            }
        } label: {
            HStack {
                Text("설정 열기")
                    .font(.title3.weight(.black))
                Spacer()
                Image(systemName: "arrow.up.right")
                    .font(.headline.weight(.black))
            }
            .foregroundStyle(ink)
            .padding(.horizontal, 20)
            .frame(maxWidth: .infinity, minHeight: 54)
            .background(fill, ignoresSafeAreaEdges: [])
        }
        .buttonStyle(.plain)
        .accessibilityHint("설정 앱에서 길눈의 카메라 권한을 켤 수 있어요.")
    }

    @ViewBuilder
    private var sceneQAResultCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                Text(cam.isSceneQALoading ? "✦ AI 장면 확인 중…" : "✦ AI 장면 설명 · \(cam.sceneQAConnectionBadge)")
                    .font(.caption.weight(.black))
                    .foregroundStyle(Severity.acidLime)
                Spacer()
                if !cam.isSceneQALoading, cam.latestSceneQAAnswer != nil {
                    Button {
                        cam.repeatSceneDescription()
                    } label: {
                        Image(systemName: "speaker.wave.2.fill")
                            .font(.subheadline.weight(.black))
                            .foregroundStyle(Severity.acidLime)
                            .frame(width: 36, height: 36)
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(TactilePillButtonStyle())
                    .accessibilityLabel("AI 장면 설명 다시 듣기")

                    Button {
                        cam.dismissSceneDescription()
                    } label: {
                        Image(systemName: "xmark")
                            .font(.subheadline.weight(.black))
                            .foregroundStyle(Color.white.opacity(0.85))
                            .frame(width: 36, height: 36)
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(TactilePillButtonStyle())
                    .accessibilityLabel("AI 장면 설명 닫기")
                }
            }

            Text(cam.isSceneQALoading ? "잠시만 기다려 주세요…" : (cam.latestSceneQAAnswer ?? ""))
                .font(.subheadline.weight(.bold))
                .foregroundStyle(Color.white)
                .lineLimit(5)
                .minimumScaleFactor(0.8)

            if !cam.isSceneQALoading, cam.isSceneQASetupRecommended {
                Button {
                    cam.isSceneQASettingsPresented = true
                } label: {
                    HStack(spacing: 6) {
                        Image(systemName: "key.fill")
                        Text("더 자세한 Gemini AI 무료 키 연결하기")
                        Spacer()
                        Image(systemName: "chevron.right")
                    }
                    .font(.caption.weight(.black))
                    .foregroundStyle(Severity.pureBlack)
                    .padding(.horizontal, 12)
                    .frame(maxWidth: .infinity, minHeight: 40)
                    .background(Severity.acidLime, ignoresSafeAreaEdges: [])
                    .contentShape(Rectangle())
                }
                .buttonStyle(TactilePillButtonStyle())
                .padding(.top, 2)
            }
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Severity.pureBlack.opacity(0.92), ignoresSafeAreaEdges: [])
    }

    // MARK: - Live Copy Formatting
    private var liveStateStamp: String {
        if cam.isCameraDenied {
            return cam.isCameraRestricted ? "● 카메라 사용 제한" : "● 카메라 권한 필요"
        }
        if cam.cameraStopMessage != nil {
            return "▲ 카메라 일시 정지"
        }
        if severity == .calm && !cam.isLiveAnalysisRunning {
            return "■ 카메라 준비 중"
        }
        return severity.stamp
    }

    private var liveMetricBadge: String {
        if cam.isCameraDenied { return "OFF" }
        if cam.cameraStopMessage != nil { return "PAUSED" }
        if let dropOff = cam.activeDropOff {
            let tag = dropOff.kind == .stairsDown ? "STAIRS" : "STEP"
            return String(format: "%@ · %.1FM", tag, dropOff.distance)
        }
        if let signal = cam.pedestrianSignal,
           primaryBox == nil || primaryBox?.label == signal.state.badgeText {
            switch signal.state {
            case .red:           return "WAIT · RED"
            case .flashingGreen: return "WAIT · BLINK"
            case .freshGreen:    return "WALK · CHECK"
            case .midPhaseGreen: return "WALK · CAUTION"
            }
        }
        if let box = primaryBox {
            if let dist = box.distanceText {
                return "\(box.positionLabel) · \(dist.uppercased())"
            }
            return "\(box.label) · \(box.positionLabel)"
        }
        if let barrier = cam.activeUnclassifiedBarrier {
            return String(format: "%@ · %.1FM", barrier.shortLabel, barrier.distanceMeters)
        }
        switch severity {
        case .danger:  return "STOP"
        case .warning: return "CAUTION"
        case .calm:    return "CLEAR"
        }
    }

    /// Promotes the short imperative phrase ("잠시 멈춰 주세요" / "천천히 이동해 주세요") into the
    /// 44pt hero headline so low-vision pedestrians recognize what to do in ~0.1 s.
    private var liveHeroCopy: (giant: String, sub: String) {
        if cam.isCameraDenied {
            let p = Self.splitSentences(cam.cameraAccessMessage)
            return (cam.isCameraRestricted ? "카메라 제한됨" : "카메라 권한 켜기", p.detail ?? p.headline)
        }
        if let stop = cam.cameraStopMessage {
            let p = Self.splitSentences(stop)
            return ("카메라 멈춤", p.headline)
        }
        if !cam.latestGuide.isEmpty {
            let p = Self.splitSentences(cam.latestGuide)
            if let detail = p.detail, !detail.isEmpty {
                if detail.count <= p.headline.count {
                    return (Self.trimPeriod(detail), p.headline)
                } else {
                    return (Self.trimPeriod(p.headline), detail)
                }
            }
            let subMeta = primaryBox.map {
                [$0.label, $0.positionLabel, $0.distanceText].compactMap { $0 }.joined(separator: " · ")
            } ?? statusText
            return (Self.trimPeriod(p.headline), subMeta)
        }
        if let dropOff = cam.activeDropOff, primaryBox == nil {
            return (dropOff.heroHeadline, dropOff.heroSubtitle)
        }
        if let signal = cam.pedestrianSignal,
           primaryBox == nil || primaryBox?.label == signal.state.badgeText {
            return (signal.state.heroHeadline, signal.state.heroSubtitle)
        }
        if let box = primaryBox {
            let meta = [box.positionLabel, box.distanceText].compactMap { $0 }.joined(separator: " · ")
            return ("\(box.label) 감지", meta.isEmpty ? "주변을 계속 살피고 있어요" : meta)
        }
        if let barrier = cam.activeUnclassifiedBarrier {
            let bypassHint = cam.activeBypassDirection.badgeText ?? "속도를 늦춰 주변을 살펴 주세요"
            return (
                "\(barrier.shortLabel) 감지",
                String(format: "정면 약 %.1fm · %@", barrier.distanceMeters, bypassHint)
            )
        }
        return (
            cam.isLiveAnalysisRunning ? "직진 안전" : "준비 중",
            cam.isLiveAnalysisRunning ? "전방 보행로가 깨끗해요" : "비전 모델을 불러오고 있어요"
        )
    }

    private static func splitSentences(_ message: String) -> (headline: String, detail: String?) {
        guard let end = message.range(of: ". ") else { return (message, nil) }
        let headline = String(message[..<end.lowerBound]) + "."
        let detail = message[end.upperBound...].trimmingCharacters(in: .whitespaces)
        return (headline, detail.isEmpty ? nil : detail)
    }

    private static func trimPeriod(_ text: String) -> String {
        text.hasSuffix(".") ? String(text.dropLast()) : text
    }
}

// MARK: - Top Scrim
/// Keeps the iOS status bar legible over a bright outdoor camera image.
private struct TopScrim: View {
    var body: some View {
        VStack(spacing: 0) {
            LinearGradient(colors: [.black.opacity(0.55), .clear], startPoint: .top, endPoint: .bottom)
                .frame(height: 96)
            Spacer(minLength: 0)
        }
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }
}

// MARK: - Braille Block Overlay
/// Paints the braille guide blocks in high-visibility acid lime, because worn or gray blocks
/// are hard to see. Decorative: the spoken guidance already says where they are.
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

/// Maps a normalized (0...1) image-space rect onto a `.resizeAspectFill` camera viewport.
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

// MARK: - High-Contrast Corner Bracket Reticle
/// Highlights the primary hazard with thick corner brackets instead of an opaque rectangle,
/// preserving residual vision inside the target while keeping high visibility.
private struct BrutalistReticleOverlay: View {
    let boxes: [LiveGuidanceBox]
    let imageSize: CGSize

    var body: some View {
        GeometryReader { geo in
            let bounds = CGRect(origin: .zero, size: geo.size)
            ZStack(alignment: .topLeading) {
                ForEach(boxes) { box in
                    let visible = aspectFillRect(box.rect, image: imageSize, view: geo.size).intersection(bounds)
                    if !visible.isNull, visible.width > 10, visible.height > 10 {
                        let color = Severity(riskScore: box.riskScore).reticleColor
                        reticle(for: box, rect: visible, viewHeight: geo.size.height, color: color)
                    }
                }
            }
            .frame(width: geo.size.width, height: geo.size.height, alignment: .topLeading)
            .clipped()
        }
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }

    @ViewBuilder
    private func reticle(for box: LiveGuidanceBox, rect r: CGRect, viewHeight: CGFloat, color: Color) -> some View {
        let tagAbove = r.minY > 76
        let tagY = tagAbove ? (r.minY - 26) : min(max(0, viewHeight - 28), max(54, r.maxY + 6))
        let tagText = [box.label, box.positionLabel, box.distanceText].compactMap { $0 }.joined(separator: " · ")

        ZStack(alignment: .topLeading) {
            Canvas { ctx, _ in
                let arm = min(22.0, min(r.width, r.height) * 0.35)
                var p = Path()
                p.move(to: CGPoint(x: r.minX, y: r.minY + arm))
                p.addLine(to: CGPoint(x: r.minX, y: r.minY))
                p.addLine(to: CGPoint(x: r.minX + arm, y: r.minY))

                p.move(to: CGPoint(x: r.maxX - arm, y: r.minY))
                p.addLine(to: CGPoint(x: r.maxX, y: r.minY))
                p.addLine(to: CGPoint(x: r.maxX, y: r.minY + arm))

                p.move(to: CGPoint(x: r.minX, y: r.maxY - arm))
                p.addLine(to: CGPoint(x: r.minX, y: r.maxY))
                p.addLine(to: CGPoint(x: r.minX + arm, y: r.maxY))

                p.move(to: CGPoint(x: r.maxX - arm, y: r.maxY))
                p.addLine(to: CGPoint(x: r.maxX, y: r.maxY))
                p.addLine(to: CGPoint(x: r.maxX, y: r.maxY - arm))

                ctx.stroke(p, with: .color(color), style: StrokeStyle(lineWidth: 4.5, lineCap: .square))
            }

            Text(tagText)
                .font(.caption.weight(.black))
                .foregroundStyle(Color.black)
                .padding(.horizontal, 8)
                .padding(.vertical, 4)
                .background(color, ignoresSafeAreaEdges: [])
                .fixedSize()
                .offset(x: max(8, r.minX), y: tagY)
        }
    }
}

// MARK: - Preview
#Preview("길눈 고대비 UI") {
    ContentView()
}
