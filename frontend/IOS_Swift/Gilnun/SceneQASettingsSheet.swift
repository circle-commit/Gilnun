import SwiftUI
import UIKit

private struct ExportedArchiveItem: Identifiable {
    let id = UUID()
    let url: URL
}

private struct ShareSheetPresenter: UIViewControllerRepresentable {
    let activityItems: [Any]

    func makeUIViewController(context: Context) -> UIActivityViewController {
        UIActivityViewController(activityItems: activityItems, applicationActivities: nil)
    }

    func updateUIViewController(_ uiViewController: UIActivityViewController, context: Context) {}
}

/// Pure Monochrome settings sheet for configuring Gemini AI scene description and managing
/// TestFlight outdoor false-positive / false-negative field captures.
struct SceneQASettingsSheet: View {
    @ObservedObject var cam: CameraManager
    let onSaved: () -> Void

    @Environment(\.dismiss) private var dismiss
    @Environment(\.openURL) private var openURL

    @State private var apiKeyDraft: String = ""
    @State private var maskedSavedKey: String? = SceneQAConfigStore.maskedUserAPIKey()
    @State private var backendURLDraft: String = SceneQAConfigStore.loadBackendURL()?.absoluteString ?? ""
    @State private var feedbackMessage: String?
    @State private var fieldStatusMessage: String?
    @State private var isConfirmingClearReports = false
    @State private var exportedArchive: ExportedArchiveItem?

    private static let obsidian = Color(red: 0.035, green: 0.035, blue: 0.043)
    private static let cardFill = Color(red: 0.082, green: 0.082, blue: 0.098)
    private static let hairline = Color.white.opacity(0.11)
    private static let aiStudioURL = URL(string: "https://aistudio.google.com/apikey")!

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    voiceGuidanceCard
                    fieldCaptureCard
                    statusCard
                    personalKeyCard
                    freeServerCard
                    usageTipCard
                }
                .padding(20)
            }
            .background(Self.obsidian.ignoresSafeArea())
            .navigationTitle("길눈 설정")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("완료") {
                        onSaved()
                        dismiss()
                    }
                    .font(.system(size: 15, weight: .semibold))
                    .foregroundStyle(.white)
                }
            }
            .onAppear {
                cam.refreshFieldFeedbackInventory()
            }
            .sheet(item: $exportedArchive) { item in
                ShareSheetPresenter(activityItems: [item.url])
            }
            .confirmationDialog(
                "저장된 현장 캡처 \(cam.fieldFeedbackState.savedReportCount)건을 모두 삭제할까요?",
                isPresented: $isConfirmingClearReports,
                titleVisibility: .visible
            ) {
                Button("모두 삭제", role: .destructive) {
                    cam.clearAllFieldReports()
                    fieldStatusMessage = "저장된 현장 캡처를 모두 삭제했습니다."
                }
                Button("취소", role: .cancel) {}
            }
        }
        .preferredColorScheme(.dark)
    }

    // MARK: - Voice Speed & Concise Briefing Personalization Card

    private var voiceGuidanceCard: some View {
        let prefs = cam.voicePreferences
        return VStack(alignment: .leading, spacing: 16) {
            VStack(alignment: .leading, spacing: 4) {
                Text("음성 안내 설정")
                    .font(.system(size: 16, weight: .bold))
                    .foregroundStyle(.white)
                Text("선택 즉시 선택한 속도와 말투로 미리 듣기가 재생됩니다.")
                    .font(.system(size: 13, weight: .regular))
                    .foregroundStyle(Color.white.opacity(0.60))
            }

            VStack(alignment: .leading, spacing: 8) {
                Text("말하기 속도")
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(Color.white.opacity(0.75))

                HStack(spacing: 8) {
                    ForEach(VoiceSpeechRatePreset.allCases, id: \.rawValue) { preset in
                        let isSelected = (prefs.speechRate == preset)
                        Button {
                            cam.setVoiceSpeechRate(preset)
                        } label: {
                            Text(preset.koreanTitle)
                                .font(.system(size: 13, weight: isSelected ? .bold : .medium))
                                .lineLimit(1)
                                .minimumScaleFactor(0.82)
                                .foregroundStyle(isSelected ? Self.obsidian : .white)
                                .frame(maxWidth: .infinity, minHeight: 44)
                                .background(
                                    isSelected ? Color.white : Color.white.opacity(0.06),
                                    in: RoundedRectangle(cornerRadius: 10, style: .continuous)
                                )
                                .overlay(
                                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                                        .strokeBorder(
                                            isSelected ? Color.white : Color.white.opacity(0.18),
                                            lineWidth: 1
                                        )
                                )
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel("말하기 속도 \(preset.koreanTitle)")
                        .accessibilityAddTraits(isSelected ? .isSelected : [])
                    }
                }
            }

            VStack(alignment: .leading, spacing: 8) {
                Text("안내 방식")
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(Color.white.opacity(0.75))

                VStack(spacing: 8) {
                    ForEach(VoiceBriefingStyle.allCases, id: \.rawValue) { style in
                        let isSelected = (prefs.briefingStyle == style)
                        Button {
                            cam.setVoiceBriefingStyle(style)
                        } label: {
                            VStack(alignment: .leading, spacing: 4) {
                                HStack {
                                    Text(style.koreanTitle)
                                        .font(.system(size: 14, weight: .bold))
                                        .foregroundStyle(isSelected ? Self.obsidian : .white)
                                    Spacer()
                                    if isSelected {
                                        Image(systemName: "checkmark")
                                            .font(.system(size: 12, weight: .bold))
                                            .foregroundStyle(Self.obsidian)
                                    }
                                }
                                Text(style.koreanExample)
                                    .font(.system(size: 12, weight: .regular))
                                    .lineSpacing(2)
                                    .foregroundStyle(isSelected ? Self.obsidian.opacity(0.78) : Color.white.opacity(0.62))
                                    .multilineTextAlignment(.leading)
                            }
                            .padding(.horizontal, 14)
                            .padding(.vertical, 11)
                            .frame(maxWidth: .infinity, minHeight: 54, alignment: .leading)
                            .background(
                                isSelected ? Color.white : Color.white.opacity(0.06),
                                in: RoundedRectangle(cornerRadius: 12, style: .continuous)
                            )
                            .overlay(
                                RoundedRectangle(cornerRadius: 12, style: .continuous)
                                    .strokeBorder(
                                        isSelected ? Color.white : Color.white.opacity(0.18),
                                        lineWidth: 1
                                    )
                            )
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel("\(style.koreanTitle). \(style.koreanExample)")
                        .accessibilityAddTraits(isSelected ? .isSelected : [])
                    }
                }
            }

            Divider()
                .overlay(Self.hairline)

            Toggle(
                isOn: Binding(
                    get: { cam.isAutoNightTorchEnabled },
                    set: { cam.setAutoNightTorchEnabled($0) }
                )
            ) {
                VStack(alignment: .leading, spacing: 3) {
                    Text("야간 보행 자동 보조등")
                        .font(.system(size: 14, weight: .semibold))
                        .foregroundStyle(.white)
                    Text("어두운 밤길에서 저전력 보조등을 켜고 주머니 속·발열 시 즉시 끕니다.")
                        .font(.system(size: 12, weight: .regular))
                        .foregroundStyle(Color.white.opacity(0.60))
                }
            }
            .tint(Color(red: 0.196, green: 0.843, blue: 0.294))
        }
        .monoCard()
    }

    // MARK: - Outdoor False-Positive / False-Negative Field Capture Card

    private var fieldCaptureCard: some View {
        let fb = cam.fieldFeedbackState
        return VStack(alignment: .leading, spacing: 14) {
            HStack(alignment: .firstTextBaseline) {
                Text("현장 오탐·미탐 캡처")
                    .font(.system(size: 16, weight: .bold))
                    .foregroundStyle(.white)
                Spacer()
                Text("\(fb.savedReportCount)건 · \(fb.formattedStorageSize)")
                    .font(.system(size: 13, weight: .medium).monospacedDigit())
                    .foregroundStyle(Color.white.opacity(0.60))
            }

            Text("보행 중 잘못된 경고(오탐)나 놓친 장애물(미탐)이 있었을 때 버튼 한 번으로 직전 3초 프레임과 YOLO 박스·판단 로그를 기기 안에만 저장합니다.")
                .font(.system(size: 14, weight: .regular))
                .lineSpacing(2)
                .foregroundStyle(Color.white.opacity(0.65))

            if fb.savedReportCount > 0 {
                Text("오탐 \(fb.falsePositiveCount)건 · 미탐 \(fb.falseNegativeCount)건 · 일반 \(fb.generalCount)건")
                    .font(.system(size: 13, weight: .medium).monospacedDigit())
                    .foregroundStyle(Color.white.opacity(0.82))
            }

            Toggle(
                isOn: Binding(
                    get: { cam.fieldFeedbackState.isQuickButtonVisible },
                    set: { cam.setFieldQuickButtonVisible($0) }
                )
            ) {
                Text("카메라 좌측 상단 빠른 캡처 버튼 표시")
                    .font(.system(size: 14, weight: .medium))
                    .foregroundStyle(.white)
            }
            .tint(Color(red: 0.196, green: 0.843, blue: 0.294))

            HStack(spacing: 10) {
                Button {
                    cam.captureFieldReport(tag: .falsePositive)
                    fieldStatusMessage = "직전 3초 장면을 ‘오탐’으로 저장했습니다."
                } label: {
                    HStack(spacing: 6) {
                        Image(systemName: "flag")
                            .font(.system(size: 12, weight: .semibold))
                        Text("오탐 기록")
                            .font(.system(size: 14, weight: .semibold))
                    }
                    .foregroundStyle(.white)
                    .frame(maxWidth: .infinity, minHeight: 44)
                    .overlay(
                        RoundedRectangle(cornerRadius: 10, style: .continuous)
                            .strokeBorder(Color.white.opacity(0.22), lineWidth: 1)
                    )
                }
                .buttonStyle(.plain)

                Button {
                    cam.captureFieldReport(tag: .falseNegative)
                    fieldStatusMessage = "직전 3초 장면을 ‘미탐’으로 저장했습니다."
                } label: {
                    HStack(spacing: 6) {
                        Image(systemName: "eye.slash")
                            .font(.system(size: 12, weight: .semibold))
                        Text("미탐 기록")
                            .font(.system(size: 14, weight: .semibold))
                    }
                    .foregroundStyle(.white)
                    .frame(maxWidth: .infinity, minHeight: 44)
                    .overlay(
                        RoundedRectangle(cornerRadius: 10, style: .continuous)
                            .strokeBorder(Color.white.opacity(0.22), lineWidth: 1)
                    )
                }
                .buttonStyle(.plain)
            }

            if fb.savedReportCount > 0 {
                HStack(spacing: 10) {
                    Button {
                        do {
                            let url = try cam.exportFieldReportsArchive()
                            exportedArchive = ExportedArchiveItem(url: url)
                        } catch let err as FieldReportExportError {
                            fieldStatusMessage = err.koreanMessage
                        } catch {
                            fieldStatusMessage = "내보내기 파일을 생성하지 못했습니다."
                        }
                    } label: {
                        HStack(spacing: 6) {
                            Image(systemName: "square.and.arrow.up")
                                .font(.system(size: 13, weight: .semibold))
                            Text("리포트 묶음 내보내기 (.tar)")
                                .font(.system(size: 14, weight: .semibold))
                        }
                        .foregroundStyle(Self.obsidian)
                        .frame(maxWidth: .infinity, minHeight: 46)
                        .background(Color.white, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                    }
                    .buttonStyle(.plain)

                    Button {
                        isConfirmingClearReports = true
                    } label: {
                        Image(systemName: "trash")
                            .font(.system(size: 14, weight: .medium))
                            .foregroundStyle(Color.white.opacity(0.75))
                            .frame(width: 46, height: 46)
                            .overlay(
                                RoundedRectangle(cornerRadius: 12, style: .continuous)
                                    .strokeBorder(Self.hairline, lineWidth: 1)
                            )
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("저장된 현장 캡처 전체 삭제")
                }
            }

            if let fieldStatusMessage {
                Text(fieldStatusMessage)
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(Self.obsidian)
                    .padding(.horizontal, 12)
                    .padding(.vertical, 9)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(Color.white, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
            }
        }
        .monoCard()
    }

    private var statusCard: some View {
        let mode = SceneQAClient.currentMode()
        return VStack(alignment: .leading, spacing: 8) {
            Text("AI 장면 설명 연결 상태")
                .font(.system(size: 12, weight: .medium))
                .foregroundStyle(Color.white.opacity(0.50))

            Text(mode.badgeText)
                .font(.system(size: 20, weight: .bold))
                .foregroundStyle(.white)

            if let maskedSavedKey {
                Text("저장된 개인 키 (Keychain 암호화): \(maskedSavedKey)")
                    .font(.system(size: 14, weight: .medium))
                    .foregroundStyle(Color.white.opacity(0.75))
            } else if case .freeProxyServer(let url) = mode {
                Text("연결된 서버: \(url.host ?? url.absoluteString)")
                    .font(.system(size: 14, weight: .medium))
                    .foregroundStyle(Color.white.opacity(0.75))
            } else {
                Text("키를 연결하지 않아도 기기 내 비전·문자 인식으로 즉시 앞 장면을 요약해 줍니다. 더 자세한 대화형 장면 해설을 원할 때만 개인 Gemini 무료 키를 연결하세요.")
                    .font(.system(size: 14, weight: .regular))
                    .lineSpacing(3)
                    .foregroundStyle(Color.white.opacity(0.68))
            }

            if let feedbackMessage {
                Text(feedbackMessage)
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(Self.obsidian)
                    .padding(.horizontal, 12)
                    .padding(.vertical, 9)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(Color.white, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                    .padding(.top, 4)
            }
        }
        .monoCard()
    }

    private var personalKeyCard: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("개인 Gemini API 키")
                .font(.system(size: 16, weight: .bold))
                .foregroundStyle(.white)

            Text("Google AI Studio에서 무료로 발급받은 키를 기기 보안 영역(Keychain)에만 암호화해 저장합니다.")
                .font(.system(size: 14, weight: .regular))
                .lineSpacing(2)
                .foregroundStyle(Color.white.opacity(0.65))

            Button {
                if let clip = UIPasteboard.general.string?.trimmingCharacters(in: .whitespacesAndNewlines),
                   !clip.isEmpty {
                    apiKeyDraft = clip
                    savePersonalKey(clip)
                } else {
                    feedbackMessage = "클립보드에 복사된 텍스트가 없습니다. 키를 복사한 뒤 다시 눌러 주세요."
                }
            } label: {
                HStack {
                    Image(systemName: "doc.on.clipboard")
                    Text("클립보드에서 키 바로 붙여넣기")
                    Spacer()
                }
                .font(.system(size: 15, weight: .semibold))
                .foregroundStyle(Self.obsidian)
                .padding(.horizontal, 16)
                .frame(maxWidth: .infinity, minHeight: 48)
                .background(Color.white, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
            }
            .buttonStyle(.plain)
            .accessibilityHint("복사해 둔 Gemini API 키를 한 번의 탭으로 저장합니다.")

            SecureField("직접 입력 (예: AIzaSy...)", text: $apiKeyDraft)
                .textInputAutocapitalization(.never)
                .autocorrectionDisabled()
                .font(.system(size: 14))
                .padding(13)
                .background(Color.white.opacity(0.06), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .strokeBorder(Self.hairline, lineWidth: 1)
                )
                .foregroundStyle(.white)

            HStack(spacing: 10) {
                Button {
                    savePersonalKey(apiKeyDraft)
                } label: {
                    Text("키 저장")
                        .font(.system(size: 14, weight: .semibold))
                        .foregroundStyle(.white)
                        .frame(maxWidth: .infinity, minHeight: 44)
                        .overlay(
                            RoundedRectangle(cornerRadius: 10, style: .continuous)
                                .strokeBorder(Color.white.opacity(0.22), lineWidth: 1)
                        )
                }
                .buttonStyle(.plain)

                if maskedSavedKey != nil {
                    Button {
                        SceneQAConfigStore.deleteUserAPIKey()
                        maskedSavedKey = nil
                        apiKeyDraft = ""
                        feedbackMessage = "저장된 개인 API 키를 삭제했습니다."
                        onSaved()
                    } label: {
                        Text("키 삭제")
                            .font(.system(size: 14, weight: .medium))
                            .foregroundStyle(Color.white.opacity(0.75))
                            .frame(maxWidth: .infinity, minHeight: 44)
                            .overlay(
                                RoundedRectangle(cornerRadius: 10, style: .continuous)
                                    .strokeBorder(Self.hairline, lineWidth: 1)
                            )
                    }
                    .buttonStyle(.plain)
                }
            }

            Button {
                openURL(Self.aiStudioURL)
            } label: {
                HStack {
                    Text("Google AI Studio 키 발급 페이지 열기")
                        .font(.system(size: 14, weight: .medium))
                    Spacer()
                    Image(systemName: "arrow.up.right")
                        .font(.system(size: 12, weight: .semibold))
                }
                .foregroundStyle(Color.white.opacity(0.82))
                .padding(.top, 2)
            }
            .buttonStyle(.plain)
        }
        .monoCard()
    }

    private var freeServerCard: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("전용 서버 연결 (선택)")
                .font(.system(size: 16, weight: .bold))
                .foregroundStyle(.white)

            Text("운영 중인 길눈 백엔드 주소가 있을 때만 입력합니다.")
                .font(.system(size: 14, weight: .regular))
                .foregroundStyle(Color.white.opacity(0.65))

            TextField("https://...", text: $backendURLDraft)
                .keyboardType(.URL)
                .textInputAutocapitalization(.never)
                .autocorrectionDisabled()
                .font(.system(size: 14))
                .padding(13)
                .background(Color.white.opacity(0.06), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .strokeBorder(Self.hairline, lineWidth: 1)
                )
                .foregroundStyle(.white)

            Button {
                SceneQAConfigStore.saveBackendURL(backendURLDraft)
                feedbackMessage = backendURLDraft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                    ? "서버 주소를 비웠습니다."
                    : "서버 주소를 저장했습니다."
                onSaved()
            } label: {
                Text("서버 주소 저장")
                    .font(.system(size: 14, weight: .semibold))
                    .foregroundStyle(.white)
                    .frame(maxWidth: .infinity, minHeight: 44)
                    .overlay(
                        RoundedRectangle(cornerRadius: 10, style: .continuous)
                            .strokeBorder(Color.white.opacity(0.22), lineWidth: 1)
                    )
            }
            .buttonStyle(.plain)
        }
        .monoCard()
    }

    private var usageTipCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("제스처 안내")
                .font(.system(size: 14, weight: .semibold))
                .foregroundStyle(.white)
            Text("• 우측 하단 ‘질문’ 버튼을 짧게 탭하면 앞 장면을 바로 요약하고, 길게 누르고 말한 뒤 손을 떼면 내 음성 질문에 답해 줍니다.\n• 좌측 상단 깃발 버튼을 누르면 직전 3초 보행 장면이 저장되며, 나타나는 바에서 ‘오탐’ 또는 ‘미탐’을 선택할 수 있습니다.\n• 화면을 한 번 탭하면 현재 안내를 다시 읽고, 두 번 탭하면 보행·문자 모드가 전환됩니다.")
                .font(.system(size: 13, weight: .regular))
                .lineSpacing(3)
                .foregroundStyle(Color.white.opacity(0.65))
        }
        .monoCard()
    }

    private func savePersonalKey(_ raw: String) {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.count >= 12 else {
            feedbackMessage = "유효한 Gemini API 키를 입력해 주세요."
            return
        }
        if SceneQAConfigStore.saveUserAPIKey(trimmed) {
            maskedSavedKey = SceneQAConfigStore.maskedUserAPIKey()
            apiKeyDraft = ""
            feedbackMessage = "개인 Gemini API 키가 연결되었습니다."
            onSaved()
        } else {
            feedbackMessage = "키 저장에 실패했습니다. 다시 시도해 주세요."
        }
    }
}

private extension View {
    func monoCard() -> some View {
        self
            .padding(18)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(
                RoundedRectangle(cornerRadius: 16, style: .continuous)
                    .fill(Color(red: 0.082, green: 0.082, blue: 0.098))
            )
            .overlay(
                RoundedRectangle(cornerRadius: 16, style: .continuous)
                    .strokeBorder(Color.white.opacity(0.11), lineWidth: 1)
            )
    }
}
