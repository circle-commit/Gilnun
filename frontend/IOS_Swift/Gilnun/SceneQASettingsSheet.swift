import SwiftUI
import UIKit

/// High-contrast, large-typography settings sheet for configuring Gemini AI scene description:
/// - Default Free Server mode (zero API key needed when connected to a Gilnun `/ask-scene` server)
/// - Personal Gemini API Key (`BYOK`) stored in the encrypted iOS Keychain for unlimited personal use
struct SceneQASettingsSheet: View {
    let onSaved: () -> Void

    @Environment(\.dismiss) private var dismiss
    @Environment(\.openURL) private var openURL

    @State private var apiKeyDraft: String = ""
    @State private var maskedSavedKey: String? = SceneQAConfigStore.maskedUserAPIKey()
    @State private var backendURLDraft: String = SceneQAConfigStore.loadBackendURL()?.absoluteString ?? ""
    @State private var feedbackMessage: String?

    private static let acidLime = Color(red: 0.85, green: 1.00, blue: 0.22)
    private static let pureBlack = Color(red: 0.03, green: 0.03, blue: 0.03)
    private static let cardFill = Color(red: 0.11, green: 0.11, blue: 0.12)
    private static let aiStudioURL = URL(string: "https://aistudio.google.com/apikey")!

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 20) {
                    statusCard

                    personalKeyCard

                    freeServerCard

                    usageTipCard
                }
                .padding(20)
            }
            .background(Self.pureBlack.ignoresSafeArea())
            .navigationTitle("AI 장면 설명 설정")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("닫기") {
                        onSaved()
                        dismiss()
                    }
                    .font(.headline.weight(.black))
                    .foregroundStyle(Self.acidLime)
                }
            }
        }
        .preferredColorScheme(.dark)
    }

    private var statusCard: some View {
        let mode = SceneQAClient.currentMode()
        return VStack(alignment: .leading, spacing: 8) {
            Text("현재 연결 상태")
                .font(.caption.weight(.black))
                .foregroundStyle(Color.white.opacity(0.68))

            Text(mode.badgeText)
                .font(.title2.weight(.black))
                .foregroundStyle(mode == .needsSetup ? .orange : Self.acidLime)

            if let maskedSavedKey {
                Text("저장된 키 (Keychain 암호화): \(maskedSavedKey)")
                    .font(.subheadline.weight(.bold))
                    .foregroundStyle(.white)
            } else if case .freeProxyServer(let url) = mode {
                Text("무료 장면 설명 서버: \(url.host ?? url.absoluteString)")
                    .font(.subheadline.weight(.bold))
                    .foregroundStyle(.white)
            } else {
                Text("평상시 보행 장애물·신호등·점자블록 안내는 설정 없이도 100% 무료 오프라인으로 작동해요. 화면을 길게 눌러 자세한 AI 장면 설명을 들으려면 아래 중 하나만 연결해 주세요.")
                    .font(.subheadline.weight(.semibold))
                    .foregroundStyle(Color.white.opacity(0.86))
            }

            if let feedbackMessage {
                Text(feedbackMessage)
                    .font(.subheadline.weight(.black))
                    .foregroundStyle(Self.pureBlack)
                    .padding(.horizontal, 12)
                    .padding(.vertical, 8)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(Self.acidLime)
                    .padding(.top, 4)
            }
        }
        .padding(18)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Self.cardFill)
    }

    private var personalKeyCard: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("1. 개인 Gemini API 키 연결 (횟수 무제한 · 추천)")
                .font(.headline.weight(.black))
                .foregroundStyle(.white)

            Text("본인 구글 계정으로 Google AI Studio 무료 키를 발급받아 붙여넣으면 서버 없이도 무제한 사용할 수 있어요. 키는 기기 보안 영역(Keychain)에만 암호화 저장돼요.")
                .font(.subheadline)
                .foregroundStyle(Color.white.opacity(0.80))

            Button {
                if let clip = UIPasteboard.general.string?.trimmingCharacters(in: .whitespacesAndNewlines),
                   !clip.isEmpty {
                    apiKeyDraft = clip
                    savePersonalKey(clip)
                } else {
                    feedbackMessage = "클립보드에 복사된 텍스트가 없어요. 키를 복사한 뒤 다시 눌러 주세요."
                }
            } label: {
                HStack {
                    Image(systemName: "doc.on.clipboard.fill")
                    Text("클립보드에서 API 키 바로 연결")
                    Spacer()
                }
                .font(.headline.weight(.black))
                .foregroundStyle(Self.pureBlack)
                .padding(.horizontal, 16)
                .frame(maxWidth: .infinity, minHeight: 54)
                .background(Self.acidLime)
            }
            .buttonStyle(.plain)
            .accessibilityHint("복사해 둔 Gemini API 키를 한 번의 탭으로 저장합니다.")

            SecureField("직접 입력 (예: AIzaSy...)", text: $apiKeyDraft)
                .textInputAutocapitalization(.never)
                .autocorrectionDisabled()
                .padding(14)
                .background(Color.white.opacity(0.08))
                .foregroundStyle(.white)

            HStack(spacing: 12) {
                Button {
                    savePersonalKey(apiKeyDraft)
                } label: {
                    Text("입력한 키 저장")
                        .font(.subheadline.weight(.black))
                        .foregroundStyle(.white)
                        .frame(maxWidth: .infinity, minHeight: 48)
                        .background(Color.white.opacity(0.16))
                }
                .buttonStyle(.plain)

                if maskedSavedKey != nil {
                    Button {
                        SceneQAConfigStore.deleteUserAPIKey()
                        maskedSavedKey = nil
                        apiKeyDraft = ""
                        feedbackMessage = "저장된 개인 API 키를 삭제했어요."
                        onSaved()
                    } label: {
                        Text("저장된 키 삭제")
                            .font(.subheadline.weight(.black))
                            .foregroundStyle(.white)
                            .frame(maxWidth: .infinity, minHeight: 48)
                            .background(Color.red.opacity(0.75))
                    }
                    .buttonStyle(.plain)
                }
            }

            Button {
                openURL(Self.aiStudioURL)
            } label: {
                HStack {
                    Text("Google AI Studio 무료 키 발급 페이지 열기")
                        .font(.subheadline.weight(.bold))
                    Spacer()
                    Image(systemName: "arrow.up.right")
                }
                .foregroundStyle(Self.acidLime)
                .padding(.top, 4)
            }
            .buttonStyle(.plain)
        }
        .padding(18)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Self.cardFill)
    }

    private var freeServerCard: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("2. 기본 무료 서버 주소 (키 없이 하루 15회 무료)")
                .font(.headline.weight(.black))
                .foregroundStyle(.white)

            Text("운영 중인 길눈 백엔드 서버 주소(예: https://api.example.com)가 있으면 API 키 없이 바로 사용할 수 있어요.")
                .font(.subheadline)
                .foregroundStyle(Color.white.opacity(0.80))

            TextField("https://...", text: $backendURLDraft)
                .keyboardType(.URL)
                .textInputAutocapitalization(.never)
                .autocorrectionDisabled()
                .padding(14)
                .background(Color.white.opacity(0.08))
                .foregroundStyle(.white)

            Button {
                SceneQAConfigStore.saveBackendURL(backendURLDraft)
                feedbackMessage = backendURLDraft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                    ? "서버 주소를 비웠어요."
                    : "기본 무료 서버 주소를 저장했어요."
                onSaved()
            } label: {
                Text("서버 주소 저장")
                    .font(.subheadline.weight(.black))
                    .foregroundStyle(.white)
                    .frame(maxWidth: .infinity, minHeight: 48)
                    .background(Color.white.opacity(0.16))
            }
            .buttonStyle(.plain)
        }
        .padding(18)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Self.cardFill)
    }

    private var usageTipCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("사용 방법")
                .font(.headline.weight(.black))
                .foregroundStyle(Self.acidLime)
            Text("• 보행 중이나 문자 읽기 중 화면 어디든 0.6초 길게 누르면 현재 앞 장면을 설명해 줘요.\n• Siri에게 \"길눈으로 앞 장면 설명해줘\"라고 말해도 바로 작동해요.")
                .font(.subheadline.weight(.semibold))
                .foregroundStyle(Color.white.opacity(0.88))
        }
        .padding(18)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Self.cardFill)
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
            feedbackMessage = "개인 Gemini API 키가 안전하게 연결되었어요!"
            onSaved()
        } else {
            feedbackMessage = "키 저장에 실패했어요. 다시 시도해 주세요."
        }
    }
}
