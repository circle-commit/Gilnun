import CoreImage
import Foundation

/// Tests the dual-mode Gemini AI Scene QA pipeline:
/// 1. Direct BYOK Gemini Interactions v1 request structure (`store: false`, `gemini-3.5-flash-lite`, sensor hint).
/// 2. Interactions v1 `steps -> model_output -> text` extraction & Korean TTS markdown stripping.
/// 3. Free Proxy Server `/ask-scene` round-trip (`X-Device-ID`, `remaining_daily_quota` badge, HTTP 429 Korean message).
/// 4. `SceneQAImageEncoder` upright `CIImage` -> resized JPEG encoding.
func runSceneQATests() {
    // 1. Connection mode priority: Personal Keychain BYOK outranks server URL; empty falls back to .needsSetup.
    let exampleServer = URL(string: "https://gilnun-api.example.com")!
    expect(
        SceneQAClient.currentMode(userAPIKey: "AIzaSyTest12345678", backendURL: exampleServer)
            == .personalAPIKey(masked: "AIza••••••5678"),
        "sceneQA mode: personal API key takes priority and masks middle characters"
    )
    expect(
        SceneQAClient.currentMode(userAPIKey: nil, backendURL: exampleServer)
            == .freeProxyServer(baseURL: exampleServer),
        "sceneQA mode: falls back to free proxy server when no personal key is stored"
    )
    expect(
        SceneQAClient.currentMode(userAPIKey: "   ", backendURL: nil) == .needsSetup,
        "sceneQA mode: reports .needsSetup when neither key nor server is configured"
    )

    // 2. Upright CIImage -> compact JPEG encoding
    let redFrame = CIImage(color: CIColor(red: 0.9, green: 0.2, blue: 0.1)).cropped(to: CGRect(x: 0, y: 0, width: 1080, height: 1920))
    let jpeg = SceneQAImageEncoder.encodeJPEG(frame: redFrame, maxLongSide: 512, compressionQuality: 0.75)
    expect(jpeg != nil && (jpeg?.count ?? 0) > 200, "sceneQA encoder: produces non-empty JPEG bytes")
    if let jpeg, jpeg.count >= 2 {
        expect(jpeg[0] == 0xFF && jpeg[1] == 0xD8, "sceneQA encoder: valid JPEG SOI header 0xFFD8")
    }

    // 3. Direct BYOK Interactions v1 request building & privacy (`store == false`)
    let sampleBytes = jpeg ?? Data([0xFF, 0xD8, 0xFF, 0xD9])
    if let req = try? SceneQAClient.buildDirectInteractionsRequest(
        jpegData: sampleBytes,
        apiKey: "AIzaSyUnitKey9999",
        question: "앞에 출입문이 어디 있어?",
        detectorHint: "온디바이스 주요 감지: 정면 사람 2.1m"
    ),
       let bodyData = req.httpBody,
       let json = (try? JSONSerialization.jsonObject(with: bodyData)) as? [String: Any] {
        expect(req.url?.absoluteString == "https://generativelanguage.googleapis.com/v1/interactions", "sceneQA direct: v1 interactions URL")
        expect(req.value(forHTTPHeaderField: "x-goog-api-key") == "AIzaSyUnitKey9999", "sceneQA direct: x-goog-api-key header")
        expect(req.value(forHTTPHeaderField: "Api-Revision") == "2026-05-20", "sceneQA direct: sends Api-Revision 2026-05-20 header")
        expect((json["model"] as? String) == "gemini-3.5-flash-lite", "sceneQA direct: uses current gemini-3.5-flash-lite model")
        expect((json["store"] as? Bool) == false, "sceneQA direct: store=false privacy-by-default")
        if let inputs = json["input"] as? [[String: Any]], inputs.count == 2 {
            expect((inputs[0]["type"] as? String) == "image" && (inputs[0]["mime_type"] as? String) == "image/jpeg", "sceneQA direct: inline JPEG image block")
            let promptText = (inputs[1]["text"] as? String) ?? ""
            expect(promptText.contains("정면 사람 2.1m") && promptText.contains("앞에 출입문이 어디 있어?"), "sceneQA direct: embeds sensor hint and user question")
        } else {
            expect(false, "sceneQA direct: expected 2 input content items")
        }
    } else {
        expect(false, "sceneQA direct: failed to build request")
    }

    // 4. Async round-trip tests (BYOK direct + Free proxy server + 429 daily quota message)
    let sem = DispatchSemaphore(value: 0)
    nonisolated(unsafe) var byokResult: SceneQAResult?
    nonisolated(unsafe) var proxyResult: SceneQAResult?
    nonisolated(unsafe) var quotaErrorText: String?

    Task.detached {
        let byokClient = SceneQAClient { request in
            let payload: [String: Any] = [
                "id": "v1_mock",
                "model": "gemini-3.5-flash-lite",
                "status": "completed",
                "steps": [
                    ["type": "thought", "signature": "sig"],
                    [
                        "type": "model_output",
                        "content": [
                            ["type": "text", "text": "**정면 2미터 앞**에 유리 출입문이 있어요.\n- 오른쪽 손잡이를 당겨 주세요."]
                        ],
                    ],
                ],
            ]
            let data = try JSONSerialization.data(withJSONObject: payload)
            let http = HTTPURLResponse(url: request.url!, statusCode: 200, httpVersion: nil, headerFields: nil)!
            return (data, http)
        }
        byokResult = try? await byokClient.describeScene(
            jpegData: sampleBytes,
            detectorHint: "정면 기둥 1.8m",
            userAPIKey: "AIzaSyPersonalKey1234",
            backendURL: nil,
            deviceID: "test-device"
        )

        let proxyClient = SceneQAClient { request in
            let payload: [String: Any] = [
                "answer": "정면 횡단보도 건너편에 약국이 보여요.",
                "model": "gemini-3.5-flash-lite",
                "source": "server_free_tier",
                "remaining_daily_quota": 14,
                "daily_limit": 15,
            ]
            let data = try JSONSerialization.data(withJSONObject: payload)
            let http = HTTPURLResponse(url: request.url!, statusCode: 200, httpVersion: nil, headerFields: nil)!
            return (data, http)
        }
        proxyResult = try? await proxyClient.describeScene(
            jpegData: sampleBytes,
            userAPIKey: nil,
            backendURL: URL(string: "https://gilnun-api.example.com"),
            deviceID: "test-device-uuid"
        )

        let quotaClient = SceneQAClient { request in
            let payload: [String: Any] = [
                "detail": "오늘 기본 무료 AI 장면 설명 15회를 모두 사용했어요. 설정에서 개인 Gemini API 키를 연결하면 횟수 제한 없이 계속 사용할 수 있어요."
            ]
            let data = try JSONSerialization.data(withJSONObject: payload)
            let http = HTTPURLResponse(url: request.url!, statusCode: 429, httpVersion: nil, headerFields: nil)!
            return (data, http)
        }
        do {
            _ = try await quotaClient.describeScene(
                jpegData: sampleBytes,
                userAPIKey: nil,
                backendURL: URL(string: "https://gilnun-api.example.com"),
                deviceID: "test-device-uuid"
            )
        } catch let err as SceneQAClientError {
            quotaErrorText = err.koreanMessage
        } catch {}

        sem.signal()
    }
    _ = sem.wait(timeout: .now() + 5.0)

    expect(
        byokResult?.answer == "정면 2미터 앞에 유리 출입문이 있어요. 오른쪽 손잡이를 당겨 주세요."
            && byokResult?.usedPersonalKey == true
            && byokResult?.quotaSummaryBadge == "개인 API 키 · 무제한",
        "sceneQA BYOK round-trip: cleans markdown and reports unlimited personal key badge"
    )
    expect(
        proxyResult?.answer == "정면 횡단보도 건너편에 약국이 보여요."
            && proxyResult?.usedPersonalKey == false
            && proxyResult?.quotaSummaryBadge == "오늘 무료 14/15회 남음",
        "sceneQA proxy round-trip: parses server answer and remaining daily free quota badge"
    )
    expect(
        quotaErrorText?.contains("개인 Gemini API 키") == true,
        "sceneQA proxy 429: surfaces Korean BYOK upgrade message when daily free limit is reached"
    )

    // 5. Instant On-Device Scene Summarizer (zero-setup & offline fallback) + automatic model fallback
    let carCenter = SceneDetection(
        label: "car",
        koreanLabel: "차량",
        confidence: 0.88,
        bbox: BoundingBox(x1: 420, y1: 720, x2: 680, y2: 1120),
        frameWidth: 1080,
        position: .center,
        areaRatio: 0.05,
        verticalRatio: 0.58,
        distanceMeters: 4.2
    )
    let signRight = SceneDetection(
        label: "movable_signage",
        koreanLabel: "입간판",
        confidence: 0.77,
        bbox: BoundingBox(x1: 790, y1: 680, x2: 1040, y2: 1420),
        frameWidth: 1080,
        position: .right,
        areaRatio: 0.09,
        verticalRatio: 0.74,
        distanceMeters: 2.1
    )
    let offlineSummary = OnDeviceSceneSummarizer.summarize(
        detections: [carCenter, signRight],
        signalState: .red,
        dropOff: nil,
        hasBraille: true,
        signTexts: ["24시 약국"],
        includeSetupTip: true
    )
    expect(
        offlineSummary.contains("빨간불")
            && offlineSummary.contains("정면에 차량")
            && offlineSummary.contains("오른쪽에 입간판")
            && offlineSummary.contains("점자블록")
            && offlineSummary.contains("24시 약국")
            && offlineSummary.contains("설정 버튼"),
        "sceneQA offline summarizer: combines multi-object directions, signal, braille, OCR sign text, and setup tip: \(offlineSummary)"
    )

    let fallbackSem = DispatchSemaphore(value: 0)
    nonisolated(unsafe) var fallbackResult: SceneQAResult?
    Task.detached {
        let fallbackClient = SceneQAClient { request in
            if request.url?.absoluteString.contains("/v1/interactions") == true {
                let http = HTTPURLResponse(url: request.url!, statusCode: 404, httpVersion: nil, headerFields: nil)!
                return (Data("{\"error\":\"not found\"}".utf8), http)
            }
            let payload: [String: Any] = [
                "id": "v1beta_fallback",
                "model": "gemini-helium",
                "outputs": [
                    ["type": "text", "text": "정면에 차량과 오른쪽에 입간판이 있어요."]
                ],
            ]
            let data = try JSONSerialization.data(withJSONObject: payload)
            let http = HTTPURLResponse(url: request.url!, statusCode: 200, httpVersion: nil, headerFields: nil)!
            return (data, http)
        }
        fallbackResult = try? await fallbackClient.describeScene(
            jpegData: sampleBytes,
            userAPIKey: "AIzaSyFallbackKey9999",
            backendURL: nil,
            deviceID: "test-device"
        )
        fallbackSem.signal()
    }
    _ = fallbackSem.wait(timeout: .now() + 5.0)
    expect(
        fallbackResult?.answer == "정면에 차량과 오른쪽에 입간판이 있어요."
            && fallbackResult?.model == "gemini-helium",
        "sceneQA BYOK fallback: retries with gemini-helium on v1beta when primary v1 model returns 404"
    )

    // 6. VoiceQuestionNormalizer & VoiceEndpointDetector (Push-to-Talk hold vs hands-free 1.25s silence)
    expect(VoiceQuestionNormalizer.clean("  음... ") == nil, "voice normalizer: drops hesitation filler '음'")
    expect(VoiceQuestionNormalizer.clean(" 어 ") == nil, "voice normalizer: drops hesitation filler '어'")
    expect(
        VoiceQuestionNormalizer.clean("  앞에 있는 가게 이름이 뭐야?  ") == "앞에 있는 가게 이름이 뭐야?",
        "voice normalizer: trims whitespace and preserves Korean question"
    )

    var endpoint = VoiceEndpointDetector(silenceFinalizeDuration: 1.25, noSpeechTimeout: 5.0, maxRecordingDuration: 9.0)
    endpoint.start(at: 100.0)
    expect(endpoint.evaluate(at: 101.0, isHoldingButton: false) == .keepListening, "voice endpoint: waits for speech")
    endpoint.observeTranscript("신호등 무슨", isFinal: false, at: 101.2)
    endpoint.observeTranscript("신호등 무슨 불이야", isFinal: false, at: 101.8)
    // While holding PTT button, pausing for 2.0s must NOT prematurely submit
    expect(endpoint.evaluate(at: 103.8, isHoldingButton: true) == .keepListening, "voice endpoint: keeps listening while finger holds PTT")
    // Once finger is released (or in hands-free mode), 1.25s after last transcript change finalizes
    expect(
        endpoint.evaluate(at: 103.2, isHoldingButton: false) == .finalizeWithQuestion("신호등 무슨 불이야"),
        "voice endpoint: finalizes after 1.25s silence once released"
    )

    var silentEndpoint = VoiceEndpointDetector(silenceFinalizeDuration: 1.25, noSpeechTimeout: 5.0, maxRecordingDuration: 9.0)
    silentEndpoint.start(at: 200.0)
    expect(silentEndpoint.evaluate(at: 205.1, isHoldingButton: false) == .finishWithoutQuestion, "voice endpoint: times out cleanly when no speech arrives")

    // 7. Question-aware offline answering (`OnDeviceSceneSummarizer.classifyIntent` & `answerQuestion`)
    expect(
        OnDeviceSceneSummarizer.classifyIntent(for: "지금 신호등 무슨 불이야?") == .signal,
        "question intent: classifies crosswalk signal query"
    )
    expect(
        OnDeviceSceneSummarizer.classifyIntent(for: "앞에 간판에 뭐라고 적혀 있어?") == .textOrSign,
        "question intent: classifies sign OCR query"
    )
    expect(
        OnDeviceSceneSummarizer.classifyIntent(for: "어느 쪽으로 비켜 가면 돼?") == .clearPathOrDirection,
        "question intent: classifies corridor bypass query"
    )

    let signalAns = OnDeviceSceneSummarizer.answerQuestion(
        question: "신호등 무슨 불이야?",
        detections: [carCenter],
        signalState: .red
    )
    expect(signalAns.contains("빨간불") && signalAns.contains("기다려"), "question answer: red signal direct answer: \(signalAns)")

    let signAns = OnDeviceSceneSummarizer.answerQuestion(
        question: "간판에 뭐라고 써 있어?",
        detections: [],
        signTexts: ["스타벅스", "아메리카노 4500원"]
    )
    expect(signAns.contains("스타벅스") && signAns.contains("4500원"), "question answer: reads sign OCR texts: \(signAns)")

    let benchRight = SceneDetection(
        label: "bench",
        koreanLabel: "벤치",
        confidence: 0.81,
        bbox: BoundingBox(x1: 780, y1: 700, x2: 1020, y2: 1180),
        frameWidth: 1080,
        position: .right,
        areaRatio: 0.06,
        verticalRatio: 0.62,
        distanceMeters: 2.3
    )
    let foundBenchAns = OnDeviceSceneSummarizer.answerQuestion(
        question: "근처에 앉을 벤치 있어?",
        detections: [carCenter, benchRight]
    )
    expect(
        foundBenchAns.contains("오른쪽") && foundBenchAns.contains("2.3미터") && foundBenchAns.contains("벤치가"),
        "question answer: reports specific target direction, distance, and josa: \(foundBenchAns)"
    )

    let missingBenchAns = OnDeviceSceneSummarizer.answerQuestion(
        question: "벤치 있어?",
        detections: [carCenter]
    )
    expect(
        missingBenchAns.contains("벤치나 의자가 감지되지 않았어요"),
        "question answer: reports absent target cleanly: \(missingBenchAns)"
    )

    let corridor = DepthCorridorProfile(
        leftClearMeters: 1.3,
        centerClearMeters: 1.5,
        rightClearMeters: 3.8,
        safeBypass: .right,
        unclassifiedBarrier: nil
    )
    let pathAns = OnDeviceSceneSummarizer.answerQuestion(
        question: "어느 쪽 길이 열려 있어?",
        detections: [carCenter],
        corridorProfile: corridor
    )
    expect(
        pathAns.contains("오른쪽 통로가 약 3.8미터 열려"),
        "question answer: reports open depth corridor meters: \(pathAns)"
    )
}
