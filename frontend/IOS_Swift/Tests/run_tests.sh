#!/usr/bin/env bash
# Checks the iOS on-device pipeline on macOS:
#   - live-guidance Swift port vs. the Python backend (fixtures from guidance_fixtures.py)
#   - Core ML detector vs. PyTorch reference detections (detector_golden.json)
#   - Core ML monocular depth (Depth Anything V2 Small), LiDAR fusion, corridor & wall finder,
#     and generative contextual Korean NLG
# Requires Xcode command line tools and python3 (standard library only).
set -euo pipefail

TESTS_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$TESTS_DIR/../../.." && pwd)"
APP_DIR="$REPO_ROOT/frontend/IOS_Swift/Gilnun"
WORK_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR"' EXIT
export CLANG_MODULE_CACHE_PATH="$WORK_DIR/clang-module-cache"

python3 "$TESTS_DIR/guidance_fixtures.py" "$WORK_DIR/guidance_fixtures.json"
xcrun coremlcompiler compile "$APP_DIR/SidewalkDetector.mlpackage" "$WORK_DIR" > /dev/null
xcrun coremlcompiler compile "$APP_DIR/BrailleBlockModel.mlpackage" "$WORK_DIR" > /dev/null
xcrun coremlcompiler compile "$APP_DIR/MonocularDepth.mlpackage" "$WORK_DIR" > /dev/null

# Same isolation settings as the app target.
xcrun swiftc -swift-version 5 -default-isolation MainActor -O \
    "$APP_DIR/SceneDetection.swift" \
    "$APP_DIR/DepthMap.swift" \
    "$APP_DIR/CloseObstacle.swift" \
    "$APP_DIR/GroundDropOff.swift" \
    "$APP_DIR/MonocularDepthEstimator.swift" \
    "$APP_DIR/GenerativeGuidanceNarrator.swift" \
    "$APP_DIR/ApproachTracker.swift" \
    "$APP_DIR/WalkingSpeedEstimator.swift" \
    "$APP_DIR/CameraYawTracker.swift" \
    "$APP_DIR/GuidanceEngine.swift" \
    "$APP_DIR/SceneAnalyzer.swift" \
    "$APP_DIR/ObjectDetector.swift" \
    "$APP_DIR/BrailleBlockSegmenter.swift" \
    "$APP_DIR/PedestrianSignal.swift" \
    "$APP_DIR/CameraViewHealthMonitor.swift" \
    "$APP_DIR/LiveSpotTextReader.swift" \
    "$APP_DIR/NavigationLandmarkTracker.swift" \
    "$APP_DIR/GuidanceDecision.swift" \
    "$APP_DIR/VoiceGuidanceSettings.swift" \
    "$APP_DIR/PerformanceGovernor.swift" \
    "$APP_DIR/SpatialAudio.swift" \
    "$APP_DIR/ShortcutRouter.swift" \
    "$APP_DIR/SceneQAService.swift" \
    "$APP_DIR/VoiceQuestionRecognizer.swift" \
    "$APP_DIR/LiveOCRStatus.swift" \
    "$APP_DIR/LiveUIState.swift" \
    "$APP_DIR/DebugTraceRecorder.swift" \
    "$APP_DIR/FieldFeedbackRecorder.swift" \
    "$APP_DIR/LivePerceptionPipeline.swift" \
    "$APP_DIR/TextReadingCoordinator.swift" \
    "$APP_DIR/SceneQACoordinator.swift" \
    "$APP_DIR/OCRFrameAnalyzer.swift" \
    "$APP_DIR/TextStabilityTracker.swift" \
    "$APP_DIR/DuplicateTextSuppressor.swift" \
    "$APP_DIR/SpeechQueue.swift" \
    "$APP_DIR/FrameWatchdog.swift" \
    "$TESTS_DIR/GuidanceTests.swift" \
    "$TESTS_DIR/DetectorTests.swift" \
    "$TESTS_DIR/DepthTests.swift" \
    "$TESTS_DIR/ObstacleTests.swift" \
    "$TESTS_DIR/DropOffTests.swift" \
    "$TESTS_DIR/TextAimingTests.swift" \
    "$TESTS_DIR/BrailleTests.swift" \
    "$TESTS_DIR/SpeechQueueTests.swift" \
    "$TESTS_DIR/TrackingTests.swift" \
    "$TESTS_DIR/EgoMotionTests.swift" \
    "$TESTS_DIR/PedestrianSignalTests.swift" \
    "$TESTS_DIR/SpatialAudioAndHapticTests.swift" \
    "$TESTS_DIR/ShortcutRouterTests.swift" \
    "$TESTS_DIR/SceneQATests.swift" \
    "$TESTS_DIR/MonocularDepthAndNLGTests.swift" \
    "$TESTS_DIR/GuidanceDecisionTests.swift" \
    "$TESTS_DIR/PerformanceGovernorTests.swift" \
    "$TESTS_DIR/FieldFeedbackAndPipelineTests.swift" \
    "$TESTS_DIR/CameraViewHealthAndNMSTests.swift" \
    "$TESTS_DIR/SpotTextAndNavigationTests.swift" \
    "$TESTS_DIR/main.swift" \
    -o "$WORK_DIR/GilnunTests"

"$WORK_DIR/GilnunTests" \
    "$WORK_DIR/guidance_fixtures.json" \
    "$WORK_DIR/SidewalkDetector.mlmodelc" \
    "$TESTS_DIR/detector_golden.json" \
    "$REPO_ROOT" \
    "$WORK_DIR/BrailleBlockModel.mlmodelc" \
    "$TESTS_DIR/braille_golden.json" \
    "$WORK_DIR/MonocularDepth.mlmodelc"
