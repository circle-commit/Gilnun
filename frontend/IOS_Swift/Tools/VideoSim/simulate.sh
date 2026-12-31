#!/usr/bin/env bash
# End-to-End Core ML + Swift guidance video simulator for Gilnun.
# Usage:
#   frontend/IOS_Swift/Tools/VideoSim/simulate.sh [video.mp4] [--out-video out.mp4] [--out-json report.json] [--expect-classes person,bollard,traffic_cone]
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$HERE/../../../.." && pwd)"
APP_DIR="$REPO_ROOT/frontend/IOS_Swift/Gilnun"
CACHE_DIR="${TMPDIR:-/tmp}/gilnun-videosim-cache"
mkdir -p "$CACHE_DIR"

# Recompile Core ML packages when missing, partially cleaned from TMPDIR, or modified
for PKG in SidewalkDetector BrailleBlockModel MonocularDepth; do
    SRC_PKG="$APP_DIR/$PKG.mlpackage"
    DST_MLMODELC="$CACHE_DIR/$PKG.mlmodelc"
    if [ ! -f "$DST_MLMODELC/coremldata.bin" ] || [ ! -f "$DST_MLMODELC/model.mil" ] || [ "$SRC_PKG/Data/com.apple.CoreML/weights/weight.bin" -nt "$DST_MLMODELC/coremldata.bin" ]; then
        rm -rf "$DST_MLMODELC"
        xcrun coremlcompiler compile "$SRC_PKG" "$CACHE_DIR" > /dev/null
    fi
done

STAMP="$(cat "$APP_DIR/SceneDetection.swift" "$APP_DIR/DepthMap.swift" "$APP_DIR/CloseObstacle.swift" "$APP_DIR/GroundDropOff.swift" \
    "$APP_DIR/MonocularDepthEstimator.swift" "$APP_DIR/SceneQAService.swift" "$APP_DIR/GenerativeGuidanceNarrator.swift" \
    "$APP_DIR/ApproachTracker.swift" "$APP_DIR/WalkingSpeedEstimator.swift" "$APP_DIR/CameraYawTracker.swift" \
    "$APP_DIR/GuidanceEngine.swift" "$APP_DIR/SceneAnalyzer.swift" "$APP_DIR/ObjectDetector.swift" \
    "$APP_DIR/BrailleBlockSegmenter.swift" "$APP_DIR/PedestrianSignal.swift" "$APP_DIR/CameraViewHealthMonitor.swift" "$APP_DIR/LiveSpotTextReader.swift" "$APP_DIR/NavigationLandmarkTracker.swift" "$APP_DIR/GuidanceDecision.swift" "$APP_DIR/VoiceGuidanceSettings.swift" "$APP_DIR/PerformanceGovernor.swift" "$APP_DIR/SpatialAudio.swift" "$APP_DIR/SpeechQueue.swift" "$HERE/main.swift" | shasum | cut -c1-12)"
BIN="$CACHE_DIR/gilnun-videosim-$STAMP"

if [ ! -x "$BIN" ]; then
    xcrun swiftc -swift-version 5 -default-isolation MainActor -O \
        "$APP_DIR/SceneDetection.swift" \
        "$APP_DIR/DepthMap.swift" \
        "$APP_DIR/CloseObstacle.swift" \
        "$APP_DIR/GroundDropOff.swift" \
        "$APP_DIR/MonocularDepthEstimator.swift" \
        "$APP_DIR/SceneQAService.swift" \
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
        "$APP_DIR/SpeechQueue.swift" \
        "$HERE/main.swift" \
        -o "$BIN"
fi

VIDEO_ARG="${1:-$REPO_ROOT/runs/error_analysis_sim/sim_walk_sample.mp4}"
if [ $# -gt 0 ]; then
    shift
fi

if [ ! -f "$VIDEO_ARG" ]; then
    echo "Sample video not found at $VIDEO_ARG; generating natively via AVFoundation from test_images..."
    "$BIN" --make-sample "$VIDEO_ARG" --repo-root "$REPO_ROOT"
fi

exec "$BIN" \
    --video "$VIDEO_ARG" \
    --detector "$CACHE_DIR/SidewalkDetector.mlmodelc" \
    --braille "$CACHE_DIR/BrailleBlockModel.mlmodelc" \
    --depth "$CACHE_DIR/MonocularDepth.mlmodelc" \
    "$@"
