#!/usr/bin/env bash
# Turnkey Automated End-to-End Test Runner for Gilnun (macOS):
#   1. Generates a deterministic 9:16 sidewalk-walking video (if needed).
#   2. Runs headless Core ML + Swift guidance simulation & assertions (`VideoSim/simulate.sh`).
#   3. Builds & launches `Gilnun.app` inside the iOS Simulator with `-GilnunVideoFeed` and
#      captures live UI screenshots across multiple walking scenes.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="${1:-$REPO_ROOT/runs/error_analysis_sim}"
mkdir -p "$OUT_DIR"

PYTHON="$REPO_ROOT/.venv/bin/python3"
if [ ! -x "$PYTHON" ]; then
    PYTHON="python3"
fi

VIDEO="$OUT_DIR/sim_walk_sample.mp4"
if [ ! -f "$VIDEO" ] && "$PYTHON" -c "import cv2" 2>/dev/null; then
    echo "=== [1/3] Generating sample sidewalk-walking video ==="
    "$PYTHON" "$REPO_ROOT/scripts/make_sample_walk_video.py" --out "$VIDEO"
fi

echo "=== [2/3] Running headless Core ML + Swift Guidance E2E Video Simulation ==="
"$REPO_ROOT/frontend/IOS_Swift/Tools/VideoSim/simulate.sh" "$VIDEO" \
    --scene-cuts 4,8,12,16 \
    --out-video "$OUT_DIR/sim_walk_annotated.mp4" \
    --out-json "$OUT_DIR/sim_walk_report.json" \
    --expect-classes person,bollard,barricade,car,pole,traffic_light \
    --min-speeches 4

echo ""
echo "=== [3/3] Running Live iOS Simulator UI + Virtual Camera E2E Verification ==="
SIM_UDID="$(xcrun simctl list devices available -j | "$PYTHON" -c '
import json, sys
data = json.load(sys.stdin)
candidates = []
for runtime, devs in data.get("devices", {}).items():
    if "iOS" not in runtime:
        continue
    for d in devs:
        if d.get("isAvailable") and "iPhone" in d.get("name", ""):
            candidates.append((1 if d.get("state") == "Booted" else 0, "Pro" in d.get("name", ""), d["udid"], d["name"]))
if not candidates:
    sys.exit(1)
candidates.sort(reverse=True)
print(candidates[0][2])
')"

echo "Target iOS Simulator UDID: $SIM_UDID"
xcrun simctl boot "$SIM_UDID" 2>/dev/null || true
xcrun simctl bootstatus "$SIM_UDID" -b

DERIVED_DATA="${TMPDIR:-/tmp}/GilnunSimDerivedData"
APP_PATH="$DERIVED_DATA/Build/Products/Debug-iphonesimulator/Gilnun.app"
# macOS's nightly TMPDIR cleaner can purge untouched weight.bin files inside cached .mlmodelc bundles
# without touching the parent directory timestamp; evict incomplete .mlmodelc outputs before building.
if [ -d "$APP_PATH" ]; then
    if [ ! -f "$APP_PATH/BrailleBlockModel.mlmodelc/weights/weight.bin" ] \
        || [ ! -f "$APP_PATH/MonocularDepth.mlmodelc/weights/weight.bin" ] \
        || [ ! -f "$APP_PATH/SidewalkDetector.mlmodelc/model0/weights/weight.bin" ]; then
        rm -rf "$DERIVED_DATA"
    fi
fi

xcodebuild build \
    -project "$REPO_ROOT/frontend/IOS_Swift/Gilnun.xcodeproj" \
    -scheme Gilnun \
    -configuration Debug \
    -destination "id=$SIM_UDID" \
    -derivedDataPath "$DERIVED_DATA" \
    CODE_SIGNING_ALLOWED=NO \
    -quiet
xcrun simctl install "$SIM_UDID" "$APP_PATH"
xcrun simctl terminate "$SIM_UDID" com.minhui.Gilnun 2>/dev/null || true

SIMCTL_CHILD_GILNUN_VIDEO_FEED="$VIDEO" xcrun simctl launch "$SIM_UDID" com.minhui.Gilnun \
    -GilnunVideoFeed "$VIDEO"

echo "Waiting for Core ML warm-up and virtual camera feed start..."
READY=0
for _ in $(seq 1 80); do
    if xcrun simctl spawn "$SIM_UDID" log show --last 8s --style compact --predicate 'process == "Gilnun"' 2>/dev/null \
        | grep -q "\[GilnunSim\] Streaming virtual camera feed"; then
        READY=1
        break
    fi
    sleep 0.5
done

if [ "$READY" -ne 1 ]; then
    echo "[FAIL] Simulator did not start virtual camera feed within 40s" >&2
    exit 1
fi

# Capture live UI across 4 distinct walking & crosswalk scenes (20s reel: 0-4, 4-8, 8-12, 12-16, 16-20s)
sleep 2.2
xcrun simctl io "$SIM_UDID" screenshot "$OUT_DIR/sim_screen_1_pedestrian.png"
sleep 4.0
xcrun simctl io "$SIM_UDID" screenshot "$OUT_DIR/sim_screen_2_barricade.png"
sleep 7.2
xcrun simctl io "$SIM_UDID" screenshot "$OUT_DIR/sim_screen_3_traffic_cone.png"
sleep 3.2
xcrun simctl io "$SIM_UDID" screenshot "$OUT_DIR/sim_screen_4_red_signal.png"

# Verify on-demand AI Scene Description card & instant offline scene summary
xcrun simctl openurl "$SIM_UDID" "gilnun://describe"
sleep 1.5
xcrun simctl io "$SIM_UDID" screenshot "$OUT_DIR/sim_screen_5_ai_scene.png"

# Verify custom spoken question Q&A (`질문 · "신호등 무슨 불이야"`)
xcrun simctl openurl "$SIM_UDID" "gilnun://ask?q=%EC%8B%A0%ED%98%B8%EB%93%B1%20%EB%AC%B4%EC%8A%A8%20%EB%B6%88%EC%9D%B4%EC%95%BC"
sleep 1.4
xcrun simctl io "$SIM_UDID" screenshot "$OUT_DIR/sim_screen_7_voice_question.png"

# Verify 1-tap 3-second field false-positive / false-negative capture & tag pill bar
xcrun simctl openurl "$SIM_UDID" "gilnun://report"
sleep 1.0
xcrun simctl io "$SIM_UDID" screenshot "$OUT_DIR/sim_screen_6_field_report.png"

LOG_FILE="$OUT_DIR/simulator_console.log"
xcrun simctl spawn "$SIM_UDID" log show --last 25s --style compact --predicate 'process == "Gilnun"' 2>/dev/null \
    | grep "\[GilnunSim\]" > "$LOG_FILE" || true

echo ""
echo "--- Captured iOS Simulator Live Detections & Spoken Guidance ---"
grep "\[GilnunSim\] GUIDE" "$LOG_FILE" || cat "$LOG_FILE"
if ! grep -q "\[GilnunSim\] GUIDE" "$LOG_FILE"; then
    echo "[FAIL] Expected at least one live Korean guidance utterance in Simulator logs" >&2
    exit 1
fi

echo ""
echo "--- Verifying Voice Urgency <-> GuidanceDecision Screen Tone Invariants ---"
grep "\[GilnunSim\] DECISION" "$LOG_FILE" || true
"$PYTHON" - "$LOG_FILE" << 'PYEOF'
import re, sys
log_text = open(sys.argv[1], encoding="utf-8", errors="replace").read()
rows = re.findall(r"\[GilnunSim\] DECISION action=(\S+) reason=(\S+) tone=(\d+) urgency=(\S+) stopWarning=(\d+)", log_text)
if not rows:
    print("[FAIL] Expected [GilnunSim] DECISION entries in simulator_console.log", file=sys.stderr)
    sys.exit(1)
for action, reason, tone_s, urgency, stop_s in rows:
    tone = int(tone_s)
    stop_w = int(stop_s)
    if stop_w == 1 and tone < 3:
        print(f"[FAIL] stopWarning=1 rendered non-stop tone={tone} ({action}/{reason})", file=sys.stderr)
        sys.exit(1)
    if urgency in ("high", "critical") and tone == 0:
        print(f"[FAIL] urgent speech ({urgency}) rendered calm tone=0 ({action}/{reason})", file=sys.stderr)
        sys.exit(1)
print(f"[OK] Verified {len(rows)} live DECISION frames with 0 voice/screen mismatches.")
PYEOF

xcrun simctl terminate "$SIM_UDID" com.minhui.Gilnun 2>/dev/null || true

echo ""
echo "[PASS] Simulator E2E verification succeeded!"
echo "  - Annotated video: $OUT_DIR/sim_walk_annotated.mp4"
echo "  - JSON report:     $OUT_DIR/sim_walk_report.json"
echo "  - Screenshots:     $OUT_DIR/sim_screen_1_pedestrian.png, sim_screen_2_barricade.png, sim_screen_3_traffic_cone.png, sim_screen_4_red_signal.png"
