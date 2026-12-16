#!/bin/sh
# Builds the trace replay against the app's own sources and runs it.
#   replay.sh <trace.jsonl> [--ground ground.json] [--speed replayed|recorded|none] [--verbose] [--csv out.csv]
# SRC=<folder with the app's Swift files> to replay a variant (default: the repo's Gilnun/).
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
SRC=${SRC:-$HERE/../../Gilnun}
# One binary per set of sources, so replaying a variant never reuses another build.
STAMP=$( (echo "$SRC"; cat "$SRC"/*.swift "$HERE"/*.swift) | shasum | cut -c1-12)
BIN=${BIN:-${TMPDIR:-/tmp}/gilnun-replay-$STAMP}
FILES="SceneDetection DepthMap CloseObstacle ApproachTracker WalkingSpeedEstimator CameraYawTracker GuidanceEngine SceneAnalyzer SpeechQueue"
NEED=0
[ -x "$BIN" ] || NEED=1
for f in $FILES; do [ "$SRC/$f.swift" -nt "$BIN" ] && NEED=1; done
for f in main TraceJSON; do [ "$HERE/$f.swift" -nt "$BIN" ] && NEED=1; done
if [ $NEED = 1 ]; then
  # Same isolation settings as the app target (see Tests/run_tests.sh).
  xcrun swiftc -swift-version 5 -default-isolation MainActor -O $(for f in $FILES; do echo "$SRC/$f.swift"; done) "$HERE/TraceJSON.swift" "$HERE/main.swift" -o "$BIN"
fi
exec "$BIN" "$@"
