"""Build a deterministic 9:16 sidewalk-walking test video from `test_images/*.jpg`.

Each segment simulates walking forward along a real Korean sidewalk scene (smooth perspective
zoom toward the walking corridor at 15 fps) so automated E2E tests (`Tools/VideoSim/simulate.sh`
and iOS Simulator `-GilnunVideoFeed`) exercise multi-frame persistence, approach tracking,
31-class hazard detection (person, barricade, bollard, traffic_cone, movable_signage), and
speech cooldown/preemption without needing a live physical walk.

Usage:
    python scripts/make_sample_walk_video.py --out runs/sim_walk_sample.mp4
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "runs" / "error_analysis_sim" / "sim_walk_sample.mp4"

# (image_rel_path, duration_sec, start_zoom, end_zoom, focus_x_frac, focus_y_frac)
SEGMENTS = [
    # Bout 1: Approaching pedestrians directly ahead on the sidewalk
    ("test_images/Bbox_0165_MP_SEL_026018.jpg", 4.0, 1.00, 1.48, 0.52, 0.54),
    # Bout 2: Sidewalk barricade, bollard, pole, and movable signage
    ("test_images/Bbox_0151_MP_SEL_023054.jpg", 4.0, 1.00, 1.45, 0.45, 0.55),
    # Bout 3: Sidewalk with newly trained 31-class traffic_cone (라바콘) + bollard + pole
    ("test_images/Bbox_0170_MP_SEL_031192.jpg", 4.0, 1.05, 1.55, 0.36, 0.68),
    # Bout 4: Approaching movable_signage (입간판) and pedestrian
    ("test_images/Bbox_0221_MP_SEL_037129.jpg", 4.0, 1.00, 1.45, 0.44, 0.44),
    # Bout 5: Night-time Korean crosswalk with lit RED pedestrian signal across the street
    ("test_images/Bbox_0110_MP_SEL_013485.jpg", 4.0, 1.00, 1.18, 0.42, 0.36),
]


def portrait_crop(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    crop_w = min(w, round(h * 9 / 16))
    left = (w - crop_w) // 2
    return np.ascontiguousarray(image[:, left : left + crop_w])


def zoom_frame(portrait: np.ndarray, zoom: float, fx: float, fy: float, out_w: int, out_h: int) -> np.ndarray:
    h, w = portrait.shape[:2]
    win_w = w / zoom
    win_h = h / zoom
    cx = fx * w
    cy = fy * h
    x1 = max(0.0, min(w - win_w, cx - win_w / 2))
    y1 = max(0.0, min(h - win_h, cy - win_h / 2))
    patch = portrait[round(y1) : round(y1 + win_h), round(x1) : round(x1 + win_w)]
    return cv2.resize(patch, (out_w, out_h), interpolation=cv2.INTER_LINEAR)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a sample 9:16 walking video for automated E2E testing.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output .mp4 path.")
    parser.add_argument("--fps", type=int, default=15, help="Frames per second.")
    parser.add_argument("--width", type=int, default=540, help="Output portrait width.")
    parser.add_argument("--height", type=int, default=960, help="Output portrait height.")
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    raw_mp4 = args.out.with_suffix(".raw.mp4")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(raw_mp4), fourcc, float(args.fps), (args.width, args.height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for {raw_mp4}")

    total_frames = 0
    for rel_path, duration, z0, z1, fx, fy in SEGMENTS:
        src_path = REPO_ROOT / rel_path
        img = cv2.imread(str(src_path))
        if img is None:
            raise FileNotFoundError(f"Missing sample image: {src_path}")
        base = portrait_crop(img)
        n_frames = max(1, round(duration * args.fps))
        for i in range(n_frames):
            t = i / max(1, n_frames - 1)
            # Smooth walking acceleration curve + subtle 1.7 Hz step bobbing
            zoom = z0 + (z1 - z0) * t
            bob_y = min(0.95, max(0.05, fy + 0.004 * np.sin(2 * np.pi * 1.7 * (i / args.fps))))
            frame = zoom_frame(base, zoom, fx, bob_y, args.width, args.height)
            writer.write(frame)
            total_frames += 1

    writer.release()

    # Re-encode to H.264 if ffmpeg is available so QuickTime / AVFoundation / Preview play cleanly everywhere.
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        subprocess.run(
            [
                ffmpeg, "-y", "-loglevel", "error",
                "-i", str(raw_mp4),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(args.out),
            ],
            check=True,
        )
        raw_mp4.unlink(missing_ok=True)
    else:
        raw_mp4.replace(args.out)

    print(f"Wrote {total_frames} frames ({total_frames / args.fps:.1f}s @ {args.fps}fps, {args.width}x{args.height}) -> {args.out}")


if __name__ == "__main__":
    main()
