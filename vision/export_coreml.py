"""Export the trained sidewalk YOLO model to Core ML for the iOS app.

Run from the repository root on macOS (requires ultralytics and coremltools):
    python -m vision.export_coreml

The exported model includes Apple's NMS pipeline, so the app receives
per-box class confidences and normalized xywh coordinates directly.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
from ultralytics import YOLO


DEFAULT_WEIGHTS = Path("runs/sidewalk/yolo26m_34c_v4/weights/best.pt")
DEFAULT_OUTPUT = Path("frontend/IOS_Swift/Gilnun/SidewalkDetector.mlpackage")

# The app analyzes upright portrait frames (1080x1920). A 960x544 (height x width)
# input is exactly what PyTorch rect inference uses for that aspect ratio at
# imgsz=960, preserving 2.125x more detail for distant small sidewalk hazards.
DEFAULT_IMGSZ = (960, 544)


def _patch_coremltools_numpy2_cast() -> None:
    """Work around coremltools calling int()/bool()/float() on 1-element 1D NumPy 2.x arrays."""

    try:
        from coremltools.converters.mil import Builder as mb
        from coremltools.converters.mil.frontend.torch import ops as torch_ops
    except ImportError:
        return

    orig_cast = getattr(torch_ops, "_cast", None)
    if orig_cast is None or getattr(orig_cast, "_numpy2_patched", False):
        return

    def _safe_cast(context, node, dtype, dtype_name):
        inputs = torch_ops._get_inputs(context, node, expected=1)
        x = inputs[0]
        if (
            x.can_be_folded_to_const()
            and isinstance(x.val, np.ndarray)
            and x.val.ndim > 0
            and x.val.size == 1
        ):
            res = mb.const(val=dtype(x.val.item()), name=node.name)
            context.add(res, node.name)
            return
        return orig_cast(context, node, dtype, dtype_name)

    _safe_cast._numpy2_patched = True  # type: ignore[attr-defined]
    torch_ops._cast = _safe_cast


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export the sidewalk YOLO model to Core ML.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="Path to best.pt.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Destination .mlpackage path.")
    parser.add_argument(
        "--imgsz",
        type=int,
        nargs=2,
        default=DEFAULT_IMGSZ,
        metavar=("HEIGHT", "WIDTH"),
        help="Model input size. Both values must be multiples of 32.",
    )
    return parser.parse_args()


def export() -> None:
    args = parse_args()
    if not args.weights.exists():
        raise FileNotFoundError(f"YOLO checkpoint not found: {args.weights}")

    _patch_coremltools_numpy2_cast()
    model = YOLO(str(args.weights))
    exported = Path(model.export(format="coreml", imgsz=list(args.imgsz), nms=True))

    if args.output.exists():
        shutil.rmtree(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(exported), str(args.output))
    print(f"Core ML model written to: {args.output}")


if __name__ == "__main__":
    export()
