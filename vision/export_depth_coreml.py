"""Fetch and verify Apple's ANE-optimized Core ML Depth Anything V2 Small model for Gilnun iOS.

Source: https://huggingface.co/apple/coreml-depth-anything-v2-small (Apache-2.0)
Variant: `DepthAnythingV2SmallF16INT8.mlpackage` (FP16 activations + INT8 weights, ~25 MB,
Apple Neural Engine accelerated).

Run from the repository root:
    .venv/bin/python -m vision.export_depth_coreml
"""

from __future__ import annotations

import argparse
from pathlib import Path
import urllib.request

import coremltools as ct


HF_REPO = "apple/coreml-depth-anything-v2-small"
DEFAULT_VARIANT = "DepthAnythingV2SmallF16INT8.mlpackage"
DEFAULT_OUTPUT = Path("frontend/IOS_Swift/Gilnun/MonocularDepth.mlpackage")
PACKAGE_FILES = (
    "Manifest.json",
    "Data/com.apple.CoreML/model.mlmodel",
    "Data/com.apple.CoreML/weights/weight.bin",
)


def download_mlpackage(output_dir: Path, variant: str = DEFAULT_VARIANT) -> Path:
    for rel_path in PACKAGE_FILES:
        dst = output_dir / rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/{HF_REPO}/resolve/main/{variant}/{rel_path}"
        print(f"Downloading {url} -> {dst}")
        req = urllib.request.Request(url, headers={"User-Agent": "Gilnun-CoreML-Exporter/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, dst.open("wb") as out_f:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out_f.write(chunk)
    return output_dir


def inspect_mlpackage(package_dir: Path) -> dict[str, object]:
    spec = ct.utils.load_spec(str(package_dir / "Data/com.apple.CoreML/model.mlmodel"))
    inputs = [
        {
            "name": inp.name,
            "type": inp.type.WhichOneof("Type"),
            "width": inp.type.imageType.width if inp.type.WhichOneof("Type") == "imageType" else None,
            "height": inp.type.imageType.height if inp.type.WhichOneof("Type") == "imageType" else None,
            "colorSpace": inp.type.imageType.colorSpace if inp.type.WhichOneof("Type") == "imageType" else None,
        }
        for inp in spec.description.input
    ]
    outputs = [
        {
            "name": out.name,
            "type": out.type.WhichOneof("Type"),
            "width": out.type.imageType.width if out.type.WhichOneof("Type") == "imageType" else None,
            "height": out.type.imageType.height if out.type.WhichOneof("Type") == "imageType" else None,
            "arrayShape": list(out.type.multiArrayType.shape) if out.type.WhichOneof("Type") == "multiArrayType" else None,
        }
        for out in spec.description.output
    ]
    total_bytes = sum(f.stat().st_size for f in package_dir.rglob("*") if f.is_file())
    summary = {
        "path": str(package_dir),
        "size_mb": round(total_bytes / (1024 * 1024), 2),
        "inputs": inputs,
        "outputs": outputs,
    }
    print(f"Verified Core ML depth package: {summary}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and verify Apple Core ML Depth Anything V2 Small.")
    parser.add_argument("--variant", default=DEFAULT_VARIANT, help="Hugging Face .mlpackage variant name.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Destination .mlpackage directory.")
    parser.add_argument("--verify-only", action="store_true", help="Inspect an already-downloaded package.")
    args = parser.parse_args()

    if not args.verify_only:
        download_mlpackage(args.output, variant=args.variant)
    inspect_mlpackage(args.output)


if __name__ == "__main__":
    main()
