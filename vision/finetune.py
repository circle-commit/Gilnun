"""Fast head-preserving fine-tuning of the sidewalk YOLO11m detector (optimized for Colab GPUs).

Unlike starting from COCO `yolo11m.pt` (40 epochs, ~15h), this script:
1. Warm-starts from the trained 28-class sidewalk checkpoint (`runs/sidewalk/yolo11m_sidewalk/weights/best.pt`).
2. When `data.yaml` has more classes (e.g. 31 classes adding `traffic_cone`, `trash`, `trash_bin`),
   builds a new `DetectionModel` with `nc=31`, copies 100% of backbone + neck + box regression
   weights, AND copies rows `0..27` of the final classification conv layers (`cv3` / `one2one_cv3`)
   so the model retains its 92.5% recall on the original 28 classes at step 0.
3. Auto-selects the largest safe batch size for the assigned Colab GPU (A100 80GB -> 128,
   A100 40GB -> 64, L4 24GB -> 32, T4 15GB -> 16) unless `--batch` is specified.
4. Runs an optional short backbone-frozen head warmup (`--head-warmup-epochs 2`) so new class
   logits settle before full-network cosine fine-tuning (`--epochs 12`), saving checkpoints to
   Google Drive every epoch and automatically resuming if interrupted.

Run from the repository root:
    python -m vision.finetune \
        --data datasets/colab_finetune/data_finetune.yaml \
        --project /content/drive/MyDrive/gilnun_sidewalk \
        --name yolo11m_31c
"""

from __future__ import annotations

import argparse
import copy
import os
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel

from vision.device import default_device


DEFAULT_BASE_WEIGHTS = Path("runs/sidewalk/yolo11m_sidewalk/weights/best.pt")
DEFAULT_DATA = Path("datasets/colab_finetune/data_finetune.yaml")
DEFAULT_PROJECT = Path("runs/sidewalk")
DEFAULT_NAME = "yolo11m_finetune"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune the sidewalk YOLO11m detector with head preservation.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_BASE_WEIGHTS, help="Trained 28-class best.pt.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Target YOLO data.yaml (28 or 31 classes).")
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT, help="Output project folder (e.g. Drive path).")
    parser.add_argument("--name", default=DEFAULT_NAME, help="Run name under --project.")
    parser.add_argument("--epochs", type=int, default=12, help="Full-network fine-tuning epochs.")
    parser.add_argument(
        "--head-warmup-epochs",
        type=int,
        default=2,
        help="Backbone-frozen warmup epochs when new classes are added (0 to skip).",
    )
    parser.add_argument("--imgsz", type=int, default=960, help="Training image size.")
    parser.add_argument(
        "--batch",
        type=int,
        default=0,
        help="Batch size (0 = auto-detect from GPU VRAM: 128 on 80GB, 64 on 40GB A100, 32 on L4, 16 on T4).",
    )
    parser.add_argument("--optimizer", default="auto", help="Ultralytics optimizer ('auto', 'AdamW', 'SGD').")
    parser.add_argument("--lr0", type=float, default=0.0015, help="Initial learning rate for full fine-tuning.")
    parser.add_argument("--lrf", type=float, default=0.05, help="Final cosine learning-rate fraction.")
    parser.add_argument("--close-mosaic", type=int, default=4, help="Disable mosaic in the last N epochs.")
    parser.add_argument("--patience", type=int, default=6, help="Early stopping patience.")
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4), help="Dataloader workers.")
    parser.add_argument("--cache", choices=["ram", "disk"], default=None, help="Optional image caching ('ram' or 'disk').")
    parser.add_argument("--device", default=None, help="'0', 'mps', or 'cpu' (auto-detected by default).")
    parser.add_argument("--seed", type=int, default=42, help="Reproducibility seed.")
    return parser.parse_args()


def auto_batch_size(device: str, imgsz: int = 640) -> int:
    """Pick a safe high-throughput batch size for YOLO11m scaled to `imgsz` and available GPU VRAM."""

    if device in {"cpu", "mps"} or not torch.cuda.is_available():
        return 8 if imgsz > 640 else 16
    try:
        gpu_index = int(str(device).split(",")[0])
    except ValueError:
        gpu_index = 0
    vram_gib = torch.cuda.get_device_properties(gpu_index).total_memory / (1024**3)
    if vram_gib >= 70:
        base_batch = 128  # A100 80GB / H100 80GB
    elif vram_gib >= 35:
        base_batch = 64   # Colab A100 40GB
    elif vram_gib >= 20:
        base_batch = 32   # Colab L4 24GB
    else:
        base_batch = 16   # Colab T4 15GB

    if imgsz > 640:
        area_scale = (640.0 / float(imgsz)) ** 2
        scaled = base_batch * area_scale
        step = 8 if scaled >= 16 else 4
        batch = max(4, int(scaled // step) * step)
    else:
        batch = base_batch
    gpu_name = torch.cuda.get_device_name(gpu_index)
    print(f"Auto-selected batch={batch} for {gpu_name} ({vram_gib:.1f} GiB VRAM, imgsz={imgsz}).")
    return batch


def _copy_cls_branches(src_branches, dst_branches, src_nc: int) -> int:
    copied = 0
    for src_branch, dst_branch in zip(src_branches, dst_branches):
        src_conv = src_branch[-1]
        dst_conv = dst_branch[-1]
        if (
            hasattr(src_conv, "weight")
            and hasattr(dst_conv, "weight")
            and src_conv.weight.shape[0] == src_nc
            and dst_conv.weight.shape[0] >= src_nc
            and src_conv.weight.shape[1:] == dst_conv.weight.shape[1:]
        ):
            with torch.no_grad():
                dst_conv.weight[:src_nc].copy_(src_conv.weight.float())
                if src_conv.bias is not None and dst_conv.bias is not None:
                    dst_conv.bias[:src_nc].copy_(src_conv.bias.float())
            copied += 1
    return copied


def build_warmstart_checkpoint(base_weights: Path, target_names: list[str], out_pt: Path) -> tuple[Path, bool]:
    """Return `(checkpoint_path, added_new_classes)` preserving all learned class rows."""

    src_yolo = YOLO(str(base_weights))
    src_model = src_yolo.model
    src_nc = int(src_model.nc)
    dst_nc = len(target_names)

    if dst_nc < src_nc:
        raise ValueError(f"Target data.yaml has fewer classes ({dst_nc}) than base checkpoint ({src_nc}).")
    if dst_nc == src_nc:
        print(f"Class count unchanged ({src_nc} classes); fine-tuning directly from {base_weights}.")
        return base_weights, False

    src_names = [src_model.names[i] for i in range(src_nc)]
    if target_names[:src_nc] != src_names:
        raise ValueError(
            f"First {src_nc} classes in data.yaml must match the base checkpoint order.\n"
            f"Expected: {src_names}\nGot:      {target_names[:src_nc]}"
        )

    cfg = copy.deepcopy(dict(src_model.yaml))
    cfg["nc"] = dst_nc
    dst_model = DetectionModel(cfg, nc=dst_nc, verbose=False)

    src_sd = src_model.float().state_dict()
    dst_sd = dst_model.state_dict()
    matched = {k: v for k, v in src_sd.items() if k in dst_sd and dst_sd[k].shape == v.shape}
    dst_model.load_state_dict(matched, strict=False)

    src_head = src_model.model[-1]
    dst_head = dst_model.model[-1]
    copied = 0
    if hasattr(src_head, "cv3") and hasattr(dst_head, "cv3"):
        copied += _copy_cls_branches(src_head.cv3, dst_head.cv3, src_nc)
    if hasattr(src_head, "one2one_cv3") and hasattr(dst_head, "one2one_cv3"):
        copied += _copy_cls_branches(src_head.one2one_cv3, dst_head.one2one_cv3, src_nc)

    dst_model.names = dict(enumerate(target_names))
    dst_model.nc = dst_nc

    out_pt.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "epoch": -1,
        "best_fitness": None,
        "model": copy.deepcopy(dst_model).half(),
        "ema": None,
        "updates": None,
        "optimizer": None,
        "train_args": {},
        "date": None,
        "version": None,
    }
    torch.save(ckpt, out_pt)
    print(
        f"Built {dst_nc}-class warm-start checkpoint -> {out_pt}\n"
        f"  Transferred {len(matched)}/{len(dst_sd)} matching tensors + preserved {src_nc}/{dst_nc} rows "
        f"across {copied} Detect classification branches (new classes: {', '.join(target_names[src_nc:])})."
    )
    return out_pt, True


def finetune() -> None:
    args = parse_args()
    project = args.project.resolve()
    run_dir = project / args.name
    last_pt = run_dir / "weights" / "last.pt"

    if last_pt.exists():
        print(f"Found existing checkpoint at {last_pt}; resuming interrupted fine-tuning...")
        model = YOLO(str(last_pt))
        model.train(resume=True)
        print(f"Fine-tuning complete. Best checkpoint: {Path(model.trainer.save_dir) / 'weights' / 'best.pt'}")
        return

    if not args.weights.exists():
        raise FileNotFoundError(f"Base checkpoint not found: {args.weights}")
    data_path = args.data.resolve()
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset config not found: {data_path}")

    config = yaml.safe_load(data_path.read_text(encoding="utf-8"))
    names_dict = config["names"]
    target_names = [names_dict[i] for i in range(len(names_dict))]

    device = args.device or default_device()
    batch = args.batch if args.batch > 0 else auto_batch_size(device, imgsz=args.imgsz)
    amp = device not in {"cpu", "mps"}

    warmstart_path = project / f"{args.name}_warmstart.pt"
    init_weights, added_new = build_warmstart_checkpoint(args.weights, target_names, warmstart_path)

    stage2_weights = init_weights
    if added_new and args.head_warmup_epochs > 0:
        warmup_name = f"{args.name}_head_warmup"
        warmup_best = project / warmup_name / "weights" / "best.pt"
        if warmup_best.exists():
            print(f"Reusing completed head warmup checkpoint: {warmup_best}")
            stage2_weights = warmup_best
        else:
            print(f"\n=== Phase 1: Backbone-frozen head warmup ({args.head_warmup_epochs} epochs) ===")
            warmup_model = YOLO(str(init_weights))
            warmup_model.train(
                data=str(data_path),
                epochs=args.head_warmup_epochs,
                imgsz=args.imgsz,
                batch=batch,
                workers=args.workers,
                device=device,
                project=str(project),
                name=warmup_name,
                exist_ok=True,
                freeze=10,  # Freeze YOLO11 backbone while new class logits settle.
                lr0=0.003,
                lrf=0.2,
                warmup_epochs=0.5,
                mosaic=0.5,
                close_mosaic=0,
                seed=args.seed,
                deterministic=False,
                amp=amp,
                cache=args.cache or False,
                val=True,
                plots=False,
            )
            candidate = Path(warmup_model.trainer.save_dir) / "weights" / "best.pt"
            stage2_weights = candidate if candidate.exists() else (Path(warmup_model.trainer.save_dir) / "weights" / "last.pt")

    print(f"\n=== Phase 2: Full-network cosine fine-tuning ({args.epochs} epochs, batch={batch}, lr0={args.lr0}) ===")
    model = YOLO(str(stage2_weights))
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=batch,
        workers=args.workers,
        device=device,
        project=str(project),
        name=args.name,
        exist_ok=True,
        patience=args.patience,
        optimizer=args.optimizer,
        lr0=args.lr0,
        lrf=args.lrf,
        cos_lr=True,
        warmup_epochs=1.0,
        close_mosaic=args.close_mosaic,
        degrees=5.0,  # Slight phone tilt while walking.
        fliplr=0.5,
        save_period=1,  # Save every epoch to Google Drive so disconnects lose nothing.
        seed=args.seed,
        deterministic=False,
        amp=amp,
        cache=args.cache or False,
        plots=True,
        val=True,
    )

    best_out = Path(model.trainer.save_dir) / "weights" / "best.pt"
    print(f"\nFine-tuning complete! Best checkpoint: {best_out}")


if __name__ == "__main__":
    finetune()
