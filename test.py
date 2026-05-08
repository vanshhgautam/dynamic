"""Inference and evaluation script with strict per-image latency measurement."""

from __future__ import annotations

import argparse
import logging
import random
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch

from config import Config, get_config
from dataset import create_dataloaders
from model import LRASPPSegmenter


def set_random_seed(seed: int) -> None:
    """Set deterministic random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup_logging(log_dir: Path) -> None:
    """Configure console and file logging for evaluation."""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "test.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[logging.FileHandler(log_path), logging.StreamHandler()],
    )


def update_confusion_matrix(
    confusion: np.ndarray,
    target: torch.Tensor,
    pred: torch.Tensor,
    num_classes: int,
    ignore_index: int,
) -> np.ndarray:
    """Update confusion matrix in-place for a batch."""
    target_np = target.detach().cpu().numpy().astype(np.int64)
    pred_np = pred.detach().cpu().numpy().astype(np.int64)

    valid = target_np != ignore_index
    target_np = target_np[valid]
    pred_np = pred_np[valid]

    if target_np.size == 0:
        return confusion

    indices = (target_np * num_classes + pred_np).astype(np.int64)
    bincount = np.bincount(indices, minlength=num_classes * num_classes)
    confusion += bincount.reshape(num_classes, num_classes)
    return confusion


def compute_iou(confusion: np.ndarray) -> Tuple[float, np.ndarray]:
    """Compute per-class and mean IoU from confusion matrix."""
    tp = np.diag(confusion).astype(np.float64)
    fp = confusion.sum(axis=0) - tp
    fn = confusion.sum(axis=1) - tp
    denom = tp + fp + fn
    iou = np.divide(tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return float(np.nanmean(iou)), iou


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Evaluate Dynamic Obstacle Bias segmentation model")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="artifacts/checkpoints/best_model.pt",
        help="Path to model checkpoint",
    )
    parser.add_argument("--data-root", type=str, default=None, help="Override dataset root path")
    parser.add_argument(
        "--warmup-iters",
        type=int,
        default=10,
        help="Warm-up iterations before strict timing on accelerators",
    )
    return parser.parse_args()


def apply_overrides(config: Config, args: argparse.Namespace) -> Config:
    """Apply CLI overrides by reconstructing dataclass configs."""
    if args.data_root is None:
        return config

    dataset_cfg = config.dataset.__class__(
        project_name=config.dataset.project_name,
        data_root=Path(args.data_root),
        image_dirname=config.dataset.image_dirname,
        mask_dirname=config.dataset.mask_dirname,
        class_names=config.dataset.class_names,
        ignore_index=config.dataset.ignore_index,
    )

    return config.__class__(
        dataset=dataset_cfg,
        model=config.model,
        loss=config.loss,
        train=config.train,
        augment=config.augment,
        paths=config.paths,
    )


def main() -> None:
    """Evaluation and latency benchmarking workflow."""
    args = parse_args()
    config = apply_overrides(get_config(), args)

    setup_logging(config.paths.log_dir)
    logger = logging.getLogger("test")

    set_random_seed(config.train.seed)
    torch.backends.cudnn.benchmark = True

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    model = LRASPPSegmenter(
        num_classes=config.num_classes,
        pretrained_backbone=False,
        freeze_backbone=False,
    ).to(device)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    dataloaders = create_dataloaders(config)
    test_loader = dataloaders["test"]

    # Warm-up removes one-time kernel initialization effects on GPU timing.
    if device.type == "cuda":
        logger.info("Running %d warm-up iterations", args.warmup_iters)
        with torch.no_grad():
            warmup_count = 0
            for images, _ in test_loader:
                images = images.to(device, non_blocking=True)
                _ = model(images)
                warmup_count += 1
                if warmup_count >= args.warmup_iters:
                    break

    confusion = np.zeros((config.num_classes, config.num_classes), dtype=np.int64)
    latencies_ms = []

    with torch.no_grad():
        for images, masks in test_loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            logits = model(images)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()

            latency_ms = (t1 - t0) * 1000.0
            latencies_ms.append(latency_ms)

            preds = torch.argmax(logits, dim=1)
            confusion = update_confusion_matrix(
                confusion=confusion,
                target=masks,
                pred=preds,
                num_classes=config.num_classes,
                ignore_index=config.dataset.ignore_index,
            )

    mean_iou, class_iou = compute_iou(confusion)

    latency_array = np.array(latencies_ms, dtype=np.float64)
    p50 = float(np.percentile(latency_array, 50))
    p95 = float(np.percentile(latency_array, 95))
    mean_latency = float(np.mean(latency_array))

    logger.info("Per-image latency (ms): mean=%.3f | p50=%.3f | p95=%.3f", mean_latency, p50, p95)
    logger.info("Final mIoU: %.4f", mean_iou)

    for idx, class_name in enumerate(config.dataset.class_names):
        logger.info("IoU[%s]=%.4f", class_name, class_iou[idx])

    logger.info("Confusion Matrix:\n%s", confusion)

    critical_fn: Dict[str, int] = {}
    for class_name in ("rock", "log"):
        if class_name in config.class_to_idx:
            idx = config.class_to_idx[class_name]
            critical_fn[class_name] = int(confusion[idx, :].sum() - confusion[idx, idx])

    logger.info("Critical False Negatives: %s", critical_fn)
    if all(v == 0 for v in critical_fn.values()):
        logger.info("Success criterion met: zero false negatives on hard obstacles.")
    else:
        logger.warning("Success criterion not met: non-zero false negatives remain.")


if __name__ == "__main__":
    main()
