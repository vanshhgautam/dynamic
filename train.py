"""Training entrypoint for Dynamic Obstacle Bias segmentation."""

from __future__ import annotations

import argparse
import logging
import random
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from config import Config, get_config
from dataset import create_dataloaders
from model import AsymmetricObstacleLoss, LRASPPSegmenter


def set_random_seed(seed: int) -> None:
    """Set deterministic random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup_logging(log_dir: Path) -> None:
    """Configure console and file logging."""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "train.log"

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


def compute_mean_iou(confusion: np.ndarray) -> Tuple[float, np.ndarray]:
    """Compute per-class and mean IoU from confusion matrix."""
    tp = np.diag(confusion).astype(np.float64)
    fp = confusion.sum(axis=0) - tp
    fn = confusion.sum(axis=1) - tp
    denom = tp + fp + fn
    iou = np.divide(tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return float(np.nanmean(iou)), iou


def train_one_epoch(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    criterion: torch.nn.Module,
    device: torch.device,
    use_amp: bool,
    grad_clip_norm: float,
) -> float:
    """Train model for one epoch."""
    model.train()
    running_loss = 0.0

    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, masks)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()

        running_loss += float(loss.item())

    return running_loss / max(len(loader), 1)


def validate(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    num_classes: int,
    ignore_index: int,
) -> Tuple[float, float, np.ndarray]:
    """Run validation and return loss, mIoU, and confusion matrix."""
    model.eval()
    total_loss = 0.0
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)

    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            logits = model(images)
            loss = criterion(logits, masks)
            total_loss += float(loss.item())

            preds = torch.argmax(logits, dim=1)
            confusion = update_confusion_matrix(
                confusion=confusion,
                target=masks,
                pred=preds,
                num_classes=num_classes,
                ignore_index=ignore_index,
            )

    mean_iou, _ = compute_mean_iou(confusion)
    avg_loss = total_loss / max(len(loader), 1)
    return avg_loss, mean_iou, confusion


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train Dynamic Obstacle Bias segmentation model")
    parser.add_argument("--data-root", type=str, default=None, help="Override dataset root path")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Override train batch size")
    parser.add_argument(
        "--freeze-backbone",
        action="store_true",
        help="Freeze model backbone parameters during training",
    )
    return parser.parse_args()


def apply_overrides(config: Config, args: argparse.Namespace) -> Config:
    """Apply CLI overrides by reconstructing dataclass configs."""
    dataset_cfg = config.dataset
    train_cfg = config.train
    model_cfg = config.model

    if args.data_root is not None:
        dataset_cfg = dataset_cfg.__class__(
            project_name=dataset_cfg.project_name,
            data_root=Path(args.data_root),
            image_dirname=dataset_cfg.image_dirname,
            mask_dirname=dataset_cfg.mask_dirname,
            class_names=dataset_cfg.class_names,
            ignore_index=dataset_cfg.ignore_index,
        )

    if args.epochs is not None or args.batch_size is not None:
        train_cfg = train_cfg.__class__(
            epochs=args.epochs if args.epochs is not None else train_cfg.epochs,
            batch_size=args.batch_size if args.batch_size is not None else train_cfg.batch_size,
            eval_batch_size=train_cfg.eval_batch_size,
            learning_rate=train_cfg.learning_rate,
            weight_decay=train_cfg.weight_decay,
            num_workers=train_cfg.num_workers,
            pin_memory=train_cfg.pin_memory,
            use_amp=train_cfg.use_amp,
            seed=train_cfg.seed,
            grad_clip_norm=train_cfg.grad_clip_norm,
        )

    if args.freeze_backbone:
        model_cfg = model_cfg.__class__(
            architecture=model_cfg.architecture,
            pretrained_backbone=model_cfg.pretrained_backbone,
            freeze_backbone=True,
        )

    return config.__class__(
        dataset=dataset_cfg,
        model=model_cfg,
        loss=config.loss,
        train=train_cfg,
        augment=config.augment,
        paths=config.paths,
    )


def main() -> None:
    """Training workflow entrypoint."""
    args = parse_args()
    config = apply_overrides(get_config(), args)

    setup_logging(config.paths.log_dir)
    logger = logging.getLogger("train")

    set_random_seed(config.train.seed)
    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = config.train.use_amp and device.type == "cuda"
    logger.info("Using device: %s | AMP enabled: %s", device, use_amp)

    dataloaders = create_dataloaders(config)

    model = LRASPPSegmenter(
        num_classes=config.num_classes,
        pretrained_backbone=config.model.pretrained_backbone,
        freeze_backbone=config.model.freeze_backbone,
    ).to(device)

    critical_penalties_idx = {
        config.class_to_idx[name]: penalty
        for name, penalty in config.loss.critical_fn_penalties.items()
        if name in config.class_to_idx
    }

    criterion = AsymmetricObstacleLoss(
        num_classes=config.num_classes,
        critical_fn_penalties=critical_penalties_idx,
        ce_weight=config.loss.ce_weight,
        fn_weight=config.loss.fn_weight,
        ignore_index=config.dataset.ignore_index,
    )

    optimizer = AdamW(
        params=[p for p in model.parameters() if p.requires_grad],
        lr=config.train.learning_rate,
        weight_decay=config.train.weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=config.train.epochs)
    scaler = GradScaler(enabled=use_amp)

    best_iou = -1.0
    checkpoint_dir = config.paths.checkpoint_dir
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_path = checkpoint_dir / config.paths.best_checkpoint_name

    logger.info("Starting training for %d epochs", config.train.epochs)

    for epoch in range(1, config.train.epochs + 1):
        train_loss = train_one_epoch(
            model=model,
            loader=dataloaders["train"],
            optimizer=optimizer,
            scaler=scaler,
            criterion=criterion,
            device=device,
            use_amp=use_amp,
            grad_clip_norm=config.train.grad_clip_norm,
        )

        val_loss, val_miou, confusion = validate(
            model=model,
            loader=dataloaders["val"],
            criterion=criterion,
            device=device,
            num_classes=config.num_classes,
            ignore_index=config.dataset.ignore_index,
        )
        scheduler.step()

        critical_stats = {}
        for class_name in ("rock", "log"):
            if class_name in config.class_to_idx:
                idx = config.class_to_idx[class_name]
                fn_count = int(confusion[idx, :].sum() - confusion[idx, idx])
                critical_stats[class_name] = fn_count

        logger.info(
            "Epoch %d/%d | train_loss=%.4f | val_loss=%.4f | val_mIoU=%.4f | critical_FN=%s",
            epoch,
            config.train.epochs,
            train_loss,
            val_loss,
            val_miou,
            critical_stats,
        )

        if val_miou > best_iou:
            best_iou = val_miou
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_miou": best_iou,
                    "config": asdict(config),
                },
                best_path,
            )
            logger.info("Saved new best checkpoint to %s", best_path)

    logger.info("Training finished. Best validation mIoU: %.4f", best_iou)


if __name__ == "__main__":
    main()
