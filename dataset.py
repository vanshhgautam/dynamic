"""Dataset and dataloader utilities for semantic segmentation."""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset

from config import Config

LOGGER = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


class SegmentationDataset(Dataset):
    """Robust semantic segmentation dataset with safe sample loading."""

    def __init__(
        self,
        image_dir: Path,
        mask_dir: Path,
        transform: Optional[A.Compose] = None,
        max_retries: int = 10,
    ) -> None:
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.max_retries = max_retries
        self.samples: List[Tuple[Path, Path]] = self._discover_samples()

        if not self.samples:
            raise ValueError(
                f"No valid image/mask pairs found in {self.image_dir} and {self.mask_dir}."
            )

    def _discover_samples(self) -> List[Tuple[Path, Path]]:
        image_candidates = [
            p for p in self.image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]

        mask_by_stem: Dict[str, Path] = {
            p.stem: p for p in self.mask_dir.iterdir() if p.is_file()
        }

        samples: List[Tuple[Path, Path]] = []
        for image_path in sorted(image_candidates):
            mask_path = mask_by_stem.get(image_path.stem)
            if mask_path is None:
                LOGGER.warning("Skipping %s: mask not found.", image_path.name)
                continue
            samples.append((image_path, mask_path))
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def _load_image_mask(self, image_path: Path, mask_path: Path) -> Tuple[np.ndarray, np.ndarray]:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)

        if image is None or mask is None:
            raise ValueError("Corrupted or unreadable image/mask file.")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if mask.ndim == 3:
            mask = mask[:, :, 0]

        return image, mask.astype(np.int64)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        attempt = 0
        current_index = index

        while attempt < self.max_retries:
            image_path, mask_path = self.samples[current_index]
            try:
                image, mask = self._load_image_mask(image_path, mask_path)

                if self.transform is not None:
                    transformed = self.transform(image=image, mask=mask)
                    image_tensor = transformed["image"]
                    mask_tensor = transformed["mask"].long()
                else:
                    image_tensor = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
                    mask_tensor = torch.from_numpy(mask).long()

                return image_tensor, mask_tensor
            except Exception as exc:  # pylint: disable=broad-except
                LOGGER.warning(
                    "Failed loading sample %s (attempt %d/%d): %s",
                    image_path.name,
                    attempt + 1,
                    self.max_retries,
                    exc,
                )
                current_index = random.randint(0, len(self.samples) - 1)
                attempt += 1

        raise RuntimeError(f"Failed to load a valid sample after {self.max_retries} retries.")


def build_transforms(config: Config) -> Dict[str, A.Compose]:
    """Create augmentation pipelines for train/val/test splits."""
    height = config.augment.image_height
    width = config.augment.image_width
    mean = config.augment.normalize_mean
    std = config.augment.normalize_std

    train_transform = A.Compose(
        [
            A.Resize(height=height, width=width),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.4),
            A.ShiftScaleRotate(
                shift_limit=0.05,
                scale_limit=0.1,
                rotate_limit=15,
                border_mode=cv2.BORDER_REFLECT_101,
                p=0.5,
            ),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ]
    )

    eval_transform = A.Compose(
        [
            A.Resize(height=height, width=width),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ]
    )

    return {
        "train": train_transform,
        "val": eval_transform,
        "test": eval_transform,
    }


def create_dataloaders(config: Config) -> Dict[str, DataLoader]:
    """Create train/val/test dataloaders from project configuration."""
    transforms = build_transforms(config)

    base = config.dataset.data_root
    image_base = base / config.dataset.image_dirname
    mask_base = base / config.dataset.mask_dirname

    datasets = {
        split: SegmentationDataset(
            image_dir=image_base / split,
            mask_dir=mask_base / split,
            transform=transforms[split],
        )
        for split in ("train", "val", "test")
    }

    return {
        "train": DataLoader(
            datasets["train"],
            batch_size=config.train.batch_size,
            shuffle=True,
            num_workers=config.train.num_workers,
            pin_memory=config.train.pin_memory,
            drop_last=True,
        ),
        "val": DataLoader(
            datasets["val"],
            batch_size=config.train.eval_batch_size,
            shuffle=False,
            num_workers=config.train.num_workers,
            pin_memory=config.train.pin_memory,
        ),
        "test": DataLoader(
            datasets["test"],
            batch_size=1,
            shuffle=False,
            num_workers=config.train.num_workers,
            pin_memory=config.train.pin_memory,
        ),
    }
