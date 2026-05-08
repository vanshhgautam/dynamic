"""Centralized configuration for Dynamic Obstacle Bias segmentation project."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


@dataclass(frozen=True)
class DatasetConfig:
    """Dataset and class metadata configuration."""

    project_name: str = "Project 27 - Dynamic Obstacle Bias"
    data_root: Path = Path("data")
    image_dirname: str = "images"
    mask_dirname: str = "masks"

    # Class indices must match values in your mask annotations.
    class_names: List[str] = field(
        default_factory=lambda: [
            "background",
            "sky",
            "terrain",
            "vegetation",
            "person",
            "flower",
            "stump",
            "rock",
            "log",
            "water",
        ]
    )

    ignore_index: int = 255


@dataclass(frozen=True)
class ModelConfig:
    """Model architecture configuration."""

    architecture: str = "lraspp_mobilenet_v3_large"
    pretrained_backbone: bool = True
    freeze_backbone: bool = False


@dataclass(frozen=True)
class LossConfig:
    """Asymmetric loss configuration for safety-critical obstacles."""

    # Safety-biased penalties for false negatives.
    critical_fn_penalties: Dict[str, float] = field(
        default_factory=lambda: {
            "rock": 800.0,
            "log": 700.0,
        }
    )
    ce_weight: float = 1.0
    fn_weight: float = 1.0


@dataclass(frozen=True)
class TrainConfig:
    """Training hyperparameters and runtime toggles."""

    epochs: int = 60
    batch_size: int = 8
    eval_batch_size: int = 1
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    num_workers: int = 4
    pin_memory: bool = True
    use_amp: bool = True
    seed: int = 42
    grad_clip_norm: float = 1.0


@dataclass(frozen=True)
class AugmentConfig:
    """Data augmentation and preprocessing configuration."""

    image_height: int = 512
    image_width: int = 512
    normalize_mean: List[float] = field(default_factory=lambda: [0.485, 0.456, 0.406])
    normalize_std: List[float] = field(default_factory=lambda: [0.229, 0.224, 0.225])


@dataclass(frozen=True)
class PathConfig:
    """Output paths for artifacts."""

    checkpoint_dir: Path = Path("artifacts/checkpoints")
    best_checkpoint_name: str = "best_model.pt"
    log_dir: Path = Path("artifacts/logs")


@dataclass(frozen=True)
class Config:
    """Root configuration object."""

    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    augment: AugmentConfig = field(default_factory=AugmentConfig)
    paths: PathConfig = field(default_factory=PathConfig)

    @property
    def num_classes(self) -> int:
        return len(self.dataset.class_names)

    @property
    def class_to_idx(self) -> Dict[str, int]:
        return {name: idx for idx, name in enumerate(self.dataset.class_names)}


def get_config() -> Config:
    """Return the default project configuration."""
    return Config()
