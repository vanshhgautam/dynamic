# Project 27: Dynamic Obstacle Bias (Advanced)

Production-ready semantic segmentation pipeline that biases learning toward **safety-critical obstacle recall** for UGV navigation.

## Objective
Design and train a segmentation model where missing critical hard obstacles is heavily penalized:

- Rock false negative penalty: `800`
- Log false negative penalty: `700`

This asymmetric objective reflects real-world risk where failing to detect a rock/log can be catastrophic, while over-predicting a benign class (for example, flower) is typically less costly.

## Architecture Strategy
- Model: `LR-ASPP + MobileNetV3-Large backbone`
- Loss: `CrossEntropy + Asymmetric False-Negative Penalty`
- Dataset strategy: full dataset (all classes in masks)

The model choice targets a practical latency/accuracy tradeoff for edge UGV deployments.

## Repository Structure

- `config.py`: central hyperparameters, paths, class mapping, hardware toggles
- `dataset.py`: robust dataset, corruption-safe loading, augmentations, dataloaders
- `model.py`: segmentation model + custom asymmetric obstacle loss
- `train.py`: training CLI, AMP, logging, checkpointing, validation IoU
- `test.py`: latency benchmarking (`time.perf_counter`), IoU, confusion matrix

## Dataset Layout

Expected folder structure:

```text
data/
  images/
    train/
    val/
    test/
  masks/
    train/
    val/
    test/
```

Notes:
- Image and mask files are matched by filename stem.
- Masks must store integer class indices per pixel.
- Adjust class names/order in `config.py` to match your dataset labels.

## Environment Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install albumentations opencv-python numpy
```

If you are CPU-only, install the CPU PyTorch build from the official selector.

## Training

```powershell
python train.py --data-root data
```

Optional overrides:

```powershell
python train.py --data-root data --epochs 80 --batch-size 12 --freeze-backbone
```

Training outputs:
- Logs: `artifacts/logs/train.log`
- Best checkpoint (by validation mIoU): `artifacts/checkpoints/best_model.pt`

## Inference + Evaluation

```powershell
python test.py --checkpoint artifacts/checkpoints/best_model.pt --data-root data
```

Script outputs:
- Strict per-image latency stats (`mean`, `p50`, `p95`)
- Final mIoU
- Per-class IoU
- Confusion matrix
- Critical false-negative counts for `rock` and `log`

## Key Safety Metric
Primary success criterion:
- `False Negatives(rock) = 0`
- `False Negatives(log) = 0`

Validation and test logs explicitly report these counts each run.

## Reproducibility
Both training and testing set seeds for:
- `random`
- `numpy`
- `torch`

This improves experiment consistency across runs.

## Performance Notes
- AMP is enabled in training when CUDA is available (`config.py -> train.use_amp`).
- `test.py` uses optional warm-up iterations before timing to reduce one-time GPU kernel startup noise.
- If you must enforce `<50ms` per image, consider lowering input resolution or switching to a smaller backbone. This tradeoff is accuracy vs. latency and should be validated against rock/log FN targets.

## Customizing for Your Project Template
You can directly replace placeholders by editing `config.py`:
- Project name
- Class mapping
- Dataset paths
- Batch size / epochs / augment settings
- Penalty strengths for critical classes

Suggested iterative workflow:
1. Train baseline with current asymmetric penalties.
2. Run `test.py` and inspect latency + confusion matrix.
3. If rock/log false negatives persist, increase `fn_weight` or class penalties.
4. If latency exceeds target, optimize model/input size and revalidate FN safety metrics.
