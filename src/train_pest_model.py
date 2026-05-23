"""
YOLOv8n-cls training script for 14-class pest classification.

Usage:
  python train_pest_model.py              # full training pipeline
  python train_pest_model.py --augment-only   # only offline augmentation
  python train_pest_model.py --visualize  # show augmentation preview + distribution
  python train_pest_model.py --no-augment # skip offline augmentation
"""
import argparse
import os
import sys
import gc
import csv
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

from augmentation import (
    augment_minority_classes,
    get_train_aug_config,
    visualize_augmentations,
    visualize_class_distribution,
)

warnings.filterwarnings("ignore")
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# ── Paths ──────────────────────────────────────────────────
ROOT       = Path("E:/pest-detection-system")
DATA_DIR   = ROOT / "pest_14classes"
MODEL_DIR  = ROOT / "models"
LOG_DIR    = ROOT / "logs"
TRAIN_DIR  = ROOT / "training"
DATASET_YAML = DATA_DIR / "dataset.yaml"

for d in [MODEL_DIR, LOG_DIR, TRAIN_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Minimum samples per class after augmentation
TARGET_COUNT = 400
# ────────────────────────────────────────────────────────────


def get_class_counts(data_dir, split):
    """Count images per class in train/val split."""
    split_dir = Path(data_dir) / split
    counts = {}
    if split_dir.exists():
        for cls_dir in sorted(split_dir.iterdir()):
            if cls_dir.is_dir():
                counts[cls_dir.name] = len(list(cls_dir.glob("*.jpg"))) + len(list(cls_dir.glob("*.png")))
    return counts


def compute_class_weights(data_dir, class_names):
    """
    Compute inverse-frequency class weights to handle imbalance.
    Returns list of weights aligned with class_names order.
    """
    train_counts = get_class_counts(data_dir, "train")
    total = sum(train_counts.values())
    n = len(class_names)

    # Inverse frequency
    weights = []
    for name in class_names:
        count = train_counts.get(name, 0)
        if count > 0:
            weights.append(total / (n * count))
        else:
            weights.append(0.0)

    # Normalize so mean = 1.0
    w = np.array(weights, dtype=np.float32)
    w = w / w[w > 0].mean() if w[w > 0].any() else w
    return w.tolist()


def plot_confusion_matrix(y_true, y_pred, class_names, save_path):
    """Plot and save confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True)
    cm_norm = np.nan_to_num(cm_norm)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(24, 10))

    # Raw counts
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names,
                ax=ax1, cbar_kws={"shrink": 0.8})
    ax1.set_title("Confusion Matrix (Counts)", fontsize=14)
    ax1.set_xlabel("Predicted")
    ax1.set_ylabel("True")

    # Normalized
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="YlOrRd",
                xticklabels=class_names, yticklabels=class_names,
                ax=ax2, cbar_kws={"shrink": 0.8})
    ax2.set_title("Confusion Matrix (Normalized)", fontsize=14)
    ax2.set_xlabel("Predicted")
    ax2.set_ylabel("True")

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Confusion matrix saved to {save_path}")


def plot_training_curves(results_df, save_path):
    """Plot training/validation loss and accuracy curves."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Loss
    ax = axes[0, 0]
    if "epoch" in results_df.columns and "train/loss" in results_df.columns:
        ax.plot(results_df["epoch"], results_df["train/loss"], label="Train Loss", color="#1f77b4")
    if "epoch" in results_df.columns and "val/loss" in results_df.columns:
        ax.plot(results_df["epoch"], results_df["val/loss"], label="Val Loss", color="#ff7f0e")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Loss Curves")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Top-1 Accuracy
    ax = axes[0, 1]
    if "epoch" in results_df.columns and "metrics/accuracy_top1" in results_df.columns:
        ax.plot(results_df["epoch"], results_df["metrics/accuracy_top1"],
                label="Train Acc@1", color="#2ca02c")
    if "epoch" in results_df.columns and "val/metrics/accuracy_top1" in results_df.columns:
        ax.plot(results_df["epoch"], results_df["val/metrics/accuracy_top1"],
                label="Val Acc@1", color="#d62728")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("Top-1 Accuracy")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Top-5 Accuracy
    ax = axes[1, 0]
    if "epoch" in results_df.columns and "metrics/accuracy_top5" in results_df.columns:
        ax.plot(results_df["epoch"], results_df["metrics/accuracy_top5"],
                label="Train Acc@5", color="#2ca02c")
    if "epoch" in results_df.columns and "val/metrics/accuracy_top5" in results_df.columns:
        ax.plot(results_df["epoch"], results_df["val/metrics/accuracy_top5"],
                label="Val Acc@5", color="#d62728")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("Top-5 Accuracy")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Learning rate
    ax = axes[1, 1]
    if "epoch" in results_df.columns and "lr/pg0" in results_df.columns:
        ax.plot(results_df["epoch"], results_df["lr/pg0"], label="LR", color="#9467bd")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning Rate")
    ax.set_title("Learning Rate Schedule")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Training curves saved to {save_path}")


def evaluate_model(model, class_names):
    """Run full evaluation: Top-1, Top-5, classification report, confusion matrix."""
    print("\n" + "=" * 60)
    print("Running evaluation on validation set...")
    print("=" * 60)

    val_results = model.val(data=str(DATA_DIR), split="val", verbose=False)

    top1 = val_results.top1
    top5 = val_results.top5
    print(f"\n  Top-1 Accuracy: {top1:.4f} ({top1 * 100:.2f}%)")
    print(f"  Top-5 Accuracy: {top5:.4f} ({top5 * 100:.2f}%)")

    # Model's internal class order (alphabetically sorted by ultralytics)
    model_names = list(model.names.values()) if hasattr(model, "names") else class_names

    # Build name-to-index lookup from model's order
    name_to_idx = {name: i for i, name in enumerate(model_names)}
    print(f"  Model class order: {model_names}")

    # Predict all val images for detailed metrics
    val_dir = DATA_DIR / "val"
    y_true_list, y_pred_list = [], []

    for cls_name in model_names:
        cls_dir = val_dir / cls_name
        if not cls_dir.exists():
            continue
        true_idx = name_to_idx[cls_name]
        for img_path in cls_dir.glob("*"):
            if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
                continue
            try:
                results = model(img_path, verbose=False)
                pred_idx = results[0].probs.top1
                y_true_list.append(true_idx)
                y_pred_list.append(pred_idx)
            except Exception:
                continue

    # Classification report
    print("\n  Generating classification report...")
    report = classification_report(y_true_list, y_pred_list,
                                   target_names=model_names,
                                   zero_division=0)
    print(report)

    # Save classification report to CSV
    report_dict = classification_report(y_true_list, y_pred_list,
                                        target_names=model_names,
                                        zero_division=0,
                                        output_dict=True)
    csv_path = MODEL_DIR / "classification_report.csv"
    df_report = pd.DataFrame(report_dict).transpose()
    df_report.to_csv(csv_path, float_format="%.4f")
    print(f"  Report saved to {csv_path}")

    # Confusion matrix
    cm_path = MODEL_DIR / "confusion_matrix.png"
    plot_confusion_matrix(y_true_list, y_pred_list, model_names, cm_path)

    return top1, top5


def export_models(model):
    """Export to ONNX and TFLite formats."""
    print("\n" + "=" * 60)
    print("Exporting models...")
    print("=" * 60)

    best_src = TRAIN_DIR / "pest_cls_14" / "weights" / "best.pt"
    best_dst = MODEL_DIR / "best.pt"

    # 1. Copy best.pt
    import shutil as _shutil
    _shutil.copy2(str(best_src), str(best_dst))
    print(f"  [1/4] PyTorch model saved to {best_dst}")

    # 2. Export ONNX (use CPU to avoid onnxruntime-gpu dependency)
    try:
        onnx_path = model.export(format="onnx", imgsz=224, simplify=True, device="cpu")
        onnx_src = Path(onnx_path)
        onnx_dst = MODEL_DIR / "best.onnx"
        if onnx_src != onnx_dst and onnx_src.exists():
            _shutil.move(str(onnx_src), str(onnx_dst))
        print(f"  [2/4] ONNX model saved to {onnx_dst}")
    except Exception as e:
        print(f"  [2/4] ONNX export failed: {e}")

    # 3. Export fp16 TFLite
    try:
        tflite_fp16_path = model.export(format="tflite", imgsz=224, int8=False, half=True)
        tflite_fp16_src = Path(tflite_fp16_path)
        tflite_fp16_dst = MODEL_DIR / "best_fp16.tflite"
        if tflite_fp16_src != tflite_fp16_dst and tflite_fp16_src.exists():
            _shutil.move(str(tflite_fp16_src), str(tflite_fp16_dst))
        print(f"  [3/4] FP16 TFLite saved to {tflite_fp16_dst}")
    except Exception as e:
        print(f"  [3/4] FP16 TFLite export failed: {e}")

    # 4. Export int8 TFLite
    try:
        tflite_int8_path = model.export(format="tflite", imgsz=224, int8=True, data=str(DATA_DIR))
        tflite_int8_src = Path(tflite_int8_path)
        tflite_int8_dst = MODEL_DIR / "best_int8.tflite"
        if tflite_int8_src != tflite_int8_dst and tflite_int8_src.exists():
            _shutil.move(str(tflite_int8_src), str(tflite_int8_dst))
        print(f"  [4/4] INT8 TFLite saved to {tflite_int8_dst}")
    except Exception as e:
        print(f"  [4/4] INT8 TFLite export failed: {e}")


def main():
    from ultralytics import YOLO

    # ── CLI ────────────────────────────────────────────────
    parser = argparse.ArgumentParser(description="Pest classification training")
    parser.add_argument("--augment-only", action="store_true",
                        help="Run offline augmentation only, then exit")
    parser.add_argument("--no-augment", action="store_true",
                        help="Skip offline augmentation step")
    parser.add_argument("--visualize", action="store_true",
                        help="Show augmentation preview + class distribution, then exit")
    parser.add_argument("--heavy-aug", action="store_true",
                        help="Use stronger augmentation (for very small datasets)")
    parser.add_argument("--target-count", type=int, default=TARGET_COUNT,
                        help=f"Target samples per class after augmentation (default: {TARGET_COUNT})")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what augmentation would do without writing files")
    args = parser.parse_args()

    print("=" * 60)
    print("Pest Classification Training — YOLOv8n-cls")
    print("=" * 60)

    # 1. Load class names
    class_names = sorted(TARGET_CLASSES, key=lambda n: TARGET_CLASSES.index(n))
    print(f"\n[Info] {len(class_names)} classes loaded")

    # 2. Dataset statistics (before augmentation)
    print("\n[Info] Dataset statistics (before augmentation):")
    for split in ("train", "val"):
        counts = get_class_counts(DATA_DIR, split)
        total = sum(counts.values())
        print(f"  {split}: {total} images across {len(counts)} classes")

    # ── Visualization mode ─────────────────────────────────
    if args.visualize:
        print("\n[Visualize] Saving class distribution plot...")
        visualize_class_distribution(str(DATA_DIR),
                                     save_path=str(MODEL_DIR / "class_distribution.png"))
        # Pick a sample image from the smallest class
        sample_dir = min(
            (d for d in (DATA_DIR / "train").iterdir() if d.is_dir()),
            key=lambda d: len(list(d.glob("*.jpg"))) + len(list(d.glob("*.png"))),
        )
        sample_img = next(
            p for p in sample_dir.glob("*")
            if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")
        )
        print(f"\n[Visualize] Generating augmentation preview from {sample_img.name}...")
        visualize_augmentations(str(sample_img), num_variants=8,
                                save_path=str(MODEL_DIR / "augmentation_preview.png"))
        print("Done. Check models/class_distribution.png and models/augmentation_preview.png")
        return

    # 3. Offline augmentation — balance minority classes
    if not args.no_augment:
        print("\n[Info] Running offline augmentation for minority classes...")
        augment_minority_classes(
            str(DATA_DIR),
            target_count=args.target_count,
            splits=("train",),
            dry_run=args.dry_run,
        )
        if args.dry_run:
            print("\n[Dry run] No files written. Remove --dry-run to apply.")
    else:
        print("\n[Info] Skipping offline augmentation (--no-augment)")

    if args.augment_only or args.dry_run:
        label = "Dry run" if args.dry_run else "Augment only"
        print(f"\nDone ({label}).")
        return

    # 4. Dataset statistics (after augmentation)
    print("\n[Info] Dataset statistics (after augmentation):")
    for split in ("train", "val"):
        counts = get_class_counts(DATA_DIR, split)
        total = sum(counts.values())
        print(f"  {split}: {total} images across {len(counts)} classes")

    # 5. Compute class weights (for reference; YOLOv8 uses augmentation-based balancing)
    class_weights = compute_class_weights(DATA_DIR, class_names)
    w_min, w_max = min(class_weights), max(class_weights)
    imbalance_ratio = w_max / w_min if w_min > 0 else float("inf")
    print(f"\n[Info] Class weight range: {w_min:.2f} – {w_max:.2f} "
          f"(imbalance ratio: {imbalance_ratio:.1f}x)")

    # 6. Detect GPU and set batch size
    import torch
    batch_size = 32
    if torch.cuda.is_available():
        mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"\n[Info] GPU: {torch.cuda.get_device_name(0)} ({mem_gb:.1f} GB)")
        if mem_gb < 6:
            batch_size = 16
            print(f"  Lower VRAM, reducing batch_size to {batch_size}")
        device = 0
    else:
        print("\n[Info] No GPU, using CPU (batch_size=16)")
        batch_size = 16
        device = "cpu"

    # 7. Load augmentation config
    aug_cfg = get_train_aug_config(heavy=args.heavy_aug)
    print(f"\n[Info] Augmentation config: mosaic={aug_cfg['mosaic']}, "
          f"mixup={aug_cfg['mixup']}, cutmix={aug_cfg['cutmix']}, "
          f"erasing={aug_cfg['erasing']}, auto_augment={aug_cfg['auto_augment']}")

    # 8. Initialize model
    print(f"\n[Info] Loading yolov8n-cls.pt pretrained weights...")
    model = YOLO("yolov8n-cls.pt")

    # 9. Train
    results = model.train(
        data=str(DATA_DIR),
        epochs=100,
        patience=30,
        imgsz=224,
        batch=batch_size,
        optimizer="AdamW",
        lr0=0.001,
        weight_decay=0.0005,
        cos_lr=True,
        warmup_epochs=3,
        label_smoothing=0.1,
        project=str(TRAIN_DIR),
        name="pest_cls_14",
        exist_ok=True,
        verbose=True,
        device=device,
        # ── Augmentation (from module) ──
        **aug_cfg,
    )

    # 10. Plot training curves
    print("\n[Info] Plotting training curves...")
    results_path = TRAIN_DIR / "pest_cls_14" / "results.csv"
    if results_path.exists():
        df = pd.read_csv(results_path)
        df.columns = df.columns.str.strip()
        plot_training_curves(df, MODEL_DIR / "training_curves.png")

    # 11. Full evaluation on best model
    print("\n[Info] Loading best model for evaluation...")
    best_model = YOLO(TRAIN_DIR / "pest_cls_14" / "weights" / "best.pt")
    top1, top5 = evaluate_model(best_model, TARGET_CLASSES)

    # 12. Export
    export_models(best_model)

    # 13. Summary
    print("\n" + "=" * 60)
    print("Training Complete!")
    print(f"  Top-1: {top1:.2%}  |  Top-5: {top5:.2%}")
    print(f"  Models saved to: {MODEL_DIR}")
    print(f"  Logs saved to:   {LOG_DIR}")
    print("=" * 60)


TARGET_CLASSES = [
    "brown plant hopper",
    "rice leaf roller",
    "asiatic rice borer",
    "yellow rice borer",
    "Locustoidea",
    "grain spreader thrips",
    "rice water weevil",
    "Phyllocnistis citrella Stainton",
    "Panonchus citri McGregor",
    "Icerya purchasi Maskell",
    "Toxoptera citricidus",
    "Papilio xuthus",
    "Deporaus marginatus Pascoe",
    "Prodenia litura",
]


if __name__ == "__main__":
    main()
