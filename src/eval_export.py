"""
Evaluation & Export only — uses already-trained best.pt.
"""
import os
import sys
import shutil
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

warnings.filterwarnings("ignore")
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["ULTRALYTICS_NO_AUTOINSTALL"] = "1"

ROOT       = Path("E:/pest-detection-system")
DATA_DIR   = ROOT / "pest_14classes"
MODEL_DIR  = ROOT / "models"
BEST_PT    = MODEL_DIR / "best.pt"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


def plot_confusion_matrix(y_true, y_pred, class_names, save_path):
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True)
    cm_norm = np.nan_to_num(cm_norm)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(24, 10))

    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names,
                ax=ax1, cbar_kws={"shrink": 0.8})
    ax1.set_title("Confusion Matrix (Counts)", fontsize=14)
    ax1.set_xlabel("Predicted")
    ax1.set_ylabel("True")

    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="YlOrRd",
                xticklabels=class_names, yticklabels=class_names,
                ax=ax2, cbar_kws={"shrink": 0.8})
    ax2.set_title("Confusion Matrix (Normalized)", fontsize=14)
    ax2.set_xlabel("Predicted")
    ax2.set_ylabel("True")

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Confusion matrix -> {save_path}")


def main():
    from ultralytics import YOLO

    print("=" * 60)
    print("Evaluation & Export — Pest Classification")
    print("=" * 60)

    if not BEST_PT.exists():
        print(f"ERROR: Model not found at {BEST_PT}")
        sys.exit(1)

    # ── Load model (CPU to avoid WinError 1455) ──
    print(f"\nLoading {BEST_PT} ...")
    model = YOLO(str(BEST_PT))

    # Model's class order (alphabetical)
    model_names = list(model.names.values())
    name_to_idx = {name: i for i, name in enumerate(model_names)}
    print(f"  {len(model_names)} classes: {model_names}")

    # ── Evaluate: Top-1, Top-5 via model.val() ──
    print("\n[1] Running model.val() on validation set...")
    val_results = model.val(data=str(DATA_DIR), split="val", verbose=False)
    top1 = val_results.top1
    top5 = val_results.top5
    print(f"  Top-1 Accuracy: {top1:.4f} ({top1 * 100:.2f}%)")
    print(f"  Top-5 Accuracy: {top5:.4f} ({top5 * 100:.2f}%)")

    # ── Per-image prediction for detailed report ──
    print("\n[2] Per-image inference for detailed metrics...")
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

    print(f"  Total predictions: {len(y_true_list)}")

    # ── Classification report ──
    print("\n[3] Classification report:")
    report = classification_report(y_true_list, y_pred_list,
                                   target_names=model_names, zero_division=0)
    print(report)

    report_dict = classification_report(y_true_list, y_pred_list,
                                        target_names=model_names,
                                        zero_division=0, output_dict=True)
    csv_path = MODEL_DIR / "classification_report.csv"
    df_report = pd.DataFrame(report_dict).transpose()
    df_report.to_csv(csv_path, float_format="%.4f")
    print(f"  Report -> {csv_path}")

    # ── Confusion matrix ──
    cm_path = MODEL_DIR / "confusion_matrix.png"
    plot_confusion_matrix(y_true_list, y_pred_list, model_names, cm_path)

    # ── Export ──
    print("\n[4] Exporting models...")
    # 4.1 Copy best.pt
    best_dst = MODEL_DIR / "best.pt"
    shutil.copy2(str(BEST_PT), str(best_dst))
    print(f"  [1/4] PyTorch -> {best_dst}")

    # 4.2 ONNX
    try:
        onnx_path = model.export(format="onnx", imgsz=224, simplify=True, device="cpu")
        onnx_src = Path(onnx_path)
        onnx_dst = MODEL_DIR / "best.onnx"
        if onnx_src != onnx_dst and onnx_src.exists():
            shutil.move(str(onnx_src), str(onnx_dst))
        print(f"  [2/4] ONNX -> {onnx_dst}")
    except Exception as e:
        print(f"  [2/4] ONNX FAILED: {e}")

    # 4.3 FP16 TFLite
    try:
        tflite_path = model.export(format="tflite", imgsz=224, int8=False, half=True)
        tflite_src = Path(tflite_path)
        tflite_dst = MODEL_DIR / "best_fp16.tflite"
        if tflite_src != tflite_dst and tflite_src.exists():
            shutil.move(str(tflite_src), str(tflite_dst))
        print(f"  [3/4] FP16 TFLite -> {tflite_dst}")
    except Exception as e:
        print(f"  [3/4] FP16 TFLite FAILED: {e}")

    # 4.4 INT8 TFLite
    try:
        tflite_path = model.export(format="tflite", imgsz=224, int8=True, data=str(DATA_DIR))
        tflite_src = Path(tflite_path)
        tflite_dst = MODEL_DIR / "best_int8.tflite"
        if tflite_src != tflite_dst and tflite_src.exists():
            shutil.move(str(tflite_src), str(tflite_dst))
        print(f"  [4/4] INT8 TFLite -> {tflite_dst}")
    except Exception as e:
        print(f"  [4/4] INT8 TFLite FAILED: {e}")

    print("\n" + "=" * 60)
    print(f"Done. Top-1: {top1:.2%} | Top-5: {top5:.2%}")
    print(f"Models in: {MODEL_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
