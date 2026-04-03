import sys
from datetime import datetime

log_file = f"train_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
err_file = f"train_err_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"

sys.stdout = open(log_file, "w", encoding="utf-8")
sys.stderr = open(err_file, "w", encoding="utf-8")

from ultralytics import YOLO
import torch
print("=" * 60)
print("YOLOv8 害虫检测模型训练")
print("=" * 60)
print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("Using CPU (slow, but works)")

print("\nLoading YOLOv8n model...")
model = YOLO("yolov8n.pt")
print("Model loaded OK")

print("\nStarting training...")
print("Dataset: IP102 (102 classes)")
print("Epochs: 100")
print("Batch size: 8 (CPU mode)")
print("Image size: 640")
print("=" * 60)

results = model.train(
    data="dataset/ip102_yolo/ip102.yaml",
    epochs=100,
    imgsz=640,
    batch=8,
    device="cpu",
    project="models",
    name="pest_yolov8",
    pretrained=True,
    mosaic=1.0,
    mixup=0.1,
    freeze=10,
    lr0=0.01,
    lrf=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    warmup_epochs=3.0,
    box=7.5,
    cls=0.5,
    dfl=1.5,
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    degrees=0.0,
    translate=0.1,
    scale=0.5,
    fliplr=0.5,
    close_mosaic=10,
    amp=False,
    workers=0,
    patience=50,
    verbose=True,
)

print("\n" + "=" * 60)
print("Training completed!")
print("=" * 60)
best_model = "models/pest_yolov8/weights/best.pt"
print(f"Best model: {best_model}")

sys.stdout.close()
sys.stderr.close()
