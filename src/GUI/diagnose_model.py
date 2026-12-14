"""
模型诊断脚本 —— 检查 TFLite 模型是否正常工作。
运行: python diagnose_model.py
"""
import os, sys, numpy as np
from PIL import Image

# ── 1. 检查模型文件 ──
BASE = os.path.dirname(os.path.abspath(__file__))
MODELS = {
    "FP16 TFLite": os.path.normpath(os.path.join(BASE, "..", "..", "models", "best_fp16.tflite")),
    "INT8 TFLite": os.path.normpath(os.path.join(BASE, "..", "..", "models", "best_int8.tflite")),
}
CLASS_NAMES = os.path.normpath(os.path.join(BASE, "resources", "class_names_zh.txt"))

print("=" * 60)
print("害虫识别模型诊断")
print("=" * 60)

for name, path in MODELS.items():
    ok = "✅ 存在" if os.path.exists(path) else "❌ 缺失"
    size = os.path.getsize(path) / 1024 if os.path.exists(path) else 0
    print(f"  {name}: {ok} ({size:.0f} KB)")

# ── 2. 检查类名 ──
with open(CLASS_NAMES, "r", encoding="utf-8") as f:
    names = [line.strip() for line in f if line.strip()]
print(f"\n  类名文件: {len(names)} 个类别")
print(f"  {names}")

# ── 3. 加载并检查 TFLite 模型 ──
import tensorflow as tf

for model_name, model_path in MODELS.items():
    if not os.path.exists(model_path):
        continue

    print(f"\n{'─' * 40}")
    print(f"[{model_name}]")
    try:
        interpreter = tf.lite.Interpreter(model_path=model_path)
        interpreter.allocate_tensors()
        inp = interpreter.get_input_details()[0]
        out = interpreter.get_output_details()[0]

        print(f"  输入 shape:  {inp['shape']}")
        print(f"  输入 dtype:  {inp['dtype']}")
        print(f"  输出 shape:  {out['shape']}")
        print(f"  输出 dtype:  {out['dtype']}")

        qp = inp.get("quantization_parameters", {})
        print(f"  量化 scale:  {qp.get('scales', 'N/A')}")
        print(f"  量化 zero:   {qp.get('zero_points', 'N/A')}")

        # ── 4. 用测试图片推理 ──
        # 创建三张不同的测试图
        test_images = {
            "纯灰色 (128,128,128)": Image.new("RGB", (224, 224), (128, 128, 128)),
            "纯绿色 (50,180,50)": Image.new("RGB", (224, 224), (50, 180, 50)),
            "纯棕色 (120,80,40)": Image.new("RGB", (224, 224), (120, 80, 40)),
        }

        for desc, img in test_images.items():
            arr = np.array(img, dtype=np.float32) / 255.0  # 归一化

            # 处理量化
            input_dtype = inp["dtype"]
            input_scale = float(qp["scales"][0]) if qp.get("scales") else None
            input_zp = int(qp["zero_points"][0]) if qp.get("zero_points") else None

            if input_dtype in (np.int8, np.uint8) and input_scale:
                arr = (arr / input_scale + input_zp)
                arr = np.clip(arr, -128, 127).astype(input_dtype)
            elif input_dtype in (np.int8, np.uint8):
                arr = (arr * 255.0 - 128.0).astype(np.int8)
            else:
                arr = arr.astype(np.float32)

            arr = np.expand_dims(arr, axis=0)

            interpreter.set_tensor(inp["index"], arr)
            interpreter.invoke()
            logits = interpreter.get_tensor(out["index"])[0]

            exp = np.exp(logits - np.max(logits))
            probs = exp / exp.sum()
            top3 = np.argsort(probs)[::-1][:3]

            print(f"\n  📷 {desc}:")
            print(f"     Logits 范围: [{logits.min():.4f}, {logits.max():.4f}]")
            print(f"     Logits std:   {logits.std():.4f}")
            for rank, idx in enumerate(top3):
                name = names[idx] if idx < len(names) else f"索引{idx}(越界!)"
                print(f"     Top{rank+1}: {name} ({probs[idx]:.4f})")

            if logits.std() < 0.001:
                print(f"     ⚠ Logits 几乎为常量——模型可能没加载权重！")

    except Exception as e:
        print(f"  ❌ 错误: {e}")

# ── 5. 对比：用 PyTorch 原版模型推理（如果可用） ──
print(f"\n{'─' * 40}")
print("[PyTorch 原版模型对比]")
PT_PATH = os.path.normpath(os.path.join(BASE, "..", "..", "models", "best.pt"))
if os.path.exists(PT_PATH):
    try:
        from ultralytics import YOLO
        model = YOLO(PT_PATH)
        print(f"  模型加载成功: {PT_PATH}")
        print(f"  类别: {list(model.names.values())}")

        for desc, img in test_images.items():
            results = model(img, verbose=False)
            probs = results[0].probs
            top3_idx = probs.top5[:3] if probs is not None else []
            print(f"\n  📷 {desc}:")
            for rank, idx in enumerate(top3_idx):
                conf = float(probs.data[idx])
                name = model.names[int(idx)]
                print(f"     Top{rank+1}: {name} ({conf:.4f})")
    except ImportError:
        print("  ⚠ ultralytics 未安装，跳过 PyTorch 对比")
    except Exception as e:
        print(f"  ❌ PyTorch 推理失败: {e}")
else:
    print(f"  ❌ 模型文件不存在: {PT_PATH}")

print(f"\n{'=' * 60}")
print("诊断完成。请把以上输出贴给我分析。")
print("=" * 60)
