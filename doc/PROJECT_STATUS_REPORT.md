# 农田害虫实时识别与预警系统 — 项目阶段报告

**报告日期**：2026-05-11
**当前阶段**：Phase 1 已完成，Phase 2 待启动

---

## 1. 项目概述

本项目基于 IP102 害虫数据集，筛选 14 类常见农田害虫，使用 YOLOv8n-cls 训练分类模型，最终部署至 Android 端实现实时识别与预警。

**14 类目标害虫**：

| # | 类别名称 | 训练集 | 验证集 | 合计 |
|---|---------|--------|--------|------|
| 1 | brown plant hopper | 500 | 83 | 583 |
| 2 | rice leaf roller | 669 | 111 | 780 |
| 3 | asiatic rice borer | 631 | 106 | 737 |
| 4 | yellow rice borer | 302 | 50 | 352 |
| 5 | Locustoidea | 836 | 139 | 975 |
| 6 | grain spreader thrips | 103 | 18 | 121 |
| 7 | rice water weevil | 513 | 86 | 599 |
| 8 | Phyllocnistis citrella Stainton | 242 | 40 | 282 |
| 9 | Panonchus citri McGregor | 231 | 38 | 269 |
| 10 | Icerya purchasi Maskell | 433 | 72 | 505 |
| 11 | Toxoptera citricidus | 113 | 19 | 132 |
| 12 | Papilio xuthus | 269 | 45 | 314 |
| 13 | Deporaus marginatus Pascoe | 126 | 21 | 147 |
| 14 | Prodenia litura | 782 | 130 | 912 |
| **合计** | | **5,750** | **958** | **6,708** |

---

## 2. Phase 0：数据集筛选

### 2.1 数据集结构

```
E:/pest-detection-system/pest_14classes/
├── dataset.yaml              # YOLOv8 分类数据集配置
├── train/
│   ├── brown plant hopper/   (500)
│   ├── rice leaf roller/     (669)
│   ├── asiatic rice borer/   (631)
│   ├── ...                   (共14个类别文件夹)
└── val/
    ├── brown plant hopper/   (83)
    ├── rice leaf roller/     (111)
    ├── asiatic rice borer/   (106)
    └── ...                   (共14个类别文件夹)
```

### 2.2 确认结果

- **状态**：✅ 完成
- **类别数**：14 类（全部匹配目标列表）
- **训练集**：5,750 张图片
- **验证集**：958 张图片
- **总计**：6,708 张图片
- **脚本**：`E:/pest-detection-system/filter_dataset.py`

---

## 3. Phase 1：模型训练与导出

### 3.1 模型文件清单

| 文件名 | 大小 | 修改时间 | 格式说明 |
|--------|------|----------|----------|
| `best.pt` | 2.9 MB | 2026-05-11 18:32 | PyTorch 权重（YOLOv8n-cls） |
| `best.onnx` | 5.6 MB | 2026-05-11 19:58 | ONNX 通用部署格式 |
| `best_fp16.tflite` | 2.8 MB | 2026-05-11 19:58 | TFLite FP16（移动端） |
| `best_int8.tflite` | 1.5 MB | 2026-05-11 20:05 | TFLite INT8 量化（移动端） |

### 3.2 训练配置

| 参数 | 值 |
|------|-----|
| 模型 | YOLOv8n-cls（1.45M 参数，3.4 GFLOPs） |
| 输入尺寸 | 224×224 |
| Epochs | 100 |
| Batch Size | 16 |
| 优化器 | AdamW（lr=0.001, weight_decay=0.0005） |
| 学习率策略 | Cosine + Warmup（3 epochs） |
| 硬件 | NVIDIA RTX 4050 Laptop GPU（6GB） |

### 3.3 训练结果

| 指标 | 数值 |
|------|------|
| **Top-1 Accuracy** | **83.40%** |
| **Top-5 Accuracy** | **97.60%** |
| Macro Avg F1 | 83.28% |
| Weighted Avg F1 | 83.50% |

**表现最好的 3 个类别**：

| 类别 | F1-score | Support |
|------|----------|---------|
| Papilio xuthus | **0.9773** | 45 |
| Panonchus citri McGregor | **0.9315** | 38 |
| Locustoidea | **0.8989** | 139 |

**表现最差的 3 个类别**：

| 类别 | F1-score | Support |
|------|----------|---------|
| asiatic rice borer | **0.7117** | 106 |
| Toxoptera citricidus | **0.7273** | 19 |
| yellow rice borer | **0.7368** | 50 |

### 3.4 生成的报告文件

| 文件 | 路径 | 大小 |
|------|------|------|
| 分类报告 CSV | `E:/pest-detection-system/models/classification_report.csv` | 868 B |
| 混淆矩阵 PNG | `E:/pest-detection-system/models/confusion_matrix.png` | 271 KB |
| 训练曲线图 | `E:/pest-detection-system/models/training_curves.png` | 191 KB |

### 3.5 生成的脚本文件

| 文件 | 路径 | 大小 |
|------|------|------|
| 数据集筛选脚本 | `E:/pest-detection-system/filter_dataset.py` | 6.5 KB |
| 训练脚本 | `E:/pest-detection-system/train_pest_model.py` | 14 KB |
| 评估导出脚本 | `E:/pest-detection-system/eval_export.py` | 5.9 KB |

---

## 4. Phase 1 问题记录

| # | 问题 | 状态 | 解决方案 |
|---|------|------|----------|
| 1 | YOLOv8 分类训练 `data` 参数必须为目录路径而非 yaml | ✅ 已解决 | 修改为 `data=str(DATA_DIR)` |
| 2 | `torch.cuda.get_device_properties().total_mem` 属性不存在 | ✅ 已解决 | 改为 `.total_memory`（PyTorch 2.5+ API 变更） |
| 3 | 分类报告全 0（类名排序不匹配） | ✅ 已解决 | evaluate_model 改用 `model.names` 获取真实类名顺序 |
| 4 | `model.save()` 返回 None | ✅ 已解决 | 改用 `shutil.copy2()` 直接复制 best.pt |
| 5 | ONNX 导出卡在 `onnxruntime-gpu` 自动安装 | ✅ 已解决 | 手动 `pip install onnxruntime-gpu` |
| 6 | TFLite 导出缺少 `onnx2tf` 等依赖 | ✅ 已解决 | 手动安装 `onnx2tf tf_keras sng4onnx onnx_graphsurgeon` |
| 7 | `ai-edge-litert` 不支持 Python 3.9 / Windows | ⚠️ 未解决 | 警告可忽略，TFLite 导出仍成功 |
| 8 | GitHub 下载缓慢导致训练超时 | ✅ 已解决 | 预处理本地模型文件 |

---

## 5. Phase 2：Android 开发状态

| 项目 | 状态 |
|------|------|
| 代码生成 | ❌ 未开始 |
| TFLite 模型 | ✅ 已就绪（best_int8.tflite, 1.5MB） |
| 待完成 | Android 项目搭建、模型集成、UI 开发、实时推理 |

---

## 6. 文件完整性检查清单

| 文件路径 | 预期大小 | 存在 | 备注 |
|----------|----------|------|------|
| `E:/pest-detection-system/pest_14classes/dataset.yaml` | <1 KB | ✅ | 14 类配置 |
| `E:/pest-detection-system/pest_14classes/train/` | 14 文件夹 | ✅ | 5,750 张图片 |
| `E:/pest-detection-system/pest_14classes/val/` | 14 文件夹 | ✅ | 958 张图片 |
| `E:/pest-detection-system/models/best.pt` | ~2.9 MB | ✅ | PyTorch 模型 |
| `E:/pest-detection-system/models/best.onnx` | ~5.6 MB | ✅ | ONNX 模型 |
| `E:/pest-detection-system/models/best_fp16.tflite` | ~2.8 MB | ✅ | TFLite FP16 |
| `E:/pest-detection-system/models/best_int8.tflite` | ~1.5 MB | ✅ | TFLite INT8 |
| `E:/pest-detection-system/models/classification_report.csv` | ~1 KB | ✅ | 分类报告 |
| `E:/pest-detection-system/models/confusion_matrix.png` | ~271 KB | ✅ | 混淆矩阵 |
| `E:/pest-detection-system/models/training_curves.png` | ~191 KB | ✅ | 训练曲线 |
| `E:/pest-detection-system/filter_dataset.py` | ~6.5 KB | ✅ | 数据筛选脚本 |
| `E:/pest-detection-system/train_pest_model.py` | ~14 KB | ✅ | 训练脚本 |
| `E:/pest-detection-system/eval_export.py` | ~5.9 KB | ✅ | 评估导出脚本 |
| `E:/pest-detection-system/training/pest_cls_14/` | — | ✅ | 训练输出目录 |

**完整性**：13/13 项全部就绪 ✅

---

## 7. 下一步建议

### 7.1 Phase 2 Android 开发方案对比

| 方案 | 描述 | 优点 | 缺点 | 预计时间 |
|------|------|------|------|----------|
| **A: TFLite + CameraX** | 直接使用 TFLite 模型 + Android CameraX API | 最小依赖，离线运行 | 需手动处理前后处理 | 2-3 天 |
| **B: ML Kit + 自定义模型** | 使用 Google ML Kit 加载自定义 TFLite | 简化推理管道 | 需 Google Play Services | 2-3 天 |
| **C: ONNX Runtime Mobile** | 使用 ONNX 模型 + ONNX Runtime for Android | 跨平台兼容 | 包体积较大 | 3-4 天 |

### 7.2 推荐方案

**推荐方案 A**（TFLite + CameraX），理由：
- `best_int8.tflite` 仅 1.5 MB，适合移动端
- 无需网络连接，100% 离线推理
- 无额外 SDK 依赖，APK 体积小
- 推理速度快（INT8 量化）

### 7.3 Phase 2 任务拆解

1. 搭建 Android 项目（Kotlin/Java，Gradle）
2. 集成 `best_int8.tflite` 到 assets
3. 实现 CameraX 实时取景
4. TFLite Interpreter 推理管道（224×224 预处理）
5. 结果 UI（Top-3 预测 + 置信度）
6. 测试与优化

---

*报告由实际文件系统检查生成，所有数据已核实。*
