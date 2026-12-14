# REBUILD.md — 跨机复刻 / 继续训练 / 继续开发 指南

> **本文件是给"另一台电脑上的执行 Agent"看的操作手册。**
> 文档里的每个数字都标注了来源：`[已验证]` = 在源机器上实测过；`[未验证]` = 来自代码逻辑或旧文档推断，没有实跑。
> 目标机器**不要**跳过任何一步的"✅ 验证"小节。验证不通过就停在原地查第 7 节，不要继续往下叠加问题。

| 项目 | 值 |
|---|---|
| 仓库 | https://github.com/wen-xiner/pest-detection-system |
| 分支 | `main` |
| 对标提交 | `1dcf0db`（feat: Web端/桌面端补齐 + 设计文档/截图/模型产物入库） |
| 文档生成日期 | 2026-12-14 |
| 源机器 | Windows 10/11，Python 3.11（项目 pycache 含 3.9/3.11 两套），NVIDIA RTX 4050 Laptop 6 GB `[已验证: pycache 与训练报告]` |

---

## 0. 先读这 4 条，再动手

1. **这里有两条路线，不要混着做。**
   - **路线 A（推荐先做）**：只复刻"能跑起来的系统"——clone + 模型 + 界面。**不需要训练、不需要下载数据集**，30–60 分钟。这是"复刻成功"的最低标准。
   - **路线 B**：完整复刻训练链路——下载 IP102、重建数据集、训 100 epochs、导出 TFLite。**数小时起步，且下载 3 GB 数据**。
2. **模型文件走 Git LFS。** 不装 `git lfs` 就 clone，你拿到的 `best_int8.tflite` 只有 **132 字节**（指针文件）`[已验证]`，界面会直接报"模型格式不正确或已损坏"。第 3 节 A1 必须先做。
3. **Python 必须是 3.8–3.12，推荐 3.11。** `tensorflow` 在 3.13/3.14 上没有可用轮子，装不上，界面就跑不起来 `[已验证: 源机器 3.13/3.14 环境缺 tensorflow，且 pip 无可装版本]`。
4. **不要用 `git clean` / 不要删 `.gitattributes`。** 后者定义 LFS 规则，删掉后所有模型文件会退化成普通大文件，仓库会被污染。

---

## 1. 事实基线（迁移前必须知道）

### 1.1 这是一个什么系统

农田害虫识别与预警系统（本科毕设级）。**分类任务，不是目标检测**：

- 数据集：IP102 → 筛出 **14 类** → YOLOv8n-cls 分类（224×224）
- 训练：`src/train_pest_model.py`（100 epochs，AdamW，label_smoothing=0.1，含"少数类过采样到 400 张"的离线增强）
- 导出：`best.pt → best.onnx → best_fp16.tflite / best_int8.tflite`
- 应用两端：**PyQt5 桌面端**（`src/GUI/`）+ **Flask Web 端**（`src/web/`，15 个路由，端口 5000）
- 知识库：`src/GUI/pest_advisor.py`（14 类害虫的防治建议，纯 Python 字典，无外部依赖）

> ⚠️ **关于 `pest_14classes/Test/` 的重要更正**：这个目录 **不是留出测试集**。实测 350 张图片的文件名与 `train/` 下 **100% 重合**（其中 78 张还是 `_aug` 增强图）→ 它是从训练集里抽出来的"演示样例图"，**只能用来演示界面，不能用来算准确率**（会虚高）。
> 真正可用的留出集要从 IP102 官方 `test.txt` 里筛（14 类共 **2884 张** `[已验证]`），做法见第 B8 节。

### 1.2 已推上仓库的模型产物（用来核对你的 clone 是否完整）

`[已验证：源机器实测字节数与 md5]`

| 文件 | 字节数 | MD5 | 说明 |
|---|---|---|---|
| `models/best.pt` | 2,999,041 | `c472731c5292bb2c26331c42f263c873` | PyTorch 权重，继续训练从它出发 |
| `models/best.onnx` | 5,841,013 | `b75dadd7f18441e73712a8a29059cf5b` | ONNX，通用部署 |
| `models/best_fp16.tflite` | 2,935,180 | `fc3864a10eeeae62df7ad91dd48c793d` | **界面实际加载的就是这个** |
| `models/best_int8.tflite` | 1,529,972 | `475d0c6360374a08873060aa1e0f429f` | 移动端量化版（当前界面未使用） |

### 1.3 指标基线

`[已验证：models/classification_report.csv，958 张验证集]`

| 指标 | 值 |
|---|---|
| Accuracy（Top-1） | **84.66%** |
| Macro avg F1 | **84.68%** |
| Weighted avg F1 | **84.68%** |
| 最好 3 类 | Papilio xuthus 0.9663 / Panonchus citri 0.9600 / Locustoidea 0.9270 |
| 最差 3 类 | asiatic rice borer 0.6699 / yellow rice borer 0.7238 / Deporaus marginatus 0.7692 |

> ⚠️ **注意口径冲突**：仓库里 `doc/PROJECT_STATUS_REPORT.md` 写的是 "Top-1 83.40% / Macro F1 83.28%"，与 CSV 的 84.66% 不一致，那是**更早一轮**训练的残留数字。
> **以 `models/classification_report.csv` 的 84.66% 为准**，不要引用 83.40%。
> Top-5 = 97.60% 只在文档里出现，CSV 没有该字段 → `[未验证]`。

### 1.4 源机器已验证 / 未验证清单（重要，别当成验证过）

| 事项 | 状态 |
|---|---|
| 仓库内容、文件数、LFS 上传、远端分支 | ✅ 已验证（486 文件，push 成功） |
| 模型文件字节数与 MD5 | ✅ 已验证 |
| 14 类 IP102 ID 映射、filter 脚本预期输出、增强后计数 | ✅ 已验证（脚本逻辑 + 实跑统计） |
| `class_names_zh.txt` 顺序与 `dataset.yaml` names 顺序一致 | ✅ 已验证（14 行逐一对齐，无错位） |
| **训练实跑能否跑通（torch/ultralytics）** | ❌ **未验证**——源机器没装 torch/ultralytics，只做了代码级核对 |
| **TFLite 导出实跑** | ❌ **未验证**——源机器没装 tensorflow |
| **GUI / Web 启动实跑** | ❌ **未验证**——源机器没装 PyQt5 与 flask |
| **IP102 下载链接可用性** | ❌ **未验证**——未实测下载 |

→ 也就是说：**代码逻辑、数据、模型、指标是核实过的；"在你机器上能不能跑通"必须由你实跑并回报。**

---

## 2. 仓库里有什么、没有什么（第一个坑就在这）

| 内容 | 在仓库 | 体积/说明 |
|---|---|---|
| 全部源码（GUI + Web + 6 个训练脚本） | ✅ | 约 3 MB |
| 4 个模型文件 | ✅ LFS | 45 MB |
| 评估产物（csv / 混淆矩阵 / 训练曲线） | ✅ | < 1 MB |
| 设计文档 + UML + 界面截图 | ✅ | 约 1.5 MB |
| IP102 索引文件（`classes/train/val/test.txt`） | ✅ | 4 个纯文本 |
| `pest_14classes/Test/` 350 张**演示样例图** | ✅ | 21.8 MB；⚠️ 与 `train/` 文件名 **100% 重合**（含 78 张 `_aug` 图），**不能当验证集用** `[已验证]` |
| **`pest_14classes/train/`（7164 张）** | ❌ **没有** | 343 MB，被 .gitignore |
| **`pest_14classes/val/`（959 张）** | ❌ **没有** | 34 MB，被 .gitignore |
| **`ip102/ip102_v1.1/images/`（75222 张）** | ❌ **没有** | 3.0 GB，被 .gitignore |
| **`training/` 训练检查点（last.pt / results.csv）** | ❌ **没有** | 所以**不能 `resume=True` 断点续训** |
| `requirements.txt` | ⚠️ 只有 `src/web/requirements.txt` | 训练与 GUI 依赖需自行安装 |

**结论：`git clone` 之后，你能立刻运行界面（路线 A），但训练必须先重建数据集（路线 B）。**

---

## 3. 路线 A：先把系统跑起来（不训练）

### A1. 装 Git LFS（必须先）

```powershell
git lfs install
```

macOS/Linux：`brew install git-lfs && git lfs install`

✅ **验证**：`git lfs version` 有输出且 ≥ 3.0。

### A2. Clone 并强制拉取 LFS 对象

```powershell
git clone https://github.com/wen-xiner/pest-detection-system.git
cd pest-detection-system
git lfs pull
```

✅ **验证（必做）**：

```powershell
# Windows
Get-Item models\best_int8.tflite | Select-Object Length
# macOS/Linux
ls -l models/best_int8.tflite
```

- 正确：**1,529,972 字节**（约 1.5 MB）
- 错误：**132 字节** → LFS 没拉下来，回到 A1 重装 `git lfs` 再 `git lfs pull`

再算一次 MD5 与 1.2 节表格比对（`certutil -hashfile models\best.pt MD5` 或 `md5sum`）。四个文件全对才继续。

### A3. 建 Python 3.11 虚拟环境

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -U pip
```

macOS/Linux：`python3.11 -m venv .venv && source .venv/bin/activate && python -m pip install -U pip`

✅ **验证**：`python -V` 显示 **3.11.x**。若显示 3.13/3.14，说明 venv 建错了，删掉重来。

### A4. 装界面依赖

```powershell
pip install tensorflow-cpu PyQt5 opencv-python matplotlib pandas Pillow flask
```

- 不要手动钉 `numpy` 版本，让 pip 按 tensorflow 的依赖自动解析。
- 如果之后出现 `_ARRAY_API not found` 一类的 numpy 二进制不兼容报错，再执行 `pip install "numpy<2"` 并重装一次 `tensorflow-cpu`。
- `tensorflow-cpu` 只用来跑 TFLite 推理，**不需要 GPU**，体积约 200 MB。

✅ **验证**：

```powershell
python -c "import numpy, tensorflow as tf, PyQt5, flask, cv2, matplotlib; print('numpy', numpy.__version__); print('tf', tf.__version__); print('ok')"
```

必须打印 numpy 1.x + tf 2.x + ok。

### A5. 启动桌面端

```powershell
cd src\GUI
python main.py
```

✅ **验证**：出现"害虫识别系统 — 稻田晨光"登录窗口（米黄/金色配色），注册一个账号能登入，切到"单张识别"选一张 `pest_14classes\Test\` 里的图，能出 Top-3 结果和防治建议，无弹窗报错。

> 常见小问题：控制台一堆 `oneDNN` / `TF-TRT` / `CPU instruction set` 警告 → 正常，忽略。

### A6. 启动 Web 端（可选）

```powershell
cd src\web
python app.py
```

浏览器打开 `http://localhost:5000`，同样要注册账号（**仓库里没有预置账号，首次必须注册**；数据库 `pest_history.db` 首次运行自动创建）。

✅ **验证**：登录 → 上传一张虫图 → 出 Top-3 → 历史记录里能查到。

### A7. 路线 A 验收标准

- [ ] 4 个模型文件字节数/MD5 与 1.2 节全对
- [ ] GUI 能登录、能识别一张 Test 图
- [ ] Web 能登录、能识别、历史记录可查
- [ ] `python -V` = 3.11.x

四条全打勾 = **复刻成功，可以交付演示**。路线 B 属于加分项。

---

## 4. 路线 B：完整复刻训练链路

> 预计：下载 3 GB + 数据筛选 5–15 分钟 + 训练（100 epochs，RTX 4050 6 GB 量级）**数小时** `[未验证：源机器训练耗时无记录，不要承诺具体时长]`。

### B1. 训练环境依赖（在 A3 的同一个 venv 里装）

```powershell
# 1) PyTorch（先按你的 CUDA 版本选 index-url）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
# 没有 NVIDIA GPU 就装 CPU 版：
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 2) 训练与评估
pip install ultralytics scikit-learn seaborn tqdm

# 3) 导出 TFLite（这一步历史上最容易卡）
pip install onnx onnxruntime onnx2tf tf_keras sng4onnx onnx_graphsurgeon
```

✅ **验证**：

```powershell
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available()); import ultralytics; print('ultralytics', ultralytics.__version__)"
```

- `cuda True` = GPU 可用（推荐）；`False` = 只能 CPU 训练，100 epochs 会非常慢，改用 B8 的备用方案。

### B2. 下载 IP102 v1.1（**版本必须是 v1.1**）

- 数据集全名：**IP102**（Insect Pest 102），这是唯一用的数据集，不要换成别的害虫集。
- 官方项目页：`https://github.com/xpwu95/IP102`（页面里提供 Google Drive / 百度网盘下载链接；**链接可用性未实测**，源机器当初就是这样拿到的）。
- 需要的是 `ip102_v1.1` 这一版（脚本里路径写死 `ip102_v1.1`）。

✅ **验证（关键：确认你拿到的是同一版本）**

仓库里 `ip102/ip102_v1.1/` 下已经推了 4 个索引文件，**它们就是版本指纹**。下载后逐个比对：

| 文件 | 行数 `[已验证]` | MD5 `[已验证]` |
|---|---|---|
| `classes.txt` | 102 | `8b2f03a3f71673b7e9aa98eb1323abf6` |
| `train.txt` | 45095 | `cb056d6ba69c44214ac1e59ecdc90cbe` |
| `val.txt` | 7508 | `46cacae5eac3b6c07708e81bd3ccd037` |
| `test.txt` | 22619 | `4c8310e2e2fa7f36c1da98913e3e5bee` |

四个全对 → 版本一致，后续划分就和源机器完全相同（这不是"差不多"，是一致的）。
有一个不对 → 你拿到的是 v1.0 或其他版本，**停下来换源**，否则类别 ID 会错位、数据划分全变。

再用 `images/` 张数二次确认：**75222 张** `[已验证]`，文件名形如 `00000.jpg`、`00001.jpg`。

### B3. 摆放到正确位置

```
<pest-detection-system 仓库根>/
└── ip102/
    └── ip102_v1.1/
        ├── classes.txt
        ├── train.txt
        ├── val.txt
        ├── test.txt
        └── images/        ← 75222 张 .jpg 平铺在这里
```

> 仓库里 `ip102/ip102_v1.1/images/` 被 .gitignore 忽略，所以这个目录**必须自己创建并放进去**，不要试图提交它。

### B4. 改 4 处硬编码路径（换机必改，否则脚本找不到数据）

`[已验证：逐个文件核对过行号]`

| # | 文件 | 行 | 现在的内容 | 改成 |
|---|---|---|---|---|
| 1 | `src/filter_dataset.py` | 12 | `INPUT_DIR  = Path("E:/pest-detection-system/ip102/ip102_v1.1")` | 你的实际路径 |
| 2 | `src/filter_dataset.py` | 13 | `OUTPUT_DIR = Path("E:/pest-detection-system/pest_14classes")` | 你的实际路径 |
| 3 | `src/train_pest_model.py` | 35 | `ROOT       = Path("E:/pest-detection-system")` | 你的仓库根路径 |
| 4 | `pest_14classes/dataset.yaml` | 2 | `path: E:/pest-detection-system/pest_14classes` | 不用手改，B5 会自动重写 |

建议在 Windows 上就用正斜杠形式（`Path("D:/work/pest-detection-system")`），避免转义踩坑。

### B5. 跑数据集筛选

```powershell
cd <仓库根>
python src/filter_dataset.py
```

脚本做的事（已核对源码）：读 `classes.txt` 建"类名→ID"表 → 从 `train.txt`/`val.txt` 里筛出 14 类的图片 → 复制到 `pest_14classes/train|val/<类名>/` → **重写 `dataset.yaml`**（`path` 自动写成本机绝对路径）。

✅ **验证（必须与下表逐类一致）** `[已验证：按官方 train/val.txt 实测统计]`

| 类名（英文，目录名） | train | val |
|---|---|---|
| brown plant hopper | 500 | 83 |
| rice leaf roller | 669 | 111 |
| asiatic rice borer | 631 | 106 |
| yellow rice borer | 302 | 50 |
| Locustoidea | 836 | 139 |
| grain spreader thrips | 103 | 18 |
| rice water weevil | 513 | 86 |
| Phyllocnistis citrella Stainton | 242 | 40 |
| Panonchus citri McGregor | 231 | 38 |
| Icerya purchasi Maskell | 433 | 72 |
| Toxoptera citricidus | 113 | 19 |
| Papilio xuthus | 269 | 45 |
| Deporaus marginatus Pascoe | 126 | 21 |
| Prodenia litura | 782 | 130 |
| **合计** | **5750** | **958** |

- 合计偏差 > 20 张 → 数据集版本不对（回 B2）或复制有失败（看脚本打印的 ERRORS）
- 出现 `NO SAMPLES` 的类 → IP102 缺该类图片，说明版本/解压不完整

### B6. 训练（会自动先做数据增强）

```powershell
cd <仓库根>          # ⚠️ 必须在仓库根目录运行，脚本里 YOLO("yolov8n-cls.pt") 是相对路径
python src/train_pest_model.py
```

脚本执行顺序（已核对源码）：
1. 统计增强前数据 → 2. **离线增强：把不足 400 张的类过采样到 400 张（只对 train）** → 3. 统计增强后数据 → 4. 算类权重 → 5. 从官方 `yolov8n-cls.pt` 开始训练 → 6. 画曲线 → 7. 用 val 评估 → 8. 导出 onnx/tflite → 9. 打印汇总

训练超参 `[已验证：读源码]`：`epochs=100, patience=30, imgsz=224, batch=32（显存<6GB 自动降 16）, optimizer=AdamW, lr0=0.001, weight_decay=0.0005, cos_lr=True, warmup_epochs=3, label_smoothing=0.1`

✅ **验证 1：增强后的数字必须是这样** `[已验证：源机器实际目录计数]`

| 类名 | 增强前 train | 增强后 train |
|---|---|---|
| yellow rice borer | 302 | **400** |
| grain spreader thrips | 103 | **400** |
| Phyllocnistis citrella Stainton | 242 | **400** |
| Panonchus citri McGregor | 231 | **400** |
| Toxoptera citricidus | 113 | **400** |
| Papilio xuthus | 269 | **400** |
| Deporaus marginatus Pascoe | 126 | **400** |
| 其余 7 类 | ≥ 400 | 不变 |
| **train 合计** | 5750 | **7164** |
| **val 合计** | 958 | **958（val 不增强）** |

脚本会打印 `[Info] Dataset statistics (after augmentation)`，看到 `train: 7164 images across 14 classes` 才算对。

> 增强生成的图片命名为 `<原名>_aug00001.jpg` 这种。**增强是随机的**，所以生成的具体图像与源机器不同，但数量一致。

✅ **验证 2：训练输出落盘**

```
training/pest_cls_14/weights/best.pt     ← 新训出的权重
training/pest_cls_14/weights/last.pt
training/pest_cls_14/results.csv         ← 每 epoch 指标
models/best.pt                           ← 脚本自动复制过来
models/best.onnx / best_fp16.tflite / best_int8.tflite
models/classification_report.csv   models/confusion_matrix.png   models/training_curves.png
```

✅ **验证 3：指标合理区间** `[参考源机器 84.66%]`

| 结果 | 判定 |
|---|---|
| Top-1 82%–88% | ✅ 正常（随机增强会让结果小幅波动） |
| Top-1 78%–82% | ⚠️ 偏低但可接受，检查类别数是否 14、增强是否只对 train |
| Top-1 < 75% | ❌ 异常，查 B5 数字是否对、是否有类 0 样本、是否误把 val 增强 |
| Top-1 > 90% | ⚠️ 可疑，很可能发生了 train/val 泄漏（例如把 Test 或 val 图混进 train） |

### B7. 单独评估 / 只导出（不重训时用）

```powershell
python src/eval_export.py
```

这个脚本用**已有的 `models/best.pt`** 重新评估并导出，不训练。适合"只想换格式"或"想复核指标"。

### B8. 构建**真正的**留出集并验证（源机器没做，建议你补上）

先重申：`pest_14classes/Test/` 的 350 张与 `train/` **文件名 100% 重合**，拿它算准确率没有意义（源机器截图里那个"100.00%"就是这么来的）。

真正的留出数据在 IP102 官方 `test.txt` 里，这 14 类合计 **2884 张** `[已验证]`：

| 类名 | 留出张数 | 类名 | 留出张数 |
|---|---|---|---|
| brown plant hopper | 251 | rice water weevil | 392 |
| rice leaf roller | 335 | Phyllocnistis citrella | 122 |
| asiatic rice borer | 316 | Panonchus citri | 116 |
| yellow rice borer | 152 | Icerya purchasi | 217 |
| Locustoidea | 419 | Toxoptera citricidus | 57 |
| grain spreader thrips | 52 | Papilio xuthus | 135 |
| rice water weevil | 257 | Deporaus marginatus | 63 |
| Prodenia litura | 392 | **合计** | **2884** |

**第 1 步：建留出集**（在仓库根目录，需已下载 IP102 images）：

```python
# 存成 tools/make_holdout.py 后运行：python tools/make_holdout.py
import shutil
from pathlib import Path

TARGET = ['brown plant hopper','rice leaf roller','asiatic rice borer','yellow rice borer',
          'Locustoidea','grain spreader thrips','rice water weevil',
          'Phyllocnistis citrella Stainton','Panonchus citri McGregor',
          'Icerya purchasi Maskell','Toxoptera citricidus','Papilio xuthus',
          'Deporaus marginatus Pascoe','Prodenia litura']

SRC, OUT = Path('ip102/ip102_v1.1'), Path('eval_holdout')
name2id = {}
for line in open(SRC / 'classes.txt', encoding='utf-8'):
    p = line.strip().split(' ', 1)
    if len(p) == 2:
        name2id[p[1].strip()] = int(p[0])
id2name = {name2id[n]: n for n in TARGET if n in name2id}

n = 0
for line in open(SRC / 'test.txt', encoding='utf-8'):
    parts = line.strip().rsplit(' ', 1)
    if len(parts) != 2:
        continue
    fname, cid = parts[0], int(parts[1])
    if cid not in id2name:
        continue
    dst = OUT / id2name[cid]
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SRC / 'images' / fname, dst / fname)
    n += 1
print('holdout images:', n)   # 期望 2884
```

**第 2 步：算准确率**（`[未验证：源机器未执行]`）：

```python
# 存成 tools/eval_holdout.py 后运行：python tools/eval_holdout.py
import os, sys
sys.path.insert(0, 'src/GUI')
from classifier import PestClassifier
from PIL import Image

TARGET = ['brown plant hopper','rice leaf roller','asiatic rice borer','yellow rice borer',
          'Locustoidea','grain spreader thrips','rice water weevil',
          'Phyllocnistis citrella Stainton','Panonchus citri McGregor',
          'Icerya purchasi Maskell','Toxoptera citricidus','Papilio xuthus',
          'Deporaus marginatus Pascoe','Prodenia litura']

clf = PestClassifier('models/best_fp16.tflite', 'src/GUI/resources/class_names_zh.txt')
zh2idx = {zh: i for i, zh in enumerate(clf.class_names_zh)}   # 中文名→训练索引（顺序已验证一致）

ok = tot = 0
for label in sorted(os.listdir('eval_holdout')):
    d = os.path.join('eval_holdout', label)
    if not os.path.isdir(d):
        continue
    true_idx = TARGET.index(label)
    for fn in os.listdir(d):
        img = Image.open(os.path.join(d, fn)).convert('RGB')
        pred_idx = zh2idx[clf.classify(img)[0][0]]
        tot += 1
        ok += int(pred_idx == true_idx)
print(f'holdout: {ok}/{tot} = {ok/tot:.2%}')
```

判定：

| 结果 | 判定 |
|---|---|
| ≥ 80% | ✅ 与 val 的 84.66% 接近，模型泛化正常 |
| 75%–80% | ✅ 可接受（留出集与验证集分布不同，低几个点是正常的） |
| 60%–75% | ⚠️ 存在一定过拟合，汇报里要写明，不要藏 |
| < 60% | ❌ 异常，先确认类别映射与 `_aug` 图是否混入留出集 |

> 注意：2884 张逐张用 TFLite 推理，CPU 上大约几分钟到十几分钟，属于正常。
> 这个留出集**不要**塞回训练，也不要基于它的结果反复调参（那就变成变相训练集了）。

### B9. 想"接着训"而不是重训

仓库**没有** `last.pt` 和 `args.yaml`，所以 ultralytics 的 `resume=True` 用不了。可行做法是**从已有权重微调**：

把 `src/train_pest_model.py` 第 397 行
```python
model = YOLO("yolov8n-cls.pt")
```
改成
```python
model = YOLO("models/best.pt")
```
再把 `epochs=100` 改成 20–30、`lr0` 降到 `0.0002`，就是"在原 84.66% 基础上继续优化"。这样组合仍然会先跑离线增强（已增强过的类不会再动，因为都 ≥400）。

---

## 5. 数据集专章（回答"下哪个、用哪些"）

### 5.1 用的数据集

- **IP102 v1.1**，102 类昆虫图像，共 75222 张 `[已验证]`
- 只使用其中 **14 类**，靠类名在 `classes.txt` 里匹配 ID

### 5.2 14 类与 IP102 ID 映射 `[已验证：实测匹配结果]`

> 这里的"ID"是 IP102 的原始类 ID；括号里是训练时 `dataset.yaml` 里的 0–13 索引（= `TARGET_CLASSES` 列表顺序）。

| 训练索引 | IP102 ID | 英文类名（= 目录名） | 中文名（界面显示） | 类别属性 |
|---|---|---|---|---|
| 0 | 7 | brown plant hopper | 褐飞虱 | 水稻 |
| 1 | 0 | rice leaf roller | 稻纵卷叶螟 | 水稻 |
| 2 | 3 | asiatic rice borer | 二化螟 | 水稻 |
| 3 | 4 | yellow rice borer | 三化螟 | 水稻 |
| 4 | 48 | Locustoidea | 蝗虫 | 通用 |
| 5 | 12 | grain spreader thrips | 稻蓟马 | 水稻 |
| 6 | 10 | rice water weevil | 稻水象甲 | 水稻 |
| 7 | 88 | Phyllocnistis citrella Stainton | 柑橘潜叶蛾 | 柑橘 |
| 8 | 74 | Panonchus citri McGregor | 柑橘全爪螨 | 柑橘 |
| 9 | 76 | Icerya purchasi Maskell | 吹绵蚧 | 柑橘 |
| 10 | 89 | Toxoptera citricidus | 橘蚜 | 柑橘 |
| 11 | 73 | Papilio xuthus | 柑橘凤蝶 | 柑橘 |
| 12 | 96 | Deporaus marginatus Pascoe | 芒果切叶象甲 | 果树 |
| 13 | 86 | Prodenia litura | 斜纹夜蛾 | 通用 |

**顺序绝对不能改。** `src/GUI/resources/class_names_zh.txt` 是 14 行中文名，按行号对应模型输出下标 `[已验证：与 dataset.yaml names 逐行一致]`。如果改顺序，模型识别结果会整体错位（比如把蝗虫显示成稻纵卷叶螟）。

### 5.3 划分规则

- **不自定义比例**，直接沿用 IP102 官方的 `train.txt` / `val.txt`（脚本就是这么写的）`[已验证：读源码]`
- 所以只要用的数据集版本一致，划分就与源机器**完全一致**，不是"差不多"
- `pest_14classes/Test/` 那 350 张**不是**从 `test.txt` 里抽的：实测文件名与 `train/` 下 100% 重合（含 78 张 `_aug` 图），是从训练集里拷出来的演示图。真正的留出集必须自己从 `test.txt` 建，见 B8 节。

### 5.4 增强规则 `[已验证：读源码 + 实测计数]`

- 只对 `train` 增强，`val` 保持原样
- 目标：每类补到 **400 张**（`TARGET_COUNT = 400`）
- 效果：train 5750 → **7164**，val 保持 958
- 少于 200 张的类会用"更重的增强"（`heavy=True`）

### 5.5 允许的偏差

| 项目 | 是否要求一致 |
|---|---|
| 14 类的选择与映射 | **必须一致** |
| train/val 划分（同一个 txt） | **必须一致** |
| 每类增强后的张数（400/7164） | **必须一致** |
| 增强生成的具体图像内容 | 允许不同（随机） |
| Top-1 准确率 | 允许 ±2 个点浮动（82%–88% 都可接受） |

---

## 6. 界面继续开发指引

### 6.1 代码地图

```
src/GUI/
├── main.py                  程序入口 + 全局 QSS 主题（「稻田晨光」金/米黄配色）
├── classifier.py            TFLite INT8/FP16 推理封装（预处理 + Top-3）
├── database.py              SQLite：history 表 + users 表（SHA-256 密码）
├── pest_advisor.py          14 类防治建议字典（改文案只动这里）
├── diagnose_model.py        模型诊断脚本（对比 fp16/int8 输出）
├── resources/class_names_zh.txt   ← 14 行中文名，顺序即类别索引
└── ui/
    ├── auth_window.py       登录/注册
    ├── main_window.py       主界面：单张/批量/摄像头/视频 4 种模式 + 阈值切换
    ├── history_window.py    历史记录（筛选/删除/导出）
    ├── analysis_window.py   统计图表 + PDF 报告导出（matplotlib）
    └── advice_window.py     防治建议弹窗

src/web/
├── app.py                   Flask：登录/识别/批量/历史/CSV/统计 共 15 个路由
├── requirements.txt         web 端依赖
├── templates/               base/login/index/history
└── static/css|js

src/  （训练侧，4 个脚本，独立于界面）
├── filter_dataset.py        IP102 → 14 类 YOLOv8-cls 结构
├── train_pest_model.py      训练主流程（含增强、评估、导出）
├── eval_export.py           仅评估 + 导出
└── augmentation.py          离线增强 + 训练增强配置 + TTA 工具
```

### 6.2 模型加载位置（改模型只改这两处）

| 端 | 文件:行 | 路径 |
|---|---|---|
| 桌面端 | `src/GUI/ui/main_window.py:27` | `../../../models/best_fp16.tflite` |
| Web 端 | `src/web/app.py:21` | `../../models/best_fp16.tflite` |

两处都是相对路径，换机不用改。**两端用的都是 FP16，不是 INT8。** 想换 INT8 就改这两行的文件名，但注意 INT8 需要量化输入（`classifier.py` 里已处理 scale/zero_point）。

### 6.3 平台差异

- `src/GUI/ui/analysis_window.py:32-39` 把中文字体路径写死成 `C:/Windows/Fonts/msyh.ttc` 等 Windows 路径 → macOS/Linux 上图表中文会变方块，改用系统里任意支持中文的 ttf（`fc-list :lang=zh` 找）
- `cv2.VideoCapture(0)` 摄像头索引在部分机器上要改成 1
- Web 端 `app.run(host="0.0.0.0", port=5000, debug=True)`，`debug=True` 只适合开发

---

## 7. 故障排查矩阵

| 症状 | 原因 | 方案 A | 方案 B（备用） |
|---|---|---|---|
| `best_int8.tflite` 只有 132 字节 | 没装/没跑 git lfs | `git lfs install && git lfs pull` | 重 clone（**先确认 lfs 已装**） |
| GUI 弹"模型格式不正确或已损坏" | 同上，加载到 LFS 指针 | 同上 | 检查 4 个模型 MD5 是否与 1.2 节一致 |
| `ModuleNotFoundError: tensorflow` | Python 3.13/3.14 装不上 TF | 用 3.11 建 venv 重装 | conda 建 `python=3.11` 环境 |
| `No module named 'ultralytics'` | 没装训练依赖 | 见 B1 | 单独 `pip install ultralytics` |
| `YOLO("yolov8n-cls.pt")` 报找不到文件 | 不在仓库根目录运行 | `cd` 到仓库根再跑 | 联网让 ultralytics 自动下载权重 |
| `No images found` / dataset 路径错 | `dataset.yaml` 的 `path` 还是 `E:/...` | 重跑 `filter_dataset.py`（自动重写 yaml） | 手改 `path` 为本机绝对路径 |
| **B5 各类数字对不上表** | IP102 不是 v1.1 | 比对 4 个 txt 的 MD5 | 换下载源，直到 MD5 一致 |
| **训练 Top-1 < 75%** | 增强没跑/类别数错/有类 0 样本 | 看脚本打印的 after-augmentation 是否 7164 | 加 `--no-augment` 对比，确认增强是否生效 |
| **训练 Top-1 > 90%** | train/val 泄漏 | 检查 val 是否被增强（应 958） | 检查 val 里是否混入了 `_aug` 图或与 train 重复的图 |
| TFLite 导出失败（onnx2tf / ai-edge-litert） | 依赖缺失或平台不支持 | 按 B1 第 3 组补装 | **直接用仓库里已推的 tflite**（模型未变时完全够用），只留 `best.pt` 训练 |
| 训练时显存不足 OOM | batch 太大 | 脚本已对 6 GB 自动降 batch=16 | 手改 `batch=8`，或 `imgsz=160` |
| GUI 中文变方块（图表） | 字体路径写死 Windows | 改 `analysis_window.py` 的字体候选列表 | 装思源黑体并指过去 |
| Web 登录报 500 | `pest_history.db` 权限/残留 | 删掉 db 文件重跑（会自动重建） | 手动 `python -c "from database import init_db; init_db()` |
| `numpy` 相关诡异报错 | 装了 numpy 2.x | `pip install "numpy<2"` | 重装 tensorflow-cpu 让它自带依赖 |

---

## 8. 路线 B 失败时的降级策略

**优先级从高到低，任何一步卡住都可以降级，不要死磕：**

1. **训练跑不通** → 只做路线 A（用仓库模型），训练作为"文档说明 + 未在本机复现"处理。系统演示不受影响。
2. **数据集下不到** → 用仓库里的 `Test/`（350 张）临时拆成小 `train/val`，能跑通"筛选 → 增强 → 训练 → 导出"全链路，**只证明流程通，训出的模型没有实际意义**，汇报时必须说清。
3. **TFLite 导出失败** → 用仓库已推的 tflite；只训练得到 `best.pt`。界面照常跑。
4. **没有 GPU** → `--no-augment` 之外再把 `epochs` 降到 20 做一次"能跑通"的验证，不要指望 CPU 跑完 100 epochs。
5. **Python 3.11 装不上** → 3.10 也可以；再不行用 conda（`conda create -n pest python=3.11`）。

---

## 9. 完成后必须回报的验收表（请对面填好发回）

| # | 检查项 | 期望 | 实际 |
|---|---|---|---|
| 1 | `git lfs version` | ≥ 3.0 | |
| 2 | 4 个模型文件字节数 | 见 1.2 节 | |
| 3 | `python -V` | 3.11.x | |
| 4 | GUI 能否识别一张 Test 图 | 能 | |
| 5 | Web 能否登录+识别 | 能 | |
| 6 | IP102 四个 txt 的 MD5 | 见 B2 表 | |
| 7 | `filter_dataset.py` 输出 train/val | 5750 / 958 | |
| 8 | 增强后 train 张数 | 7164 | |
| 9 | 训练 Top-1 / Macro F1 | 82%–88% / ≥0.82 | |
| 10 | 官方留出集 2884 张准确率（B8） | ≥ 75% | |

**第 1–5 项是硬指标**，全过就算复刻成功；6–10 项属于训练复现，过了是加分。

---

## 10. 明确不要做的事

1. 不要用 Python 3.13/3.14（tensorflow 没有轮子）。
2. 不要换成 IP102 v1.0 或其他害虫数据集（类 ID、划分都会变）。
3. 不要改 14 类的**顺序**（`class_names_zh.txt` 靠行号对应模型下标）。
4. 不要删 `.gitattributes`（LFS 规则）。
5. 不要把 `ip102/.../images/`、`pest_14classes/train|val/`、`training/`、`pest_history.db`、`*.npy` 提交进仓库。
6. 不要把 `eval_holdout/`（B8 建的留出集）塞回训练，也不要基于它的结果反复调参。
7. 不要把 `doc/PROJECT_STATUS_REPORT.md` 里的 **83.40%** 当最终指标，以 `models/classification_report.csv` 的 **84.66%** 为准。
8. 不要覆盖 `models/` 下已有的模型文件后再声称"复刻完成"—— 覆盖前先备份，并记录新旧 MD5。
9. 不要用 `pest_14classes/Test/` 算准确率、也不要写进论文/汇报表格（它与训练集 100% 重叠，结果虚高）。它只能用来演示界面。

---

## 附：一份最短的"我现在该做什么"决策树

```
你只想让系统跑起来给人看？
  └─ 走路线 A（第 3 节），到 A7 打四个勾就结束。

你要复现训练 / 改模型 / 写论文实验？
  └─ 先把路线 A 跑通（证明环境没问题）
     └─ 再走路线 B：B2 下数据 → B3 摆位置 → B4 改路径 → B5 筛数据（对数字）
        → B6 训练（对 7164 与 Top-1 区间）→ B8 从官方 test.txt 建留出集验证

你只想改界面 / 加功能？
  └─ 路线 A 跑到 A4 就行，然后直接看第 6 节的代码地图。
```

*本文档由源机器 Agent 依据实测数据生成；标注 `[未验证]` 的项必须由目标机器实跑确认后再对外表述为"已完成"。*
