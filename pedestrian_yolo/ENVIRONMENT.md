# 复现环境说明

本项目**复用机器上已有的 conda 环境 `yolo11`**，无需新建。
以下记录精确版本，便于换机复现。

## 1. 当前环境

| 项 | 值 |
|---|---|
| conda | 24.9.2 |
| 环境名 | `yolo11` |
| Python | 3.11.16 |
| PyTorch | 2.14.0+cu126（CUDA 12.6 构建） |
| torchvision | 0.29.0+cu126 |
| Ultralytics | 8.4.156（本地源码以可编辑模式安装） |
| cuDNN | 91002 |
| numpy | 2.4.6 |
| opencv-python | 5.0.0.93 |

> **注意**：`ultralytics` 是指向本地源码仓库的可编辑安装。若该仓库被修改，行为会随之改变。
> 如需完全隔离，可执行 `conda create --clone yolo11 -n pedyolo`。

## 2. GPU 检查

运行 `nvidia-smi` 与项目环境自检，确认驱动可用且 PyTorch 能识别 CUDA 设备。

## 3. 首次运行前自检

```powershell
conda activate yolo11
Set-Location "<项目英文路径>"
python scripts\check_env.py --root . --ascii-root .
```

期望看到 `[OK] 全部检查通过，可开始训练`。

## 4. 训练

```powershell
conda activate yolo11
Set-Location "<项目英文路径>"

# 冒烟测试（1 epoch @320，约 30 秒，验证流水线）
python scripts\train.py --fold 1 --smoke --device cpu

# 正式训练（自动选设备：有卡用卡，无卡用 CPU）
python scripts\train.py --fold 1 --epochs 100 --imgsz 640

# 强制指定
python scripts\train.py --fold 1 --device 0      # GPU
python scripts\train.py --fold 1 --device cpu    # CPU
```

## 5. ⚠️ 中文路径陷阱（本项目必须遵守）

项目真实路径含中文：`<项目实际路径>`

**Windows 下 `cv2.imread` 无法读取含中文的绝对路径**，实测返回 `None`，会导致训练直接失败。
`np.fromfile + cv2.imdecode` 可以绕过，但 Ultralytics 内部固定使用 `imread`。

**解决方案**：建立 ASCII 目录联接，训练统一走 `<项目英文路径>`。

```powershell
# 已创建，如丢失可重建（无需管理员）
New-Item -ItemType Junction -Path "<项目英文路径>" -Target "<项目实际路径>"
```

- 文件真实位置仍在作业目录（提交不受影响）
- 数据集 yaml 与图像列表中的 `path:` 一律使用 `./...`
- `scripts/train.py` 会自动检测并强制走 ASCII 路径

## 6. 目录结构

```
pedestrian_yolo/
├── configs/
│   └── base.yaml              # 基线配置（B0/B1/B2 + 评价协议 + T1-T4 定义）
├── data/
│   ├── raw/PennFudanPed/      # 原始数据（170 图 / 170 掩码 / 170 标注）
│   └── processed/
│       ├── images/            # 170 张 PNG
│       ├── labels/            # YOLO 格式标签
│       ├── splits/            # 5 折划分（stem 列表）
│       ├── lists/             # 5 折划分（ASCII 绝对路径）
│       ├── fold{1..5}.yaml    # Ultralytics 数据集配置
│       ├── pennfudan.yaml     # 全量配置（参考）
│       └── stats.json         # 数据集统计（含标注层级分析）
├── weights/
│   └── yolo11s.pt             # 18.4 MB, 9.46M 参数
├── src/data/prepare.py        # 解析 PASCAL 标注 → YOLO 格式 + 统计 + 划分
├── scripts/
│   ├── check_env.py           # 环境自检
│   ├── make_fold_yaml.py      # 生成每折 yaml（ASCII 路径）
│   └── train.py               # 训练入口（设备自适应）
├── runs/                      # 训练输出
└── results/                   # 汇总表（待填）
```

## 7. 已知性能基线（CPU）

| 配置 | 训练速度 | 单 epoch | 验证 |
|---|---|---|---|
| 320 @ batch 8 | ~1.1 it/s | ~26 s | 3.0 s |
| 640 @ batch 8 | 见 `runs/bench640` | — | — |
| 推理 | — | — | 72 ms/图 @320 |

> CPU 上完成「5 折 × 3 种子 × 100 epochs」不现实（估算 >40 小时）。
> **建议等 GPU 接入后再跑全量实验**，CPU 仅用于流水线验证与调试。

## 8. 换机重建环境

```powershell
# 方式一：克隆现有环境（最快）
conda create --clone yolo11 -n pedyolo

# 方式二：按 requirements.txt 安装
conda create -n pedyolo python=3.11 -y
conda activate pedyolo
pip install -r requirements.txt
```

> 使用 NVIDIA GPU 时，按驱动版本选择兼容的 CUDA 12.x 版 PyTorch。若 `requirements.txt` 装到 CPU 版，
> 请改用官方 CUDA 索引：
> `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126`
