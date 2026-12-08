# 基于 YOLO 的行人目标检测与漏检分析研究

课题代码工程。基线模型 **YOLO11s**，数据集 **Penn-Fudan**，聚焦漏检（miss / false negative）的归因与改进。

---

## 快速开始

CityPersons 改进一的 B1 复评、忽略区处理、分类损失和四组训练命令见[开发与复现说明](../01_开发文档/改进一_忽略区屏蔽与质量感知分类/README.md)。正式训练与复评见[实验记录](../04%20实验结果分析/改进一_忽略区屏蔽与质量感知分类/reports/正式实验记录.md)。

CityPersons 改进二的 P2 模型初始化、训练和评估见[复现指南](../01_开发文档/改进二_P2小目标检测头/REPRODUCE.md)。

CityPersons 改进三的训练和评估请参见[复现指南](../01_开发文档/改进三_遮挡感知双框监督/REPRODUCE.md)。

> 完整的命令手册、预期输出与已知陷阱见 **[USAGE.md](USAGE.md)**。

```powershell
conda activate yolo11
Set-Location "<项目英文路径>"          # 必须走 ASCII 路径，见下方"中文路径陷阱"

# 1. 自检（首次务必运行）
python scripts\check_env.py --root . --ascii-root .

# 2. 冒烟测试（1 epoch @320，约 30 秒）
python scripts\train.py --fold 1 --smoke --device cpu

# 3. 正式训练（设备自适应：有卡用卡，无卡用 CPU）
python scripts\train.py --fold 1 --epochs 100 --imgsz 640
```

## 当前状态

| 项 | 状态 |
|---|---|
| conda 环境 | ✅ 复用 `yolo11`（Python 3.11.16 / torch 2.14.0+cu126 / ultralytics 8.4.156） |
| 权重 | ✅ `weights/yolo11s.pt`（18.4 MB，9.46M 参数，21.4 GFLOPs） |
| 数据集 | ✅ Penn-Fudan 170 图 / **423 实例**，已转 YOLO 格式 |
| 划分 | ✅ 5 折交叉验证（分层，图像级不跨折） |
| 训练流水线 | ✅ 端到端验证通过（CPU 冒烟测试） |
| GPU | ⏳ CUDA 训练前运行环境自检 |

详细环境说明见 [ENVIRONMENT.md](ENVIRONMENT.md)。

---

## 数据集：一个必须知道的事实

官方页面称 Penn-Fudan 有 345 个行人、高度均在 [180, 390] px。**实测发现这只对原始标注成立。**

| 标注层级 | 数量 | 框高 min | 框高 p50 | 高度<180px | 面积<96² |
|---|---|---|---|---|---|
| 原始标注 | 345 | 174 px | 287 px | 0.3% | 0.0% |
| **补标（added）** | **78** | **19 px** | 173 px | **57.7%** | **46.2%** |
| 合计 | **423** | 19 px | 286 px | 10.9% | 8.5% |

`data/raw/PennFudanPed/added-object-list.txt` 列出了这 78 个"极小、高度遮挡"的补标对象。

**对本课题的意义**：
1. 评价必须声明用哪一级标注（345 可与文献对齐，423 才覆盖小目标）
2. 这 78 个天然构成**难例子集**，使 T1（小目标漏检）分析在本数据上依然可行
3. "原始 vs 补标"是一组成本极低、说服力强的天然分层对比

完整统计见 `data/processed/stats.json`。

---

## ⚠️ 中文路径陷阱

项目真实路径含中文（`<项目实际路径>`）。
**Windows 下 `cv2.imread` 无法读取含中文的绝对路径**，实测返回 `None`，Ultralytics 训练会直接失败。

解决方案：ASCII 目录联接，训练统一走 `<项目英文路径>`。

```powershell
# 已创建；若丢失可重建（无需管理员）
New-Item -ItemType Junction -Path "<项目英文路径>" -Target "<项目真实路径>"
```

文件真实位置仍在作业目录，提交不受影响。`scripts/train.py` 会自动检测并强制走 ASCII 路径。

---

## 目录结构

```
pedestrian_yolo/
├── USAGE.md                   # ★ 使用手册（所有命令均实测通过）
├── configs/base.yaml          # 基线配置（B0/B1/B2 + 评价协议 + T1-T4 定义）
├── data/
│   ├── raw/PennFudanPed/      # 原始数据
│   └── processed/
│       ├── images/ labels/    # YOLO 格式
│       ├── splits/ lists/     # 5 折划分
│       ├── fold{1..5}.yaml    # Ultralytics 配置
│       ├── gt.json            # 像素框 + 标注层级（original/added）
│       └── stats.json         # 统计（含标注层级分析）
├── weights/yolo11s.pt
├── src/
│   ├── data/prepare.py        # 标注解析 + 统计 + 划分
│   ├── data/gt.py             # GT / 预测缓存统一读写、层级过滤
│   ├── eval/matching.py       # IoU + 贪心一对一匹配（COCO 口径）
│   ├── eval/metrics.py        # AP / P / R / F1 / MR-FPPI
│   └── infer/predict.py       # 一次前向，产出 NMS 前/后两套结果
├── scripts/
│   ├── check_env.py           # 环境自检
│   ├── test_metrics.py        # 评价内核自检（37 项）
│   ├── test_crossval.py       # 与 torchvision / ultralytics 交叉验证（16 项）
│   ├── make_fold_yaml.py      # 生成每折 yaml
│   ├── train.py               # 训练入口（设备自适应）
│   ├── predict.py             # 推理并缓存预测
│   └── evaluate.py            # 从缓存评价（不重新推理）
├── runs/                      # 训练输出 + preds/ 预测缓存
└── ../04 实验结果分析/         # 实验结果归档
```

---

## 实测性能（CPU）

| 配置 | 单 epoch | 推理 |
|---|---|---|
| 320 @ batch 4 | **31.9 s** | 71 ms/图 |
| 640 @ batch 4 | **84.9 s** | 172 ms/图 |

### 排期估算

| 场景 | 单次训练（100 epochs @640） | 全量实验（5 折 × 3 种子 = 15 次） |
|---|---|---|
| **CPU 实测** | ≈ **2.4 小时** | ≈ **35 小时** ❌ 不现实 |
| **GPU 预估** | ≈ 5–13 分钟 | ≈ 1.5–3 小时 ✅ 可行 |

> GPU 数字为**基于算力比的预估，尚未实测**。GPU 接入后建议先跑一次
> `python scripts\train.py --fold 1 --smoke --imgsz 640` 校准真实速度。

**结论：CPU 只用于流水线验证与调试，全量实验等 GPU 接入后再跑。**

---

## 5 折划分

| 折 | train | val | test |
|---|---|---|---|
| fold1 | 115 | 20 | 35 |
| fold2 | 115 | 20 | 35 |
| fold3 | 116 | 20 | 34 |
| fold4 | 116 | 21 | 33 |
| fold5 | 116 | 21 | 33 |

按每图人数分层，图像级划分，禁止同图跨折。

---

## 下一步

1. **等 GPU 接入** → 跑 `check_env.py` 确认 `cuda_available=True`
2. 校准 GPU 速度 → 定稿实验预算
3. 建立三级基线 B0（零样本）/ B1（微调）/ B2（高分辨率）
4. 实现漏检分型（T1–T4）与分层评价脚本
5. 按归因结果选择改进路线

对应提纲见 `../01_文档/基于YOLO的行人检测与漏检分析_提纲与工作计划.docx`。
