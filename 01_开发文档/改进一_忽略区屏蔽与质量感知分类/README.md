# 改进一 · 忽略区屏蔽与质量感知分类

改进一用忽略区屏蔽和质量感知分类，检验模型能否在相近的误报水平下找回更多低分行人。CityPersons 的 2,975 张训练图与 500 张验证图已配对，`base` 与 `both` 各完成 100 轮训练和统一复评。常规行人组在每图误报不超过 0.5 个时，召回率从 **81.5%** 提升到 **83.6%**。`ignore` 和 `quality` 的单项结果待补。[主对照结果](../../04%20实验结果分析/改进一_忽略区屏蔽与质量感知分类/results/formal_comparison.md) · [正式实验记录](../../04%20实验结果分析/改进一_忽略区屏蔽与质量感知分类/reports/正式实验记录.md)

## 训练改了什么

1. **忽略区屏蔽。** 当一个预测位置落在标注里的忽略区，且它没有匹配到有效行人时，分类损失跳过这个位置。即使忽略区与行人框重叠，匹配到有效行人的位置仍然参与训练。
2. **质量感知分类。** YOLO11 原来会给匹配成功的位置一个分类目标分数。这里把该分数与预测框和真人标注框的重合程度（IoU）混合，各占 50%，再计算二元交叉熵。例如原目标是 `0.4`，框的 IoU 是 `1.0` 时，新目标是 `0.7`。计算这个目标时截断 IoU 的梯度，定位损失和样本匹配沿用 YOLO11 的实现。

| 文件 | 用途 |
|---|---|
| `scripts/make_citypersons_yolo.py`、`src/data/citypersons_ignore.py` | 导出 `.ignore.json`，让忽略框和行人框一起缩放、翻转和裁剪，再分开送入损失计算。 |
| `src/improve1.py`、`src/improve1_trainer.py` | 实现分类损失的两项改动，接入训练流程。 |
| `scripts/train_improve1.py`、`scripts/test_improve1.py` | 提供四组训练开关，验证忽略区、目标分数、梯度和评估配对。 |
| `scripts/pilot_citypersons.py` | 复用项目评估，增加固定误报水平下的召回率和逐人配对。 |
| `scripts/run_improve1_suite.py` | 串行运行四组训练，统一复评 B1 和各组，保存对照汇总。 |

## 环境与数据准备

以下为 Linux GPU 服务器上的复现流程。命令从仓库的 `05 pedestrian_yolo/` 目录运行。先配置带 CUDA 的 PyTorch，再用 `python -m pip install ultralytics==8.4.224 scipy polars` 安装训练和评估所需的包。训练和 GPU 复评在已分配的计算节点上执行。

准备完整的 Cityscapes `train`、`val` 原图和对应的 CityPersons `gtBboxCityPersons` 标注。原图目录和标注目录均按 `train/<city>/`、`val/<city>/` 组织。另需官方 COCO 预训练的 `yolo11s.pt` 和组内 YOLO11s B1 基线权重。将以下输入路径替换为服务器上的实际位置。

```bash
IMAGES=/path/to/leftImg8bit
ANNOTATIONS=/path/to/gtBboxCityPersons
B1=/path/to/yolo11s_citypersons_finetune640_best.pt
GT="$PWD/data/citypersons/improve1/processed"
YOLO_DATA="$PWD/data/citypersons/improve1/yolo"

for SPLIT in train val; do
  python scripts/prepare_citypersons.py --ann "$ANNOTATIONS/$SPLIT" \
    --img-root "$IMAGES" --split "$SPLIT" --out "$GT"
done
python scripts/make_citypersons_yolo.py --gt-dir "$GT" \
  --img-root "$IMAGES" --out "$YOLO_DATA" --with-ignore
```

预处理应配对 2,975 张训练图和 500 张验证图。转换输出包括 `citypersons.yaml`、YOLO 行人标签和包含忽略框的 `.ignore.json` 文件。

## 训练与统一评估

将 `yolo11s.pt` 放在 `weights/`。`base` 两项均关闭，`ignore` 只屏蔽忽略区，`quality` 只调整分类目标，`both` 同时启用。下例运行主对照的两组，输入尺寸为 640，batch 为 8，种子为 0，训练上限为 100 轮，早停耐心值为 30。运行全部四组时，将末尾改为 `--variants base both ignore quality`。

```bash
python scripts/run_improve1_suite.py \
  --data "$YOLO_DATA/citypersons.yaml" --gt "$GT/gt_val.json" \
  --img-root "$IMAGES" --weights weights/yolo11s.pt --b1 "$B1" \
  --project runs/improve1_reproduce --summary runs/improve1_reproduce/comparison.json \
  --device 0 --batch 8 --workers 3 --epochs 100 --variants base both
```

各组的训练配置、每轮指标和最佳权重按组保存。脚本用同一批 500 张验证图评估各组的 `best.pt` 和组内 B1，输出对照汇总及逐人评估记录。

## 复评已有权重

已有训练权重时，可以直接使用同一份 `gt_val.json` 和验证图复评。将下例中的 `--model` 替换为对应的 `best.pt` 路径。

```bash
python scripts/pilot_citypersons.py --gt "$GT/gt_val.json" --img-root "$IMAGES" \
  --model runs/improve1_reproduce/base/weights/best.pt --imgsz 640 --device 0 \
  --batch 4 --save-cases --out runs/improve1_review/base
python scripts/pilot_citypersons.py --gt "$GT/gt_val.json" --img-root "$IMAGES" \
  --model runs/improve1_reproduce/both/weights/best.pt --imgsz 640 --device 0 \
  --batch 4 --save-cases --compare-to runs/improve1_review/base/pilot_val_640.json \
  --out runs/improve1_review/both
```

固定分数阈值的评估用 IoU 0.5 和置信度门槛 0.25，候选框保留到 0.01，常规 NMS IoU 为 0.7。上例以 `base` 为逐人对照，记录低分漏检中被找回的人数及新增漏检人数，并比较两组在相同误报上限下的召回率。
