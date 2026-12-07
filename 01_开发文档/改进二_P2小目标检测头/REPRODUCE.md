# 复现 P2-640 的训练和验证

## 环境和输入

以下命令在仓库的 `05 pedestrian_yolo/` 下用 Bash 运行。B2 的正式环境为 Linux、Python 3.11.18、PyTorch 2.14.0+cu126、Ultralytics 8.4.156 和单张 NVIDIA L40S。依赖见 [requirements.txt](../../05%20pedestrian_yolo/requirements.txt)。已配置同版本环境时直接激活即可。新环境可用以下命令安装。

```bash
conda create -n yolo11-p2 python=3.11 pip -y
conda activate yolo11-p2
python -m pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

使用已授权取得的 [Cityscapes](https://www.cityscapes-dataset.com/) 街景图像及 CityPersons 的 gtBboxCityPersons 标注。下例中的 DATA 替换为自己的绝对路径，路径下应有 raw/leftImg8bit 和 raw/gtBboxCityPersons，两者分别含 train、val。若已经有匹配的 citypersons.yaml 和 gt_val.json，可跳至模型初始化。首次转换时使用新的输出目录，转换脚本会重建其下的标签。

```bash
export DATA=/absolute/path/to/citypersons
export DEVICE=0
for split in train val; do
  python scripts/prepare_citypersons.py --ann "$DATA/raw/gtBboxCityPersons/$split" --img-root "$DATA/raw/leftImg8bit" --split "$split" --out "$DATA/processed"
done
python scripts/make_citypersons_yolo.py --gt-dir "$DATA/processed" --img-root "$DATA/raw/leftImg8bit" --out "$DATA/yolo"
```

训练集 2975 图，验证集 500 图。标签为单类 pedestrian。训练时忽略区域没有写进 YOLO 标签；评估时由原始 GT JSON 恢复忽略区域和可见比例。

## 初始化与正式训练

将官方 COCO 预训练的 `yolo11s.pt` 放入 `weights/`。构建脚本会对 640 输入执行前向检查，打印步长和各尺度特征图尺寸。若使用已有 B2 最佳权重，可直接进行下节复评。

```bash
python scripts/build_p2.py --weights weights/yolo11s.pt --output weights/yolo11s-citypersons-p2-init.pt
python scripts/train_p2.py --model weights/yolo11s-citypersons-p2-init.pt --data "$DATA/yolo/citypersons.yaml" --device "$DEVICE" --project "$PWD/runs" --name E2_640_formal_amp
```

正式配置为 640 输入、batch 16、100 轮、patience 30、workers 8、seed 0、AMP 开启，以及 optimizer=auto。原始运行选择了 AdamW。训练输出目录包含 args.yaml、results.csv 和 weights/best.pt。首次使用上述名称时输出到 runs/E2_640_formal_amp；Ultralytics 在重名时会分配新目录，评估时请使用本次运行实际生成的权重。

## 同机复评和绘图

B1 使用[第一部分发布的 finetune640 最佳权重](https://github.com/Lu-hanting/dl_projectwork_2/releases/tag/v1.0-citypersons-finetune640)。B2 使用上一步训练所得最佳权重。下列命令在同一张 GPU 上以 batch 4 评估两个模型。

```bash
export OUT="$PWD/runs/p2_comparison"
python scripts/evaluate_p2.py --b1 weights/yolo11s_citypersons_finetune640_best.pt --b2 runs/E2_640_formal_amp/weights/best.pt --gt "$DATA/processed/gt_val.json" --img-root "$DATA/raw/leftImg8bit" --device "$DEVICE" --out "$OUT"
python "../04 实验结果分析/改进二_P2小目标检测头/figures/plot_transitions.py" "$OUT/paired_small.csv" "$OUT/small_transitions.png"
```

四个子集均使用项目已有匹配、忽略处理和五类漏检诊断。输入为 640，候选阈值 0.01，工作阈值 0.25，匹配 IoU 0.5，常规 NMS IoU 0.7。输出 subset_metrics.csv（每模型每子集一行）、paired_small.csv（每个小行人一行）和 false_positives_by_image.csv（每图一行）。GT 索引从 0 开始，对应筛选到小行人子集后的顺序。公开结果图由配对表绘制。[归档结果](../../04%20实验结果分析/改进二_P2小目标检测头/results/) · [Cityscapes 使用条款](https://www.cityscapes-dataset.com/license/)

### 本次实验文件的 SHA-256

| 输入或权重 | SHA-256 |
|---|---|
| COCO yolo11s.pt | `85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5` |
| B1 最佳权重 | `97192ccd8f785e90a61483391511bf99ce4088ead5a4c565ea807bc97e2a0b72` |
| B2 最佳权重 | `441dbb352cb14a9c3a9ace626c6fb62e9afd9dcdd19f3444ab14c6d9b8f4c6dd` |
| gt_val.json | `3208ae91d5ab4656ee8366823efa29dd79c47318171c4505976f8075993fd053` |

原始 B1 在 A800、Ultralytics 8.4.224 上训练。上表标识本报告使用的文件；不同 GPU、依赖版本或重新训练均可能造成数值差异。
