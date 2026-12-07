# 复现改进三第 1 次实验

## 1. 建立环境

从仓库根目录执行以下命令，后续命令均在 `05 pedestrian_yolo` 目录运行。实验使用 Python 3.12.11、PyTorch 2.6.0 的 CUDA 12.4 构建和 Ultralytics 8.4.224。 [PyTorch 安装说明](https://pytorch.org/get-started/previous-versions/)

```bash
cd "05 pedestrian_yolo"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python3.12 -m venv .venv-occlusion
source .venv-occlusion/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 \
  --index-url https://download.pytorch.org/whl/cu124
python -m pip install ultralytics==8.4.224 numpy==2.2.6 scipy==1.13.1 \
  opencv-python==5.1.0.95 pillow==10.4.0
python -c 'import torch, ultralytics; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0), ultralytics.__version__)'
```

## 2. 准备原图、标注及预训练权重

把官方 `anno_train.mat`、`anno_val.mat` 放进标注目录。原图根目录需包含 `train/<city>/` 和 `val/<city>/`，文件名保留 `_leftImg8bit.png` 后缀。可使用 Cityscapes 的 `leftImg8bit` 原图包，或按官方文件名从本次使用的 Kaggle 镜像提取。 [Cityscapes 下载页](https://www.cityscapes-dataset.com/downloads/) · [官方 CityPersons 标注](https://github.com/cvgroup-njust/CityPersons/tree/master/annotations) · [Kaggle 图像包](https://www.kaggle.com/datasets/hakurei/citypersons)

```bash
export ANNOTATIONS=/path/to/citypersons/annotations
export IMAGES=/path/to/citypersons/leftImg8bit
export RUN_ROOT=/path/to/experiment_run_1
export WEIGHTS="$RUN_ROOT/yolo11s.pt"
mkdir -p "$RUN_ROOT"
curl -fL https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt -o "$WEIGHTS"
echo "85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5  $WEIGHTS" | sha256sum -c -
```

对于已下载的 Kaggle 外层 ZIP，可先执行以下命令。校验按官方名单核对 2,975 张训练图和 500 张验证图，只提取这两个划分。

```bash
python -m scripts.occlusion.prepare_citypersons_archive \
  --archive /path/to/citypersons-kaggle.zip \
  --annotations "$ANNOTATIONS" --images "$IMAGES"
```

## 3. 运行训练和对照

下面以系统编号 1 的 A40 为例。`CUDA_VISIBLE_DEVICES=1` 将该卡映射为程序内的 `--device 0`。换卡时修改环境变量。运行脚本会先生成配对标签，随后使用相同的预训练权重和训练配置顺序完成改进组、B1 和重遮挡评估。

```bash
CUDA_VISIBLE_DEVICES=1 bash scripts/occlusion/run_a40.sh \
  "$IMAGES" "$ANNOTATIONS" "$RUN_ROOT" "$WEIGHTS"
```

第 1 次实验的固定配置为 640 输入、batch 16、100 轮预算、8 个加载进程、AMP、seed 0 和 patience 30。B1 三项附加损失权重均为零。改进组的可见框、RepGT、RepBox 权重依次为 `0.2`、`0.1`、`0.1`。

| 输出 | 用途 |
| --- | --- |
| `converted/annotation_audit.json` | 核对图像数、完整框数和可用可见框数 |
| `runs/citypersons-occlusion-a40/` | 改进组日志、`args.yaml` 和 `weights/best.pt` |
| `runs/citypersons-b1-a40/` | 同机 B1 日志、`args.yaml` 和 `weights/best.pt` |
| `results/heavy-comparison.json` | 同图同目标配对结果、漏检分型和误检框 |

如需重新评估已有权重，运行 `python -m scripts.occlusion.evaluate --help` 查看输入。评估工作置信度为 `0.25`，匹配 IoU 为 `0.50`，NMS IoU 为 `0.70`。复现使用的是 [PR #1 的分批推理版本](https://github.com/Lu-hanting/dl_projectwork_2/pull/1)，第 1 次的对照值见 [实验记录](../../04%20实验结果分析/改进三_遮挡感知双框监督/reports/experiment_run_1_key_findings.md)。
