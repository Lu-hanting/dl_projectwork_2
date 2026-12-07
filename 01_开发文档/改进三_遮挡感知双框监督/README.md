# 改进三 遮挡感知双框监督

以同机训练的 YOLO11s B1 为对照，评估可见框辅助监督和 Repulsion Loss 对 CityPersons 重遮挡行人的影响。[第 1 次实验结果](../../04%20实验结果分析/改进三_遮挡感知双框监督/reports/experiment_run_1_key_findings.md) · [复现指南](REPRODUCE.md)

## 运行环境

| 项目 | 第 1 次实验实测配置 |
| --- | --- |
| 系统与 GPU | Linux x86-64，单张 NVIDIA A40，显存 46,068 MiB，驱动 550.144.03 |
| Python | 3.12.11 |
| PyTorch 与 CUDA | PyTorch 2.6.0+cu124、torchvision 0.21.0+cu124、CUDA 运行时 12.4 |
| 检测框架 | Ultralytics 8.4.224 |
| 数据依赖 | NumPy 2.2.6、SciPy 1.13.1、OpenCV 5.1.0 |

## 数据集

CityPersons 的图像来自 Cityscapes。第 1 次实验使用 **2,975 张训练图、500 张验证图**，原图均为 **2,048 × 1,024 px**。图像取自 Kaggle 镜像，按官方 `anno_train.mat`、`anno_val.mat` 的文件清单核对后提取。训练集保留 **16,526 个行人框**，验证集保留 **3,157 个**，其中 **733 个**属于本实验的重遮挡子集。验证集中有 1 个零面积可见框，对应的有效完整框仍保留。 [CityPersons 官方标注](https://github.com/cvgroup-njust/CityPersons/tree/master/annotations) · [Cityscapes](https://www.cityscapes-dataset.com/) · [Kaggle 镜像](https://www.kaggle.com/datasets/hakurei/citypersons)

## 方法

1. **配对标注。** 从同一个标注对象读取完整框和可见框。把可见框的四角送入与完整框相同的几何增强流程，增强后重建可见框。缺失和退化的可见框跳过辅助监督。
2. **可见框辅助回归。** 原 Detect 头照常训练完整框与行人分类。P3、P4、P5 各接一个 1×1 卷积，沿用原分配器的实例对应关系，用 Smooth L1 学习可见框相对于完整框预测的中心偏移和宽高比例。
3. **排斥损失。** RepGT 约束预测框与邻近非目标真值框的交叠。RepBox 约束分配到不同真值目标的预测框交叠。两项都在同一张图内计算。 [Repulsion Loss 原文](https://openaccess.thecvf.com/content_cvpr_2018/html/Wang_Repulsion_Loss_Detecting_CVPR_2018_paper.html)

## 网络结构与参数量

![YOLO11s 遮挡感知双框监督网络结构](architecture.svg)

| 模型 | YOLO11s 配置模块 | 额外回归卷积 | Ultralytics 统计层数（融合前） | 参数量（融合前） |
| --- | ---: | ---: | ---: | ---: |
| 同机 B1 | 24 | 0 | 181 | 9,428,179 |
| 改进三 | 24 | 3 | 184 | 9,431,775 |

配置的 **24 个模块**按顶层 YAML 节点计数，包括 Backbone 11 个、PAN-FPN 12 个、Detect 1 个。训练时从 P3、P4、P5 接出 `128→4`、`256→4`、`512→4` 的卷积，含偏置一共增加 **3,596 个参数（约 0.038%）**。上述参数和层数由本次两个 `best.pt` 加载后实测。推理调用原 Detect 路径，可见框卷积和排斥损失只在计算损失时使用。

## 代码入口

- [可复用标注与损失模块](../../05%20pedestrian_yolo/src/occlusion) 位于 `src/occlusion/`。
- [训练、评估与数据准备入口](../../05%20pedestrian_yolo/scripts/occlusion) 位于 `scripts/occlusion/`。

- `scripts/occlusion/annotations.py` 准备训练标签、双框对应关系和评估真值。
- `losses.py` 实现可见框分支、RepGT 和 RepBox。
- `train.py` 使用独立的损失权重开关训练 B1、组合方案和消融组。
- `evaluate.py` 在同一验证集上配对评估两个权重，输出重遮挡指标和逐目标变化。
- `prepare_citypersons_archive.py` 按官方标注文件清单提取 Kaggle 压缩包的训练图和验证图。
- `run_a40.sh` 顺序运行转换、两组训练和配对评估。
