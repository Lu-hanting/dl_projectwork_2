# 第一部分：YOLO11s 基线与 CityPersons 640 微调实验

本目录归档 CityPersons 数据集上的基线微调实验产物，覆盖 `YOLO11` 四规模（`n / s / m / l`）与五代 YOLO（`YOLOv8s / YOLOv10s / YOLO11s / YOLO12s / YOLO26s`）的零样本与 640 全量微调对照。

- **目录结构**：`results/`（汇总表与完整训练/评测日志）· `figures/`（四张 PNG/PDF 结果图、绘图脚本与 `plot_data/`）· `reports/`（技术报告）
- **相关文档**：[第一部分技术报告](reports/第一部分技术报告.md) · [实验说明与复现命令](../../01_开发文档/2%20数据集微调实验说明.md) · [五代 YOLO 对比汇总](results/CityPersons_yolo_5versions.md) · [四规模微调汇总](results/CityPersons_finetune640_4scales.md) · [四规模零样本汇总](results/CityPersons_zero_shot_4scales.md)
- **微调权重（Releases）**：[v1.0-citypersons-finetune640](https://github.com/Lu-hanting/dl_projectwork_2/releases/tag/v1.0-citypersons-finetune640)（含 `yolo11n/s/m/l` 最优 `best.pt` 及 `SHA256SUMS.txt`）

---

## 一、实验设置

- **数据集与划分**：CityPersons（训练 18 城 2,975 图 / 16,526 行人，验证 3 城 500 图 / 3,157 行人，城市级零泄漏）
- **统一训练口径**：`imgsz=640`，`epochs=100`，`batch=16`，`optimizer=auto`，`lr0=0.01`，`seed=0`，`single_cls=True`，全量端到端微调（不冻结主干）
- **评测口径**：CityPersons 官方协议（IoU 0.5，工作阈值 `conf=0.25`，候选阈值 `0.01`，官方四子集与 ignore 过滤规则）；速度实测为 NVIDIA A800 80GB FP16、`640×320`

---

## 二、五代 YOLO（`s` 规模）基座选型对照

| 模型 | 参数量 | GFLOPs (`@640`) | 批吞吐 (`batch=16`) | `@640` Reas MR | `@640` Reas MR⁻² | `@640` Small MR | `@640` FPPI | `@640` 定位偏差 | `@1280` Reas MR / MR⁻² |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `YOLOv8s` | 11.14M | 28.6G | 1489 img/s | 15.5% | 0.304 | 39.3% | 0.97 | 33 | 7.4% / 0.237 |
| `YOLOv10s` | 8.07M | 24.9G | 1397 img/s | 15.3% | 0.322 | 36.4% | 1.02 | 41 | 7.4% / 0.269 |
| **`YOLO11s`** | **9.43M** | **21.7G** | **1659 img/s** | **14.2%** | **0.297** | **34.6%** | 0.98 | **31** | **7.2%** / 0.262 |
| `YOLO12s` | 9.25M | 23.5G | 1056 img/s | 16.0% | 0.313 | 39.9% | 0.99 | 44 | 7.8% / 0.251 |
| `YOLO26s` | 9.95M | 22.7G | 1203 img/s | 15.6% | 0.297 | 38.4% | **0.87** | 45 | 8.3% / **0.234** |

![五代 YOLO 效率与漏检率对比](figures/fig4_yolo_versions_comparison.png)

> `@640` 基线下 `YOLO11s` 算力最低（`21.7G`）、吞吐最快（`1659 img/s`），Reasonable 漏检率（`14.2%`）、Small 漏检率（`34.6%`）与定位偏差（`31`）均为五代最优；`YOLO26s` 去 NMS 压低了高分辨率 FPPI 与 `MR⁻²`，但去 DFL（`reg_max=1`）导致定位偏差增至 `YOLO11s` 的 `1.5–3.7` 倍。

---

## 三、`YOLO11s` 零样本 vs 640 全量微调诊断

| 模式 | 评测分辨率 | Reasonable 漏检率 | Reasonable AP50 | Reasonable MR⁻² | Small 漏检率 | Heavy Occ. 漏检率 | FPPI | T1 / T2 / T3 / T4 / T5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `zero-shot` | 640 | 37.6% | 0.7161 | 0.555 | 82.1% | 79.7% | 0.54 | 70 / 92 / 411 / 2 / 19 |
| **`finetune_640`** | **640** | **14.2%** | **0.8786** | **0.297** | **34.6%** | **42.2%** | 0.98 | **8 / 31 / 165 / 1 / 20** |
| `zero-shot` | 1280 | 16.1% | 0.8411 | 0.468 | 36.4% | 69.3% | 0.95 | 21 / 25 / 194 / 2 / 13 |
| **`finetune_640`** | **1280** | **7.2%** | **0.9224** | **0.262** | **13.2%** | **30.2%** | 1.27 | **5 / 4 / 89 / 0 / 15** |

![YOLO11s CityPersons 漏检诊断](figures/fig1_baseline_diagnosis.png)

> 微调将 `@640` Reasonable 漏检率由 `37.6%` 降至 `14.2%`（−23.4 pp），但残留漏检中 `T3 置信度不足` 仍占 `73.3%`（`165/225`），小目标（`34.6%`）与重遮挡（`42.2%`）为主要瓶颈，直接对应后续忽略区屏蔽、P2 小目标头与遮挡感知三项改进。

---

## 四、YOLO11 四规模（`n / s / m / l`）收敛与权衡

![YOLO11 四规模训练曲线与参数量权衡](figures/fig2_scale_and_training.png)

> 四个规模均在第 `86–90` 轮收敛（验证集 mAP50-95 依次为 `0.389 / 0.435 / 0.464 / 0.473`）；`n → s` 收益最大（Reasonable −4.9 pp、小目标 −11.1 pp），继续放大至 `m / l` 边际收益递减，选 `YOLO11s` 作主基座在效率与精度上最为均衡。

---

## 五、五类典型漏检样例（`T1–T5`）

![YOLO11s 五类典型漏检样例](figures/fig3_miss_cases_gallery.png)

> 微调后 `YOLO11s @640` 在 CityPersons val 上的五类漏检样例（红框：漏检真值；橙色虚线：偏移、低分或被 NMS 抑制的候选框；绿框：保留检测框），五类计数依次为 `T1` 完全漏检 8、`T2` 定位偏差 31、`T3` 置信度不足 165、`T4` NMS 抑制 1、`T5` 匹配歧义 20。
