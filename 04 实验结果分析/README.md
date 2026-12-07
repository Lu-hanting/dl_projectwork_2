# 实验结果分类说明

每个实验按 `results/`（数据与结果汇总）、`figures/`（图表及绘图脚本）和 `reports/`（实验报告）组织。

- `漏检分析实验/`：未经目标数据集微调的 Penn-Fudan 与 CityPersons 漏检分析。现有汇总保存在 `reports/`；数据和图表目录暂为空。
- [CityPersons数据集微调实验](CityPersons数据集微调实验/README.md)：YOLO11（`n/s/m/l`）四规模及五代 YOLO（`v8s / v10s / 11s / 12s / 26s`）的微调与零样本对照。`results/citypersons_logs/` 按模型和 `finetune_640`、`zero_shot` 区分记录；`figures/plot_data/` 保存绘图所需数据。
- [改进二 P2 小目标检测头](改进二_P2小目标检测头/reports/P2_640_漏检分析.md)：B1 与 B2 四子集复评、341 个小行人的配对结果及误检变化。
- [改进三遮挡感知双框监督](改进三_遮挡感知双框监督/reports/experiment_run_1_key_findings.md)：同机 B1 与双框监督方案的 CityPersons 重遮挡对照。

零样本对照未进行目标数据集微调；不同实验的具体设置见各自报告。
