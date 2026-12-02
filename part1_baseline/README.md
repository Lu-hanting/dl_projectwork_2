# 第一部分：YOLO11s 技术核对与 CityPersons 640 微调基线

## 目录结构

```text
part1_baseline/
├── README.md                                 ← 目录说明与权重链接
├── report/
│   └── 第一部分技术报告.md                    ← 源码核对、数据核验、640 微调基线与图表说明
├── figures/
│   ├── fig1_baseline_diagnosis.{png,pdf}     ← 图 1：子集漏检率与漏检原因对比
│   ├── fig2_scale_and_training.{png,pdf}     ← 图 2：四规模训练曲线与参数量对比
│   ├── fig3_miss_cases_gallery.{png,pdf}     ← 图 3：五类漏检真实样例
│   ├── generate_vivid_figures.py             ← 重画图 1、图 2
│   ├── generate_miss_gallery.py              ← 重画图 3（需提供 5 张 val 原图）
│   └── plot_data/                            ← 绘图数据（JSON / CSV）
└── results/
    ├── CityPersons_zero_shot_4scales.md      ← 四规模 zero-shot 评测汇总
    ├── CityPersons_finetune640_4scales.md    ← 四规模 640 微调评测汇总
    └── citypersons_logs/                     ← yolo11n/s/m/l 的 args.yaml、results.csv 与评测 JSON
```

## 微调权重

四个规模的 640 全量微调最优权重（`best.pt`）及校验文件放在 Releases：

- https://github.com/Lu-hanting/dl_projectwork_2/releases/tag/v1.0-citypersons-finetune640
- 包含 `yolo11n`、`yolo11s`、`yolo11m`、`yolo11l` 四个 `best.pt` 及 `SHA256SUMS.txt`

## 主要结果（YOLO11s，CityPersons val 全量 500 图）

| 模式 | 评测分辨率 | Reasonable 漏检率 | Reasonable AP50 | Reasonable MR⁻² | Small 漏检率 | Heavy Occ. 漏检率 | FPPI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `zero-shot` | 640 | 37.6% | 0.7161 | 0.555 | 82.1% | 79.7% | 0.54 |
| `finetune_640`（全量微调，Ep 86） | 640 | **14.2%** | **0.8786** | **0.297** | **34.6%** | **42.2%** | 0.98 |
| `zero-shot` | 1280 | 16.1% | 0.8411 | 0.468 | 36.4% | 69.3% | 0.95 |
| `finetune_640`（全量微调，Ep 86） | 1280 | **7.2%** | **0.9224** | **0.262** | **13.2%** | **30.2%** | 1.27 |

更多源码位置、数据核验细节以及三张图的参考图注见 [`report/第一部分技术报告.md`](./report/%E7%AC%AC%E4%B8%80%E9%83%A8%E5%88%86%E6%8A%80%E6%9C%AF%E6%8A%A5%E5%91%8A.md)。
