# 大作业根目录：基于 YOLO 的行人目标检测与漏检分析研究

> 课程：深度学习进阶（第二阶段大作业）
> 整理日期：2026-11-28

## 目录结构

```
大作业/
├── README.md                  ← 本文件（目录导航）
├── 作业计划书.md              ← 当前工作计划（2026-11-29 更新，五阶段排期）
│
├── 00_作业要求/                ← 老师下发的原始作业要求（唯一真源）
│   ├── 09_YOLO_行人检测与漏检分析.pdf
│   └── 09_YOLO_行人检测与漏检分析_提取文本.txt   ← PDF 的纯文本版（便于检索引用）
│
├── 01_文档/                    ← 课题文档区（提纲、技术底稿、方案，均为写作素材）
│   ├── 基于YOLO的行人检测与漏检分析_提纲与工作计划.md/.docx   ← V1.0 提纲（2026-11-17）
│   ├── YOLO11技术原理说明.md    ← 第 2/4 章技术底稿（源码级细节）
│   ├── PennFudan数据集说明.md   ← 第 3 章数据底稿（含两级标注发现）
│   ├── YOLO漏检分析_文献与资料调研.md
│   ├── YOLO11行人检测改进方案.docx   ← 三个改进模块的设计（含消融与判定标准）
│   ├── build_docx.py            ← 由脚本生成"提纲与工作计划.docx"
│   └── build_plan_docx.py       ← 由脚本生成"作业计划书.docx"
│
├── 02_文献/                    ← 参考文献 PDF（与 01_文档/调研笔记中的条目对应）
│   ├── 2106.02426v1.pdf        ← NMS-Loss（T4 分型的核心依据）
│   ├── 1904.03629v1.pdf
│   ├── 复杂交通场景下的目标检测方法.pdf
│   ├── 无人设备航拍行人识别算法研究.pdf
│   ├── 面向复杂油田场景…抽油机小目标检测算法_任永良.pdf
│   └── CAAI Trans on Intel Tech - 2024 - Lyu - Construction personnel….pdf
│
└── pedestrian_yolo/             ← 课题代码工程（保持原位，勿移动）
    ├── README.md / USAGE.md / ENVIRONMENT.md / CITYPERSONS.md
    ├── configs/  src/  scripts/       ← 评价内核（已自检）、训练/推理/归因脚本
    ├── data/    raw→processed，5 折划分、gt.json、stats.json
    ├── weights/ runs/  logs/          ← 权重、预测缓存、训练输出
    ├── results/                       ← ★ 两份 B0 结果报告（Penn-Fudan / CityPersons）
    └── report/                        ← 论文写作区：前置章节 docx 及其构建脚本
```

## 阅读顺序（新人/复习导航）

1. `00_作业要求/` —— 明确要做什么（七项目标 + 小论文）
2. `作业计划书.md` —— 当前阶段的计划与进度（**最新对齐点**）
3. `01_文档/基于YOLO的…提纲与工作计划.md` —— 论文提纲与方法学设计
4. `pedestrian_yolo/results/` —— 两份数据集上的 B0 实测结果（关键证据）
5. `工作记录.md` —— 按时间线回溯每一步决策

## 工程注意事项

- 若 Windows 下图像读取遇到中文路径问题，请使用指向项目目录的纯英文路径或目录联接。
- Penn-Fudan 原始图像随工程提供。运行 CityPersons 实验前，请按数据说明设置图像和标注目录。
- 重建 docx：`conda activate yolo11` 后在 `01_文档\` 下运行 `python build_docx.py`
  （生成提纲 docx）或 `python build_plan_docx.py`（生成作业计划书 docx）。
