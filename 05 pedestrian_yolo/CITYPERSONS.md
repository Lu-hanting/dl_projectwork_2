# CityPersons 接入说明（B 路线）

> 目标：CityPersons 作"主战场"，Penn-Fudan 保留为"饱和参照"，构成双数据集的错误谱系对照。
>
> **当前状态：数据已就位、基线已跑完、训练集已就绪。**
> 零样本 B0 结果见 **[../04 实验结果分析/漏检分析实验/reports/CityPersons_B0结果.md](../04 实验结果分析/漏检分析实验/reports/CityPersons_B0结果.md)**——
> Reasonable 漏检率 **37.6%**（Penn-Fudan 为 0%），判定 ✅ 余量真实存在。
> 剩余阻塞项只有 GPU（B1 微调）。

---

## 0. 数据与产物位置

| 内容 | 位置 |
|---|---|
| Cityscapes 图像（3475 张） | `<数据集根目录>/leftImg8bit_trainvaltest\leftImg8bit` |
| CityPersons 标注（3475 个 JSON） | `<数据集根目录>/gtBbox_cityPersons_trainval\gtBboxCityPersons` |
| 解析后 GT | `data/citypersons/processed/gt_{train,val}.json` |
| **YOLO 训练集（可直接用）** | `<CityPersons YOLO 目录>\citypersons.yaml` |
| B0 结果 | `../04 实验结果分析/漏检分析实验/reports/CityPersons_B0结果.md`、`runs/citypersons/*.json` |

训练命令（GPU 到位后直接跑）：

```powershell
python scripts\train.py --data "<CityPersons YOLO 目录>/citypersons.yaml" --epochs 100 --imgsz 640
```

`<CityPersons YOLO 目录>` 用**目录联接**指向原始图像（省 10 GB），标签按
`labels/{split}/{city}/{id}_leftImg8bit.txt` 组织。已验证两个划分都能正确加载：
train 2975 图 / 16526 框，val 500 图 / 3157 框。

---

## 1. 已就位的东西

| 内容 | 位置 | 状态 |
|---|---|---|
| 官方 val 标注（500 图 / 5795 框） | `data/raw/citypersons/val_gt.json` | ✅ 已放入 |
| 解析后 GT | `data/citypersons/processed/gt_val.json` | ✅ 已生成 |
| 官方子集统计 | `data/citypersons/processed/summary_val.json` | ✅ 已生成 |
| Cityscapes 图像 | 需自备 | ❌ **缺这个** |

已完成的代码：

| 模块 | 文件 | 作用 | 自检 |
|---|---|---|---|
| 标注解析 | `src/data/citypersons.py` | COCO/gtBbox/gtFine 三种格式自动识别、官方子集 | 60 项 |
| ignore 支持 | `src/eval/matching.py`、`metrics.py` | 命中 ignore 的框不计 FP | 同上 |
| 漏检分型 | `src/eval/taxonomy.py` | T1–T5 判定 | 22 项 |
| 数据准备 | `scripts/prepare_citypersons.py` | 标注 → GT / YOLO 标签 / 统计 | 冒烟 13 项 |
| 试点脚本 | `scripts/pilot_citypersons.py` | 零样本 B0 + 分型 + 判定 | 同上 |
| 训练集构建 | `scripts/make_citypersons_yolo.py` | 建 Ultralytics 目录结构（联接 + 标签） | 已实跑验证 |

---

## 2. 还缺什么：Cityscapes 图像

标注已经够了，但**推理必须有图**。在 https://www.cityscapes-dataset.com/ 注册（免费）后下载：

| 包 | 大小 | 说明 |
|---|---|---|
| `leftImg8bit_trainvaltest.zip` | 约 11 GB | 全部图像 |
| `leftImg8bit_val` 单独包 | 约 1 GB | **只做评价够用**，先下这个 |
| ~~`citypersons_annotations_trainval.zip`~~ | — | **这个包名不存在**（我此前记错） |

真正的标注包名是 **`gtBbox_cityPersons_trainval.zip`（2.2 MB，packageID=28）**。
如果还要 train 标注就下它；只要 val 的话，官方仓库里的 `evaluation/val_gt.json`
就是同一份数据（本项目已放入 `data/raw/citypersons/val_gt.json`）。

> 官方仓库：<https://github.com/cvgroup-njust/CityPersons>
> 直链格式：`https://www.cityscapes-dataset.com/file-handling/?packageID=28`（需登录 cookie）

⚠️ 路径必须 ASCII，否则 `cv2.imread` 返回 `None`。中文路径请建目录联接：

```powershell
New-Item -ItemType Junction -Path "<Cityscapes 图像目录>" -Target "<真实路径>"
```

---

## 3. 官方评测协议（重要，已对齐）

本项目的子集定义**严格抄自官方 `eval_MR_multisetup.py`**，不是自己造的：

```python
HtRng  = [[50, inf], [50, 75], [50, inf], [20, inf]]
VisRng = [[0.65, inf], [0.65, inf], [0.2, 0.65], [0.2, inf]]
Setup  = ['Reasonable', 'Reasonable_small', 'Reasonable_occ=heavy', 'All']
```

| 子集 | 高度 | 可见比 vis_ratio |
|---|---|---|
| Reasonable | ≥ 50 px | ≥ 0.65 |
| Reasonable_small | [50, 75) | ≥ 0.65 |
| Reasonable_occ=heavy | ≥ 50 px | [0.20, 0.65) |
| All | ≥ 20 px | ≥ 0.20 |

**两个极易搞错的点**（本项目初版曾在此出错，已修正并加测试）：

1. **过滤用的是可见比 `vis_ratio`（可见面积/完整面积），不是遮挡比。**
   Reasonable 要求 `vis_ratio ≥ 0.65`，等价于**遮挡比 ≤ 0.35** —— 这才是原论文正文
   写的 "occlusion ratio [0, 0.35]"。若按"遮挡比 ≤ 0.65"去筛，子集会大一圈。
2. **检测框也要按高度区间过滤，且带 1.25 倍容差**：
   `min_h/1.25 ≤ det_height < max_h*1.25`。漏掉这步会让 MR 系统性偏低。

其余协议要点：IoU 固定 0.5；`maxDets=1000`；MR 取 9 个 FPPI 点
`[0.01, 0.0178, 0.0316, 0.0562, 0.1, 0.1778, 0.3162, 0.5623, 1.0]` 的对数平均。
（本项目的 `FPPI_REF` 与 `log_avg_mr` 与此完全一致，可直接复用。）

---

## 4. 真实数据统计（已用官方 val_gt.json 实算）

500 图 / 3157 个有效行人 GT / 2638 个 ignore 区域，每图 6.31 人。

| 子集 | GT 数 | 每图 | 占有效 GT |
|---|---|---|---|
| Reasonable | **1579** | 3.16 | 50.0% |
| Reasonable_small | **341** | 0.68 | 10.8% |
| Reasonable_occ=heavy | **733** | 1.47 | 23.2% |
| All | **2875** | 5.75 | 91.1% |

### 这就是"余量"的来源

| | Penn-Fudan | CityPersons (Reasonable) |
|---|---|---|
| 每图人数 | 2.49 | **6.31** |
| 框高 p50（原图） | 286 px | **116 px** |
| **640 输入下的框高 p50** | **326 px** | **36 px** |
| 1280 输入下的框高 p50 | 651 px | 72 px |
| 高度 < 50 px 占比 | 0.9% | 39.4%（全部行人） |
| 可见比 < 0.65 占比 | 3.1%（GT 间交叠） | **37.4%** |

**在 640 输入下，CityPersons 的行人比 Penn-Fudan 小 9 倍**（36 px vs 326 px）。
36 px 在 stride=8 的特征图上只有 4~5 个格子——这正是漏检会大量出现、且"提高分辨率"
真正有作用的区间（640→1280 让 36 px 变 72 px，翻倍）。

---

## 5. 执行流程

### 第 1 步：管线自检（不需图像，10 秒）

```powershell
conda activate yolo11
Set-Location "<项目英文路径>"
python scripts\test_citypersons_pipeline.py
```

预期：`全部通过：13 项  [管线可用，可以下载真实 CityPersons 了]`

### 第 2 步：准备 GT（标注已就位，可跳过）

```powershell
python scripts\prepare_citypersons.py `
    --ann data/raw/citypersons/val_gt.json `
    --img-root "<Cityscapes 图像目录>/leftImg8bit" `
    --split val --no-check-images
```

（下载图像后去掉 `--no-check-images`，会校验每张图是否存在。）

### 第 3 步：零样本试点

```powershell
# 先少量试跑（约 1 分钟）
python scripts\pilot_citypersons.py `
    --gt ./data/citypersons/processed/gt_val.json `
    --img-root "<Cityscapes 图像目录>/leftImg8bit" `
    --split val --limit 50

# 全量验证集（CPU 约 8 分钟，不需要 GPU）
python scripts\pilot_citypersons.py `
    --gt ./data/citypersons/processed/gt_val.json `
    --img-root "<Cityscapes 图像目录>/leftImg8bit" `
    --split val
```

### 第 4 步：读判定

判定标准**事先登记在脚本里**，避免事后解释：

| 条件 | 判定 |
|---|---|
| Reasonable 漏检率 > 10% 且 T1+T2 > 50% | ✅ 余量真实存在 → B 路线成立 |
| 3% ~ 10% | ⚠ 余量有限 → 再评估 |
| < 3% | ❌ 同样饱和 → 换 VisDrone / TinyPerson |

参照系：官方 leaderboard 上 SOTA 检测器在 Reasonable 上的 MR 是 **6.23%~12.97%**
（见官方仓库 README）。零样本 YOLO11s 大概率显著更差，余量应该充足。

---

## 6. 为什么必须先做 ignore region 支持

CityPersons 有 **2638 个 ignore 区域**（占全部标注的 46%）：骑行者、坐姿者、人群、
以及"太小/太遮挡/已标 ignore"的行人。按官方协议，**检测框命中这些区域既不算 TP 也不算 FP，必须丢弃**。

不做的后果：这些框全部计为误检，精度被系统性低估，而且**指标看起来"正常"，只是偏低**——
这是最难察觉的错误。本项目已在 `src/eval/matching.py` 的 `ignore_mask()` 与
`metrics.py` 三处（P/R/F1、AP 排序、MR-FPPI）统一处理，并用已知答案验证。

匹配优先级是 **GT 优先**：一个框既覆盖 GT 又覆盖 ignore 区域时仍判 TP，与官方一致。

---

## 7. 为什么新增了 T5（匹配歧义）

提纲原本只有 T1–T4。CityPersons 每图 6.31 人、37% 重遮挡，必须加第 5 类：

贪心一对一匹配是"一个框只能给一个 GT"。两个相邻行人的框高度重叠时，一个高分框
常常同时覆盖两人，只能判给其中一人，另一人被记为漏检。

**这不是模型失败，而是"用矩形框表示遮挡关系"的固有局限。** 混进 T1–T4 会系统性
高估漏检率。所以单列 T5，并在报告中注明"T5 不计入模型漏检"。

Penn-Fudan 上 T5 = 0（全数据集只有 1 对行人框 IoU>0.5），所以之前不需要；
CityPersons 上它会显著出现——这本身就是"数据变难"的证据。

---

## 8. 已知限制

| 限制 | 说明 | 应对 |
|---|---|---|
| **只有 val 标注就位** | `val_gt.json` 只含 val 500 图 | 训练需下 `gtBbox_cityPersons_trainval.zip`（2.2 MB） |
| **图像未下载** | 推理必需 | 下 `leftImg8bit_val`（约 1 GB）即可先跑评价 |
| **ignore 无法写入 YOLO 标签** | 标准 YOLO 格式无 ignore 概念，训练时被当背景 | 论文中说明；这是 YOLO 在 CityPersons 上的已知精度损失 |
| **训练需 GPU** | train 2975 图，CPU 约 61 h/折 | 零样本评价不需要训练；B1/B2 等 GPU |
| **单类设定** | 只检测 pedestrian，rider/sitting 进 ignore | 与 Penn-Fudan 一致，便于对照 |

---

## 9. 命令速查

| 目的 | 命令 |
|---|---|
| 管线自检（不需图像） | `python scripts\test_citypersons_pipeline.py` |
| ignore/子集自检 | `python scripts\test_ignore.py` |
| 分型自检 | `python scripts\test_taxonomy.py` |
| 准备 GT | `python scripts\prepare_citypersons.py --ann <标注> --img-root "<图像>" --split val` |
| 生成训练标签 | 同上，加 `--labels` |
| 零样本试点 | `python scripts\pilot_citypersons.py --gt <gt_val.json> --img-root "<图像>" --split val` |
| 少量试跑 | 同上，加 `--limit 50` |
| 提高分辨率 | 同上，加 `--imgsz 1280` |
| 只要某几个子集 | 同上，加 `--subsets reasonable,all` |

---

## 10. 参考

- Zhang S., Benenson R., Schiele B. *CityPersons: A Diverse Dataset for Pedestrian Detection.*
  CVPR 2017. arXiv:[1702.05693](https://arxiv.org/abs/1702.05693)
- 官方评测代码与标注：<https://github.com/cvgroup-njust/CityPersons>
  （`eval_MR_multisetup.py` 是本项目子集协议的唯一依据）
- Cordts M. et al. *The Cityscapes Dataset for Semantic Urban Scene Understanding.* CVPR 2016.
- Dollár P. et al. *Pedestrian Detection: An Evaluation of the State of the Art.* IEEE TPAMI 2012.
