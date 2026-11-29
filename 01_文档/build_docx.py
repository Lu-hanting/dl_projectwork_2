# -*- coding: utf-8 -*-
"""Build the DOCX deliverable: outline + work plan for the YOLO pedestrian detection project."""
import re
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.section import WD_SECTION
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

BODY_CN = "宋体"
HEAD_CN = "黑体"
LATIN = "Times New Roman"

ACCENT = RGBColor(0x1F, 0x3B, 0x63)
GREY = RGBColor(0x55, 0x55, 0x55)


# ---------------------------------------------------------------- helpers
def set_run_font(run, cn=BODY_CN, latin=LATIN, size=None, bold=None, color=None):
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if color is not None:
        run.font.color.rgb = color
    run.font.name = latin
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:ascii"), latin)
    rFonts.set(qn("w:hAnsi"), latin)
    rFonts.set(qn("w:eastAsia"), cn)


def add_rich(par, text, size=10.5, cn=BODY_CN, base_bold=False, color=None):
    """Render **bold** segments and strip `code` backticks."""
    text = text.replace("`", "")
    for i, seg in enumerate(re.split(r"\*\*(.+?)\*\*", text)):
        if not seg:
            continue
        run = par.add_run(seg)
        set_run_font(run, cn=cn, size=size, bold=(base_bold or i % 2 == 1), color=color)
    return par


def shade(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hexcolor)
    tcPr.append(shd)


def cell_margins(table, top=40, bottom=40, left=70, right=70):
    tblPr = table._tbl.tblPr
    mar = OxmlElement("w:tblCellMar")
    for tag, val in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        el = OxmlElement(f"w:{tag}")
        el.set(qn("w:w"), str(val))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tblPr.append(mar)


def repeat_header(row):
    trPr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:tblHeader")
    el.set(qn("w:val"), "true")
    trPr.append(el)


def add_page_number_footer(section):
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    fld1 = OxmlElement("w:fldChar"); fld1.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText"); instr.set(qn("xml:space"), "preserve"); instr.text = " PAGE "
    fld2 = OxmlElement("w:fldChar"); fld2.set(qn("w:fldCharType"), "end")
    run._r.append(fld1); run._r.append(instr); run._r.append(fld2)
    set_run_font(run, size=9, color=GREY)


# ---------------------------------------------------------------- document setup
doc = Document()

sec = doc.sections[0]
sec.page_width = Cm(21.0)
sec.page_height = Cm(29.7)
sec.left_margin = Cm(2.2)
sec.right_margin = Cm(2.2)
sec.top_margin = Cm(2.2)
sec.bottom_margin = Cm(2.0)
add_page_number_footer(sec)

style = doc.styles["Normal"]
style.font.name = LATIN
style.font.size = Pt(10.5)
style.element.rPr.rFonts.set(qn("w:eastAsia"), BODY_CN)
style.paragraph_format.line_spacing = 1.4
style.paragraph_format.space_after = Pt(4)


# ---------------------------------------------------------------- block builders
def H(text, level):
    p = doc.add_paragraph(style=f"Heading {level}")
    pf = p.paragraph_format
    sizes = {1: 15, 2: 12.5, 3: 11}
    before = {1: 16, 2: 12, 3: 9}
    after = {1: 8, 2: 6, 3: 4}
    pf.space_before = Pt(before[level])
    pf.space_after = Pt(after[level])
    pf.keep_with_next = True
    run = p.add_run(text)
    set_run_font(run, cn=HEAD_CN, size=sizes[level], bold=True, color=ACCENT)
    if level == 1:
        pPr = p._p.get_or_add_pPr()
        pbdr = OxmlElement("w:pBdr")
        bottom = OxmlElement("w:bottom")
        bottom.set(qn("w:val"), "single")
        bottom.set(qn("w:sz"), "6")
        bottom.set(qn("w:space"), "3")
        bottom.set(qn("w:color"), "1F3B63")
        pbdr.append(bottom)
        pPr.append(pbdr)
    return p


def P(text, indent=True, size=10.5):
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0.74) if indent else Cm(0)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    add_rich(p, text, size=size)
    return p


def BUL(text, level=0, marker="•"):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.left_indent = Cm(0.74 + 0.7 * level)
    pf.first_line_indent = Cm(-0.45)
    pf.space_after = Pt(2)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    run = p.add_run(marker + " ")
    set_run_font(run, size=10.5)
    add_rich(p, text, size=10.5)
    return p


def QUOTE(text):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.left_indent = Cm(0.74)
    pf.space_before = Pt(4)
    pf.space_after = Pt(6)
    pPr = p._p.get_or_add_pPr()
    pbdr = OxmlElement("w:pBdr")
    left = OxmlElement("w:left")
    left.set(qn("w:val"), "single"); left.set(qn("w:sz"), "18")
    left.set(qn("w:space"), "8"); left.set(qn("w:color"), "B8C6DB")
    pbdr.append(left)
    pPr.append(pbdr)
    add_rich(p, text, size=9.5, color=GREY)
    return p


def CAPTION(text, before=False):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6 if before else 2)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = before
    run = p.add_run(text)
    set_run_font(run, cn=HEAD_CN, size=9, bold=True, color=GREY)
    return p


def TABLE(headers, rows, widths=None, fontsize=8.5, caption=None):
    if caption:
        CAPTION(caption, before=True)
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    cell_margins(t)

    hdr = t.rows[0]
    repeat_header(hdr)
    for i, h in enumerate(headers):
        c = hdr.cells[i]
        c.text = ""
        par = c.paragraphs[0]
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.paragraph_format.space_after = Pt(1)
        par.paragraph_format.line_spacing = 1.0
        run = par.add_run(h.replace("**", ""))
        set_run_font(run, cn=HEAD_CN, size=fontsize, bold=True)
        shade(c, "DCE3EF")

    for r in rows:
        cells = t.add_row().cells
        for i, val in enumerate(r):
            c = cells[i]
            c.text = ""
            par = c.paragraphs[0]
            par.paragraph_format.space_after = Pt(1)
            par.paragraph_format.line_spacing = 1.0
            par.alignment = WD_ALIGN_PARAGRAPH.LEFT
            add_rich(par, str(val), size=fontsize)

    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)

    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


# ================================================================ CONTENT
# ---- Cover
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(30)
run = p.add_run("基于 YOLO 的行人目标检测与漏检分析研究")
set_run_font(run, cn=HEAD_CN, size=21, bold=True, color=ACCENT)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(18)
run = p.add_run("课题提纲与工作计划")
set_run_font(run, cn=HEAD_CN, size=15, bold=False, color=ACCENT)

TABLE(
    ["项目", "内容"],
    [
        ["课程", "深度学习进阶（第二阶段大作业）"],
        ["依据文件", "09_YOLO_行人检测与漏检分析.pdf"],
        ["数据集", "Penn-Fudan Pedestrian 行人图像及逐人标注数据集"],
        ["核心要求", "以 YOLO 建立行人检测基线，先确定最值得解决的漏检类型，再设计并验证有依据的改进方案，最后给出精度—误检—开销的联合评价与消融"],
        ["交付物", "小论文形式报告（含典型图像、检测指标、运行开销与消融分析）"],
        ["版本", "v1.0　编制日期：2026-11-17"],
    ],
    widths=[3.0, 13.6],
    fontsize=9,
)

QUOTE("说明：本文件分为三部分——第 0 部分把原题要求拆解为可核对的评分点；第 1 部分是论文提纲；第 2 部分是工作计划、风险与规范。第 3 部分为可立即启动的待办清单。")

# ---- Part 0
H("第 0 部分　作业要求解读（写作前的对齐）", 1)

P("原题文件的核心不是“训练一个 YOLO”，而是**先归因、后改进、再权衡**。原文以下四处措辞直接决定了全文的重心：")

TABLE(
    ["原文表述", "对本文的约束"],
    [
        ["“本课题的动机是围绕实际可见的漏检现象提出改进，而不是只追求总体 mAP 的小幅增加”",
         "必须以**错误分型与分层统计**为主线，mAP 只是附属指标"],
        ["“只有将错误类型、定位质量和运行开销结合起来分析，才能判断改进是否有应用价值”",
         "必须做**三元权衡**：漏检下降 / 误检上升 / 延迟上升，缺一不可"],
        ["“技术路线由错误分析决定，不预先限定为某一种增强或网络改动”",
         "必须给出**由分析结论推出的路线选择依据**，不能先定方法再补理由"],
        ["“少量测试图像上的平均指标可能受到个别复杂场景影响”",
         "必须做**统计可靠性处理**（交叉验证、多随机种子、置信区间）"],
    ],
    widths=[7.4, 9.2],
    fontsize=8.5,
    caption="表 P-1　原题关键表述与写作约束",
)

H("0.1　七项研究目标与论文章节映射", 2)
P("原题列出的七项内容，建议在写作时逐条落到具体章节，最后在第 7.1 节用一张“目标—结论”对照表回收，这是阅卷时最容易被看见的完成度证据。")

TABLE(
    ["#", "原题要求", "对应章节", "关键产出"],
    [
        ["(1)", "行人图像与逐人检测标注整理，明确检测任务和评价对象", "第 3 章", "数据统计表、划分方案、评价协议"],
        ["(2)", "预训练 YOLO 行人检测基线建立", "第 4.1–4.2 节", "基线配置表、总体指标表"],
        ["(3)", "按目标尺度、遮挡或多人重叠分析漏检与误检", "第 4.3–4.5 节", "**漏检分型体系**、分层统计图"],
        ["(4)", "针对主要错误类型设计并实现改进方法", "第 5 章", "方法设计、伪代码、实现细节"],
        ["(5)", "检测框、漏检目标与误检区域的可视化比较", "第 6.5 节", "定性对比图（绿/红/黄标注）"],
        ["(6)", "mAP、召回率、误检情况与推理耗时的综合评价", "第 6.2–6.4 节", "主结果表、代价分析图"],
        ["(7)", "所选方法关键组成部分的消融分析", "第 6.6 节", "组件消融表、超参敏感性"],
    ],
    widths=[1.1, 6.2, 2.6, 6.7],
    fontsize=8.5,
    caption="表 P-2　七项研究目标与章节映射",
)

# ---- Part 1
H("第 1 部分　论文提纲", 1)
P("建议篇幅：6000–8000 字，图 6–10 幅，表 5–7 张。以下为各章内容与写作要点。")

H("摘要（250–300 字）", 2)
P("按“问题 → 数据与基线 → 归因发现 → 改进方法 → 量化收益与代价 → 结论”六要素组织，必须出现具体数字。示例句式：")
QUOTE("“在 Penn-Fudan 的 5 折交叉验证上，基线漏检率为 21.3%，其中 58% 属于小尺度目标上的完全漏检；本文方法将小尺度目标召回率由 0.61 提升至 0.79，总体漏检率降至 15.4%，代价是单图延迟由 12 ms 增至 31 ms、每图误检数由 0.8 增至 1.4。”")
P("关键词：行人检测；YOLO；漏检分析；小目标；遮挡；消融实验")

H("第 1 章　引言", 2)
BUL("**1.1 研究背景与应用价值**：行人检测需同时完成定位与识别，是交通监控、客流统计、辅助驾驶的基础环节；与图像级“是否有人”的判断不同，检测输出的是实例级框。")
BUL("**1.2 问题提出：为什么单看 mAP 不够**：场景存在多行人共存、相互遮挡、远处目标极小、背景复杂等难点；漏检与误检的代价不对称——漏检导致计数偏低与风险漏报，误检引发无效告警，却常被单一平均分掩盖；YOLO 具备单阶段、端到端、实时的优势，但 COCO 预训练特征迁移到新场景时，尺度分布、遮挡程度与背景先验均发生偏移。")
BUL("**1.3 本文工作与贡献**（写 3 条，务必具体）：")
BUL("（1）建立可操作的**漏检分型体系**，把漏检拆为“完全漏检 / 定位偏差 / 置信度不足 / NMS 抑制”四类，并给出每类的测量方法；", level=1, marker="–")
BUL("（2）通过尺度 × 遮挡 × 密度的分层分析定位主导错误类型，并据此选择改进路线；", level=1, marker="–")
BUL("（3）在统一协议下给出**精度—误检—延迟**的联合评价与消融，明确说明收益边界。", level=1, marker="–")
BUL("**1.4 论文组织结构**。")

H("第 2 章　相关工作", 2)
BUL("**2.1 行人检测方法演进**：手工特征时代（HOG + SVM、Caltech 基准与 MR-FPPI 评价体系）→ 两阶段 CNN（Faster R-CNN 系列）→ 单阶段（SSD、YOLO 系列、RetinaNet）→ 无锚框与集合预测（FCOS、DETR）。")
BUL("**2.2 YOLO 系列与基线选型理由**：从 v1 的网格回归，到 v3 的多尺度 FPN、v4/v5 的工程化增强、v8/v11 的 anchor-free 解耦头与 TAL 分配策略、CIoU/DFL 回归损失；2025 年 9 月发布的 YOLO26 进一步取消 NMS 与 DFL，改为双头端到端推理，并引入 STAL 小目标感知标签分配。")

P("本文的选型原则不是“取最新”，而是**取最能支撑漏检归因分析的基线**——基线必须让待研究的错误类型真实存在，同时留有改进空间。据此按五项针对本课题的准则比较候选模型：")

TABLE(
    ["候选模型（s 变体）", "NMS 能否干预（T4 / 路线 B 的前提）", "内置小目标机制", "生态与复现成熟度", "对本课题的判定"],
    [
        ["YOLOv5s（≈7.2M）", "能，IoU-NMS 单入口", "无", "极高（教程最多，已停止主要更新）", "可用但偏旧，不宜作主模型"],
        ["YOLOv8s（≈11.2M）", "能，IoU-NMS 单入口", "无，可加 P2 头", "极高", "备选：作跨架构对照"],
        ["**YOLO11s（≈9.4M）**", "**能，IoU-NMS 单入口**", "**无，可加 P2 头**", "**高**", "**主模型（推荐）**"],
        ["YOLOv10s（≈7.2M）", "难：一致双分配，NMS-free", "无", "中", "不建议：T4 不可观测"],
        ["YOLO12s（≈9.3M）", "能", "注意力为主，非小目标专向", "中（社区实现，权重仅检测）", "不建议：小数据上注意力不稳"],
        ["YOLO26s（待核）", "**原生 NMS-free**", "**有，STAL 专向小目标**", "中高（新，训练配方亦新）", "不作主线；宜作附录对照"],
    ],
    widths=[3.0, 4.6, 3.4, 2.8, 2.8],
    fontsize=8,
    caption="表 P-3　候选 YOLO 模型对本课题的适配性比较",
)

P("**结论：主模型采用 COCO 预训练的 YOLO11s（单类设定），输入 640 作为基线工作点。** 依据有五条：")

BUL("**保留完整的错误谱系**。NMS 存在，第 4 章的 T4（NMS 抑制型漏检）才可观测，第 5 章的路线 B（Soft-NMS / DIoU-NMS）才可用；二者是本课题分型体系与消融设计的结构性前提。")
BUL("**留有真实的改进空间**。YOLO11s 没有小目标专用标签分配（STAL 是 YOLO26 才引入的），因此 T1 类小目标漏检确实存在、也确实能由本文方法改善；若基座模型已内置该能力，改进收益会被提前吃掉，结论反而难以归因。")
BUL("**容量与数据规模匹配**。s 规模约 9.4M 参数，在每折约 119 张训练图上依靠 COCO 预训练特征加强增广可稳定收敛；n 规模偏弱，会使误差主要反映“容量不足”而非“场景困难”；m / l 规模在 170 图上过拟合风险明显。")
BUL("**工程上可改造、可消融**。单一 NMS 入口便于替换变体与 hook NMS 前输出；yaml 可直接增删 P2 检测头；imgsz 参数即时生效。三个改进轴都能干净地单独开关，这是消融实验成立的前提。")
BUL("**可复现且可比**。生态成熟、文档完备、审阅者熟悉；相较 YOLO26 的新训练配方（MuSGD、ProgLoss），在小数据上更不易出现训练不稳定。")

P("**关于“为什么不用最新的 YOLO26”——答辩时很可能被追问，建议准备如下回答**：YOLO26 原生 NMS-free，使 T4 类错误结构性消失，路线 B 随之失去作用对象；其 STAL 又已针对小目标，会压缩 T1 侧的自研空间。换言之，选用它会让本课题的两条主线（拥挤抑制、小目标）同时失去可操作性。这不是能力判断，而是**研究设计的取舍**：课题需要的是一个错误谱系完整、改进余地真实的基线。")

P("**推荐的折中方案**：主线仍用 YOLO11s 完成全部归因与改进；另在附录补一组 YOLO26s 的同协议对照（同一划分、同一评价脚本，可只跑主要配置）。这样既守住方法学主线，又体现对前沿的掌握，并把“是否值得升级架构”转化为一个有数据支撑的讨论点。若对照显示 YOLO26s 在本数据上收益很小，恰好可引证既有研究的结论——面向通用基准的架构改进在领域特定小数据上收益有限，作为讨论章节的一个发现。")

P("注：括号内为各版本 s 变体的公开参数量，正式写作时请以 Ultralytics 官方模型表复核；YOLO26s 的参数量待核。")
BUL("**2.3 小目标与遮挡场景的检测改进**：小目标侧——多尺度特征（FPN）、高分辨率输入、P2 浅层检测头、切片推理（SAHI）、针对性数据增强（过采样、Copy-Paste、尺度抖动）；遮挡与拥挤侧——Soft-NMS、DIoU-NMS、自适应 NMS 阈值、可见区域感知的回归目标。")
BUL("**2.4 检测错误分析方法**：COCO 误差分析口径、TIDE 工具包的六类误差分解、oLRP 定位召回精度、行人检测的 MR-FPPI 曲线与对数平均漏检率。")
BUL("**2.5 小结**：现有工作多报告总体指标，对“漏检属于哪一类、改进的收益落在哪一层、付出了什么代价”讨论不足，这正是本文的切入点。")

H("第 3 章　数据与任务定义", 2)
BUL("**3.1 数据集概况（已用脚本实测，勿照抄官方页面）**：Penn-Fudan 含 **170 幅**校园与街道场景图像、**423 个**逐人实例标注（边界框 + 实例掩码），其中 96 幅摄于宾夕法尼亚大学、74 幅摄于复旦大学；每图 1～8 人，均值 **2.49**。")
BUL("**关键事实：本数据集有两级标注**。官方页面所称的 345 个行人、高度均在 [180, 390] px、且全部直立，**只对原始标注成立**；本版本另外补标了 78 个「极小、高度遮挡」的行人（见 data/raw/PennFudanPed/added-object-list.txt）。实测对比：")

TABLE(
    ["标注层级", "数量", "框高 min", "框高 p50", "高度<180px 占比", "面积<96² 占比"],
    [
        ["原始标注（original）", "345", "174 px", "287 px", "0.3%", "0.0%"],
        ["补标（added）", "78", "**19 px**", "173 px", "**57.7%**", "**46.2%**"],
        ["合计", "**423**", "19 px", "286 px", "10.9%", "8.5%"],
    ],
    widths=[4.0, 2.0, 2.4, 2.4, 3.0, 2.8],
    fontsize=8.5,
    caption="表 P-4　Penn-Fudan 两级标注的实测尺度对比",
)

BUL("这一结构带来两个直接后果，务必写进论文：（1）**评价必须声明使用哪一级标注**——只用 345 个可与文献对齐，用 423 个才覆盖小目标与重度遮挡，二者指标不可混谈；（2）**423 个标注天然提供了难例子集**，使 T1（小目标/完全漏检）分析在本数据上依然可行，且可用「原始 vs 补标」做一组天然的分层对比，这是本课题一个成本极低而说服力强的实验设计。", level=1, marker="–")

BUL("**3.2 数据整理与预处理**：")
BUL("标注解析——掩码转外接框，并与原始框交叉校验（面积一致性检查），防止解析错误；", level=1, marker="–")
BUL("类别统一——仅保留 person 单类，其余类别在评价中忽略；", level=1, marker="–")
BUL("过滤准则——明确是否剔除极小框（如面积小于 8×16 像素）并在文中声明，避免“悄悄改数据”；", level=1, marker="–")
BUL("**统计描述（表 1）**——图像数、实例数、每图人数分布、框宽/高/面积/宽高比分布、图像分辨率分布、目标相对尺度分布。", level=1, marker="–")
BUL("**3.3 数据划分**：采用 5 折交叉验证（按图像划分，禁止同图跨折），每折约 训练 119 / 验证 17 / 测试 34；说明小样本下单一划分的方差问题，同时报告“各折均值 ± 标准差”与“合并预测的总体指标”两种口径。若行有余力，可增设**外部泛化验证**：用 CityPersons 验证子集做**零样本推理**（不训练、不调参），检验改进是否只是对 Penn-Fudan 过拟合——该项只消耗推理时间，是性价比最高的加分实验。")
BUL("**3.4 任务与评价对象定义**：单类检测；正样本为完整或部分可见的行人；匹配规则为按置信度降序贪心一对一匹配，主指标 IoU ≥ 0.5，辅以 0.5:0.95；说明是否设置忽略区域（ignore region），建议对“标注遗漏的人形区域”不设忽略，但在局限性中讨论。")
BUL("**3.5 评价指标体系（分层设计，本文的方法学骨架）**：")

TABLE(
    ["维度", "指标", "用途"],
    [
        ["总体精度", "AP50、AP50-95、Precision、Recall、F1", "与文献结果可比"],
        ["漏检导向", "漏检率 MR、每图误检数 FPPI、**MR-FPPI 曲线与对数平均漏检率**", "行人检测经典口径，刻画工作点权衡"],
        ["分层精度", "各尺度 / 遮挡 / 密度 / 截断子集上的 Recall 与 AP", "**证明改进收益落在预期层**"],
        ["定位质量", "TP 的 IoU 分布、归一化中心偏移、宽高误差", "区分“找不到”与“框不准”"],
        ["效率", "参数量、FLOPs、单图延迟（含预处理与后处理）、FPS、峰值显存", "代价侧证据"],
        ["统计可靠性", "bootstrap 95% 置信区间、多种子均值 ± 标准差、配对检验", "小数据结论的护栏"],
    ],
    widths=[2.4, 7.6, 6.6],
    fontsize=8.5,
    caption="表 P-5　分层评价指标体系",
)

BUL("**3.6 评价脚本自检（必须做，写进正文一句话即可加分）**：用 GT 充当预测输入应得 AP = 1.0；用随机框应接近 0；用构造样本验证匹配与分型逻辑。这一步能挡掉大部分“指标算错但结论漂亮”的隐患。")

H("第 4 章　基线建立与漏检归因分析（核心章节，建议占全文 30%）", 2)

BUL("**4.1 基线配置**：模型采用 **COCO 预训练 YOLO11s**（单类设定，约 9.4M 参数、21.5 GFLOPs），输入 640，默认超参，训练至收敛；选型依据见第 2.2 节与表 P-3。设置**三级基线**以暴露域偏移——")
BUL("**B0 零样本**：COCO 权重直接推理，不微调；", level=1, marker="–")
BUL("**B1 微调**：在训练折上微调；", level=1, marker="–")
BUL("**B2 微调 + 高分辨率**：输入 1280，作为“最简单的小目标对策”，同时充当后续方法的参照点。", level=1, marker="–")
BUL("**4.2 基线总体性能（表 2）**：报告 P / R / AP50 / AP50-95 / MR / 每图误检数 / 延迟；B0 与 B1 的差距即为预训练特征迁移带来的收益。")

BUL("**4.3 漏检分型体系（本文方法学贡献，需给出可执行定义）**")
P("设 G 为真值框集合，D_low 为**低阈值候选集**（置信度阈值取 0.01，即 NMS 后保留的全部候选），τ 为工作阈值（建议 0.25）。对任一在工作阈值下未被匹配的真值框 g，按下表判定其漏检类型：", indent=True)

TABLE(
    ["类型", "名称", "判定条件", "语义", "对应的可行改进"],
    [
        ["T1", "完全漏检", "对全部候选 d，max IoU(g, d) < 0.1", "网络根本没在该处响应", "提升分辨率、浅层特征、切片推理、数据增强"],
        ["T2", "定位偏差型", "0.1 ≤ max IoU(g, d) < 0.5", "有响应但框不准", "回归损失（EIoU / WIoU）、更高分辨率、回归头"],
        ["T3", "置信度不足型", "max IoU ≥ 0.5，且该框置信度 < τ", "找对了但不敢报", "损失加权、阈值校准、正样本增广"],
        ["T4", "NMS 抑制型", "该框置信度 ≥ τ，且 **NMS 前存在、NMS 后消失**", "被邻近高分框抑制", "Soft-NMS / DIoU-NMS / 自适应阈值"],
    ],
    widths=[1.1, 2.3, 5.2, 3.2, 4.8],
    fontsize=8.5,
    caption="表 P-6　漏检四类分型体系（本文核心方法学工具）",
)

BUL("T2 进一步细分：**中心偏移主导 / 尺度失配（框过大或过小）/ 宽高比失配**，按哪一项贡献的 IoU 损失最大判定。", level=1, marker="–")
BUL("T4 需 hook 检测头在 NMS **之前**的输出，这是实现上的关键细节，务必在文中说明（体现工程能力）。", level=1, marker="–")
BUL("**误检分型**（对照 TIDE 口径）：背景误检（与任何 GT 的 IoU < 0.1）/ 定位漂移误检（0.1 ≤ IoU < 0.5）/ 重复框（IoU ≥ 0.5 但与已匹配 TP 重复）/ **语义性误检**（海报人像、镜面反射、雕像等“像人但不是行人”的目标——Penn-Fudan 的校园场景中值得单独统计，往往能形成有趣的发现）。", level=1, marker="–")
BUL("附**归因流程图**（图 1）：候选生成 → 低阈值匹配 → 逐类判定 → 分层汇总。", level=1, marker="–")

BUL("**4.4 分层漏检分析（图 2–图 5）**")
BUL("**尺度**：实测 COCO 绝对分箱为 **small 5 / medium 31 / large 387**（合计 423），比例约 1 : 7 : 92 —— 分层可用但**极度不均衡**，small 档仅 5 个实例，单独报指标没有统计意义。因此采用**双口径**：（a）COCO 绝对分箱，用于与文献对照，但 small 档只做定性说明、不报置信区间；（b）**按本数据集框高分位数切分的相对分箱**（四分位或五分位），作为分层分析的主口径；（c）另按**标注层级**（原始 345 / 补标 78）分层，直接对应小目标与重度遮挡；", level=1, marker="–")
BUL("**遮挡**：以同图 GT 间的最大交叠比 occ(g) = max(其他真值框与 g 的交集面积 / g 的面积) 分箱——无（0）/ 轻（0–0.2）/ 中（0.2–0.5）/ 重（>0.5）。**须声明**：这是“标注间遮挡”的可计算代理，未涵盖被非行人物体遮挡的情形；", level=1, marker="–")
BUL("**密度**：每图人数分箱（1 / 2 / 3 / ≥4）；", level=1, marker="–")
BUL("**截断**：框触及图像边界（留 2 像素容差）；", level=1, marker="–")
BUL("**交互分析**：尺度 × 遮挡的漏检率热力图（图 5），用于发现“小且被遮挡”是否为最坏组合；", level=1, marker="–")
BUL("每个分层同时报告召回率、四类漏检的**占比堆叠图**、以及该层的样本数（避免小样本分箱被过度解读）。", level=1, marker="–")

BUL("**4.5 典型失败案例（图 6）**：选 4–6 幅代表图，逐图标注漏检框与判定类型，配一句解释。建议覆盖远景小目标群、两人重度重叠、边界截断、语义性误检四种情形。")

BUL("**4.6 结论与改进路线决策（承上启下，本章最重要的产出）**")
P("先定量陈述“主要错误类型是什么、占比多少、集中在哪一层”，再按下表**预先登记**路线选择规则——先定规则再看结果，可有效避免事后挑选有利结论：", indent=True)

TABLE(
    ["若归因结果呈现", "则选择路线", "预期代价"],
    [
        ["T1 占比最高且集中于**相对**小尺度", "**路线 A**：提高推理分辨率（优先）／切片推理（谨慎）", "延迟增长；切片可能切断大目标"],
        ["T4 占比显著（拥挤场景）", "**路线 B**：DIoU-NMS / Soft-NMS / 自适应阈值", "后处理变慢，重复框可能增多"],
        ["T3 占比显著", "**路线 C**：置信度校准 + 正样本损失加权", "误检上升"],
        ["T2 占比显著", "**路线 D**：回归损失替换 + 高分辨率微调", "训练成本"],
    ],
    widths=[6.0, 6.8, 3.8],
    fontsize=8.5,
    caption="表 P-7　归因结果与技术路线决策表",
)
P("**本数据集的先验判断（基于实测统计，写进论文可显著加分）**：漏检的主要来源应预期集中在**补标的 78 个实例**上——它们的框高中位数仅 173 px、57.7% 低于 180 px、46.2% 面积小于 96²，而原始 345 个几乎全是大目标（高度中位数 287 px）。据此：（1）T1（完全漏检）与 T2（定位偏差）应主要出现在补标子集，**分层报告时这一组差异本身就是核心结果**；（2）路线 A（提高分辨率）对补标子集有明确收益空间，但需注意**切片推理仍可能切断大目标**，故优先「整体提高 imgsz」而非「切片」；（3）原始 345 个子集若漏检率已很低，改进空间有限，**不要用总体指标掩盖子集差异**。")
P("另用一句话说明为何**不**选其他路线，体现判断力而非堆砌方法。")

H("第 5 章　改进方法设计", 2)
BUL("**5.1 设计原则**：明确“本文方法只针对第 4 章定位出的 X 类漏检，不承诺改善 Y 类”，把能力边界划清。")
BUL("**5.2 路线 A：小尺度漏检**——A1 提高推理分辨率（640 → 1280），零训练成本；A2 **切片推理**，按 640×640 滑窗切分、重叠率 0.2，各切片独立推理后与全图结果做融合 NMS；A3（可选）P2 检测头微调，作为训练侧对照。需给出算法伪代码、重叠率与切片尺寸的选取依据、复杂度分析（推理次数约为 ⌈H/s⌉·⌈W/s⌉）。")
BUL("**5.3 路线 B：遮挡 / 拥挤漏检**——B1 Soft-NMS（高斯衰减，说明 σ 取值）；B2 DIoU-NMS（以中心距修正抑制准则）；B3 密度自适应阈值。说明三者与原始 IoU-NMS 的差异，以及对“高分框吃掉邻近真框”的缓解机理。")
BUL("**5.4 路线 C（可选，训练侧）**：多尺度训练、针对性增强（随机缩放、行人 Copy-Paste、随机遮挡块模拟）、损失替换（WIoU / EIoU）。")
BUL("**5.5 组合方案与超参选择策略**：只使用验证折选超参，测试折仅在最终报告时使用一次；记录搜索范围与选中值。")
BUL("**5.6 实现细节**：框架与版本、硬件、训练轮次与早停、随机种子、融合 NMS 的 IoU 阈值、切片边界的裁切处理。")

H("第 6 章　实验与结果分析", 2)
BUL("**6.1 实验设置**：环境、划分、超参、重复次数、报告口径。")
BUL("**6.2 主结果（表 3）**：行包括 B0 / B1 / B2 / A / B / A+B；列包括 P、R、AP50、AP50-95、MR、每图误检数、延迟、FLOPs、参数量。")
BUL("**6.3 分层收益分析（图 7）**：改进前后各尺度、各遮挡层的召回率变化柱状图。**关键论证**是收益应主要落在方法针对的那一层；若收益弥散到所有层，则需重新解释机理（这本身也是有价值的讨论）。")
BUL("**6.4 代价分析（图 8，直接呼应原题“是否有应用价值”）**：MR-FPPI 曲线看是否整体左移；**延迟—漏检率散点图**把每个配置画成一个点，直观展示帕累托前沿；明确回答“收益是否以误检增多或推理成本提高为代价”，并给出可接受的工作点建议。")
BUL("**6.5 可视化比较（图 9–图 10）**：同一图像上并排展示基线 / 改进结果，绿 = TP、红 = 漏检、黄 = 误检；建议做两组（小目标组、拥挤组）加一组失败案例。")
BUL("**6.6 消融实验（表 4–表 5）**：先做逐项累加的组件消融以分离贡献，再做超参敏感性分析（切片重叠率 {0.1, 0.2, 0.3}、推理分辨率 {640, 960, 1280}、NMS IoU 阈值 {0.5, 0.6, 0.7}、Soft-NMS σ）。")

TABLE(
    ["配置", "高分辨率", "切片推理", "融合 NMS", "DIoU-NMS", "AP50", "小目标 R", "延迟"],
    [
        ["基线", "–", "–", "–", "–", "—", "—", "—"],
        ["+A1", "✓", "–", "–", "–", "—", "—", "—"],
        ["+A1+A2", "✓", "✓", "✓", "–", "—", "—", "—"],
        ["+A1+A2+B2", "✓", "✓", "✓", "✓", "—", "—", "—"],
    ],
    widths=[2.6, 1.9, 1.9, 1.9, 1.9, 1.8, 2.0, 1.8],
    fontsize=8,
    caption="表 P-8　组件消融表模板（跑实验后填入数值）",
)

BUL("**6.7 统计显著性与稳健性**：5 折 × 3 种子；bootstrap（1000 次，图像级重采样）给出 mAP / R 的 95% 置信区间；两配置差异用配对 bootstrap，报告差值区间是否跨越 0；说明结论在多数折上是否成立。")
BUL("**6.8 讨论**：失效情形（切片引入的重复框、被边界切断的目标等改进后反而变差的案例）；与“只追 mAP”的对比——若 AP 提升很小但小目标召回提升显著，如何论证其价值；泛化性边界（单场景、单类别、170 幅图，结论能推广到多远）。")
BUL("**6.9 本章小结**。")

H("第 7 章　结论与展望", 2)
BUL("**7.1 主要结论**：用“目标—结论”对照表逐条回收原题的七项要求。")
BUL("**7.2 局限性**：数据规模与场景同质性、遮挡代理指标的近似性、单类设定、硬件与延迟测量的可比性、未利用视频时序信息。")
BUL("**7.3 展望**：迁移到 CrowdHuman / CityPersons 等更大规模拥挤场景数据；视频时序关联以降低瞬时漏检；蒸馏与轻量化以抵消切片推理的开销；端侧部署。")

H("参考文献（建议 15–25 篇）", 2)
P("以下为核心条目，仅保证条目真实性，具体卷期页码请以数据库为准。")

REFS = [
    ("YOLO 与检测架构", [
        "Redmon J., Divvala S., Girshick R., Farhadi A. You Only Look Once: Unified, Real-Time Object Detection. CVPR 2016.",
        "Redmon J., Farhadi A. YOLO9000: Better, Faster, Stronger. CVPR 2017.",
        "Redmon J., Farhadi A. YOLOv3: An Incremental Improvement. arXiv:1804.02767, 2018.",
        "Bochkovskiy A., Wang C.-Y., Liao H.-Y. M. YOLOv4: Optimal Speed and Accuracy of Object Detection. arXiv:2004.10934, 2020.",
        "Ge Z., Liu S., Wang F., Li Z., Sun J. YOLOX: Exceeding YOLO Series in 2021. arXiv:2107.08430, 2021.",
        "Wang C.-Y., Bochkovskiy A., Liao H.-Y. M. YOLOv7: Trainable Bag-of-Freebies Sets New State-of-the-Art for Real-Time Object Detectors. CVPR 2023.",
        "Jocher G., Chaurasia A., Qiu J. Ultralytics YOLOv8 / YOLO11. 软件与文档, 2023–2024.",
        "Ultralytics. Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models. arXiv:2606.03748, 2026.（NMS-free、去 DFL、STAL 小目标感知标签分配）",
        "A Comparative Study of YOLOv8, YOLO11, YOLO12, and YOLO26 for Aircraft Detection in High-Resolution Satellite Imagery. IEEE, 2026.（IEEE Xplore 11689351；结论：面向通用基准的架构改进在领域特定小数据上收益有限）",
    ]),
    ("通用检测与多尺度特征", [
        "Ren S., He K., Girshick R., Sun J. Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks. NeurIPS 2015.",
        "Liu W. et al. SSD: Single Shot MultiBox Detector. ECCV 2016.",
        "Lin T.-Y. et al. Feature Pyramid Networks for Object Detection. CVPR 2017.",
        "Lin T.-Y., Goyal P., Girshick R., He K., Dollár P. Focal Loss for Dense Object Detection. ICCV 2017.",
        "Tian Z., Shen C., Chen H., He T. FCOS: Fully Convolutional One-Stage Object Detection. ICCV 2019.",
        "Carion N. et al. End-to-End Object Detection with Transformers. ECCV 2020.",
    ]),
    ("后处理与损失", [
        "Bodla N., Singh B., Chellappa R., Davis L. S. Soft-NMS — Improving Object Detection with One Line of Code. ICCV 2017.",
        "Zheng Z. et al. Distance-IoU Loss: Faster and Better Learning for Bounding Box Regression. AAAI 2020.（含 DIoU-NMS）",
        "Liu S., Huang D., Wang Y. Adaptive NMS: Refining Pedestrian Detection in a Crowd. CVPR 2019.",
        "Rezatofighi H. et al. Generalized Intersection over Union. CVPR 2019.",
    ]),
    ("小目标与数据增强", [
        "Akyon F. C., Altinuc S. O., Temizel A. Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection. ICIP 2022. arXiv:2202.06934, DOI:10.1109/ICIP46576.2022.9897990",
        "Kisantal M. et al. Augmentation for Small Object Detection. arXiv:1902.07296, 2019.",
        "Ghiasi G. et al. Simple Copy-Paste is a Strong Data Augmentation Method for Instance Segmentation. CVPR 2021.",
    ]),
    ("错误分析与行人检测评价", [
        "Bolya D., Foley S., Hays J., Hoffman J. TIDE: A General Toolbox for Identifying Object Detection Errors. ECCV 2020. arXiv:2008.08115",
        "Dollár P., Wojek C., Schiele B., Perona P. Pedestrian Detection: An Evaluation of the State of the Art. IEEE TPAMI, 2012.（MR-FPPI 与对数平均漏检率）",
        "Oksuz K. et al. Imbalance Problems in Object Detection: A Review. IEEE TPAMI, 2021.",
    ]),
    ("数据集与拥挤场景", [
        "Wang L., Shi J., Song G., Shen I.-F. Object Detection Combining Recognition and Segmentation. ACCV 2007.（Penn-Fudan 数据集出处）",
        "Shao S. et al. CrowdHuman: A Benchmark for Detecting Human in a Crowd. arXiv:1805.00123, 2018.",
        "Zhang S., Benenson R., Schiele B. CityPersons: A Diverse Dataset for Pedestrian Detection. CVPR 2017.",
    ]),
]

for group, items in REFS:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run(group)
    set_run_font(run, cn=HEAD_CN, size=9.5, bold=True)
    for it in items:
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.left_indent = Cm(0.9)
        pf.first_line_indent = Cm(-0.55)
        pf.space_after = Pt(2)
        pf.line_spacing = 1.2
        run = p.add_run("· " + it)
        set_run_font(run, size=8.5)

H("图表清单（建议先搭骨架再填数）", 2)
P("下表为**最终论文**的图表规划，编号为图 1–图 10、表 1–表 6；本文件自身的表格统一以**表 P-n** 编号，以免与论文编号混淆。")
TABLE(
    ["编号", "类型", "内容"],
    [
        ["图 1", "流程图", "漏检归因流程（候选生成 → 匹配 → 分型 → 汇总）"],
        ["图 2", "直方图", "数据集目标尺度 / 宽高比 / 每图人数分布"],
        ["图 3", "折线图", "各尺度分箱的召回率（基线）"],
        ["图 4", "堆叠柱状图", "各遮挡层的四类漏检占比"],
        ["图 5", "热力图", "尺度 × 遮挡的漏检率"],
        ["图 6", "图像网格", "典型失败案例（标注漏检类型）"],
        ["图 7", "柱状图", "改进前后分层召回率对比"],
        ["图 8", "双轴图", "MR-FPPI 曲线 + 延迟—漏检率散点"],
        ["图 9", "图像对比", "基线 vs 改进的检测结果（绿 TP / 红 漏检 / 黄 误检）"],
        ["图 10", "示意图", "切片推理流程与融合 NMS 过程"],
        ["表 1", "表", "数据集统计"],
        ["表 2", "表", "三级基线总体性能"],
        ["表 3", "表", "主实验结果（精度 + 效率）"],
        ["表 4", "表", "组件消融"],
        ["表 5", "表", "超参敏感性"],
        ["表 6", "表", "分层指标明细（放附录）"],
    ],
    widths=[1.6, 2.6, 12.4],
    fontsize=8.5,
    caption="表 P-9　论文图表清单",
)

# ---- Part 2
H("第 2 部分　工作计划", 1)

H("2.1　时间安排（按 6 周设计，可按实际截止日期等比压缩）", 2)
QUOTE("假设 2026-11-17 启动、6 周完成。若截止日期更早，优先保留第 1、3、4、5 周的骨架，压缩第 2 周与写作时间。")

TABLE(
    ["周次", "阶段", "主要任务", "产出物", "完成判据"],
    [
        ["W1\n11/17–11/23", "准备与基建",
         "环境搭建（PyTorch + Ultralytics + 绘图）；下载并解析 Penn-Fudan；掩码转框校验；数据统计；5 折划分；**评价脚本编写与自检**",
         "数据统计表、划分文件、metrics.py 与自检报告",
         "GT 当预测输入可得 AP = 1.0；随机框结果 ≈ 0"],
        ["W2\n11/24–11/30", "基线建立",
         "训练 B1（微调）与 B2（高分辨率）；跑 B0 零样本；固定超参；测延迟与 FLOPs；建立结果表自动生成脚本",
         "基线配置表、基线指标表、日志与权重",
         "三次运行指标波动 < 2 个点，可复现"],
        ["W3\n12/01–12/07", "**漏检归因**\n（关键周）",
         "实现四类漏检判定（含 NMS 前 hook）；实现误检分型；完成尺度 / 遮挡 / 密度 / 截断分层统计；筛选典型案例；**填写路线决策表**",
         "图 1–图 6、归因结论备忘、路线选择说明",
         "四类漏检占比之和 = 100%，各分箱样本数已标注"],
        ["W4\n12/08–12/14", "改进实现",
         "实现所选路线（A 切片推理 / B NMS 变体 / C 训练侧）；跑通端到端；调融合 NMS 与切片参数；记录复杂度",
         "改进方法代码、伪代码、参数表",
         "验证折上稳定优于基线，且不劣化其他层"],
        ["W5\n12/15–12/21", "实验与验证",
         "5 折 × 3 种子全量实验；消融；超参敏感性；bootstrap 置信区间与配对检验；绘制图 7–图 10",
         "表 3–表 6、图 7–图 10、统计检验结果",
         "主结论在 ≥ 4/5 折上成立，差值区间不含 0"],
        ["W6\n12/22–12/28", "撰写与收尾",
         "论文写作；图表统一风格；参考文献核对；补充附录；代码整理与复现说明；预演汇报",
         "论文定稿、代码仓库、汇报 PPT",
         "七项要求逐条可指认到章节与图表"],
    ],
    widths=[2.0, 2.0, 5.6, 3.5, 3.5],
    fontsize=8,
    caption="表 P-10　六周工作计划",
)

H("2.2　里程碑与决策点（Gate）", 2)
TABLE(
    ["里程碑", "时点", "判定问题", "未通过时的动作"],
    [
        ["**G1** 评价流水线可信", "W1 末", "GT 输入能否得 AP = 1.0？匹配与分型逻辑是否自洽？",
         "暂停一切实验，先修评价代码——**这一步出错会让后续全部结论作废**"],
        ["**G2** 基线可解释", "W2 末", "指标是否落在合理区间？B0 与 B1 的差距是否符合域偏移预期？",
         "检查数据划分泄漏、类别映射、坐标格式（xyxy 与 xywh、是否归一化）"],
        ["**G3** 归因结论成立", "W3 末", "主导错误类型是否有足够样本支撑？是否已在多个折上一致？",
         "若样本不足，把分析下移到“候选级”（低阈值），扩大分析池"],
        ["**G4** 改进有收益", "W4 末", "是否在验证折上稳定改善目标层？代价是否可接受？",
         "启用决策表中的备选路线；把负结果转为分析性结论"],
        ["**G5** 论文定稿", "W6 末", "七项要求是否都有对应章节与证据？", "按映射表逐项补缺"],
    ],
    widths=[3.2, 1.6, 6.0, 5.8],
    fontsize=8.5,
    caption="表 P-11　里程碑与决策点",
)

H("2.3　工程与实验记录规范", 2)
P("建议的目录结构（评价与训练解耦，改指标不必重训）：")

CODE = """project/
├── configs/                  # 每个实验一份 yaml
├── data/
│   ├── raw/                  # 原始 Penn-Fudan
│   └── processed/            # YOLO 格式标签 + 5 折划分 json
├── src/
│   ├── data/prepare.py       # 解析、校验、划分
│   ├── eval/metrics.py       # AP / MR-FPPI / 分层指标
│   ├── eval/matching.py      # 匹配与漏检分型
│   ├── eval/bootstrap.py     # 置信区间与配对检验
│   ├── analysis/stratify.py  # 分层统计
│   ├── infer/sliced.py       # 切片推理与融合 NMS
│   ├── infer/nms_variants.py # Soft-NMS / DIoU-NMS
│   └── viz/visualize.py      # 检测框 / 漏检 / 误检可视化
├── scripts/                  # 一键复现各表各图
├── runs/<exp_id>/            # 权重、日志、预测结果
├── results/                  # 汇总 csv / md（论文表格由此生成）
└── paper/"""

p = doc.add_paragraph()
p.paragraph_format.left_indent = Cm(0.4)
p.paragraph_format.space_after = Pt(6)
p.paragraph_format.line_spacing = 1.1
pPr = p._p.get_or_add_pPr()
pbdr = OxmlElement("w:pBdr")
for side in ("top", "left", "bottom", "right"):
    el = OxmlElement(f"w:{side}")
    el.set(qn("w:val"), "single"); el.set(qn("w:sz"), "4")
    el.set(qn("w:space"), "6"); el.set(qn("w:color"), "C8D0DC")
    pbdr.append(el)
pPr.append(pbdr)
shd = OxmlElement("w:shd")
shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), "F5F7FA")
pPr.append(shd)
for i, line in enumerate(CODE.split("\n")):
    if i:
        br_run = p.add_run("\n")
        set_run_font(br_run, cn=BODY_CN, latin="Consolas", size=8.5)
    run = p.add_run(line)
    set_run_font(run, cn=BODY_CN, latin="Consolas", size=8.5)

P("规范要点：")
BUL("每个实验一个唯一 exp_id，同时记录 git commit、完整 config、随机种子、环境版本；")
BUL("预测结果统一存为 json / csv，**评价与训练解耦**，改指标不用重训；")
BUL("论文中每张表、每幅图都由脚本从 results/ 生成，禁止手抄数字；")
BUL("固定随机种子，同时保留 3 个种子以估计方差。")

H("2.4　风险与应对", 2)
TABLE(
    ["风险", "可能影响", "应对措施"],
    [
        ["**数据量小**（170 图 / 345 实例）", "单一划分结论不可靠，指标方差大",
         "5 折交叉验证 + 3 种子 + bootstrap 置信区间；只陈述跨折稳健的结论"],
        ["**分层后单格样本过少**", "“小目标 + 重度遮挡”格可能只有个位数样本",
         "合并分箱；报告每格样本数；把细粒度分析标注为“探索性”而非“确证性”"],
        ["**改进无显著收益**", "实验周期被拖长",
         "预先准备 A / B / C 三条路线；把“改进无效”写成有价值的负结果分析（说明瓶颈不在所选环节）"],
        ["**算力不足**", "无法跑全量实验",
         "使用 n / s 规模模型；优先选择**推理期**方案（切片推理无需重训）；控制输入分辨率"],
        ["**超参在测试集上调**", "结论虚高、可复现性差",
         "严格三段分离：训练 / 验证 / 测试；超参只在验证折选；测试折只报告一次"],
        ["**评价口径与文献不一致**", "指标不可比",
         "明确写清 IoU 阈值、匹配方式、是否单类、是否忽略小框；与 COCO 官方口径交叉核对一次"],
        ["**延迟测量不可比**", "效率结论失真",
         "固定硬件、batch = 1、预热 50 次取中位数、含预处理与后处理并声明"],
        ["**遮挡代理指标失真**", "分层结论被质疑",
         "在局限性中明确“仅考虑标注间遮挡”；可辅以人工抽检 20 例做校准"],
    ],
    widths=[4.0, 4.6, 8.0],
    fontsize=8.5,
    caption="表 P-12　风险清单与应对",
)

H("2.5　分工建议", 2)
BUL("**单人完成**：按上述周次顺序推进，W3 与 W5 最耗时，建议提前预留缓冲。")
BUL("**2–3 人小组**：成员 A 负责数据管线与评价体系（W1–W2，后续支持指标问题）；成员 B 负责基线与训练侧改进（W2、W4）；成员 C 负责归因分析与可视化（W3、W5）。论文由主导者统稿，各人负责对应章节初稿。")

# ---- Part 3
H("第 3 部分　本周即可启动的待办清单", 1)
TODOS = [
    "向任课教师确认：截止日期、报告页数与格式要求、是否允许使用 Ultralytics 现成实现、是否需提交代码、单人还是小组。",
    "搭建环境，跑通 YOLOv8s 在 COCO 单图上的推理，确认 GPU 可用。",
    "下载 Penn-Fudan，编写解析脚本，输出“图像数 / 实例数 / 框尺寸分布”三项核对数字。",
    "编写 metrics.py，用 GT 当预测输入验证 AP = 1.0。",
    "生成 5 折划分文件，检查无同图跨折。",
    "建立 results/ 汇总表模板与实验记录模板。",
]
for i, t in enumerate(TODOS, 1):
    BUL(f"（{i}）{t}", marker="□")

H("附　三条容易被忽略但很能加分的做法", 1)
BUL("**把“评价脚本自检”写进论文**。用 GT 当预测得 AP = 1.0 这一步，能直接向读者证明指标实现可信，成本极低、说服力很高。")
BUL("**预先登记决策规则**。在跑实验之前把“什么归因结果对应什么技术路线”写下来，能有效避免事后挑选有利结果，也让“技术路线由错误分析决定”这句话真正落地。")
BUL("**主动报告负结果与失效案例**。原题反复强调“谨慎”“代价”“是否真有应用价值”，一个诚实的“该方法在重度遮挡下无效”的段落，比多报 1 个点 mAP 更贴合评分取向。")

doc.save("基于YOLO的行人检测与漏检分析_提纲与工作计划.docx")
print("saved")
