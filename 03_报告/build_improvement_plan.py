from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt

from build_pre_experiment_report import (
    add_body,
    add_bullets,
    add_caption,
    add_heading,
    add_page_number,
    add_para,
    add_run_text,
    add_table,
    arrow,
    centered_text,
    configure_styles,
    fit_font,
    keep_with_next,
    rounded_box,
)


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent.parent
ASSET_DIR = HERE / "improvement_assets"
OUTPUT = WORKSPACE / "01_文档" / "YOLO11行人检测改进方案.docx"
ASSET_DIR.mkdir(parents=True, exist_ok=True)


def make_overview_figure() -> Path:
    path = ASSET_DIR / "改进方案总体结构.png"
    img = Image.new("RGB", (1900, 1030), "white")
    draw = ImageDraw.Draw(img)
    title = fit_font(52, bold=True)
    head = fit_font(32, bold=True)
    body = fit_font(26)
    small = fit_font(23)

    draw.text((950, 55), "CityPersons误差驱动的YOLO11改进框架", font=title,
              fill="#17365D", anchor="ma")

    rounded_box(draw, (65, 170, 425, 850), "#F4F6F7", "#7F8C8D", radius=26, width=4)
    centered_text(draw, (85, 195, 405, 285), "现有B0诊断", head, fill="#17365D")
    for y, txt, color in [
        (340, "小目标\n漏检率 82.1%", "#C0392B"),
        (520, "重遮挡\n漏检率 79.7%", "#C0392B"),
        (700, "T3低置信漏检\n占 69.2%", "#C0392B"),
    ]:
        rounded_box(draw, (105, y - 48, 385, y + 82), "#FDEDEC", color, radius=20, width=3)
        centered_text(draw, (115, y - 38, 375, y + 72), txt, body, fill="#7B241C")

    modules = [
        (515, 200, 935, 410, "改进一", "目标域与质量感知训练", "忽略区屏蔽 + IoU质量标签\n主要压低T3与错误排序"),
        (515, 475, 935, 685, "改进二", "P2高分辨率检测头", "stride 4特征 + 960输入\n主要改善小目标T1/T2"),
        (515, 750, 935, 960, "改进三", "遮挡感知双框监督", "可见框辅助 + Repulsion Loss\n主要改善重遮挡T2"),
    ]
    for left, top, right, bottom, tag, name, desc in modules:
        rounded_box(draw, (left, top, right, bottom), "#EAF2F8", "#4F81BD", radius=24, width=4)
        draw.text((left + 26, top + 23), tag, font=small, fill="#4F81BD")
        draw.text(((left + right) / 2, top + 72), name, font=head, fill="#17365D", anchor="ma")
        draw.multiline_text(((left + right) / 2, top + 130), desc, font=small,
                            fill="#2C3E50", anchor="ma", align="center", spacing=8)
        arrow(draw, (425, (top + bottom) // 2), (505, (top + bottom) // 2))

    rounded_box(draw, (1055, 280, 1815, 840), "#FDFEFE", "#2E86C1", radius=28, width=5)
    centered_text(draw, (1090, 305, 1780, 405), "统一YOLO11s主干", head, fill="#17365D")
    stages = [
        (1135, 455, 1325, 610, "Backbone\nC3k2 + SPPF"),
        (1370, 455, 1560, 610, "Neck\nP2–P5融合"),
        (1605, 455, 1765, 610, "Head\n分类/回归"),
    ]
    for left, top, right, bottom, txt in stages:
        rounded_box(draw, (left, top, right, bottom), "#D6EAF8", "#2874A6", radius=18, width=3)
        centered_text(draw, (left, top, right, bottom), txt, small, fill="#154360")
    arrow(draw, (1325, 532), (1365, 532))
    arrow(draw, (1560, 532), (1600, 532))
    centered_text(draw, (1120, 670, 1750, 785),
                  "训练期联合优化，推理期可移除可见框辅助分支\n以MR⁻²为主指标，同时报告FPPI、错误谱系与延迟",
                  body, fill="#2C3E50")
    for _, top, _, bottom, *_ in modules:
        arrow(draw, (935, (top + bottom) // 2), (1045, 560), fill="#2E86C1")

    img.save(path, dpi=(220, 220))
    return path


def add_figure(doc: Document, path: Path, caption: str, width: float = 6.65) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(str(path), width=Inches(width))
    add_caption(doc, caption)


def add_ref(doc: Document, text: str) -> None:
    p = doc.add_paragraph(style="Body Text")
    p.paragraph_format.first_line_indent = Inches(0)
    p.paragraph_format.left_indent = Inches(0.23)
    p.paragraph_format.first_line_indent = Inches(-0.23)
    add_run_text(p, text, font_size=9.5)


def build_document() -> None:
    overview = make_overview_figure()
    doc = Document()
    configure_styles(doc)
    sec = doc.sections[0]
    sec.page_width = Inches(8.5)
    sec.page_height = Inches(11)
    sec.top_margin = Inches(0.82)
    sec.bottom_margin = Inches(0.78)
    sec.left_margin = Inches(0.9)
    sec.right_margin = Inches(0.9)
    sec.header_distance = Inches(0.35)
    sec.footer_distance = Inches(0.38)
    add_page_number(sec.footer.paragraphs[0])

    # Cover
    for _ in range(4):
        doc.add_paragraph()
    p = doc.add_paragraph(style="Title")
    add_run_text(p, "YOLO11行人检测改进方案", bold=True, font_size=25)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    add_run_text(p, "面向CityPersons小目标与密集遮挡场景", font_size=15)
    doc.add_paragraph()
    for label, value in [
        ("基础模型", "Ultralytics YOLO11s"),
        ("目标数据集", "CityPersons"),
        ("设计依据", "B0错误谱系与目标检测文献"),
        ("方案性质", "实验前改进设计，不包含虚构实验结果"),
    ]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_run_text(p, f"{label}  {value}", font_size=11)
    for _ in range(6):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_run_text(p, "2026年11月", font_size=11)
    doc.add_page_break()

    add_heading(doc, "摘要", 1)
    add_para(doc, "本方案针对YOLO11s在CityPersons验证集上的小目标、密集遮挡与低置信度漏检问题，提出一套由错误谱系驱动、可逐项消融验证的改进设计。现有B0模型直接采用COCO预训练权重、未在CityPersons上微调，因此其结果首先反映域偏移与目标尺度差异，不能直接作为结构改进的最终对照。基于该前提，方案将CityPersons微调后的B1设为共同基线，并设计三项互补改进：第一，使用训练期忽略区屏蔽和质量感知分类目标，减少错误负样本监督并改善分类置信度与定位质量的对齐；第二，在YOLO11颈部和检测头中加入stride 4的P2分支，并配合960像素输入，以较低代价增强小行人表征；第三，保留CityPersons可见框标注，增加训练期可见区域辅助监督和Repulsion Loss，缓解遮挡行人之间的定位混淆。方案以官方MR⁻²为主指标，以FPPI、子集召回率、错误类型和推理效率为辅助指标，并给出从单项消融到组合模型的实验矩阵。")
    add_body(doc, "关键词：", "YOLO11；行人检测；CityPersons；小目标检测；遮挡感知；质量感知学习")

    add_heading(doc, "1 问题诊断与设计目标", 1)
    add_heading(doc, "1.1 B0结果的证据边界", 2)
    add_para(doc, "当前B0采用COCO预训练YOLO11s在CityPersons验证集上零样本评估，输入尺寸为640，未进行目标域微调。其价值在于定位问题和确定改进优先级，而不是证明某一结构已经失效。正式实验应先建立CityPersons微调的B1，并将所有结构和损失改进与B1在相同训练预算下比较。")
    add_table(doc,
              ["评估切片", "关键结果", "错误证据", "设计含义"],
              [
                  ["Reasonable", "Recall 62.4%；MR⁻² 0.555", "T3低置信漏检占69.2%", "优先改善目标域适配与分数质量"],
                  ["Reasonable_small", "Recall 17.9%；MR⁻² 0.841", "T1+T2约41.5%", "需要更高分辨率特征而非只调阈值"],
                  ["Heavy occlusion", "Recall 20.3%；MR⁻² 0.875", "T2定位/匹配错误占38.5%", "需要显式遮挡与邻人解耦监督"],
                  ["640→1280", "small漏检率下降44.3个百分点", "延迟增至约2.3倍，FPPI升高", "分辨率有效，但需更优精度—效率折中"],
                  ["NMS相关", "T4仅占Reasonable漏检0.3%", "候选删除多不等于真值漏检由NMS导致", "Soft-NMS不列为首要改进"],
              ],
              [1.18, 1.45, 1.62, 2.22])
    add_heading(doc, "1.2 总体目标", 2)
    add_bullets(doc, [
        "精度目标：优先降低Reasonable_small与heavy occlusion子集的MR⁻²，同时降低T1、T2和T3漏检。",
        "效率目标：在接近1280输入的召回收益下，使延迟和显存开销明显低于直接使用1280输入的基线。",
        "可解释性目标：每项改进必须对应明确错误类型，并通过单项消融验证，而不是只报告最终组合结果。",
        "统计目标：主实验至少运行3个随机种子，报告均值、标准差，并在固定FPPI工作点进行成对比较。",
    ])

    add_heading(doc, "2 文献依据与方案映射", 1)
    add_para(doc, "本方案不将通用检测模块简单堆叠到YOLO11，而是依据CityPersons错误类型选择文献中与问题机制直接相关的方法。表2给出了文献结论、当前证据与拟采用改动之间的映射。")
    add_table(doc,
              ["文献与核心思想", "可借鉴机制", "对应B0问题", "本方案中的落点"],
              [
                  ["FPN [2]：自顶向下与横向连接构建强语义多尺度特征", "高分辨率层获得较强语义", "小目标T1/T2", "增加P2特征融合与stride 4检测头"],
                  ["TPH-YOLOv5 [3]：增加预测头改善无人机图像小目标检测", "额外细尺度检测层", "36像素中位行人在P3仅约4.5个网格", "以P2@640/960替代单纯1280输入"],
                  ["GFL [4]：将定位质量融入分类分数", "质量感知标签与排序", "Reasonable中T3占69.2%", "以IoU质量构造正样本分类目标"],
                  ["TOOD [5]：缓解分类和定位任务的空间失配", "任务对齐的样本与特征", "高分框不一定定位更准", "沿用YOLO11任务对齐分配，并增强质量监督"],
                  ["Repulsion Loss [6]：预测框远离邻近非目标行人", "密集实例去混淆", "重遮挡T2占38.5%", "对拥挤样本加入RepGT/RepBox项"],
                  ["OR-CNN [7]：利用可见区域与遮挡信息", "部件/可见区域辅助监督", "重遮挡完整框难定位", "训练期增加可见框或可见中心辅助分支"],
                  ["CityPersons [1]：目标域训练显著影响困难行人检测", "域内数据与规范评测", "B0为零样本", "先建立B1目标域微调共同基线"],
              ],
              [1.65, 1.38, 1.35, 2.02])
    add_para(doc, "需要强调的是，YOLO11本身已经包含解耦检测头、分布式边框回归和任务对齐分配等现代设计。因此，本方案不重复引入完整TOOD头，也不把更换NMS作为核心创新，而是围绕质量标签、P2分支和遮挡监督做最小且可验证的改动。")
    add_figure(doc, overview, "图1  错误类型、三项改进与统一YOLO11主干的对应关系")

    add_heading(doc, "3 改进一 目标域与质量感知训练", 1)
    add_heading(doc, "3.1 改进动机", 2)
    add_para(doc, "B0中Reasonable集合的大部分漏检属于T3，即真值附近存在候选框，但其置信度不足以进入最终结果。这一现象可能同时来自COCO到CityPersons的域偏移、忽略区域被错误当作背景，以及分类分数不能准确反映定位质量。仅降低置信度阈值会同时增加假阳性，且单调的后处理标定不能改变候选排序，因此需要在训练目标层面改善有效正负样本和分数质量。")
    add_heading(doc, "3.2 具体设计", 2)
    add_body(doc, "（1）建立B1共同基线。", "使用COCO预训练权重初始化，在CityPersons训练集上进行单类行人微调。建议先冻结主干5～10个epoch稳定检测头，再解冻全网络训练；所有后续模型复用相同的数据划分、优化器、训练轮数和增强预算。")
    add_body(doc, "（2）训练期忽略区屏蔽。", "CityPersons评测会忽略特定区域，但标准YOLO标签转换通常不保留这些区域。转换数据时应额外导出ignore mask；正负样本分配和分类损失计算时，对落入ignore mask且未匹配有效行人的特征点置零权重，避免把难以判定的人群、反射或骑行区域作为强负样本。ignore区域不生成正样本，也不参与背景损失。")
    add_body(doc, "（3）质量感知分类目标。", "保留YOLO11的DFL边框回归与任务对齐分配，将正样本分类标签由固定1调整为与匹配质量相关的连续值。可使用预测框与完整人体真值框的IoU作为质量标签，并在训练早期对该值停止梯度；分类损失采用QFL式二元交叉熵调制。这样，高质量定位获得更高分类目标，低质量候选受到降权，从而改善置信度排序。")
    add_body(doc, "（4）稳健训练细节。", "对极小目标设置合理的正样本中心范围，避免因匹配过严而没有正样本；对质量标签采用下限截断或指数平滑，降低训练初期IoU过低造成的梯度稀疏。训练完成后统一在验证集进行置信度扫描，不使用测试集选择阈值。")
    add_heading(doc, "3.3 消融与判定标准", 2)
    add_table(doc,
              ["实验", "忽略区屏蔽", "质量感知目标", "主要观察量", "成功判据"],
              [
                  ["B1", "否", "否", "目标域微调基线", "形成共同对照"],
                  ["E1a", "是", "否", "FPPI、T3、背景假阳性", "同召回下FPPI下降"],
                  ["E1b", "否", "是", "MR⁻²、T3、分数—IoU相关性", "同FPPI下召回提高"],
                  ["E1", "是", "是", "Reasonable与small综合指标", "优于两项单独使用且训练稳定"],
              ],
              [0.72, 1.02, 1.08, 1.83, 2.03])
    add_para(doc, "预期作用是减少T3和背景误报，并改善候选排序；这是待实验检验的研究假设，不应在实验完成前写成已取得的提升。")

    add_heading(doc, "4 改进二 P2高分辨率小目标检测头", 1)
    add_heading(doc, "4.1 改进动机", 2)
    add_para(doc, "CityPersons中B0输入640时，目标高度中位数约为36像素。在YOLO11默认最细的P3层上，stride为8，对应目标高度仅约4.5个特征单元，浅层边缘与纹理信息在多次下采样后容易丢失。将输入从640提高到1280显著降低小目标漏检，证明空间分辨率是关键因素，但延迟约增至2.3倍且FPPI上升。因此需要通过结构保留细粒度信息，在精度和效率之间取得更优折中。")
    add_heading(doc, "4.2 结构设计", 2)
    add_body(doc, "（1）增加P2融合路径。", "从主干stride 4阶段引出P2特征，将P3上采样后与P2横向特征拼接，再使用轻量C3k2模块融合。为避免浅层噪声过大，可适当减小P2通道数，并保留P3、P4、P5三层原有路径。")
    add_body(doc, "（2）增加stride 4检测头。", "检测头由P3/P4/P5扩展为P2/P3/P4/P5。P2主要负责极小和小行人，其他尺度继续覆盖中大目标。以36像素目标估算，其在P2上约占9个特征单元，几何表征能力明显高于P3。")
    add_body(doc, "（3）选择960作为主折中分辨率。", "设置640、960和1280三档输入，重点考察P2@960。与直接1280相比，960的像素数量约为其56.25%，有望降低显存和延迟；与P2结合后仍可保留较高的小目标特征分辨率。最终判断必须依据实测延迟和MR⁻²，而不是只按像素数推算。")
    add_body(doc, "（4）尺度友好增强。", "采用随机缩放、裁剪和适度的行人Copy-Paste增加小目标样本，但应限制会继续缩小行人的强Mosaic比例，并检查裁剪后完整框、可见框与ignore mask同步更新。训练后期关闭强Mosaic，使定位分布回到真实街景。")
    add_heading(doc, "4.3 分辨率—结构解耦实验", 2)
    add_table(doc,
              ["配置", "检测尺度", "输入", "目的", "必须报告"],
              [
                  ["B1-640", "P3/P4/P5", "640", "微调基线", "MR⁻²、延迟、显存"],
                  ["B1-960", "P3/P4/P5", "960", "分离输入增益", "small MR⁻²与FPPI"],
                  ["B1-1280", "P3/P4/P5", "1280", "高分辨率上界对照", "精度—效率代价"],
                  ["E2-640", "P2/P3/P4/P5", "640", "分离P2结构增益", "T1/T2与参数量"],
                  ["E2-960", "P2/P3/P4/P5", "960", "候选主模型", "全指标与吞吐率"],
              ],
              [0.86, 1.35, 0.65, 1.68, 2.15])
    add_para(doc, "若E2-640已明显优于B1-960，说明主要收益来自P2结构；若只有提高输入分辨率有效，则应重新评估P2融合质量。候选主模型E2-960应同时满足small MR⁻²下降、T1/T2减少，且延迟明显低于B1-1280。")

    add_heading(doc, "5 改进三 遮挡感知双框监督与排斥损失", 1)
    add_heading(doc, "5.1 改进动机", 2)
    add_para(doc, "重遮挡子集中T2定位或匹配错误占38.5%，表明模型并非完全没有感知到行人，而是容易把相邻人体的可见区域、完整框范围和中心位置混淆。CityPersons同时提供完整人体框和可见区域框，这为显式遮挡建模提供了监督信号。OR-CNN证明可见区域信息有助于遮挡行人检测，Repulsion Loss则直接约束预测框远离邻近非目标行人。")
    add_heading(doc, "5.2 具体设计", 2)
    add_body(doc, "（1）保留双框标注。", "数据转换阶段同时保存full box与visible box，并计算可见比例。主检测分支仍预测评测所需的full box；visible box只用于训练期辅助监督，避免改变官方评测接口。")
    add_body(doc, "（2）可见区域辅助分支。", "在检测头共享特征上增加轻量回归分支，预测相对于full box归一化的visible box偏移，或采用更简化的可见中心与可见比例预测。辅助分支只对存在有效visible box的正样本计算损失，推理部署时可以删除，因此不会必然增加线上延迟。")
    add_body(doc, "（3）Repulsion Loss。", "对每个正样本，在同图像内寻找与其预测框重叠最大的非目标行人，加入RepGT项以抑制预测框向邻人真值框漂移；对高重叠的不同预测框加入RepBox项以减少框之间的非必要重合。该损失只在拥挤或重遮挡样本上启用，并使用较小权重，避免把真实相邻行人过度推开。")
    add_body(doc, "（4）遮挡分层采样。", "训练批次中保持无遮挡、部分遮挡和重遮挡样本的合理比例。不能只过采样重遮挡图像，否则模型可能降低对普通行人的召回。建议按可见比例分桶采样，并在损失日志中分别记录三类样本。")
    add_heading(doc, "5.3 渐进式实现路线", 2)
    add_table(doc,
              ["阶段", "实现内容", "复杂度", "判定重点"],
              [
                  ["E3a", "仅增加可见中心/可见比例辅助监督", "低", "heavy T2是否下降，主干是否获得遮挡线索"],
                  ["E3b", "仅增加RepGT，暂不启用RepBox", "中", "相邻真值混淆是否减少"],
                  ["E3c", "完整visible box辅助分支", "中", "是否优于简化辅助任务"],
                  ["E3", "visible辅助 + RepGT/RepBox", "高", "heavy MR⁻²、T2、FPPI的综合变化"],
              ],
              [0.72, 2.85, 0.75, 2.08])
    add_para(doc, "优先实施E3a和E3b可以降低工程风险。如果两者均未改善heavy子集，则不应直接堆叠完整模块，而应先检查full/visible框对齐、邻人选择规则和ignore区域处理。")

    add_heading(doc, "6 组合实验设计", 1)
    add_heading(doc, "6.1 主实验矩阵", 2)
    add_table(doc,
              ["编号", "模型配置", "回答的问题", "预期主要受益切片"],
              [
                  ["B0", "COCO预训练YOLO11s，640，零样本", "现有诊断，不作为结构公平基线", "—"],
                  ["B1", "CityPersons微调YOLO11s，640", "目标域适配能解决多少问题", "全体"],
                  ["E1", "B1 + ignore-aware + quality-aware", "T3和分数排序能否改善", "Reasonable、small"],
                  ["E2", "B1 + P2，640/960", "细粒度特征能否替代部分高分辨率成本", "small"],
                  ["E3", "B1 + visible auxiliary + repulsion", "遮挡定位混淆能否改善", "heavy"],
                  ["E4", "B1 + E1 + E2", "质量学习与P2是否互补", "small、Reasonable"],
                  ["E5", "B1 + E1 + E2 + E3", "完整方案的精度—效率前沿", "全体，重点small/heavy"],
              ],
              [0.58, 2.25, 2.1, 1.45])
    add_heading(doc, "6.2 评测协议", 2)
    add_bullets(doc, [
        "主指标：CityPersons官方log-average miss rate，即MR⁻²；分别报告Reasonable、Reasonable_small和heavy occlusion。",
        "辅助指标：Recall、Precision、AP50、FPPI，以及固定FPPI=0.1和1.0处的召回率。",
        "诊断指标：T1没有候选、T2定位/匹配错误、T3低置信度、T4被NMS抑制、T5其他；同时报告各类型的绝对数量和比例。",
        "效率指标：参数量、FLOPs、峰值显存、单张延迟和吞吐率；在同一GPU、相同batch与预热策略下测量。",
        "统计策略：每个关键配置运行至少3个随机种子，报告均值±标准差；对同一验证图像进行成对bootstrap置信区间。",
        "阈值策略：候选分析使用统一的低候选阈值；最终工作点只在验证集选择，并报告完整FPPI—miss rate曲线。",
    ])
    add_heading(doc, "6.3 推荐实施顺序", 2)
    add_table(doc,
              ["优先级", "任务", "原因", "完成标志"],
              [
                  ["P0", "核验标注转换与建立B1", "排除域偏移和标签错误", "B1可复现且官方评测一致"],
                  ["P1", "P2@640/960", "B0分辨率实验已显示最大潜在收益", "small MR⁻²改善且效率优于1280"],
                  ["P1", "ignore-aware + quality-aware", "直接对应T3和忽略区训练偏差", "同FPPI召回提升"],
                  ["P2", "visible辅助 + Repulsion", "针对heavy，但实现与标注依赖更高", "heavy T2下降且FPPI可控"],
                  ["P3", "Soft-NMS/DIoU-NMS对照", "现有T4占比极低", "仅作消融，不作为主贡献"],
              ],
              [0.7, 2.03, 2.12, 1.53])

    add_heading(doc, "7 风险、边界与决策门槛", 1)
    add_table(doc,
              ["风险", "可能表现", "排查与缓解"],
              [
                  ["B0与B1混用", "把域适配收益误写为结构创新", "所有主结论相对B1；B0只用于问题诊断"],
                  ["P2浅层噪声与假阳性", "small召回提高但FPPI显著上升", "减小P2通道、提高质量约束、检查ignore mask"],
                  ["质量标签训练不稳定", "早期正样本分数过低或梯度稀疏", "停止IoU标签梯度、设置平滑/下限、延后启用"],
                  ["排斥损失过强", "真实相邻行人被错误分离，召回下降", "只对拥挤样本启用并扫描较小损失权重"],
                  ["visible标注使用错误", "辅助任务与full box冲突", "统一坐标变换，逐图可视化full/visible/ignore三类框"],
                  ["只看AP50", "遮挡定位和低FPPI性能被掩盖", "以官方MR⁻²为主，结合FPPI曲线和错误谱系"],
              ],
              [1.45, 2.05, 2.88])
    add_para(doc, "建议设置三道决策门槛：第一，B1必须稳定复现后才进入结构改进；第二，单项改进必须在目标切片上产生与机制一致的错误类型变化；第三，组合模型只有在多个随机种子上形成精度—效率Pareto改进时，才作为最终模型。若某项改进只通过显著增加FPPI或计算量换取召回，则应降低其优先级。")

    add_heading(doc, "8 预期贡献", 1)
    add_bullets(doc, [
        "形成一套由CityPersons错误谱系驱动的YOLO11改进流程，使结构选择能够对应T1—T5具体漏检机制。",
        "提出P2检测头与中等输入分辨率的组合，探索比直接1280推理更实用的小目标精度—效率折中。",
        "将CityPersons的full/visible双框与密集检测排斥约束结合，在不改变官方输出格式的前提下增强遮挡感知。",
        "通过ignore-aware和quality-aware训练，区分域适配、排序质量和结构分辨率带来的收益，提升实验结论可信度。",
    ])
    add_para(doc, "以上均为实验前的方案设计和可检验假设。最终报告应以实际消融结果决定保留哪些模块，不应预先承诺提升幅度。")

    add_heading(doc, "参考文献", 1)
    refs = [
        "[1] Zhang S, Benenson R, Schiele B. CityPersons: A Diverse Dataset for Pedestrian Detection. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, 2017. https://openaccess.thecvf.com/content_cvpr_2017/html/Zhang_CityPersons_A_Diverse_CVPR_2017_paper.html",
        "[2] Lin T Y, Dollár P, Girshick R, et al. Feature Pyramid Networks for Object Detection. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, 2017. https://doi.org/10.1109/CVPR.2017.106",
        "[3] Zhu X, Lyu S, Wang X, Zhao Q. TPH-YOLOv5: Improved YOLOv5 Based on Transformer Prediction Head for Object Detection on Drone-captured Scenarios. ICCV Workshops, 2021. https://openaccess.thecvf.com/content/ICCV2021W/VisDrone/html/Zhu_TPH-YOLOv5_Improved_YOLOv5_Based_on_Transformer_Prediction_Head_for_Object_ICCVW_2021_paper.html",
        "[4] Li X, Wang W, Wu L, et al. Generalized Focal Loss: Learning Qualified and Distributed Bounding Boxes for Dense Object Detection. Advances in Neural Information Processing Systems, 2020. https://proceedings.neurips.cc/paper/2020/hash/f0bda020d2470f2e74990a07a607ebd9-Abstract.html",
        "[5] Feng C, Zhong Y, Gao Y, Scott M R, Huang W. TOOD: Task-aligned One-stage Object Detection. Proceedings of the IEEE/CVF International Conference on Computer Vision, 2021. https://openaccess.thecvf.com/content/ICCV2021/html/Feng_TOOD_Task-Aligned_One-Stage_Object_Detection_ICCV_2021_paper.html",
        "[6] Wang X, Xiao T, Jiang Y, et al. Repulsion Loss: Detecting Pedestrians in a Crowd. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, 2018. https://openaccess.thecvf.com/content_cvpr_2018/html/Wang_Repulsion_Loss_Detecting_CVPR_2018_paper.html",
        "[7] Zhang S, Wen L, Bian X, Lei Z, Li S Z. Occlusion-aware R-CNN: Detecting Pedestrians in a Crowd. Proceedings of the European Conference on Computer Vision, 2018. https://www.ecva.net/papers/eccv_2018/papers_ECCV/html/Shifeng_Zhang_Occlusion-aware_R-CNN_Detecting_ECCV_2018_paper.php",
        "[8] Shao S, Zhao Z, Li B, et al. CrowdHuman: A Benchmark for Detecting Human in a Crowd. arXiv:1805.00123, 2018. https://www.crowdhuman.org/",
        "[9] Ultralytics. YOLO11 Documentation. https://docs.ultralytics.com/models/yolo11/",
        "[10] Ultralytics. YOLO11 Model Configuration. https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/11/yolo11.yaml",
    ]
    for ref in refs:
        add_ref(doc, ref)

    doc.core_properties.title = "YOLO11行人检测改进方案"
    doc.core_properties.subject = "面向CityPersons小目标与密集遮挡场景的改进设计"
    doc.core_properties.keywords = "YOLO11, CityPersons, pedestrian detection, small object, occlusion"
    doc.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    build_document()
