from __future__ import annotations

from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw, ImageFont
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
OUTPUT = ROOT / "基于YOLO11的复杂场景行人检测研究_前置章节.docx"
ASSETS.mkdir(parents=True, exist_ok=True)

FONT_SONG = "SimSun"
FONT_HEI = "SimHei"
FONT_LATIN = "Times New Roman"
FONT_CODE = "Consolas"
NAVY = "17365D"
MID_BLUE = "4F81BD"
PALE_BLUE = "EAF2F8"
PALE_GRAY = "F4F6F7"
GRID = "D9D9D9"


def east_asia_font(run, east: str = FONT_SONG, latin: str = FONT_LATIN) -> None:
    run.font.name = latin
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), east)
    run._element.get_or_add_rPr().rFonts.set(qn("w:ascii"), latin)
    run._element.get_or_add_rPr().rFonts.set(qn("w:hAnsi"), latin)


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=110, start=120, bottom=110, end=120) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for m, v in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{m}"))
        if node is None:
            node = OxmlElement(f"w:{m}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(v))
        node.set(qn("w:type"), "dxa")


def set_table_borders(table, color: str = GRID, size: str = "6") -> None:
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.first_child_found_in("w:tblBorders")
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = qn(f"w:{edge}")
        element = borders.find(tag)
        if element is None:
            element = OxmlElement(f"w:{edge}")
            borders.append(element)
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), size)
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), color)


def prevent_row_split(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    cant_split = OxmlElement("w:cantSplit")
    tr_pr.append(cant_split)


def repeat_table_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def keep_with_next(paragraph, value=True) -> None:
    paragraph.paragraph_format.keep_with_next = value


def add_page_number(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = "1"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.extend([begin, instr, separate, text, end])
    east_asia_font(run)
    run.font.size = Pt(9)


def add_run_text(paragraph, text: str, bold=False, italic=False, font_size=11) -> None:
    run = paragraph.add_run(text)
    east_asia_font(run)
    run.bold = bold
    run.italic = italic
    run.font.size = Pt(font_size)
    run.font.color.rgb = RGBColor(0, 0, 0)


def add_body(doc: Document, lead: str, body: str) -> None:
    p = doc.add_paragraph(style="Body Text")
    add_run_text(p, lead, bold=True)
    add_run_text(p, body)


def add_para(doc: Document, text: str, style="Body Text") -> None:
    p = doc.add_paragraph(style=style)
    add_run_text(p, text)


def add_bullets(doc: Document, items: Iterable[str]) -> None:
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        add_run_text(p, item)


def add_caption(doc: Document, text: str) -> None:
    p = doc.add_paragraph(style="Caption")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_run_text(p, text, bold=True, font_size=10)
    keep_with_next(p)


def add_equation(doc: Document, filename: str, width: float) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(5)
    p.add_run().add_picture(str(ASSETS / filename), width=Inches(width))


def add_table(doc: Document, headers: list[str], rows: list[list[str]], widths: list[float]) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_borders(table)
    header = table.rows[0]
    repeat_table_header(header)
    for idx, (cell, text) in enumerate(zip(header.cells, headers)):
        cell.width = Inches(widths[idx])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(cell, NAVY)
        set_cell_margins(cell)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        run = p.add_run(text)
        east_asia_font(run, FONT_HEI, FONT_LATIN)
        run.bold = True
        run.font.size = Pt(9.5)
        run.font.color.rgb = RGBColor(255, 255, 255)
    for ridx, row_data in enumerate(rows):
        row = table.add_row()
        prevent_row_split(row)
        if ridx % 2 == 1:
            for cell in row.cells:
                set_cell_shading(cell, PALE_BLUE)
        for idx, (cell, text) in enumerate(zip(row.cells, row_data)):
            cell.width = Inches(widths[idx])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if idx == 0 else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.1
            run = p.add_run(text)
            east_asia_font(run)
            run.font.size = Pt(9)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def fit_font(size: int, bold=False):
    candidates = [
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
        Path(r"C:\Windows\Fonts\simsun.ttc"),
    ]
    for p in candidates:
        if p.exists():
            return ImageFont.truetype(str(p), size=size, index=0)
    return ImageFont.load_default()


def rounded_box(draw, xy, fill, outline, radius=18, width=3):
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def centered_text(draw, box, text, font, fill="#15202B", spacing=8):
    left, top, right, bottom = box
    bbox = draw.multiline_textbbox((0, 0), text, font=font, spacing=spacing, align="center")
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    draw.multiline_text(((left + right - w) / 2, (top + bottom - h) / 2), text, font=font, fill=fill, spacing=spacing, align="center")


def arrow(draw, start, end, fill="#4F81BD", width=6):
    draw.line([start, end], fill=fill, width=width)
    x2, y2 = end
    x1, y1 = start
    if abs(x2 - x1) >= abs(y2 - y1):
        sign = 1 if x2 > x1 else -1
        pts = [(x2, y2), (x2 - sign * 18, y2 - 11), (x2 - sign * 18, y2 + 11)]
    else:
        sign = 1 if y2 > y1 else -1
        pts = [(x2, y2), (x2 - 11, y2 - sign * 18), (x2 + 11, y2 - sign * 18)]
    draw.polygon(pts, fill=fill)


def make_detection_pipeline() -> Path:
    path = ASSETS / "figure_detection_pipeline.png"
    img = Image.new("RGB", (1800, 430), "white")
    draw = ImageDraw.Draw(img)
    font = fit_font(34)
    small = fit_font(25)
    boxes = [
        (45, 100, 290, 315),
        (360, 100, 650, 315),
        (720, 100, 1050, 315),
        (1120, 100, 1425, 315),
        (1495, 100, 1760, 315),
    ]
    labels = [
        "输入图像\nI",
        "骨干网络\n提取多层特征",
        "特征融合\n形成多尺度表示",
        "检测头\n分类与边界框回归",
        "后处理\n置信度筛选与NMS",
    ]
    fills = ["#F4F6F7", "#EAF2F8", "#E8F5E9", "#FFF3E0", "#F3E5F5"]
    outlines = ["#7F8C8D", "#4F81BD", "#5B9279", "#C8873A", "#8E6AAE"]
    for b, label, f, o in zip(boxes, labels, fills, outlines):
        rounded_box(draw, b, f, o)
        centered_text(draw, b, label, font)
    for a, b in zip(boxes[:-1], boxes[1:]):
        arrow(draw, (a[2] + 8, 208), (b[0] - 8, 208))
    draw.text((45, 35), "深度学习目标检测的一般处理流程", font=fit_font(38), fill="#17365D")
    draw.text((1280, 350), "输出：类别、位置与置信度", font=small, fill="#566573")
    img.save(path, dpi=(220, 220))
    return path


def make_yolo_timeline() -> Path:
    path = ASSETS / "figure_yolo_timeline.png"
    img = Image.new("RGB", (1800, 930), "white")
    draw = ImageDraw.Draw(img)
    title_font = fit_font(39)
    font = fit_font(29)
    small = fit_font(23)
    draw.text((55, 35), "YOLO发展路线与主要技术变化", font=title_font, fill="#17365D")
    x_positions = [150, 510, 870, 1230, 1600]
    y_main = 215
    draw.line([(x_positions[0], y_main), (x_positions[-1], y_main)], fill="#4F81BD", width=8)
    for x in x_positions:
        draw.ellipse((x - 15, y_main - 15, x + 15, y_main + 15), fill="#17365D")
    main_labels = [
        ("YOLOv1", "统一单阶段回归\n网格化预测"),
        ("YOLOv2", "锚框与多尺度训练\nBatch Normalization"),
        ("YOLOv3", "Darknet 53\n三尺度预测"),
        ("YOLOv4", "CSP SPP PAN\n训练技巧系统整合"),
        ("YOLOv7", "E ELAN\n可训练优化策略"),
    ]
    for x, (name, desc) in zip(x_positions, main_labels):
        box = (x - 145, 270, x + 145, 430)
        rounded_box(draw, box, "#EAF2F8", "#4F81BD")
        centered_text(draw, box, f"{name}\n{desc}", font)

    draw.text((55, 520), "Ultralytics工程分支", font=fit_font(33), fill="#17365D")
    branch_x = [310, 900, 1490]
    branch_labels = [
        ("YOLOv5", "C3 CSP结构\nSPPF与PAN式融合"),
        ("YOLOv8", "C2f模块\nAnchor free解耦头与DFL"),
        ("YOLO11", "C3k2与C2PSA\n轻量分类分支和多任务支持"),
    ]
    y_branch = 700
    draw.line([(branch_x[0], y_branch), (branch_x[-1], y_branch)], fill="#5B9279", width=8)
    for x, (name, desc) in zip(branch_x, branch_labels):
        draw.ellipse((x - 15, y_branch - 15, x + 15, y_branch + 15), fill="#2E6F5E")
        box = (x - 200, 735, x + 200, 895)
        rounded_box(draw, box, "#E8F5E9", "#5B9279")
        centered_text(draw, box, f"{name}\n{desc}", font)
    draw.line([(1230, 430), (1230, 520), (900, 520), (900, 685)], fill="#AAB7B8", width=4)
    draw.text((1030, 465), "社区与工程实现继续分化", font=small, fill="#566573")
    img.save(path, dpi=(220, 220))
    return path


def make_yolo11_architecture() -> Path:
    path = ASSETS / "figure_yolo11_architecture.png"
    img = Image.new("RGB", (1800, 1000), "white")
    draw = ImageDraw.Draw(img)
    font = fit_font(28)
    title_font = fit_font(39)
    small = fit_font(23)
    draw.text((55, 35), "YOLO11目标检测网络结构", font=title_font, fill="#17365D")

    stages = [
        ((70, 120, 480, 850), "Backbone 骨干网络", "#EAF2F8", "#4F81BD"),
        ((560, 120, 1130, 850), "Neck 多尺度特征融合", "#E8F5E9", "#5B9279"),
        ((1210, 120, 1730, 850), "Detect Head 检测头", "#FFF3E0", "#C8873A"),
    ]
    for box, title, fill, outline in stages:
        rounded_box(draw, box, fill, outline, radius=25, width=4)
        draw.text((box[0] + 25, box[1] + 22), title, font=fit_font(32), fill="#17202A")

    backbone_nodes = [
        ((125, 210, 425, 300), "Conv 下采样"),
        ((125, 350, 425, 445), "C3k2 特征提取"),
        ((125, 500, 425, 595), "SPPF 扩大感受野"),
        ((125, 650, 425, 750), "C2PSA 空间注意力"),
    ]
    for box, text in backbone_nodes:
        rounded_box(draw, box, "white", "#4F81BD", radius=15, width=3)
        centered_text(draw, box, text, font)
    for a, b in zip(backbone_nodes[:-1], backbone_nodes[1:]):
        arrow(draw, ((a[0][0] + a[0][2]) // 2, a[0][3] + 5), ((b[0][0] + b[0][2]) // 2, b[0][1] - 5), "#4F81BD", 5)

    neck_nodes = [
        ((625, 235, 1065, 345), "自顶向下路径\n上采样 + 拼接"),
        ((625, 430, 1065, 540), "C3k2 跨尺度融合"),
        ((625, 625, 1065, 735), "自底向上路径\n下采样 + 拼接"),
    ]
    for box, text in neck_nodes:
        rounded_box(draw, box, "white", "#5B9279", radius=15, width=3)
        centered_text(draw, box, text, font)
    for a, b in zip(neck_nodes[:-1], neck_nodes[1:]):
        arrow(draw, ((a[0][0] + a[0][2]) // 2, a[0][3] + 5), ((b[0][0] + b[0][2]) // 2, b[0][1] - 5), "#5B9279", 5)

    head_nodes = [
        ((1280, 210, 1660, 315), "P3 stride 8\n小目标"),
        ((1280, 405, 1660, 510), "P4 stride 16\n中目标"),
        ((1280, 600, 1660, 705), "P5 stride 32\n大目标"),
    ]
    for box, text in head_nodes:
        rounded_box(draw, box, "white", "#C8873A", radius=15, width=3)
        centered_text(draw, box, text, font)
    draw.text((1265, 760), "每个尺度包含分类分支与边界框分布回归分支", font=small, fill="#6E4B20")

    arrow(draw, (485, 485), (550, 485), "#6C7A89", 6)
    arrow(draw, (1140, 485), (1200, 485), "#6C7A89", 6)
    draw.text((70, 900), "输入图像经骨干网络形成层级特征，颈部结构融合语义与细节，检测头在三个尺度上进行Anchor free预测。", font=small, fill="#566573")
    img.save(path, dpi=(220, 220))
    return path


def _crop_formula(img: Image.Image, padding: int = 24) -> Image.Image:
    gray = img.convert("L")
    bbox = gray.point(lambda x: 0 if x > 245 else 255).getbbox()
    if bbox is None:
        return img
    left = max(0, bbox[0] - padding)
    top = max(0, bbox[1] - padding)
    right = min(img.width, bbox[2] + padding)
    bottom = min(img.height, bbox[3] + padding)
    return img.crop((left, top, right, bottom))


def make_equation_assets() -> None:
    """Render the report's fixed equations as high-resolution bitmap math."""
    math_font = fit_font(60)
    small = fit_font(42)

    def simple(name: str, text: str, width=1800, height=180):
        img = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(img)
        bbox = draw.textbbox((0, 0), text, font=math_font)
        draw.text(((width - (bbox[2] - bbox[0])) / 2, (height - (bbox[3] - bbox[1])) / 2), text, font=math_font, fill="black")
        _crop_formula(img).save(ASSETS / name, dpi=(300, 300))

    simple("eq_detection.png", "Ypred = fθ(I),     Ypred = {(bi, ci, si) | i = 1, ..., N}")
    simple("eq_mr.png", "MR^(-2) = exp[(1/9) sum log m(fk)],     k = 1, ..., 9")
    simple("eq_dfl.png", "d_pred = sum(j=0..K) pj*j,     sum(j=0..K) pj = 1")

    # IoU with a proper stacked fraction.
    img = Image.new("RGB", (1500, 280), "white")
    draw = ImageDraw.Draw(img)
    lhs = "IoU(Bp, Bg) ="
    lhs_box = draw.textbbox((0, 0), lhs, font=math_font)
    lhs_w = lhs_box[2] - lhs_box[0]
    num = "|Bp ∩ Bg|"
    den = "|Bp ∪ Bg|"
    num_box = draw.textbbox((0, 0), num, font=math_font)
    den_box = draw.textbbox((0, 0), den, font=math_font)
    frac_w = max(num_box[2] - num_box[0], den_box[2] - den_box[0]) + 40
    total_w = lhs_w + 35 + frac_w
    x0 = (img.width - total_w) / 2
    draw.text((x0, 102), lhs, font=math_font, fill="black")
    fx = x0 + lhs_w + 35
    draw.text((fx + (frac_w - (num_box[2] - num_box[0])) / 2, 28), num, font=math_font, fill="black")
    draw.line((fx, 137, fx + frac_w, 137), fill="black", width=4)
    draw.text((fx + (frac_w - (den_box[2] - den_box[0])) / 2, 151), den, font=math_font, fill="black")
    _crop_formula(img).save(ASSETS / "eq_iou.png", dpi=(300, 300))

    # Precision and recall, each shown as a stacked fraction.
    img = Image.new("RGB", (2100, 300), "white")
    draw = ImageDraw.Draw(img)
    items = [("Precision =", "TP", "TP + FP"), ("Recall =", "TP", "TP + FN")]
    starts = [140, 1160]
    for start, (label, num, den) in zip(starts, items):
        label_box = draw.textbbox((0, 0), label, font=math_font)
        label_w = label_box[2] - label_box[0]
        draw.text((start, 108), label, font=math_font, fill="black")
        num_box = draw.textbbox((0, 0), num, font=math_font)
        den_box = draw.textbbox((0, 0), den, font=math_font)
        frac_w = max(num_box[2] - num_box[0], den_box[2] - den_box[0]) + 48
        fx = start + label_w + 28
        draw.text((fx + (frac_w - (num_box[2] - num_box[0])) / 2, 30), num, font=math_font, fill="black")
        draw.line((fx, 145, fx + frac_w, 145), fill="black", width=4)
        draw.text((fx + (frac_w - (den_box[2] - den_box[0])) / 2, 160), den, font=math_font, fill="black")
    _crop_formula(img).save(ASSETS / "eq_pr.png", dpi=(300, 300))


def configure_styles(doc: Document) -> None:
    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = FONT_LATIN
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), FONT_SONG)
    normal.font.size = Pt(11)

    title = styles["Title"]
    title.font.name = FONT_HEI
    title._element.rPr.rFonts.set(qn("w:eastAsia"), FONT_HEI)
    title.font.size = Pt(25)
    title.font.bold = True
    title.font.color.rgb = RGBColor(0, 0, 0)
    title.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_after = Pt(20)
    title_ppr = title._element.get_or_add_pPr()
    title_border = title_ppr.find(qn("w:pBdr"))
    if title_border is not None:
        title_ppr.remove(title_border)

    body = styles["Body Text"]
    body.font.name = FONT_LATIN
    body._element.rPr.rFonts.set(qn("w:eastAsia"), FONT_SONG)
    body.font.size = Pt(11)
    body.paragraph_format.first_line_indent = Cm(0.74)
    body.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    body.paragraph_format.space_after = Pt(3)
    body.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    for idx, size in ((1, 17), (2, 14), (3, 12)):
        style = styles[f"Heading {idx}"]
        style.font.name = FONT_HEI
        style._element.rPr.rFonts.set(qn("w:eastAsia"), FONT_HEI)
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.paragraph_format.space_before = Pt(12 if idx == 1 else 8)
        style.paragraph_format.space_after = Pt(6)
        style.paragraph_format.keep_with_next = True

    caption = styles["Caption"]
    caption.font.name = FONT_LATIN
    caption._element.rPr.rFonts.set(qn("w:eastAsia"), FONT_HEI)
    caption.font.size = Pt(10)
    caption.font.color.rgb = RGBColor(0, 0, 0)
    caption.paragraph_format.space_before = Pt(6)
    caption.paragraph_format.space_after = Pt(4)

    bullet = styles["List Bullet"]
    bullet.font.name = FONT_LATIN
    bullet._element.rPr.rFonts.set(qn("w:eastAsia"), FONT_SONG)
    bullet.font.size = Pt(11)
    bullet.paragraph_format.left_indent = Cm(0.9)
    bullet.paragraph_format.first_line_indent = Cm(-0.45)
    bullet.paragraph_format.line_spacing = 1.35
    bullet.paragraph_format.space_after = Pt(2)


def add_heading(doc: Document, text: str, level: int) -> None:
    p = doc.add_heading(text, level=level)
    keep_with_next(p)


def add_figure(doc: Document, path: Path, caption: str, width: float = 6.7) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(str(path), width=Inches(width))
    add_caption(doc, caption)


def build_document() -> None:
    make_equation_assets()
    detection_fig = make_detection_pipeline()
    timeline_fig = make_yolo_timeline()
    architecture_fig = make_yolo11_architecture()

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
    add_run_text(p, "基于YOLO11的复杂场景行人检测研究", bold=True, font_size=25)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(10)
    add_run_text(p, "深度学习进阶课程报告", font_size=15)
    doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_run_text(p, "研究对象  小目标与遮挡场景下的单类行人检测", font_size=11)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_run_text(p, "基础模型  Ultralytics YOLO11s", font_size=11)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_run_text(p, "数据集  Penn Fudan Pedestrian 与 CityPersons", font_size=11)
    for _ in range(7):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_run_text(p, "2026年11月", font_size=11)
    doc.add_page_break()

    add_heading(doc, "第一章 绪论", 1)
    add_heading(doc, "1.1 研究背景与意义", 2)
    add_body(
        doc,
        "行人检测是目标检测技术在交通与公共空间感知中的典型应用。",
        "自动驾驶系统需要识别道路中的行人并估计其位置，视频监控系统需要在连续画面中发现人员，移动机器人也需要依据行人位置进行避障和交互。与一般物体识别相比，行人检测同时要求模型判断画面中是否存在目标，并给出能够支持后续跟踪、距离估计或行为分析的边界框。漏检会使后续系统失去关键观测，因此检测器的召回能力具有直接的应用意义。",
    )
    add_para(
        doc,
        "深度学习推动目标检测从人工特征与滑动窗口分类转向端到端特征学习。以Faster R CNN为代表的两阶段方法先生成候选区域，再对候选区域进行分类和回归，通常具有较强的区域建模能力；以SSD和YOLO为代表的单阶段方法直接在密集位置上预测类别与边界框，减少了候选区域处理过程，更适合对推理速度有要求的任务。[1–4]",
    )
    add_para(
        doc,
        "YOLO将目标检测统一为一次前向传播中的密集预测问题。该路线经过锚框、多尺度检测、跨阶段特征连接、特征金字塔和Anchor free检测头等技术演进，逐渐形成适用于不同模型规模与部署平台的检测框架。Ultralytics于2024年发布的YOLO11在YOLOv8结构基础上引入C3k2和C2PSA等模块，并继续采用多尺度、Anchor free的解耦检测头。[11–12] 其速度、模型规模和工程工具链适合课程实践中的训练、误差分析与部署比较。",
    )
    add_para(
        doc,
        "行人检测仍存在明显的场景难点。远距离行人在输入图像中只占少量像素，多次下采样后可用特征有限；密集人群中的边界框高度重叠，遮挡又使完整人体范围难以判断；来自不同城市、相机和标注规范的数据还会造成域偏移。CityPersons专门提供尺度与遮挡多样的城市行人标注，并设置ignore区域和基于FPPI的漏检率评价，为分析这些问题提供了较严格的基准。[17]",
    )

    add_heading(doc, "1.2 应用场景与研究目标", 2)
    add_body(
        doc,
        "本课题面向城市街景和监控画面中的行人检测。",
        "系统接收单幅图像，输出每名行人的边界框与置信度。研究重点不是增加检测类别，而是在单类条件下分析模型为什么漏掉行人，以及尺度、遮挡、定位误差、置信度筛选和后处理分别产生了多大影响。",
    )
    add_para(
        doc,
        "课题采用YOLO11s作为基础模型。YOLO11s在模型容量和推理成本之间保持中等规模，既能直接加载COCO预训练权重，也便于在行人数据上微调。Penn Fudan Pedestrian包含目标相对较大的行人，可作为较简单场景；CityPersons建立在Cityscapes街景上，包含更多小行人与遮挡样本，可作为主要困难场景。两个数据集的对照有助于判断同一方法在不同目标尺度和拥挤程度下的适用范围。",
    )
    add_para(doc, "围绕这一场景，本文关注以下问题：")
    add_bullets(
        doc,
        [
            "COCO预训练的YOLO11s迁移到行人场景后，漏检主要来自完全未响应、定位偏差、置信度不足，还是NMS抑制。",
            "输入分辨率与多尺度特征层如何影响小目标行人的可见特征和检测召回率。",
            "重遮挡条件下，分类置信度下降与完整人体边界框定位困难各占多大作用。",
            "在提高召回率的同时，误检数量、推理延迟和计算资源会发生怎样的变化。",
        ],
    )
    add_para(
        doc,
        "本文的目标是建立一套可复现的YOLO11行人检测与漏检分析流程。后续章节将在统一评价协议下比较零样本迁移、数据集微调和小目标改进方案，并通过漏检分型把总体指标变化落实到具体错误机制。",
    )

    add_heading(doc, "1.3 本文研究内容与结构安排", 2)
    add_body(
        doc,
        "本文从目标检测基础、模型原理、改进设计和实验验证四个层次组织研究。",
        "首先说明两阶段与单阶段检测方法的差别，以及多尺度特征、边界框回归、置信度和NMS在检测流程中的作用；随后梳理YOLO主要版本的技术路线，重点分析YOLO11的C3k2、SPPF、C2PSA、FPN与PAN式特征融合、Anchor free解耦检测头和DFL回归。",
    )
    add_para(
        doc,
        "在此基础上，后续改进设计将依据小目标、遮挡和域偏移分别建立假设，实验部分则在Penn Fudan和CityPersons上比较不同配置，报告Recall、Precision、AP、FPPI和MR等指标，并结合漏检类型与推理效率解释结果。",
    )
    add_para(
        doc,
        "全文拟安排为六章。第一章介绍研究背景、研究问题与总体结构；第二章介绍视觉目标检测和行人检测基础；第三章梳理YOLO发展路线并说明YOLO11技术原理；第四章提出面向小目标与遮挡场景的改进设计；第五章给出实验设置、结果和误差分析；第六章总结研究结论与局限。",
    )

    doc.add_page_break()
    add_heading(doc, "第二章 相关工作 视觉目标检测与行人检测基础", 1)
    add_para(
        doc,
        "目标检测需要在同一模型中完成语义判断与空间定位。行人检测在此基础上进一步受到尺度变化、人体遮挡和密集分布的影响。本章从检测任务的表示出发，比较两阶段与单阶段方法，并说明多尺度特征、后处理和行人检测评价协议。",
    )

    add_heading(doc, "2.1 视觉目标检测的任务表示", 2)
    add_body(
        doc,
        "视觉目标检测将输入图像映射为一组结构化预测。",
        "每个预测通常包含边界框、类别和置信度。对于本课题的单类行人检测，类别固定为person，但模型仍需判断每个候选位置是否对应行人，并回归其边界框。该过程可写为：",
    )
    add_equation(doc, "eq_detection.png", 4.4)
    add_para(
        doc,
        "其中，I表示输入图像，fθ表示参数为θ的检测网络，预测集合中的b、c和s分别表示边界框、类别和置信度。训练阶段需要将预测与真实框匹配，并分别计算分类损失与定位损失；推理阶段还需要根据置信度和框之间的重叠关系去除低质量或重复预测。",
    )
    add_figure(doc, detection_fig, "图2-1 深度学习目标检测的一般处理流程", 6.7)

    add_heading(doc, "2.2 两阶段与单阶段目标检测", 2)
    add_heading(doc, "2.2.1 两阶段检测方法", 3)
    add_body(
        doc,
        "两阶段方法将候选区域生成与目标分类定位分开处理。",
        "R CNN首先从图像中提取候选区域并分别进行卷积特征计算；Fast R CNN共享整幅图像的卷积特征；Faster R CNN进一步引入区域建议网络，使候选框生成与检测网络共享特征并联合训练。[1–2]",
    )
    add_para(
        doc,
        "区域建议网络首先估计哪些位置可能包含目标，第二阶段再对候选区域进行更细致的分类和边界框修正。这种结构能够集中计算于有限候选区域，对目标与背景的区分较充分，但候选框处理和区域特征提取会增加计算路径。在实时监控或移动端场景中，推理延迟往往成为其应用约束。",
    )

    add_heading(doc, "2.2.2 单阶段检测方法", 3)
    add_body(
        doc,
        "单阶段方法直接在特征图的密集位置上预测类别与边界框。",
        "SSD在多个尺度的特征图上使用默认框进行预测，YOLO则从统一回归框架出发，通过一次前向传播同时完成位置和类别预测。[3–4] 相比两阶段方法，单阶段检测减少了显式候选区域处理过程，并能充分利用卷积计算的并行性。",
    )
    add_para(
        doc,
        "密集预测也带来正负样本不平衡和重复框问题。训练时，模型需要从大量背景位置中选择与真实目标匹配的正样本；推理时，同一目标可能在相邻位置产生多个候选框，需要使用非极大值抑制进行合并。对于小目标，能够承担预测的特征位置较少，标签分配和特征分辨率因此更加重要。",
    )
    add_caption(doc, "表2-1 两阶段与单阶段检测方法比较")
    add_table(
        doc,
        ["比较维度", "两阶段方法", "单阶段方法"],
        [
            ["典型方法", "Faster R CNN", "SSD与YOLO系列"],
            ["基本流程", "候选区域生成后再分类与回归", "在多尺度特征图上直接密集预测"],
            ["主要优势", "候选区域建模充分，定位与分类流程清晰", "计算路径短，推理速度和部署效率较高"],
            ["主要约束", "区域处理增加计算和延迟", "密集样本分配、类别不平衡和重复框更突出"],
            ["与本课题关系", "提供精度参照和区域建模思路", "YOLO11属于该路线，是本文的基础模型"],
        ],
        [1.25, 2.6, 2.6],
    )

    add_heading(doc, "2.3 多尺度特征与边界框预测", 2)
    add_heading(doc, "2.3.1 特征金字塔与尺度分工", 3)
    add_body(
        doc,
        "卷积网络在逐层下采样时获得更强语义，同时降低空间分辨率。",
        "浅层特征保留边缘和局部纹理，适合描述小目标的位置；深层特征具有更大的感受野和更强类别语义，但小目标可能只剩少量激活。FPN通过自顶向下路径和横向连接，把深层语义传递到高分辨率特征层；PANet进一步增加自底向上的信息路径，使不同尺度的定位信息与语义信息充分交换。[13–14]",
    )
    add_para(
        doc,
        "现代YOLO检测器通常在P3、P4和P5三个层级上输出预测，它们相对于输入图像的步长分别为8、16和32。若输入图像中的行人高度为36像素，则在stride 8的P3特征图上仅跨越约4.5个单元。边界、头肩和四肢信息经过下采样后容易混合，这解释了提高输入分辨率或引入更高分辨率检测层为何可能改善小目标检测。",
    )

    add_heading(doc, "2.3.2 Anchor based与Anchor free预测", 3)
    add_body(
        doc,
        "Anchor based方法预先为每个特征位置设置若干形状先验。",
        "模型预测相对于锚框的偏移和尺度变化。锚框能够编码数据中常见的宽高比，但需要聚类或人工设置，并会产生大量候选框。YOLOv2和YOLOv3均采用这一思路。[5–6]",
    )
    add_para(
        doc,
        "Anchor free方法直接以特征图位置为参考预测目标框，不再依赖预设宽高。YOLOv8和YOLO11采用Anchor free检测头，将类别预测与边界框回归分为独立分支。该设计简化了先验配置，但仍需要合理的标签分配策略，使一个真实目标与若干高质量特征位置建立对应。",
    )

    add_heading(doc, "2.3.3 边界框重叠与非极大值抑制", 3)
    add_body(
        doc,
        "交并比衡量预测框与真实框或两个预测框之间的重叠程度。",
        "设Bp为预测框，Bg为真实框，IoU定义为交集面积与并集面积之比：",
    )
    add_equation(doc, "eq_iou.png", 3.0)
    add_para(
        doc,
        "训练和评价可用IoU判断定位质量。推理时，NMS按照置信度排序候选框，保留高分框并删除与其高度重叠的低分框。该过程能够去除同一行人的重复检测，但在密集人群中也可能误删相邻行人的框。是否需要修改NMS，应依据真实漏检中被抑制目标的数量判断，而不能仅依据NMS删除候选框的总比例。",
    )

    add_heading(doc, "2.4 行人检测的主要困难", 2)
    add_heading(doc, "2.4.1 小目标与远距离行人", 3)
    add_body(
        doc,
        "小目标问题的核心是有效像素和特征单元数量不足。",
        "远距离行人的外观细节弱，缩放与压缩会进一步减少可辨识信息。当目标只覆盖少量特征位置时，中心位置偏移一个单元就可能造成明显的IoU变化，分类置信度和边界框定位都会受到影响。提高输入尺寸、多尺度训练和增加高分辨率检测层是常见方向，但会增加显存、计算量和误检风险。",
    )

    add_heading(doc, "2.4.2 遮挡与密集分布", 3)
    add_body(
        doc,
        "遮挡使可见区域与完整人体边界框之间出现差异。",
        "模型可能从头肩或局部躯干判断出有人，却难以推断被遮挡的完整人体范围。相邻行人的外观与框高度相似，还可能在标签匹配和NMS阶段发生竞争。因此，遮挡场景中的漏检既可能来自分类置信度不足，也可能来自IoU低于匹配阈值的定位误差。",
    )

    add_heading(doc, "2.4.3 域偏移与标注协议", 3)
    add_body(
        doc,
        "预训练数据与目标场景的差异会改变模型的置信度分布。",
        "COCO覆盖多种日常物体与拍摄条件，而城市行人数据在视角、目标尺度、遮挡比例和背景结构上具有更集中的分布。直接迁移时，模型可能在正确位置产生候选框，却给出偏低分数。标注规则也会影响训练和评价，例如CityPersons区分完整人体框、可见区域和ignore区域；若训练流程把ignore区域当成普通背景，模型可能受到错误负监督。",
    )

    add_heading(doc, "2.5 数据集与评价指标", 2)
    add_heading(doc, "2.5.1 Penn Fudan与CityPersons", 3)
    add_body(
        doc,
        "Penn Fudan和CityPersons提供了难度差异明显的行人场景。",
        "Penn Fudan Pedestrian主要包含校园和街景图像，行人通常占据较大图像区域，适合验证数据处理和微调流程。CityPersons在Cityscapes图像上增加行人标注，包含城市、季节和天气变化，并提供完整框、可见框及ignore区域。[17]",
    )
    add_para(
        doc,
        "CityPersons官方评价按照行人高度和可见比例定义Reasonable、Reasonable small、Reasonable occ heavy与All等子集。Reasonable关注高度不小于50像素且可见比例不低于0.65的行人；small进一步限定高度范围；occ heavy则用于评价明显遮挡的行人。分子集报告能够区分尺度和遮挡因素，避免总体指标掩盖困难样本。",
    )

    add_heading(doc, "2.5.2 Precision Recall AP与MR", 3)
    add_body(
        doc,
        "Precision与Recall分别描述预测的可靠性和目标覆盖程度。",
        "TP、FP和FN分别表示正确检测、误检与漏检，则有：",
    )
    add_equation(doc, "eq_pr.png", 4.3)
    add_para(
        doc,
        "AP由不同置信度阈值下的Precision Recall曲线计算。AP50采用IoU 0.5作为正确匹配阈值，适合观察是否检测到目标；COCO式AP50 95进一步平均多个IoU阈值，对定位精度要求更高。[18]",
    )
    add_para(
        doc,
        "行人检测还常使用FPPI与漏检率。FPPI表示每幅图像的平均误检数，漏检率等于一减去召回率。CityPersons采用9个对数均匀分布的FPPI参考点计算对数平均漏检率MR负二次方，数值越低表示性能越好：",
    )
    add_equation(doc, "eq_mr.png", 4.4)
    add_caption(doc, "表2-2 本课题使用的主要评价量")
    add_table(
        doc,
        ["评价量", "主要含义", "使用目的"],
        [
            ["Recall", "真实行人中被正确检出的比例", "直接衡量漏检程度"],
            ["Precision", "输出检测中正确检测的比例", "衡量降低阈值或增加候选带来的误检"],
            ["AP50", "IoU 0.5条件下PR曲线面积", "比较总体检测与排序能力"],
            ["FPPI", "每幅图像的平均误检数量", "对应监控场景的误报负担"],
            ["MR负二次方", "指定FPPI区间内的对数平均漏检率", "CityPersons主要指标，越低越好"],
            ["推理时间", "单幅图像预处理、前向和后处理耗时", "评价精度提升的计算代价"],
        ],
        [1.2, 2.75, 2.5],
    )

    add_heading(doc, "2.6 本章小结", 2)
    add_para(
        doc,
        "本章从结构化预测角度介绍了目标检测任务，并比较了两阶段与单阶段方法。多尺度特征融合用于协调空间细节与高层语义，Anchor free检测头减少先验框配置，NMS负责去除重复预测。对于行人检测，小目标主要限制可用特征分辨率，遮挡主要增加完整框定位的不确定性，域偏移则可能改变候选框的置信度。Penn Fudan与CityPersons的难度差异，以及AP、FPPI和MR等指标，为后续分析YOLO11的适用性和改进方向提供了依据。",
    )

    doc.add_page_break()
    add_heading(doc, "第三章 YOLO发展路线与YOLO11技术原理", 1)
    add_para(
        doc,
        "YOLO不是由单一团队连续维护的统一版本序列。YOLOv1至YOLOv3由Joseph Redmon及合作者提出，YOLOv4和YOLOv7来自后续研究团队，YOLOv5、YOLOv8和YOLO11则属于Ultralytics工程分支。本章按检测表示、特征提取、特征融合和训练推理方式梳理这些路线，并重点说明本文使用的YOLO11s。",
    )

    add_heading(doc, "3.1 YOLO技术路线的分析框架", 2)
    add_body(
        doc,
        "YOLO各版本的变化可以从四个相互关联的维度理解。",
        "第一是预测表示，即模型使用网格、锚框还是Anchor free位置表示目标；第二是骨干网络，即如何在计算量受限条件下提取稳定特征；第三是颈部结构，即如何融合不同分辨率的语义与定位信息；第四是训练和推理机制，包括标签分配、损失函数、数据增强与NMS。",
    )
    add_para(
        doc,
        "这四个维度不能简单等同于版本编号。例如，CSP结构解决梯度流和计算复用问题，FPN与PAN处理尺度融合，DFL描述边界框回归表示，NMS则属于推理后处理。同一检测器可以同时组合这些方法。按功能划分技术，有助于判断后续改进究竟作用于特征提取、尺度融合、监督方式还是后处理。",
    )
    add_figure(doc, timeline_fig, "图3-1 YOLO发展路线与主要技术变化", 6.65)
    doc.add_page_break()
    add_caption(doc, "表3-1 YOLO代表版本的技术位置")
    add_table(
        doc,
        ["版本", "主要结构或表示", "对后续路线的影响"],
        [
            ["YOLOv1", "统一单阶段回归与网格预测", "建立一次前向传播完成检测的基本形式"],
            ["YOLOv2", "锚框、多尺度训练和维度聚类", "提高召回率并扩展尺度适应"],
            ["YOLOv3", "Darknet 53与三尺度检测", "形成多尺度YOLO的经典结构"],
            ["YOLOv4", "CSPDarknet、SPP、PAN与训练技巧", "系统整合骨干、融合与训练策略"],
            ["YOLOv5", "C3、SPPF及成熟工程工具链", "推动训练、导出与部署的一体化"],
            ["YOLOv7", "E ELAN与可训练优化策略", "强调训练阶段增益与部署图效率"],
            ["YOLOv8", "C2f、Anchor free解耦头与DFL", "奠定Ultralytics后续模型的检测表示"],
            ["YOLO11", "C3k2、C2PSA与轻量分类分支", "在YOLOv8基础上调整特征提取和效率"],
        ],
        [1.0, 2.55, 2.9],
    )

    add_heading(doc, "3.2 从统一回归到多尺度锚框预测", 2)
    add_heading(doc, "3.2.1 YOLOv1的统一检测框架", 3)
    add_body(
        doc,
        "YOLOv1将整幅图像直接映射为边界框与类别概率。",
        "模型把输入划分为网格，由目标中心所在单元负责预测该目标，并在单次网络前向中联合完成分类和定位。[4] 这一设计避免了候选区域分类器的重复计算，使实时检测成为YOLO路线的核心目标。",
    )
    add_para(
        doc,
        "早期网格责任分配也限制了同一网格内多个目标的表达能力，对小目标和密集目标不利。定位损失直接回归坐标，类别和位置误差的权重需要人工平衡。这些限制推动后续版本改进目标表示与多尺度预测。",
    )

    add_heading(doc, "3.2.2 YOLOv2与YOLOv3的尺度扩展", 3)
    add_body(
        doc,
        "YOLOv2引入锚框并通过维度聚类获得适合数据分布的框形状。",
        "Batch Normalization、多尺度训练和高分辨率分类预训练进一步改善了泛化与尺度适应。[5] YOLOv3采用Darknet 53骨干，并在三个尺度上进行预测，使较高分辨率特征承担小目标检测，深层低分辨率特征承担大目标检测。[6]",
    )
    add_para(
        doc,
        "从YOLOv1到YOLOv3，核心变化是从单一网格回归发展为基于锚框的多尺度密集预测。检测速度仍由统一网络保证，而召回率和尺度覆盖得到加强。当前YOLO11虽然不再使用锚框，但P3、P4、P5多尺度输出延续了这一基本思想。",
    )

    add_heading(doc, "3.3 骨干网络与特征融合的工程化发展", 2)
    add_heading(doc, "3.3.1 YOLOv4的CSP SPP与PAN组合", 3)
    add_body(
        doc,
        "YOLOv4系统组合了适用于实时检测的骨干、特征融合和训练策略。",
        "其CSPDarknet骨干利用跨阶段部分连接改善梯度流和计算复用，SPP在不显著改变特征图尺寸的条件下扩大感受野，PAN结构加强自顶向下与自底向上的多尺度信息传递。[7] 这套组合对后续YOLO工程实现影响较大。",
    )
    add_para(
        doc,
        "YOLOv4还区分训练阶段使用而不增加推理成本的策略，以及会改变网络结构的模块。Mosaic、标签平滑和改进损失等方法体现出一个重要方向：实时检测性能不仅取决于网络层数，也取决于数据增强、监督方式和训练配置。",
    )

    add_heading(doc, "3.3.2 YOLOv5与YOLOv7的效率优化", 3)
    add_body(
        doc,
        "YOLOv5把CSP思想、PAN式融合、SPPF和完整训练部署工具链结合起来。",
        "其主要影响来自工程可用性，包括自动锚框、混合精度训练、模型导出和不同规模模型配置。[9] YOLOv7则通过E ELAN、模型缩放和训练阶段的辅助策略提高实时检测器的精度与效率。[8]",
    )
    add_para(
        doc,
        "这些版本并非简单的同一作者序列，而是不同研究与工程分支对实时检测问题的持续探索。它们共同强调两个目标：一是在部署图中控制参数量和计算量，二是在训练阶段通过更好的梯度路径、标签分配和增强策略提高特征质量。",
    )

    add_heading(doc, "3.4 从YOLOv8到YOLO11", 2)
    add_heading(doc, "3.4.1 YOLOv8的Anchor free检测头", 3)
    add_body(
        doc,
        "YOLOv8将Ultralytics检测模型转向Anchor free解耦头。",
        "骨干和颈部大量使用C2f模块，分类与边界框回归采用不同分支。回归分支不直接预测单个连续距离，而是预测边界到参考点四个方向的离散概率分布，并使用Distribution Focal Loss学习分布。[10,15]",
    )
    add_para(
        doc,
        "C2f通过分支和级联瓶颈复用中间特征，使融合卷积同时接收多级输出。Anchor free表示省去预设锚框宽高，标签分配则根据分类分数和定位质量选择正样本。YOLO11沿用这一检测头基础，因此理解YOLOv8的表示方式是分析YOLO11的前提。",
    )

    add_heading(doc, "3.4.2 YOLO11的结构调整", 3)
    add_body(
        doc,
        "Ultralytics官方名称为YOLO11，而不是统一论文序列中的YOLOv11。",
        "YOLO11于2024年发布，提供n、s、m、l和x等规模，并支持检测、分割、姿态估计、分类和旋转框等任务。[11] 本文采用其中的YOLO11s检测模型。",
    )
    add_para(
        doc,
        "与YOLOv8相比，YOLO11使用C3k2替换主要C2f模块，在骨干末端的SPPF之后加入C2PSA空间注意力，并在检测头分类分支中使用更轻量的深度可分离卷积设计。其检测配置仍从P3、P4和P5输出三个尺度，并继续使用Anchor free解耦头和DFL边界框表示。[11–12]",
    )

    add_heading(doc, "3.5 YOLO11的网络结构", 2)
    add_figure(doc, architecture_fig, "图3-2 YOLO11目标检测网络结构", 6.6)

    add_heading(doc, "3.5.1 C3k2骨干特征提取", 3)
    add_body(
        doc,
        "C3k2建立在C2f式跨阶段部分连接上，并允许替换内部重复单元。",
        "输入特征经过卷积后分为不同路径，一部分保留较短的信息路径，另一部分通过若干Bottleneck或C3k单元，随后把中间输出拼接并用卷积融合。该结构既保留跨阶段连接对梯度传播的帮助，也允许通过不同卷积核配置调整感受野与计算量。[12]",
    )
    add_para(
        doc,
        "YOLO11使用步长为2的卷积逐步降低特征图尺寸，并在不同阶段堆叠C3k2。浅层特征保留位置和纹理，深层特征聚合人体轮廓与场景上下文。对于行人检测，骨干网络是否能在下采样前保留头肩和细长人体结构，会直接影响小目标候选的质量。",
    )

    add_heading(doc, "3.5.2 SPPF与C2PSA", 3)
    add_body(
        doc,
        "SPPF通过连续最大池化以较低成本获得多个感受野。",
        "YOLO11在骨干末端先使用SPPF聚合局部与较大范围上下文，再使用C2PSA处理深层特征。C2PSA将通道划分为旁路与注意力路径，注意力路径由Position Sensitive Attention模块和前馈网络组成，最终与旁路特征融合。[11–12]",
    )
    add_para(
        doc,
        "深层注意力能够建模相距较远区域之间的关系。例如，在人体部分被车辆或其他行人遮挡时，可见的头肩与下肢特征可能位于不同位置，较大的上下文有助于形成整体判断。不过，C2PSA位于低分辨率深层，不能替代浅层高分辨率特征；极小行人在进入该层前已经损失的细节无法仅靠注意力恢复。",
    )

    add_heading(doc, "3.5.3 FPN与PAN式多尺度融合", 3)
    add_body(
        doc,
        "YOLO11颈部通过上采样、拼接、C3k2和下采样形成双向特征路径。",
        "自顶向下路径把深层语义传递到较高分辨率层，自底向上路径再把定位特征送回深层。最终的P3、P4和P5特征分别对应stride 8、16和32，在不同目标尺度上进行检测。",
    )
    add_para(
        doc,
        "多尺度融合缓解了单一特征层难以同时检测远处小行人与近处大行人的问题，但YOLO11默认最细检测层仍是P3。若行人在输入中高度很小，P3上的空间表示仍然有限。后续改进是否增加P2层或提高输入尺寸，应通过目标像素高度、召回率和计算成本共同判断。",
    )

    add_heading(doc, "3.5.4 Anchor free解耦检测头", 3)
    add_body(
        doc,
        "YOLO11在每个尺度上分别进行类别预测和边界框回归。",
        "分类分支判断参考位置对应行人的可能性，回归分支预测参考位置到边界框四条边的距离分布。解耦结构使两项任务使用相对独立的特征变换，减少分类所需语义与定位所需几何信息之间的直接冲突。",
    )
    add_para(
        doc,
        "回归分支使用DFL把连续距离表示为相邻离散区间上的概率分布。若pj表示第j个区间的概率，预测距离由分布期望得到：",
    )
    add_equation(doc, "eq_dfl.png", 2.7)
    add_para(
        doc,
        "分布表示能够描述边界位置的不确定性，并提供比单值回归更细的监督。训练时，YOLO11的检测损失同时包含分类损失、基于IoU的边界框损失和DFL；正样本选择综合分类得分与定位质量。推理时，各尺度预测被解码到输入图像坐标，经过置信度筛选和NMS得到最终结果。",
    )

    add_caption(doc, "表3-2 YOLO11关键模块及其作用")
    add_table(
        doc,
        ["模块", "所在位置", "主要作用", "与行人检测的关系"],
        [
            ["C3k2", "骨干与颈部", "跨阶段特征复用并调整内部卷积结构", "影响细长人体和局部轮廓的特征保留"],
            ["SPPF", "骨干末端", "以连续池化扩大感受野", "利用道路与人群上下文辅助判断"],
            ["C2PSA", "SPPF之后", "在深层特征中建模空间关系", "有助于遮挡条件下的整体语义，但不能恢复已丢失细节"],
            ["FPN PAN式颈部", "骨干与检测头之间", "双向融合不同尺度特征", "协调远处小行人与近处大行人"],
            ["Anchor free解耦头", "P3 P4 P5", "分别完成分类和分布式边界框回归", "减少锚框配置，定位仍依赖有效特征位置"],
            ["NMS", "推理后处理", "删除同一目标的重复预测", "密集场景可能误抑制相邻行人，需要用错误统计验证"],
        ],
        [1.05, 1.25, 2.05, 2.25],
    )

    add_heading(doc, "3.6 YOLO11用于行人检测的适用性与局限", 2)
    add_body(
        doc,
        "YOLO11适合建立兼顾精度、速度和可复现性的行人检测基线。",
        "其单阶段结构能够直接输出行人框，多尺度检测头覆盖不同目标大小，COCO预训练权重提供通用人体特征，Ultralytics工具链则支持训练、验证、推理和模型导出。YOLO11s的参数规模适中，便于比较输入尺寸、训练策略和网络改动。",
    )
    add_para(doc, "该模型在复杂行人场景中仍存在三类结构性限制：")
    add_bullets(
        doc,
        [
            "默认最细输出为stride 8的P3层，极小行人只对应少量特征位置，分类和定位容易同时退化。",
            "完整人体框在重遮挡条件下具有较强不确定性，通用检测损失没有显式利用可见框或人体部件监督。",
            "标准NMS依据矩形框重叠删除候选，无法直接表达密集行人之间的遮挡关系，但其实际影响必须通过NMS前后候选追踪确定。",
        ],
    )
    add_para(
        doc,
        "此外，COCO预训练的置信度不能直接视为CityPersons上的校准概率。阈值变化会同时改变召回率和FPPI，单独降低阈值只能移动工作点，不能替代数据集微调或特征改进。后续实验需要把固定阈值指标与完整PR曲线、MR FPPI曲线结合报告。",
    )

    add_heading(doc, "3.7 本课题的技术定位", 2)
    add_body(
        doc,
        "本课题把YOLO11s视为可分析和可改进的基础检测器。",
        "研究不以更换大型模型作为起点，而是先对候选框产生、定位、置信度筛选和NMS过程进行分型。完全未产生有效候选、候选框定位不足、正确框分数偏低、NMS误抑制以及密集匹配歧义分别对应不同原因，也需要不同改进。",
    )
    add_para(
        doc,
        "数据层面，Penn Fudan用于验证较大目标场景，CityPersons用于分析小目标和遮挡。模型层面，基础配置采用COCO预训练YOLO11s和P3至P5检测头。评价层面，同时使用Recall、Precision、AP50、FPPI和MR，并在Reasonable、small和heavy子集上分别统计。效率层面，记录输入尺寸、推理时间和内存消耗，避免只报告精度而忽略部署代价。",
    )
    add_para(
        doc,
        "这一定位使后续改进设计能够与错误证据对应：若小目标以完全漏检和定位误差为主，应优先改善输入或高分辨率特征；若正确候选主要因低置信度被过滤，应优先进行目标域微调、损失与阈值分析；若密集场景确有大量NMS抑制，再考虑Soft NMS或其他后处理。改进是否有效，将由对应错误类型是否下降以及FPPI与延迟是否可接受共同判断。",
    )

    add_heading(doc, "3.8 本章小结", 2)
    add_para(
        doc,
        "本章按照预测表示、骨干网络、特征融合和训练推理机制梳理了YOLO的发展。YOLOv1建立统一单阶段回归框架，YOLOv2和YOLOv3引入锚框与多尺度预测，YOLOv4至YOLOv7加强CSP结构、特征融合和训练策略，Ultralytics分支则由YOLOv5的工程化结构发展到YOLOv8的Anchor free检测头。YOLO11在这一基础上使用C3k2、SPPF和C2PSA，并通过FPN与PAN式颈部向P3、P4和P5检测头提供多尺度特征。其结构适合作为实时行人检测基线，但默认特征分辨率、完整框监督和后处理仍可能限制小目标与遮挡场景性能。下一章将基于这些机制提出改进设计。",
    )

    doc.add_page_break()
    add_heading(doc, "参考文献", 1)
    refs = [
        "[1] Girshick R, Donahue J, Darrell T, Malik J. Rich Feature Hierarchies for Accurate Object Detection and Semantic Segmentation. CVPR, 2014.",
        "[2] Ren S, He K, Girshick R, Sun J. Faster R CNN Towards Real Time Object Detection with Region Proposal Networks. NeurIPS, 2015.",
        "[3] Liu W, Anguelov D, Erhan D, et al. SSD Single Shot MultiBox Detector. ECCV, 2016.",
        "[4] Redmon J, Divvala S, Girshick R, Farhadi A. You Only Look Once Unified Real Time Object Detection. CVPR, 2016.",
        "[5] Redmon J, Farhadi A. YOLO9000 Better Faster Stronger. CVPR, 2017.",
        "[6] Redmon J, Farhadi A. YOLOv3 An Incremental Improvement. arXiv 1804.02767, 2018.",
        "[7] Bochkovskiy A, Wang C Y, Liao H Y M. YOLOv4 Optimal Speed and Accuracy of Object Detection. arXiv 2004.10934, 2020.",
        "[8] Wang C Y, Bochkovskiy A, Liao H Y M. YOLOv7 Trainable Bag of Freebies Sets New State of the Art for Real Time Object Detectors. CVPR, 2023.",
        "[9] Ultralytics. YOLOv5. https://github.com/ultralytics/yolov5.",
        "[10] Ultralytics. YOLOv8 Documentation. https://docs.ultralytics.com/models/yolov8/.",
        "[11] Ultralytics. YOLO11 Documentation. https://docs.ultralytics.com/models/yolo11/.",
        "[12] Ultralytics. YOLO11 Model Configuration. https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/11/yolo11.yaml.",
        "[13] Lin T Y, Dollar P, Girshick R, et al. Feature Pyramid Networks for Object Detection. CVPR, 2017.",
        "[14] Liu S, Qi L, Qin H, Shi J, Jia J. Path Aggregation Network for Instance Segmentation. CVPR, 2018.",
        "[15] Li X, Wang W, Wu L, et al. Generalized Focal Loss Learning Qualified and Distributed Bounding Boxes for Dense Object Detection. NeurIPS, 2020.",
        "[16] Feng C, Zhong Y, Gao Y, Scott M R, Huang W. TOOD Task Aligned One Stage Object Detection. ICCV, 2021.",
        "[17] Zhang S, Benenson R, Schiele B. CityPersons A Diverse Dataset for Pedestrian Detection. CVPR, 2017.",
        "[18] Lin T Y, Maire M, Belongie S, et al. Microsoft COCO Common Objects in Context. ECCV, 2014.",
        "[19] Dollar P, Wojek C, Schiele B, Perona P. Pedestrian Detection An Evaluation of the State of the Art. IEEE TPAMI, 2012.",
        "[20] Dalal N, Triggs B. Histograms of Oriented Gradients for Human Detection. CVPR, 2005.",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(0.74)
        p.paragraph_format.first_line_indent = Cm(-0.74)
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.space_after = Pt(4)
        add_run_text(p, ref, font_size=9.5)

    # Ensure widow and orphan control for all paragraphs.
    for p in doc.paragraphs:
        p_pr = p._p.get_or_add_pPr()
        if p_pr.find(qn("w:widowControl")) is None:
            widow = OxmlElement("w:widowControl")
            p_pr.append(widow)

    doc.core_properties.title = "基于YOLO11的复杂场景行人检测研究"
    doc.core_properties.subject = "深度学习进阶课程报告前置章节"
    doc.core_properties.keywords = "YOLO11, 行人检测, 小目标, CityPersons, 目标检测"
    doc.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    build_document()
