# -*- coding: utf-8 -*-
"""Build 作业计划书.docx from 作业计划书.md (same styling conventions as build_docx.py)."""
import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

BODY_CN = "宋体"
HEAD_CN = "黑体"
LATIN = "Times New Roman"
MONO = "Consolas"
ACCENT = RGBColor(0x1F, 0x3B, 0x63)
GREY = RGBColor(0x60, 0x60, 0x60)

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "作业计划书.md"
OUTPUT = HERE.parent / "作业计划书.docx"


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
    text = text.replace("`", "")
    for i, seg in enumerate(re.split(r"\*\*(.+?)\*\*", text)):
        if not seg:
            continue
        run = par.add_run(seg)
        set_run_font(run, cn=cn, size=size, bold=(base_bold or i % 2 == 1), color=color)


def shade(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hexcolor)
    tcPr.append(shd)


def head_row(table):
    for cell in table.rows[0].cells:
        shade(cell, "1F3B63")
        for p in cell.paragraphs:
            for r in p.runs:
                r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
                r.font.bold = True


def zebra(table):
    for i, row in enumerate(table.rows[1:], start=1):
        if i % 2 == 1:
            for cell in row.cells:
                shade(cell, "EEF2F8")


def render_table(doc, rows):
    header = [c.strip() for c in rows[0].strip().strip("|").split("|")]
    body = []
    for line in rows[2:]:
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        while len(cells) < len(header):
            cells.append("")
        body.append(cells[: len(header)])
    t = doc.add_table(rows=1 + len(body), cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, text in enumerate(header):
        p = t.rows[0].cells[j].paragraphs[0]
        add_rich(p, text, size=9, base_bold=True)
    for i, cells in enumerate(body, start=1):
        for j, text in enumerate(cells):
            p = t.rows[i].cells[j].paragraphs[0]
            add_rich(p, text, size=9)
    head_row(t)
    zebra(t)
    for row in t.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.space_before = Pt(1)
                p.paragraph_format.space_after = Pt(1)


def render_code(doc, lines):
    for ln in lines:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.left_indent = Cm(0.6)
        run = p.add_run(ln if ln else " ")
        set_run_font(run, cn=BODY_CN, latin=MONO, size=8.5)
        run.font.color.rgb = RGBColor(0x33, 0x33, 0x33)


def add_heading(doc, text, level):
    p = doc.add_paragraph()
    sizes = {0: 16, 1: 13.5, 2: 12}
    p.paragraph_format.space_before = Pt(14 if level else 0)
    p.paragraph_format.space_after = Pt(6)
    if level == 0:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(14)
    add_rich(p, text, size=sizes.get(level, 11), cn=HEAD_CN, base_bold=True,
             color=ACCENT if level < 2 else None)
    return p


def main():
    md = SRC.read_text(encoding="utf-8")
    lines = md.splitlines()
    doc = Document()
    for section in doc.sections:
        section.top_margin = Cm(2.2)
        section.bottom_margin = Cm(2.2)
        section.left_margin = Cm(2.4)
        section.right_margin = Cm(2.4)

    i, first_h1 = 0, True
    while i < len(lines):
        ln = lines[i]

        # fenced code block
        if ln.strip().startswith("```"):
            block = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                block.append(lines[i])
                i += 1
            i += 1
            render_code(doc, block)
            continue

        # table
        if ln.strip().startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(lines[i])
                i += 1
            if len(rows) >= 2:
                render_table(doc, rows)
                doc.add_paragraph().paragraph_format.space_after = Pt(2)
            continue

        s = ln.strip()
        if not s or s == "---":
            i += 1
            continue

        m = re.match(r"^(#{1,3})\s+(.*)", s)
        if m:
            level = len(m.group(1)) - 1  # ## -> 1
            text = m.group(2).strip()
            if level == 0:
                add_heading(doc, text, 0)
            elif level == 1 and first_h1 and text.startswith("基于 YOLO"):
                # subtitle right under the title
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_after = Pt(16)
                add_rich(p, text, size=12, cn=HEAD_CN, base_bold=True, color=GREY)
                first_h1 = False
            else:
                add_heading(doc, text, min(level, 2))
            i += 1
            continue

        if s.startswith(">"):
            buf = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                buf.append(lines[i].strip().lstrip(">").strip())
                i += 1
            for j, b in enumerate(buf):
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Cm(0.55)
                p.paragraph_format.space_before = Pt(0 if j else 4)
                p.paragraph_format.space_after = Pt(4)
                add_rich(p, b, size=9.5, color=GREY)
            continue

        m = re.match(r"^[-*]\s+(.*)", s)
        if m:
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.space_after = Pt(2)
            add_rich(p, m.group(1), size=10.5)
            i += 1
            continue

        m = re.match(r"^(\d+)\.\s+(.*)", s)
        if m:
            p = doc.add_paragraph(style="List Number")
            p.paragraph_format.space_after = Pt(2)
            add_rich(p, m.group(2), size=10.5)
            i += 1
            continue

        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.35
        add_rich(p, s, size=10.5)
        i += 1

    doc.save(OUTPUT)
    print("saved:", OUTPUT.name)


if __name__ == "__main__":
    main()
