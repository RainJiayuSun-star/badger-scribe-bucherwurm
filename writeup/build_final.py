"""Build the final writeup's figures and an editable Word export."""

from __future__ import annotations

import argparse
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "WRITEUP.md"
FIGURES = ROOT / "writeup" / "figures"
IMAGE = re.compile(r"!\[([^]]+)\]\(([^)]+)\)")
INLINE = re.compile(r"(`[^`]+`|\[[^]]+\]\([^)]+\))")


def build_figures(font_dir: Path | None = None) -> None:
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    FIGURES.mkdir(exist_ok=True)
    if font_dir:
        font_manager.fontManager.addfont(font_dir / "Roboto-Regular.ttf")
    plt.rcParams.update({"font.family": "Roboto", "font.size": 9})
    dark, light, accent = "#22577A", "#9DB4C0", "#8B4A2B"
    fig, ax = plt.subplots(figsize=(7.0, 2.35), layout="constrained")
    scores = [0.143, 0.150, 0.138, 0.129, 0.126, 0.124, 0.124, 0.115, 0.143]
    ax.plot(range(1, 8), scores[:7], "o-", color=dark, label="208-page release")
    ax.plot(range(8, 10), scores[7:], "s-", color=accent, label="238-page release")
    ax.axvline(7.5, color="#999999", linestyle=":", linewidth=1)
    for i, value in enumerate(scores, 1):
        ax.annotate(f"{value:.3f}", (i, value), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8)
    ax.set_xticks(range(1, 10), [f"{i:02d}" for i in range(1, 10)])
    ax.set(xlabel="Submission", ylabel="Public macro CER", xlim=(0.6, 9.4), ylim=(0.109, 0.158))
    ax.legend(loc="lower left", frameon=False, fontsize=8, ncol=2)
    ax.grid(axis="y", color="#dddddd")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(FIGURES / "final_leaderboard_progression.png", dpi=240)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.0, 2.45), layout="constrained")
    labels = ["Kade\nChurro", "Kade\nKurrent Transcriber", "Survey 011\nChurro", "Dominy, original\nChurro"]
    for offset, values, color, label in [
        (-0.18, [0.2150, 0.0563, 0.2841, 0.4628], light, "Zero-shot"),
        (0.18, [0.0872, 0.0435, 0.1090, 0.3265], dark, "Fine-tuned"),
    ]:
        bars = ax.bar([i + offset for i in range(4)], values, 0.34, color=color, label=label)
        ax.bar_label(bars, labels=[f"{v:.4f}" for v in values], padding=3, fontsize=8)
    ax.set_xticks(range(4), labels)
    ax.set(ylabel="Held-out CER", ylim=(0, 0.55))
    ax.legend(loc="upper left", frameon=False, fontsize=8, ncol=2)
    ax.grid(axis="y", color="#dddddd")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(FIGURES / "final_category_cer.png", dpi=240)
    plt.close(fig)


def build_docx(out: Path, font_dir: Path | None = None) -> None:
    from docx import Document
    from docx.opc.constants import RELATIONSHIP_TYPE
    from docx.opc.packuri import PackURI
    from docx.opc.part import Part
    from docx.enum.style import WD_STYLE_TYPE
    from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt, RGBColor

    doc = Document()
    if font_dir:
        from uuid import UUID
        from lxml import etree

        font_table = doc.part.part_related_by(RELATIONSHIP_TYPE.FONT_TABLE)
        font_xml = etree.fromstring(font_table.blob)
        font = OxmlElement("w:font")
        font.set(qn("w:name"), "Roboto")
        font_xml.append(font)
        for weight, tag, key in [
            ("Regular", "embedRegular", UUID("55f1a955-79c8-48ef-af7d-6f029cbdd703")),
            ("Bold", "embedBold", UUID("c6833367-35e5-4830-8de2-8c918212ee10")),
        ]:
            data = (font_dir / f"Roboto-{weight}.ttf").read_bytes()
            # OOXML reverses the GUID bytes and XORs the first 32 font bytes.
            mask = key.bytes[::-1] * 2
            obfuscated = bytes(byte ^ mask[i] for i, byte in enumerate(data[:32])) + data[32:]
            part = Part(PackURI(f"/word/fonts/Roboto-{weight}.odttf"),
                        "application/vnd.openxmlformats-officedocument.obfuscatedFont",
                        obfuscated, font_table.package)
            node = OxmlElement(f"w:{tag}")
            node.set(qn("r:id"), font_table.relate_to(part, RELATIONSHIP_TYPE.FONT))
            node.set(qn("w:fontKey"), "{" + str(key).upper() + "}")
            font.append(node)
        font_table._blob = etree.tostring(font_xml)
    section = doc.sections[0]
    section.page_width, section.page_height = Inches(8.5), Inches(11)
    section.top_margin = section.bottom_margin = Inches(0.64)
    section.left_margin = section.right_margin = Inches(0.85)
    styles = doc.styles
    for name, size, after, before in [
        ("Normal", 11, 3, 0), ("Title", 16, 5, 0), ("Heading 1", 12, 3, 7),
        ("Heading 2", 11, 3, 6), ("List Bullet", 11, 3, 0),
        ("Figure Caption", 9, 5, 2), ("Submission Card", 9, 1, 0),
        ("Result Cell", 9.2, 1.8, 1.8),
    ]:
        style = styles[name] if name in styles else styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        style.font.name = "Roboto"
        fonts = style._element.find(f"{qn('w:rPr')}/{qn('w:rFonts')}")
        for attr in tuple(fonts.attrib):
            if attr.lower().endswith("theme"):
                del fonts.attrib[attr]
        for face in ("ascii", "hAnsi", "eastAsia", "cs"):
            fonts.set(qn(f"w:{face}"), "Roboto")
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.font.bold = name.startswith("Heading") or name == "Title"
        style.paragraph_format.line_spacing = 1.0
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.space_before = Pt(before)
    styles["Normal"].paragraph_format.first_line_indent = Inches(0.35)
    for name in ("Title", "Heading 1", "Heading 2", "Figure Caption", "Submission Card", "Result Cell"):
        styles[name].paragraph_format.first_line_indent = Inches(0)
    title_props = styles["Title"]._element.get_or_add_pPr()
    for border in title_props.findall(qn("w:pBdr")):
        title_props.remove(border)
    styles["List Bullet"].paragraph_format.first_line_indent = Inches(-0.16)
    styles["List Bullet"].paragraph_format.left_indent = Inches(0.28)

    def inline(paragraph, value: str) -> None:
        for part in INLINE.split(value):
            if part.startswith("`") and part.endswith("`"):
                paragraph.add_run(part[1:-1]).font.name = "Roboto"
            elif part.startswith("[") and "](" in part:
                label, url = part[1:-1].split("](", 1)
                rel = paragraph.part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink", is_external=True)
                link = OxmlElement("w:hyperlink")
                link.set(qn("r:id"), rel)
                run = OxmlElement("w:r")
                props = OxmlElement("w:rPr")
                color = OxmlElement("w:color")
                color.set(qn("w:val"), "22577A")
                props.append(color)
                run.append(props)
                node = OxmlElement("w:t")
                node.text = label
                run.append(node)
                link.append(run)
                paragraph._p.append(link)
            elif part:
                paragraph.add_run(part)

    def table(rows: list[list[str]]) -> None:
        widths = (2.18, 1.22, 0.62, 0.62, 2.16) if len(rows[0]) == 5 else (1.26, 1.70, 1.38, 2.46)
        grid = doc.add_table(rows=0, cols=len(widths))
        grid.alignment = WD_TABLE_ALIGNMENT.CENTER
        grid.autofit = False
        for col, width in zip(grid.columns, widths):
            col.width = Inches(width)
        borders = OxmlElement("w:tblBorders")
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
            border = OxmlElement(f"w:{edge}")
            for key, val in [("val", "single"), ("sz", "6"), ("color", "D9D9D9")]:
                border.set(qn(f"w:{key}"), val)
            borders.append(border)
        grid._tbl.tblPr.append(borders)
        for index, row in enumerate(rows):
            cells = grid.add_row().cells
            row_props = grid.rows[-1]._tr.get_or_add_trPr()
            row_props.append(OxmlElement("w:cantSplit"))
            if index == 0:
                row_props.append(OxmlElement("w:tblHeader"))
            for col, (cell, value, width) in enumerate(zip(cells, row, widths)):
                cell.width = Inches(width)
                cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                paragraph = cell.paragraphs[0]
                paragraph.style = "Result Cell"
                paragraph.paragraph_format.keep_with_next = index == 0 or (len(widths) == 5 and index < len(rows) - 1)
                inline(paragraph, value)
                if len(widths) == 5 and col in (2, 3):
                    paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                shade = OxmlElement("w:shd")
                shade.set(qn("w:fill"), "22577A" if index == 0 else "FFFFFF" if index % 2 else "EAF3F9")
                cell._tc.get_or_add_tcPr().append(shade)
                if index == 0:
                    for run in paragraph.runs:
                        run.bold = True
                        run.font.color.rgb = RGBColor(255, 255, 255)

    lines = iter(SOURCE.read_text(encoding="utf-8").splitlines())
    after_table = False
    for line in lines:
        if not line:
            continue
        if line.startswith("```"):
            is_command = line == "```bash"
            for item in lines:
                if item.startswith("```"):
                    break
                paragraph = doc.add_paragraph(style="Submission Card")
                if item.startswith("code_url: "):
                    url = item.removeprefix("code_url: ")
                    inline(paragraph, f"code_url: [Recorded pipeline commit {url.rsplit('/', 1)[-1][:7]}]({url})")
                else:
                    inline(paragraph, item)
                    if is_command:
                        for run in paragraph.runs:
                            run.font.name = "Roboto"
                            run.font.size = Pt(8.2)
                paragraph.paragraph_format.keep_with_next = True
            paragraph.paragraph_format.keep_with_next = False
        elif match := IMAGE.fullmatch(line):
            paragraph = doc.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.first_line_indent = Inches(0)
            paragraph.paragraph_format.keep_with_next = True
            width = 5.8 if match.group(1).startswith("Figure 2.") else 6.5
            paragraph.add_run().add_picture(str(ROOT / match.group(2)), width=Inches(width))
            doc.add_paragraph(match.group(1), style="Figure Caption")
        elif line.startswith("Table "):
            paragraph = doc.add_paragraph(line, style="Figure Caption")
            paragraph.paragraph_format.keep_with_next = True
        elif line.startswith("| "):
            rows = [[cell.strip() for cell in line.strip("|").split("|")]]
            for item in lines:
                if not item.startswith("| "):
                    break
                if not item.startswith("| ---"):
                    rows.append([cell.strip() for cell in item.strip("|").split("|")])
            table(rows)
            after_table = True
        elif line.startswith(("### ", "## ", "# ")):
            marker, heading = line.split(" ", 1)
            style = {"#": "Title", "##": "Heading 1", "###": "Heading 2"}[marker]
            paragraph = doc.add_paragraph(heading, style=style)
            if marker == "#":
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif line.startswith("- "):
            inline(doc.add_paragraph(style="List Bullet"), line[2:])
        else:
            paragraph = doc.add_paragraph()
            if after_table:
                paragraph.paragraph_format.space_before = Pt(5)
                after_table = False
            inline(paragraph, line)
            if line.startswith(("Ian Gloege,", "Repository:")):
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                paragraph.paragraph_format.first_line_indent = Inches(0)
    doc.core_properties.title = "Bücherwurm Research Writeup"
    doc.core_properties.author = "Team Bücherwurm"
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", action="store_true")
    parser.add_argument("--docx", type=Path)
    parser.add_argument("--font-dir", type=Path, help="Directory containing the Roboto Regular and Bold TTFs")
    args = parser.parse_args()
    if args.figures:
        build_figures(args.font_dir)
    if args.docx:
        build_docx(args.docx, args.font_dir)
