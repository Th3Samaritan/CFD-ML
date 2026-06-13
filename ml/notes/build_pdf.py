"""Convert the CFD-ML study note markdown into a formatted PDF (reportlab)."""
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (HRFlowable, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

MD = Path(__file__).with_name("cfd-ml-benchmarks-and-evaluation-note.md")
OUT = Path(__file__).with_name("cfd-ml-benchmarks-and-evaluation-note.pdf")

styles = getSampleStyleSheet()
S = {
    "h1": ParagraphStyle("h1", parent=styles["Title"], fontSize=18, spaceBefore=18, spaceAfter=10, textColor=colors.HexColor("#1a365d"), alignment=0),
    "h2": ParagraphStyle("h2", parent=styles["Heading1"], fontSize=14, spaceBefore=14, spaceAfter=6, textColor=colors.HexColor("#1a365d")),
    "h3": ParagraphStyle("h3", parent=styles["Heading2"], fontSize=12, spaceBefore=10, spaceAfter=4, textColor=colors.HexColor("#2c5282")),
    "body": ParagraphStyle("body", parent=styles["Normal"], fontSize=10, leading=14, spaceAfter=5),
    "bullet": ParagraphStyle("bullet", parent=styles["Normal"], fontSize=10, leading=14, leftIndent=18, bulletIndent=6, spaceAfter=3),
    "bullet2": ParagraphStyle("bullet2", parent=styles["Normal"], fontSize=10, leading=14, leftIndent=34, bulletIndent=22, spaceAfter=3),
    "cell": ParagraphStyle("cell", parent=styles["Normal"], fontSize=8.5, leading=11),
    "cellh": ParagraphStyle("cellh", parent=styles["Normal"], fontSize=8.5, leading=11, fontName="Helvetica-Bold"),
}


def inline(text):
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<link href="\2" color="blue"><u>\1</u></link>', text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<i>\1</i>", text)
    text = re.sub(r"`([^`]+)`", r'<font face="Courier" size="9">\1</font>', text)
    return text


def make_table(rows):
    data = []
    for i, row in enumerate(rows):
        cells = [c.strip() for c in row.strip().strip("|").split("|")]
        style = S["cellh"] if i == 0 else S["cell"]
        data.append([Paragraph(inline(c), style) for c in cells])
    ncols = len(data[0])
    width = 6.7 * inch
    if ncols == 2:
        widths = [width * 0.5, width * 0.5]
    elif ncols == 3:
        widths = [width * 0.34, width * 0.4, width * 0.26]
    else:
        widths = [width / ncols] * ncols
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c5282")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef2f7")]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#a0aec0")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return t


def header_style(line):
    for prefix, key in (("# ", "h1"), ("## ", "h2"), ("### ", "h3"), ("#### ", "h3")):
        if line.startswith(prefix):
            return key, line[len(prefix):]
    return None, line


story = []
lines = MD.read_text(encoding="utf-8").splitlines()
i = 0
while i < len(lines):
    line = lines[i]
    stripped = line.strip()
    if not stripped:
        i += 1
        continue
    if stripped == "---":
        story.append(Spacer(1, 6))
        story.append(HRFlowable(width="100%", thickness=0.7, color=colors.HexColor("#a0aec0")))
        story.append(Spacer(1, 6))
        i += 1
        continue
    key, text = header_style(stripped)
    if key:
        story.append(Paragraph(inline(text), S[key]))
        i += 1
        continue
    if stripped.startswith("|"):
        rows = []
        while i < len(lines) and lines[i].strip().startswith("|"):
            if not re.match(r"^\|[\s:\-|]+\|$", lines[i].strip()):
                rows.append(lines[i])
            i += 1
        story.append(Spacer(1, 3))
        story.append(make_table(rows))
        story.append(Spacer(1, 6))
        continue
    m = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)$", line)
    if m:
        indent, marker, text = m.groups()
        # absorb continuation lines indented under the bullet
        j = i + 1
        while j < len(lines) and lines[j].strip() and not re.match(r"^(\s*)([-*]|\d+\.)\s+", lines[j]) \
                and not lines[j].lstrip().startswith(("|", "#")) and lines[j].startswith("  "):
            text += " " + lines[j].strip()
            j += 1
        style = S["bullet2"] if len(indent) >= 2 else S["bullet"]
        bullet = marker if marker[0].isdigit() else ("–" if len(indent) >= 2 else "•")
        story.append(Paragraph(f"{bullet} {inline(text)}", style))
        i = j
        continue
    if stripped.startswith(">"):
        story.append(Paragraph(inline(stripped.lstrip("> ")), S["body"]))
        i += 1
        continue
    # plain paragraph: absorb following plain lines
    para = [stripped]
    j = i + 1
    while j < len(lines) and lines[j].strip() and not lines[j].lstrip().startswith(("#", "|", "-", "*", ">")) \
            and not re.match(r"^\s*\d+\.\s", lines[j]) and lines[j].strip() != "---":
        para.append(lines[j].strip())
        j += 1
    story.append(Paragraph(inline(" ".join(para)), S["body"]))
    i = j

doc = SimpleDocTemplate(str(OUT), pagesize=letter,
                        leftMargin=0.9 * inch, rightMargin=0.9 * inch,
                        topMargin=0.8 * inch, bottomMargin=0.8 * inch,
                        title="CFD + ML Study Notes", author="Compiled with Claude Code")
doc.build(story)
print(f"Wrote {OUT}")
