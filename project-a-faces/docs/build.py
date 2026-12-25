"""Build the Word and PDF documents from the Markdown sources.

Numbers are never typed by hand: {{file:path.to.value|format}} is read from results/*.json when a
document is built. `|pct` prints 0.553 as 55.3%, `|pp` prints a difference in percentage points.
Figures and tables are numbered in the order of their captions: write `Figure @fig-roc` and `Table @tab-models`.
References are numbered in the order in which a document cites them; the ones it does not cite are left out.
Needs: pypandoc_binary, python-docx, and LibreOffice for the PDF files.
"""
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pypandoc
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from docx.text.paragraph import Paragraph

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
INK, SHADE = RGBColor(0x1F, 0x2A, 0x37), "E8EDF2"


def value(match):
    source, _, form = match.group(1).partition("|")
    file, _, path = source.partition(":")
    x = json.loads((ROOT / "results" / f"{file}.json").read_text())
    keys = path.split(".")
    while keys:  # a key may itself contain dots, for example tune_lr_0.0001
        n = next((n for n in range(len(keys), 0, -1) if isinstance(x, dict) and ".".join(keys[:n]) in x), 1)
        key, keys = ".".join(keys[:n]), keys[n:]
        x = x[int(key)] if isinstance(x, list) else x[key]
    if form == "pct":
        return f"{100 * x:.1f}%"
    if form == "pp":
        return f"{100 * x:+.1f}".replace("-", "\u2212")
    if form == "p":
        return "< 0.001" if x < 0.001 else f"= {x:.3f}"
    return format(x, form) if form else str(x)


def number(text, name):
    """Replace @fig-... and @tab-... by running numbers, in the order of the captions."""
    for kind, caption in (("fig", r"^!\[Figure @(fig-[\w-]+)"), ("tab", r"^: Table @(tab-[\w-]+)")):
        labels = re.findall(caption, text, flags=re.M)
        if len(labels) != len(set(labels)):
            sys.exit(f"{name}: a {kind} caption occurs twice")
        for label in re.findall(rf"@({kind}-[\w-]+)", text):
            if label not in labels:
                sys.exit(f"{name}: @{label} has no caption")
        text = re.sub(rf"@({kind}-[\w-]+)", lambda m: str(labels.index(m.group(1)) + 1), text)
    return text


def cite(text, name):
    """Number the references by first use and drop the ones that are not cited."""
    if "\n# References" not in text:
        return text
    before, after = text.split("\n# References", 1)
    entries = {int(n): e for n, e in re.findall(r"^(\d+)\. (.+)$", after, flags=re.M)}
    rest = after[after.index("\n# "):] if "\n# " in after else ""
    order, group = {}, r"\[(\d+(?:(?:, |\u2013)\d+)*)\](?!\()"

    def renumber(m):
        numbers = []
        for part in m.group(1).split(", "):
            a, _, b = part.partition("\u2013")
            numbers += range(int(a), int(b or a) + 1)
        for n in numbers:
            if n not in entries:
                sys.exit(f"{name}: reference {n} does not exist")
            order.setdefault(n, len(order) + 1)
        numbers, runs = sorted(order[n] for n in numbers), []
        for n in numbers:
            if runs and n == runs[-1][1] + 1:
                runs[-1][1] = n
            else:
                runs.append([n, n])
        return "[" + ", ".join(str(a) if a == b else f"{a}{', ' if b == a + 1 else chr(0x2013)}{b}" for a, b in runs) + "]"
    before, rest = re.sub(group, renumber, before), re.sub(group, renumber, rest)
    return before + "\n# References {-}\n\n" + "\n".join(f"{i}. {entries[n]}" for n, i in order.items()) + "\n" + rest


def reference(path):
    """Styles that pandoc copies into every document."""
    subprocess.run([pypandoc.get_pandoc_path(), "-o", str(path), "--print-default-data-file", "reference.docx"], check=True)
    d = Document(path)
    s = d.sections[0]
    s.page_width, s.page_height = Cm(21), Cm(29.7)
    s.left_margin = s.right_margin = Cm(2.4)
    s.top_margin = s.bottom_margin = Cm(2.3)

    def style(name, size, bold=None, before=0, after=6, colour=INK, italic=None, keep=False, align=None):
        st = d.styles[name]
        st.font.name, st.font.size, st.font.bold, st.font.italic = "Calibri", Pt(size), bold, italic
        st.font.color.rgb = colour
        rpr = st.element.get_or_add_rPr()
        for spacing in rpr.findall(qn("w:spacing")):
            rpr.remove(spacing)
        fonts = rpr.get_or_add_rFonts()
        for a in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
            fonts.attrib.pop(qn(a), None)
        for a in ("w:ascii", "w:hAnsi", "w:cs"):
            fonts.set(qn(a), "Calibri")
        st.paragraph_format.space_before, st.paragraph_format.space_after = Pt(before), Pt(after)
        st.paragraph_format.keep_with_next = keep
        if align is not None:
            st.paragraph_format.alignment = align
    black = RGBColor(0x22, 0x22, 0x22)
    for n in ("Normal", "Body Text", "First Paragraph"):
        style(n, 11, colour=black)
        d.styles[n].paragraph_format.line_spacing = 1.12
    style("Compact", 11, colour=black, after=2)
    style("Title", 24, True, 0, 6, align=WD_ALIGN_PARAGRAPH.LEFT)
    style("Subtitle", 13, False, 0, 14, RGBColor(0x55, 0x60, 0x6B), align=WD_ALIGN_PARAGRAPH.LEFT)
    style("Heading 1", 17, True, 20, 6, keep=True)
    style("Heading 2", 13.5, True, 14, 4, keep=True)
    style("Heading 3", 11.5, True, 10, 3, keep=True)
    style("Image Caption", 9.5, False, 2, 12, RGBColor(0x44, 0x4F, 0x5A))
    style("Table Caption", 9.5, False, 10, 4, RGBColor(0x44, 0x4F, 0x5A), keep=True)
    style("Block Text", 11, False, 4, 8, black)
    d.save(path)


def element(tag, **attributes):
    e = OxmlElement(tag)
    for k, v in attributes.items():
        e.set(qn("w:" + k), str(v))
    return e


def contents(d, pages):
    """Replace the line @@TOC@@ by a table of contents that Word can update."""
    mark = next((p for p in d.paragraphs if p.text == "@@TOC@@"), None)
    if mark is None:
        return
    heads = [p for p in d.paragraphs if p.style.name in ("Heading 1", "Heading 2") and p.text.strip()]
    right = d.sections[0].page_width - d.sections[0].left_margin - d.sections[0].right_margin

    def code(p, kind, text=None):
        r = element("w:r")
        r.append(element("w:fldChar", fldCharType=kind))
        p.append(r)
        if text:
            r = element("w:r")
            t = element("w:instrText")
            t.text = text
            r.append(t)
            p.append(r)
    for i, h in enumerate(heads):
        line = mark.insert_paragraph_before(style="Compact")
        line.paragraph_format.left_indent = Cm(0.7 * (h.style.name == "Heading 2"))
        line.paragraph_format.space_after = Pt(1)
        line.paragraph_format.space_before = Pt(4 if h.style.name == "Heading 1" else 0)
        line.paragraph_format.tab_stops.add_tab_stop(right, WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        if i == 0:
            code(line._p, "begin", ' TOC \\o "1-2" \\h \\z \\u ')
            code(line._p, "separate")
        run = line.add_run(f"{h.text.replace(chr(9), '  ')}\t{pages.get(i, '')}")
        run.font.size, run.font.bold = Pt(10.5), h.style.name == "Heading 1"
        if i == len(heads) - 1:
            code(line._p, "end")
    mark._p.getparent().remove(mark._p)
    return heads


def find_pages(pdf, titles):
    """The page on which each heading stands, read from the finished PDF."""
    text = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], check=True, capture_output=True, text=True).stdout
    squeezed = [["".join(line.split()) for line in page.splitlines()] for page in text.split("\f")]
    pages, start = {}, 0
    for i, title in enumerate(titles):
        want = "".join(title.split())
        for n in range(start, len(squeezed)):
            if any(line == want or (len(line) > 25 and want.startswith(line)) for line in squeezed[n]):
                pages[i], start = n + 1, n
                break
    return pages


def finish(path, pages=None):
    """Table rules, header shading, repeated header rows, contents and page numbers."""
    d = Document(path)
    contents(d, pages or {})
    width = d.sections[0].page_width - d.sections[0].left_margin - d.sections[0].right_margin
    for t in d.tables:
        t.alignment, t.autofit = WD_TABLE_ALIGNMENT.LEFT, False
        n = len(t.columns)
        longest = [max(min(max(len(p.text) for p in r.cells[c].paragraphs), 46) for r in t.rows) for c in range(n)]
        word = [max(len(w) for r in t.rows for w in (r.cells[c].text.split() or [""])) for c in range(n)]
        least = [(w + 4) / 92 for w in word]  # about 92 characters fit on one line of a full-width table
        free = max(1 - sum(least), 0)
        extra = [max(x / 92 - m, 0) for x, m in zip(longest, least)]
        parts = [m + free * e / max(sum(extra), 1e-9) for m, e in zip(least, extra)]
        share = [int(width * x / sum(parts)) for x in parts]
        pr = t._tbl.tblPr
        for old in pr.findall(qn("w:tblW")) + pr.findall(qn("w:tblBorders")) + pr.findall(qn("w:tblLayout")):
            pr.remove(old)
        borders = element("w:tblBorders")
        for side in ("top", "bottom", "insideH"):
            borders.append(element(f"w:{side}", val="single", sz=6 if side != "insideH" else 4, space=0, color="AEB8C2"))
        pr.append(element("w:tblW", w=int(sum(share) / 635), type="dxa"))
        pr.append(borders)
        pr.append(element("w:tblLayout", type="fixed"))
        for g, w in zip(t._tbl.tblGrid.findall(qn("w:gridCol")), share):
            g.set(qn("w:w"), str(int(w / 635)))
        for i, row in enumerate(t.rows):
            rp = row._tr.get_or_add_trPr()
            rp.append(element("w:cantSplit"))
            if i == 0 and not rp.findall(qn("w:tblHeader")):
                rp.append(element("w:tblHeader"))
            for c, cell in enumerate(row.cells):
                cell.width = share[c]
                if i == 0:
                    cell._tc.get_or_add_tcPr().append(element("w:shd", val="clear", color="auto", fill=SHADE))
                for p in cell.paragraphs:
                    p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(2.5)
                    p.paragraph_format.line_spacing = 1.0
                    p.paragraph_format.keep_with_next = i < len(t.rows) - 1 and len(t.rows) < 12
                    for r in p.runs:
                        r.font.size = Pt(9.5)
                        if i == 0:
                            r.font.bold = True
        after = t._tbl.getnext()  # a little air below every table
        if after is not None and after.tag == qn("w:p"):
            Paragraph(after, t._parent).paragraph_format.space_before = Pt(10)
    for p in d.paragraphs:  # keep a figure on the page of its caption
        if p._p.findall(".//" + qn("w:drawing")):
            p.paragraph_format.keep_with_next = True
    foot = d.sections[0].footer.paragraphs[0] if d.sections[0].footer.paragraphs else d.sections[0].footer.add_paragraph()
    foot.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
        r = foot.add_run()
        r.font.size, r.font.name = Pt(9), "Calibri"
        if kind:
            r._r.append(element("w:fldChar", fldCharType=kind))
        else:
            i = element("w:instrText")
            i.text = text
            r._r.append(i)
    d.save(path)


def to_pdf(docx, tmp):
    subprocess.run(["soffice", f"-env:UserInstallation=file://{tmp}/office", "--headless", "--convert-to", "pdf",
                    "--outdir", str(HERE), str(docx)], check=True, capture_output=True, timeout=240)


def source(name):
    """The Markdown text of a document with every include, number and reference filled in."""
    text = (HERE / "source" / f"{name}.md").read_text()
    while "{{include " in text:
        text = re.sub(r"\{\{include (.+?)\}\}", lambda m: (HERE / "source" / m.group(1)).read_text().strip(), text)
    text = text.replace("{{toc}}", "@@TOC@@").replace("{{page}}", '```{=openxml}\n<w:p><w:r><w:br w:type="page"/></w:r></w:p>\n```')
    text = re.sub(r"\{\{(.+?)\}\}", value, text)
    return cite(number(text, name), name)


def build(name, pdf=True):
    text = source(name)
    with tempfile.TemporaryDirectory() as tmp:
        ref = Path(tmp) / "reference.docx"
        reference(ref)
        out = HERE / f"{name}.docx"
        extra = [f"--reference-doc={ref}", f"--resource-path={ROOT}"] + (["--number-sections"] if "@@TOC@@" in text else [])
        raw = Path(tmp) / "raw.docx"
        pypandoc.convert_text(text, "docx", format="markdown+tex_math_dollars+pipe_tables+smart", outputfile=str(raw), extra_args=extra)
        shutil.copy(raw, out)
        finish(out)
        if pdf and shutil.which("soffice"):
            to_pdf(out, tmp)
            if "@@TOC@@" in text:  # the second round puts the page numbers into the contents
                titles = [p.text for p in Document(raw).paragraphs if p.style.name in ("Heading 1", "Heading 2") and p.text.strip()]
                shutil.copy(raw, out)
                finish(out, find_pages(out.with_suffix(".pdf"), titles))
                to_pdf(out, tmp)
    print("built", out.name)


if __name__ == "__main__":
    for n in sys.argv[1:] or sorted(f.stem for f in (HERE / "source").glob("[0-9]*.md")):
        build(n)
