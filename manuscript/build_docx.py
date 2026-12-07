"""Bài 9 (Biomedical Engineering Letters). Build out/Manuscript.docx from manuscript_filled.md (run fill_values.py first):
title page, structured abstract, keywords, main text, References, Statements and Declarations, tables, figure captions
with figures. Times New Roman 11 pt, single (1.15) spacing, line numbers, page numbers. Figures also copied as
out/Fig1.tif ... (600 dpi) and Fig1.eps. out/ is git-ignored."""
import os, re, shutil, sys
sys.path.insert(0, os.path.expanduser("~/paper8/manuscript"))
import build_docx as B  # reuse runs/para/table/blocks helpers from bài 8
from docx import Document
from docx.shared import Pt, Cm
from docx.oxml.ns import qn
import subprocess, zipfile
from docx.oxml import parse_xml
from docx.enum.text import WD_TAB_ALIGNMENT
H = os.path.dirname(os.path.abspath(__file__)); OUT = f"{H}/out"; os.makedirs(OUT, exist_ok=True)
EQ = f"{H}/eq_tmp"; os.makedirs(EQ, exist_ok=True)  # git-ignored scratch for LaTeX -> OMML via pandoc
MNS = 'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math" xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
def omml(latex):
    open(f"{EQ}/e.md", "w").write(f"$${latex}$$\n"); subprocess.run(["pandoc", f"{EQ}/e.md", "-o", f"{EQ}/e.docx"], check=True)
    x = zipfile.ZipFile(f"{EQ}/e.docx").read("word/document.xml").decode()
    m = re.search(r"<m:oMath>.*</m:oMath>", x, re.S); assert m, latex
    return m.group(0).replace("<m:oMath>", f"<m:oMath {MNS}>", 1)
def equation(d, line):
    m = re.match(r"\$\$(.+)\$\$\s*\((\d+)\)\s*$", line); latex, num = m.group(1), m.group(2)
    p = d.add_paragraph(); pf = p.paragraph_format
    pf.tab_stops.add_tab_stop(Cm(8.25), WD_TAB_ALIGNMENT.CENTER); pf.tab_stops.add_tab_stop(Cm(16.5), WD_TAB_ALIGNMENT.RIGHT)
    pf.space_before = Pt(3); pf.space_after = Pt(3)
    p.add_run("\t"); p._p.append(parse_xml(omml(latex))); p.add_run(f"\t({num})")
def heading(d, text, level):
    p = d.add_paragraph(); r = p.add_run(text); r.bold = level < 3; r.italic = level == 3; r.font.size = Pt(13 if level == 1 else 11)
    p.paragraph_format.space_before = Pt(8 if level == 1 else 6); p.paragraph_format.space_after = Pt(2); p.paragraph_format.keep_with_next = True
def main():
    md = open(f"{H}/manuscript_filled.md").read()
    body, _, rest = md.partition("<!--REFERENCES-->"); refs, _, rest = rest.partition("<!--ENDREFS-->")
    decl, _, rest = rest.partition("<!--TABLES-->"); tables, _, legends = rest.partition("<!--FIGURES-->")
    d = Document(); B.base(d, spacing=1.15)
    st = d.styles["Normal"]; st.font.size = Pt(11); st.paragraph_format.space_after = Pt(4)
    first = True
    for kind, x in B.blocks(body.split("\n")):
        if kind == "table": B.table(d, *x); continue
        if x.startswith("# "):
            p = B.para(d, x[2:], bold=True, size=14); first = False; continue
        if x.startswith("## "): heading(d, x[3:], 1); continue
        if x.startswith("### "): heading(d, x[4:], 2); continue
        if x.startswith("$$"): equation(d, x); continue
        if x.startswith("- "):
            p = B.para(d, x[2:]); p.style = d.styles["List Bullet"]; continue
        B.para(d, x)
    heading(d, "References", 1)
    for r in [x for x in refs.strip().split("\n") if x.strip()]:
        p = d.add_paragraph(); p.paragraph_format.left_indent = Cm(0.75); p.paragraph_format.first_line_indent = Cm(-0.75); B.runs(p, r, 10)
    for kind, x in B.blocks(decl.split("\n")):
        if x.startswith("## "): heading(d, x[3:], 1); continue
        B.para(d, x)
    tab = {}; cur = None
    for kind, x in B.blocks(tables.split("\n")):
        if kind == "line" and x.startswith("**Table"): cur = re.match(r"\*\*Table (\d+)", x).group(1); tab[cur] = [x, None]
        elif kind == "table": tab[cur][1] = x
    for t in sorted(tab, key=int):
        B.page_break(d); cap, (rows, notes) = tab[t]; B.para(d, cap, keep=True); B.table(d, rows, notes, size=9)
    figs = [x for k, x in B.blocks(legends.split("\n")) if k == "line" and x.startswith("**Fig")]
    B.page_break(d); heading(d, "Figure captions", 1)
    for x in figs: B.para(d, x)
    for x in figs:
        n = re.match(r"\*\*Fig\. (\d+)", x).group(1); B.page_break(d)
        d.add_picture(f"{H}/figs/Fig{n}.png", width=Cm(16.5)); B.para(d, f"**Fig. {n}**")
    d.save(f"{OUT}/Manuscript.docx")
    for n in range(1, 4):
        for e in ("tif", "eps"): shutil.copy(f"{H}/figs/Fig{n}.{e}", f"{OUT}/Fig{n}.{e}")
    print("built", sorted(os.listdir(OUT)))
if __name__ == "__main__": main()
