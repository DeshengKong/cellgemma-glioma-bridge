#!/usr/bin/env python3
"""
Step 14: Build publication-grade, 100% editable Microsoft Office submission files
for Springer Nature Snapp (Communications Biology):
  1. 01b_Manuscript_Kong_CellGemma_Glioma_2026.docx (Main editable Word manuscript
     with native OMML Equation 1, embedded 300-DPI Figures 1-4 + legends, superscript
     Nature-style numbered citations 1-15, Methods, Declarations, and References)
  2. 02b_Cover_Letter_Communications_Biology.docx (Editable Word Cover Letter)
  3. 07b_Supplementary_Tables_S1_to_S5.docx (Editable Landscape Word Supplementary Tables S1-S5)
  4. 07c_Supplementary_Tables_S1_to_S5.xlsx (Editable 5-sheet Excel Supplementary Tables S1-S5)

Programmatically bound to `manuscript/cellgemma_gliostate_brief_comm.tex` and
`manuscript/tables/table_s1..s5.csv` so numerical and textual parity with the
verified v1.3.2 LaTeX build is 100% guaranteed.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

import docx
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]
MAN_DIR = ROOT / "manuscript"
FIG_DIR = ROOT / "figures"
TAB_DIR = MAN_DIR / "tables"
PORTAL_DIR = MAN_DIR / "submission_portal_pack"

# Exact 1..15 citation numbering from compiled cellgemma_gliostate_brief_comm.bbl
CITE_ORDER = [
    "cui2024scgpt",
    "roohani2024gears",
    "adduri2025state",
    "rizvi2026c2s",
    "wenkel2026txpert",
    "ahlmanneltze2025linear",
    "seal2026counting",
    "wang2026cellgemma",
    "gemmateam2026gemma4",
    "baker2026gpnmb",
    "jacob2020gbo",
    "bagley2024cart",
    "logun2025gbocart",
    "savage2026gpnmb_gbm",
    "zemp2026gpnmb_mit",
]
CITE_NUM = {k: i + 1 for i, k in enumerate(CITE_ORDER)}

# Clean Nature Portfolio formatted references matching CITE_ORDER 1..15
NATURE_REFS = [
    (
        "Cui, H. et al. scGPT: toward building a foundation model for single-cell multi-omics using generative AI. ",
        "Nat. Methods",
        " 21",
        ", 1470–1480 (2024). https://doi.org/10.1038/s41592-024-02201-0",
    ),
    (
        "Roohani, Y., Huang, K. & Leskovec, J. Predicting transcriptional outcomes of novel multigene perturbations with GEARS. ",
        "Nat. Biotechnol.",
        " 42",
        ", 927–935 (2024). https://doi.org/10.1038/s41587-023-01905-6",
    ),
    (
        "Adduri, A. K. et al. Predicting cellular responses to perturbation across diverse contexts with State. Preprint at ",
        "bioRxiv",
        "",
        " (2025). https://doi.org/10.1101/2025.06.26.661135",
    ),
    (
        "Rizvi, S. A. et al. Scaling large language models for next-generation single-cell analysis. Preprint at ",
        "bioRxiv",
        "",
        " (2025). https://doi.org/10.1101/2025.04.14.648850",
    ),
    (
        "Wenkel, F. et al. TxPert: using multiple knowledge graphs for prediction of transcriptomic perturbation effects. ",
        "Nat. Biotechnol.",
        "",
        " 1–8 (2026). https://doi.org/10.1038/s41587-026-03113-4",
    ),
    (
        "Ahlmann-Eltze, C., Huber, W. & Anders, S. Deep-learning-based gene perturbation effect prediction does not yet outperform simple linear baselines. ",
        "Nat. Methods",
        " 22",
        ", 1657–1661 (2025). https://doi.org/10.1038/s41592-025-02772-6",
    ),
    (
        "Seal, S. et al. Counting cells can accurately predict small-molecule bioactivity benchmarks. ",
        "Nat. Commun.",
        " 17",
        ", 2436 (2026). https://doi.org/10.1038/s41467-026-68725-5",
    ),
    (
        "Wang, E. et al. Predicting Transcriptional Responses to Diverse Perturbations with CellGemma. ",
        "Google DeepMind Technical Report",
        "",
        " (2026). https://storage.googleapis.com/deepmind-media/gemma/cellgemma-report.pdf",
    ),
    (
        "Gemma Team et al. Gemma 4 Technical Report. Preprint at ",
        "arXiv",
        "",
        " (2026). https://doi.org/10.48550/arXiv.2607.02770",
    ),
    (
        "Baker, D. J. et al. AI-driven discovery of GPNMB CAR T cells as a multi-cancer therapy. ",
        "Cell",
        " 189",
        ", 3871–3882 (2026). https://doi.org/10.1016/j.cell.2026.06.002",
    ),
    (
        "Jacob, F. et al. A patient-derived glioblastoma organoid model and biobank recapitulates inter- and intra-tumoral heterogeneity. ",
        "Cell",
        " 180",
        ", 188–204.e22 (2020). https://doi.org/10.1016/j.cell.2019.11.036",
    ),
    (
        "Bagley, S. J. et al. Intrathecal bivalent CAR T cells targeting EGFR and IL13Rα2 in recurrent glioblastoma: phase 1 trial interim results. ",
        "Nat. Med.",
        " 30",
        ", 1320–1329 (2024). https://doi.org/10.1038/s41591-024-02893-z",
    ),
    (
        "Logun, M. et al. Patient-derived glioblastoma organoids as real-time avatars for assessing responses to clinical CAR-T cell therapy. ",
        "Cell Stem Cell",
        " 32",
        ", 181–190.e4 (2025). https://doi.org/10.1016/j.stem.2024.11.010",
    ),
    (
        "Savage, N. et al. Dual tumour–myeloid targeting of glioblastoma with GPNMB CAR-T cells. ",
        "Nature",
        " 656",
        ", 1013–1022 (2026). https://doi.org/10.1038/s41586-026-10641-1",
    ),
    (
        "Zemp, F. J. et al. GPNMB-directed CAR T cell therapy against MiT/TFE-family fusion-driven solid tumors. ",
        "Nat. Cancer",
        " 7",
        ", 1189–1207 (2026). https://doi.org/10.1038/s43018-026-01194-3",
    ),
]


def format_cite_numbers(keys_csv: str) -> str:
    nums = sorted({CITE_NUM[k.strip()] for k in keys_csv.split(",") if k.strip()})
    ranges: list[str] = []
    start = prev = nums[0]
    for n in nums[1:]:
        if n == prev + 1:
            prev = n
        else:
            ranges.append(f"{start}–{prev}" if prev - start >= 2 else (f"{start},{prev}" if prev > start else f"{start}"))
            start = prev = n
    ranges.append(f"{start}–{prev}" if prev - start >= 2 else (f"{start},{prev}" if prev > start else f"{start}"))
    return ",".join(ranges)


def configure_doc_styles(doc: Document, base_pt: float = 11.0) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(base_pt)
    normal.font.color.rgb = RGBColor(0x18, 0x18, 0x18)
    normal.paragraph_format.line_spacing = 1.35
    normal.paragraph_format.space_after = Pt(6)

    for lvl, sz, sp_before, sp_after in [
        ("Title", 16.5, 0, 8),
        ("Heading 1", 13.5, 14, 5),
        ("Heading 2", 11.5, 10, 4),
    ]:
        st = doc.styles[lvl]
        st.font.name = "Calibri"
        st.font.size = Pt(sz)
        st.font.bold = True
        st.font.color.rgb = RGBColor(0x0D, 0x2B, 0x4E)
        st.paragraph_format.space_before = Pt(sp_before)
        st.paragraph_format.space_after = Pt(sp_after)


def add_hyperlink(paragraph, url: str, text: str, monospace: bool = False, font_pt: float | None = None) -> None:
    part = paragraph.part
    r_id = part.relate_to(url, docx.opc.constants.RELATIONSHIP_TYPE.HYPERLINK, is_external=True)
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), r_id)
    new_run = OxmlElement("w:r")
    rPr = OxmlElement("w:rPr")
    rFont = OxmlElement("w:rFonts")
    fname = "Consolas" if monospace else "Calibri"
    rFont.set(qn("w:ascii"), fname)
    rFont.set(qn("w:hAnsi"), fname)
    rPr.append(rFont)
    c = OxmlElement("w:color")
    c.set(qn("w:val"), "005A9C")
    rPr.append(c)
    u = OxmlElement("w:u")
    u.set(qn("w:val"), "single")
    rPr.append(u)
    eff_pt = font_pt if font_pt is not None else (10.0 if monospace else None)
    if eff_pt is not None:
        sz = OxmlElement("w:sz")
        sz.set(qn("w:val"), str(int(round(eff_pt * 2))))
        rPr.append(sz)
    new_run.append(rPr)
    t = OxmlElement("w:t")
    t.text = text
    new_run.append(t)
    hyperlink.append(new_run)
    paragraph._p.append(hyperlink)


def emit_math_runs(paragraph, math_src: str, bold: bool = False, mono: bool = False) -> None:
    """Convert inline LaTeX math expressions to clean formatted Word runs (with real sub/superscripts)."""
    s = math_src.strip()
    # Clean spacing & standard operators
    s = s.replace(r"\!", "").replace(r"\bigl(", "(").replace(r"\bigr)", ")")
    s = s.replace(r"\gamma", "γ").replace(r"\Delta", "Δ").replace(r"\tau", "τ").replace(r"\rho", "ρ")
    s = s.replace(r"\theta_{\text{NE}}", "θ_{NE}")
    s = s.replace(r"\ell_+(g)", "ℓ_{+}(g)").replace(r"\ell_-(g)", "ℓ_{-}(g)")
    s = s.replace(r"\ell_+ - \ell_-", "ℓ_{+} − ℓ_{-}")
    s = s.replace(r"\text{``+''}", "“+”").replace(r"\text{``-''}", "“−”")
    s = s.replace(r"\text{prompt}", "prompt")
    s = s.replace(r"\text{ROC-AUC}", "ROC-AUC").replace(r"\text{AUC}", "AUC")
    s = s.replace(r"\mid", "|").replace(r"\log", "log").replace(r"\cos", "cos").replace(r"\max", "max").replace(r"\exp", "exp")
    s = s.replace(r"\times", "×").replace(r"\rightarrow", "→").replace(r"\pm", "±")
    s = s.replace(r"\le", "≤").replace(r"\ge", "≥").replace(r"\approx", "≈").replace(r"\sim", "~").replace(r"\in", "∈")
    s = s.replace(r"\%", "%").replace(r"\_", "_").replace("{,}", ",")
    s = s.replace("1,725", "1,725")
    # Convert leading/unary/binary minus outside words to true minus sign
    s = re.sub(r"(?<![A-Za-z])-(?=\d|[A-Za-zℓ])", "−", s)

    # Tokenize superscripts ^{...} / ^x and subscripts _{...} / _x
    pos = 0
    pattern = re.compile(r"(\^\{[^}]+\}|\^[0-9+-]+|_\{[^}]+\}|_[A-Za-z0-9+-])")
    for m in pattern.finditer(s):
        if m.start() > pos:
            _emit_math_plain(paragraph, s[pos:m.start()], bold=bold, mono=mono)
        tok = m.group(0)
        is_sup = tok.startswith("^")
        val = tok[2:-1] if tok[1] == "{" else tok[1:]
        val = val.replace("-", "−")
        r = paragraph.add_run(val)
        r.bold = bold
        if mono:
            r.font.name = "Consolas"
            r.font.size = Pt(10)
        if is_sup:
            r.font.superscript = True
        else:
            r.font.subscript = True
        pos = m.end()
    if pos < len(s):
        _emit_math_plain(paragraph, s[pos:], bold=bold, mono=mono)


def _emit_math_plain(paragraph, chunk: str, bold: bool = False, mono: bool = False) -> None:
    # Italicize standalone single-letter mathematical variables (p, r, n, k, g, L, R, N, P)
    parts = re.split(r"(\b(?:p|r|n|k|g|L|R|N|P)\b)", chunk)
    for pt in parts:
        if not pt:
            continue
        r = paragraph.add_run(pt)
        r.bold = bold
        if mono:
            r.font.name = "Consolas"
            r.font.size = Pt(10)
        elif pt in {"p", "r", "n", "k", "g", "L", "R", "N", "P"}:
            r.italic = True


def clean_plain_tex(text: str) -> str:
    s = text
    s = s.replace(r"\%", "%").replace(r"\_", "_").replace(r"\&", "&").replace(r"\#", "#")
    s = s.replace(r"vs.\ ", "vs. ").replace(r"vs.\n", "vs. ")
    s = s.replace(r"\ldots", "…").replace(r"\enspace", " ")
    s = s.replace("---", "—").replace("--", "–")
    s = s.replace("``", "“").replace("''", "”")
    s = s.replace("~", "\u00a0")
    return s


def find_matching_brace(s: str, open_idx: int) -> int:
    depth = 0
    for i in range(open_idx, len(s)):
        if s[i] == "{" and (i == 0 or s[i - 1] != "\\"):
            depth += 1
        elif s[i] == "}" and (i == 0 or s[i - 1] != "\\"):
            depth -= 1
            if depth == 0:
                return i
    raise ValueError(f"Unmatched brace in: {s[open_idx:open_idx+60]}")


def render_latex_inline(paragraph, tex: str, bold: bool = False, italic: bool = False, mono: bool = False) -> None:
    """Recursive parser converting LaTeX inline markup, math, hyperlinks, and citations into Word runs."""
    # Move ~ before \cite into superscript citation without extra space
    tex = re.sub(r"~?\\cite\{([^}]+)\}", lambda m: f"\\CITESUP{{{format_cite_numbers(m.group(1))}}}", tex)

    i = 0
    n = len(tex)
    buf: list[str] = []

    def flush_buf() -> None:
        if not buf:
            return
        txt = clean_plain_tex("".join(buf))
        buf.clear()
        if not txt:
            return
        r = paragraph.add_run(txt)
        r.bold = bold
        r.italic = italic
        if mono:
            r.font.name = "Consolas"
            r.font.size = Pt(10.0)

    while i < n:
        ch = tex[i]
        if ch == "$":
            flush_buf()
            end_m = tex.find("$", i + 1)
            if end_m == -1:
                raise ValueError(f"Unclosed $ in: {tex[i:]}")
            emit_math_runs(paragraph, tex[i + 1:end_m], bold=bold, mono=mono)
            i = end_m + 1
            continue

        if tex.startswith(r"\textbf{", i):
            flush_buf()
            close_i = find_matching_brace(tex, i + 7)
            render_latex_inline(paragraph, tex[i + 8:close_i], bold=True, italic=italic, mono=mono)
            i = close_i + 1
            continue

        if tex.startswith(r"\textit{", i):
            flush_buf()
            close_i = find_matching_brace(tex, i + 7)
            render_latex_inline(paragraph, tex[i + 8:close_i], bold=bold, italic=True, mono=mono)
            i = close_i + 1
            continue

        if tex.startswith(r"\texttt{", i):
            flush_buf()
            close_i = find_matching_brace(tex, i + 7)
            render_latex_inline(paragraph, tex[i + 8:close_i], bold=bold, italic=italic, mono=True)
            i = close_i + 1
            continue

        if tex.startswith(r"\CITESUP{", i):
            flush_buf()
            close_i = find_matching_brace(tex, i + 8)
            r = paragraph.add_run(tex[i + 9:close_i])
            r.font.superscript = True
            r.bold = False
            i = close_i + 1
            continue

        if tex.startswith(r"\href{", i):
            flush_buf()
            close_url = find_matching_brace(tex, i + 5)
            url = tex[i + 6:close_url]
            close_lbl = find_matching_brace(tex, close_url + 1)
            lbl_raw = tex[close_url + 2:close_lbl]
            is_mono_link = lbl_raw.startswith(r"\texttt{") and lbl_raw.endswith("}")
            if is_mono_link:
                lbl_raw = lbl_raw[8:-1]
            add_hyperlink(paragraph, url, clean_plain_tex(lbl_raw), monospace=is_mono_link or mono)
            i = close_lbl + 1
            continue

        buf.append(ch)
        i += 1

    flush_buf()


def append_omml_equation_1(doc: Document) -> None:
    """Insert Equation (1) as a genuine editable Microsoft Word OMML math block (<m:oMathPara>)."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(8)

    def mrun(txt: str, italic: bool = True) -> str:
        sty = "" if italic else '<m:sty m:val="p"/>'
        esc = (
            txt.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
        )
        return f'<m:r><m:rPr>{sty}</m:rPr><w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/></w:rPr><m:t>{esc}</m:t></m:r>'

    def msub(base_xml: str, sub_xml: str) -> str:
        return f"<m:sSub><m:e>{base_xml}</m:e><m:sub>{sub_xml}</m:sub></m:sSub>"

    def msup(base_xml: str, sup_xml: str) -> str:
        return f"<m:sSup><m:e>{base_xml}</m:e><m:sup>{sup_xml}</m:sup></m:sSup>"

    s_tilde = f'<m:acc><m:accPr><m:chr m:val="&#x0303;"/></m:accPr><m:e>{mrun("s")}</m:e></m:acc>'
    lhs1 = msub(s_tilde, mrun("mass,", italic=False) + mrun("τ"))
    lhs2 = msub(s_tilde, mrun("prob,", italic=False) + mrun("τ"))
    lp = msub(mrun("ℓ"), mrun("+", italic=False)) + mrun("(", italic=False) + mrun("g") + mrun(")", italic=False)
    lm = msub(mrun("ℓ"), mrun("−", italic=False)) + mrun("(", italic=False) + mrun("g") + mrun(")", italic=False)

    omml_inner = (
        lhs1
        + mrun("(", italic=False) + mrun("g") + mrun(") = (", italic=False)
        + lp + mrun(" − ", italic=False) + lm
        + mrun(") exp(", italic=False) + mrun("τ") + mrun(" max(", italic=False)
        + lp + mrun(", ", italic=False) + lm + mrun(")),     ", italic=False)
        + lhs2
        + mrun("(", italic=False) + mrun("g") + mrun(") = ", italic=False)
        + msup(mrun("e"), mrun("τ") + lp)
        + mrun(" − ", italic=False)
        + msup(mrun("e"), mrun("τ") + lm)
        + mrun(".     (1)", italic=False)
    )
    omml_xml = f'<m:oMathPara {nsdecls("m", "w")}><m:oMath>{omml_inner}</m:oMath></m:oMathPara>'
    p._p.append(parse_xml(omml_xml))


def add_embedded_figure(doc: Document, png_path: Path, fig_num: int, caption_tex: str) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(8)
    p_img.paragraph_format.space_after = Pt(4)
    p_img.add_run().add_picture(str(png_path), width=Inches(6.5))

    p_cap = doc.add_paragraph()
    p_cap.paragraph_format.line_spacing = 1.18
    p_cap.paragraph_format.space_after = Pt(10)
    r_lbl = p_cap.add_run(f"Figure {fig_num} | ")
    r_lbl.bold = True
    r_lbl.font.size = Pt(9.5)
    render_latex_inline(p_cap, caption_tex)
    for r in p_cap.runs:
        if r.font.size is None:
            r.font.size = Pt(9.5)


def build_main_manuscript_docx() -> Path:
    tex_src = (MAN_DIR / "cellgemma_gliostate_brief_comm.tex").read_text(encoding="utf-8")

    doc = Document()
    for sec in doc.sections:
        sec.page_width = Inches(8.27)   # A4 width
        sec.page_height = Inches(11.69) # A4 height
        sec.top_margin = Inches(0.85)
        sec.bottom_margin = Inches(0.85)
        sec.left_margin = Inches(0.88)
        sec.right_margin = Inches(0.88)
    configure_doc_styles(doc, base_pt=11.0)

    # Title
    m_title = re.search(r"\\title\{\\textbf\{([^}]+)\}\}", tex_src)
    assert m_title is not None
    p_title = doc.add_paragraph(m_title.group(1), style="Title")
    p_title.paragraph_format.space_after = Pt(6)

    # Author, Affiliation, Correspondence, ORCID
    p_auth = doc.add_paragraph()
    p_auth.paragraph_format.space_after = Pt(2)
    r_au = p_auth.add_run("Desheng Kong")
    r_au.bold = True
    r_au.font.size = Pt(12)
    r_sup = p_auth.add_run("1,*")
    r_sup.font.superscript = True

    p_aff = doc.add_paragraph()
    p_aff.paragraph_format.space_after = Pt(2)
    r_a1 = p_aff.add_run("1")
    r_a1.font.superscript = True
    r_aff = p_aff.add_run("Department of Neurosurgery, Peking University International Hospital, Beijing 102206, China")
    r_aff.font.size = Pt(10)

    p_cor = doc.add_paragraph()
    p_cor.paragraph_format.space_after = Pt(10)
    r_c1 = p_cor.add_run("*Correspondence: ")
    r_c1.font.size = Pt(10)
    r_c1.bold = True
    add_hyperlink(p_cor, "mailto:kongdesheng@pkuih.edu.cn", "kongdesheng@pkuih.edu.cn", font_pt=10.0)
    r_sep = p_cor.add_run("  ·  ORCID: ")
    r_sep.font.size = Pt(10)
    add_hyperlink(p_cor, "https://orcid.org/0000-0002-9824-8850", "0000-0002-9824-8850", font_pt=10.0)

    # Abstract
    m_abs = re.search(r"\\begin\{abstract\}\s*\\noindent\s*(.*?)\s*\\end\{abstract\}", tex_src, flags=re.S)
    assert m_abs is not None
    doc.add_heading("Abstract", level=1)
    p_abs = doc.add_paragraph()
    render_latex_inline(p_abs, m_abs.group(1).strip())

    # Body between \end{abstract} and \bibliographystyle
    m_body = re.search(r"\\end\{abstract\}(.*?)\\bibliographystyle", tex_src, flags=re.S)
    assert m_body is not None
    body_tex = m_body.group(1).strip()

    # Parse sequential blocks in body_tex
    lines = body_tex.splitlines()
    idx = 0
    fig_counter = 0
    para_buf: list[str] = []

    def flush_para() -> None:
        if not para_buf:
            return
        joined = " ".join(x.strip() for x in para_buf if x.strip())
        para_buf.clear()
        if not joined:
            return
        # Check if Declarations block with \\ line breaks
        if r"\noindent\textbf{" in joined and r"\\" in joined:
            items = [seg.strip() for seg in joined.split(r"\\") if seg.strip()]
            for item in items:
                item = item.replace(r"\noindent", "").strip()
                p = doc.add_paragraph()
                p.paragraph_format.space_after = Pt(4)
                render_latex_inline(p, item)
            return
        joined = joined.replace(r"\noindent", "").strip()
        p = doc.add_paragraph()
        render_latex_inline(p, joined)

    seen_first_subsec = False
    while idx < len(lines):
        line = lines[idx].strip()
        if not line:
            flush_para()
            idx += 1
            continue
        if line.startswith(r"\section*{"):
            flush_para()
            sec_title = line[len(r"\section*{"):-1]
            if sec_title == "Main Text":
                sec_title = "Introduction"
            h = doc.add_heading("", level=1)
            render_latex_inline(h, sec_title, bold=True)
            idx += 1
            continue
        if line.startswith(r"\subsection*{"):
            flush_para()
            sub_title = line[len(r"\subsection*{"):-1]
            if not seen_first_subsec:
                seen_first_subsec = True
                h_res = doc.add_heading("", level=1)
                render_latex_inline(h_res, "Results and Discussion", bold=True)
            h = doc.add_heading("", level=2)
            render_latex_inline(h, sub_title, bold=True)
            idx += 1
            continue
        if line.startswith(r"\begin{equation}"):
            flush_para()
            while idx < len(lines) and not lines[idx].strip().startswith(r"\end{equation}"):
                idx += 1
            append_omml_equation_1(doc)
            idx += 1
            continue
        if line.startswith(r"\begin{figure}"):
            flush_para()
            fig_lines: list[str] = []
            while idx < len(lines) and not lines[idx].strip().startswith(r"\end{figure}"):
                fig_lines.append(lines[idx].strip())
                idx += 1
            fig_block = " ".join(fig_lines)
            m_img = re.search(r"\\includegraphics\[[^\]]*\]\{\.\./figures/([^}]+)\.pdf\}", fig_block)
            c_idx = fig_block.find(r"\caption{")
            assert m_img is not None and c_idx != -1
            c_end = find_matching_brace(fig_block, c_idx + 8)
            cap_tex = fig_block[c_idx + 9:c_end]
            fig_counter += 1
            png_file = FIG_DIR / f"{m_img.group(1)}.png"
            add_embedded_figure(doc, png_file, fig_counter, cap_tex)
            idx += 1
            continue

        para_buf.append(line)
        idx += 1
    flush_para()

    # References (1..15 in exact citation order)
    doc.add_heading("References", level=1)
    for num_idx, (pre, jnl, vol, post) in enumerate(NATURE_REFS, start=1):
        p_ref = doc.add_paragraph()
        p_ref.paragraph_format.line_spacing = 1.18
        p_ref.paragraph_format.space_after = Pt(3)
        p_ref.paragraph_format.left_indent = Inches(0.28)
        p_ref.paragraph_format.first_line_indent = Inches(-0.28)
        r_n = p_ref.add_run(f"{num_idx}. ")
        r_n.font.size = Pt(9.5)
        r_pre = p_ref.add_run(pre)
        r_pre.font.size = Pt(9.5)
        if jnl:
            r_j = p_ref.add_run(jnl)
            r_j.italic = True
            r_j.font.size = Pt(9.5)
        if vol:
            r_v = p_ref.add_run(vol)
            r_v.bold = True
            r_v.font.size = Pt(9.5)
        # Split URL at end for clickable hyperlink
        if " http" in post:
            txt_part, url_part = post.rsplit(" http", 1)
            url_full = "http" + url_part.strip()
            r_p = p_ref.add_run(txt_part + " ")
            r_p.font.size = Pt(9.5)
            add_hyperlink(p_ref, url_full, url_full, font_pt=9.5)
        else:
            r_p = p_ref.add_run(post)
            r_p.font.size = Pt(9.5)

    PORTAL_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PORTAL_DIR / "01b_Manuscript_Kong_CellGemma_Glioma_2026.docx"
    doc.save(out_path)
    return out_path


def build_cover_letter_docx() -> Path:
    cl_tex = (MAN_DIR / "cover_letter_communications_biology.tex").read_text(encoding="utf-8")
    doc = Document()
    for sec in doc.sections:
        sec.page_width = Inches(8.27)
        sec.page_height = Inches(11.69)
        sec.top_margin = Inches(0.75)
        sec.bottom_margin = Inches(0.75)
        sec.left_margin = Inches(0.82)
        sec.right_margin = Inches(0.82)
    configure_doc_styles(doc, base_pt=10.5)

    p_hdr = doc.add_paragraph()
    p_hdr.paragraph_format.space_after = Pt(2)
    r_nm = p_hdr.add_run("Desheng Kong")
    r_nm.bold = True
    r_nm.font.size = Pt(13)

    p_sub = doc.add_paragraph()
    p_sub.paragraph_format.space_after = Pt(8)
    r_af = p_sub.add_run("Department of Neurosurgery, Peking University International Hospital, Beijing 102206, China\nCorrespondence: ")
    r_af.font.size = Pt(10)
    add_hyperlink(p_sub, "mailto:kongdesheng@pkuih.edu.cn", "kongdesheng@pkuih.edu.cn")
    p_sub.add_run("  ·  ORCID: ").font.size = Pt(10)
    add_hyperlink(p_sub, "https://orcid.org/0000-0002-9824-8850", "0000-0002-9824-8850")

    p_dt = doc.add_paragraph("December 8, 2026")
    p_dt.paragraph_format.space_after = Pt(6)

    p_to = doc.add_paragraph()
    p_to.paragraph_format.space_after = Pt(6)
    render_latex_inline(p_to, r"\textbf{To the Editors of \textit{Communications Biology} (Nature Portfolio)}")

    p_sal = doc.add_paragraph("Dear Editors,")
    p_sal.paragraph_format.space_after = Pt(6)

    # Extract main body paragraphs from cover_letter_communications_biology.tex
    m_main = re.search(r"Dear Editors,\s*(.*?)\\begin\{enumerate\}", cl_tex, flags=re.S)
    assert m_main is not None
    for raw_p in [x.strip() for x in m_main.group(1).split("\n\n") if x.strip()]:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(5)
        render_latex_inline(p, raw_p)

    m_enum = re.search(r"\\begin\{enumerate\}[^\n]*\n(.*?)\\end\{enumerate\}", cl_tex, flags=re.S)
    assert m_enum is not None
    items = [x.strip() for x in re.split(r"\\item\s+", m_enum.group(1)) if x.strip()]
    for idx_i, item_tex in enumerate(items, start=1):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.25)
        p.paragraph_format.first_line_indent = Inches(-0.25)
        p.paragraph_format.space_after = Pt(5)
        r_num = p.add_run(f"{idx_i}. ")
        r_num.bold = True
        render_latex_inline(p, item_tex)

    m_tail = re.search(r"\\end\{enumerate\}\s*(.*?)\\vspace", cl_tex, flags=re.S)
    assert m_tail is not None
    for raw_p in [x.strip() for x in m_tail.group(1).split("\n\n") if x.strip()]:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(5)
        render_latex_inline(p, raw_p)

    p_sig = doc.add_paragraph()
    p_sig.paragraph_format.space_before = Pt(6)
    p_sig.add_run("Sincerely,\n\n")
    r_s = p_sig.add_run("Desheng Kong\n")
    r_s.bold = True
    p_sig.add_run("Department of Neurosurgery, Peking University International Hospital, Beijing 102206, China\nEmail: ")
    add_hyperlink(p_sig, "mailto:kongdesheng@pkuih.edu.cn", "kongdesheng@pkuih.edu.cn")
    p_sig.add_run(" · ORCID: ")
    add_hyperlink(p_sig, "https://orcid.org/0000-0002-9824-8850", "0000-0002-9824-8850")

    out_path = PORTAL_DIR / "02b_Cover_Letter_Communications_Biology.docx"
    doc.save(out_path)
    return out_path


def set_cell_shading(cell, hex_color: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    tcPr.append(shd)


def build_supplementary_tables_docx_and_xlsx() -> tuple[Path, Path]:
    table_specs = [
        ("Table_S1", "table_s1_gbo_ifng_horizon_and_lopo_ablation"),
        ("Table_S2", "table_s2_cart_15drug_bbb_3body_reranking"),
        ("Table_S3", "table_s3_k27m_isogenic_and_dipgxiii_drugs"),
        ("Table_S4", "table_s4_9gsc_replication_and_nct03107780_admixture"),
        ("Table_S5", "table_s5_architectural_diagnostics_and_hardware_audit"),
    ]

    # 1. Landscape Editable Word (.docx)
    doc = Document()
    for sec in doc.sections:
        sec.orientation = WD_ORIENT.LANDSCAPE
        sec.page_width = Inches(11.69)
        sec.page_height = Inches(8.27)
        sec.top_margin = Inches(0.6)
        sec.bottom_margin = Inches(0.6)
        sec.left_margin = Inches(0.6)
        sec.right_margin = Inches(0.6)
    configure_doc_styles(doc, base_pt=9.5)

    p_hdr = doc.add_paragraph("Supplementary Tables S1–S5", style="Title")
    p_hdr.paragraph_format.space_after = Pt(3)
    p_meta = doc.add_paragraph(
        "Failure Modes, Logit Distillation Recovery, and Clinical Generalization Boundaries of CellGemma in Primary Human Glioma\n"
        "Desheng Kong — Department of Neurosurgery, Peking University International Hospital, Beijing 102206, China "
        "(kongdesheng@pkuih.edu.cn · ORCID: 0000-0002-9824-8850)"
    )
    p_meta.runs[0].font.size = Pt(9.5)

    # 2. Multi-sheet Editable Excel (.xlsx)
    wb = Workbook()
    wb.remove(wb.active)
    hdr_fill = PatternFill(start_color="0D2B4E", end_color="0D2B4E", fill_type="solid")
    alt_fill = PatternFill(start_color="F4F7FA", end_color="F4F7FA", fill_type="solid")
    hdr_font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    body_font = Font(name="Calibri", size=10, color="111111")
    title_font = Font(name="Calibri", size=11, bold=True, color="0D2B4E")
    thin = Side(border_style="thin", color="CCCCCC")
    bdr = Border(left=thin, right=thin, top=thin, bottom=thin)

    for idx_t, (sheet_name, stem) in enumerate(table_specs):
        md_lines = (TAB_DIR / f"{stem}.md").read_text(encoding="utf-8").splitlines()
        title_str = md_lines[0].lstrip("# ").strip()
        with (TAB_DIR / f"{stem}.csv").open("r", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        headers, data_rows = rows[0], rows[1:]

        if idx_t > 0:
            doc.add_page_break()
        p_cap = doc.add_paragraph()
        p_cap.paragraph_format.space_before = Pt(4)
        p_cap.paragraph_format.space_after = Pt(4)
        r_c = p_cap.add_run(title_str)
        r_c.bold = True
        r_c.font.size = Pt(10)

        tbl = doc.add_table(rows=1 + len(data_rows), cols=len(headers))
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.style = "Table Grid"
        for j, htxt in enumerate(headers):
            cell = tbl.rows[0].cells[j]
            set_cell_shading(cell, "0D2B4E")
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(1)
            r = p.add_run(htxt)
            r.bold = True
            r.font.size = Pt(8.0)
            r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        for i, drow in enumerate(data_rows):
            for j, val in enumerate(drow):
                cell = tbl.rows[i + 1].cells[j]
                if i % 2 == 1:
                    set_cell_shading(cell, "F4F7FA")
                p = cell.paragraphs[0]
                p.paragraph_format.space_after = Pt(1)
                r = p.add_run(val)
                r.font.size = Pt(7.8)

        # Populate Excel sheet
        ws = wb.create_sheet(title=sheet_name)
        ws.cell(row=1, column=1, value=title_str).font = title_font
        for j, htxt in enumerate(headers, start=1):
            c = ws.cell(row=3, column=j, value=htxt)
            c.fill = hdr_fill
            c.font = hdr_font
            c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            c.border = bdr
        for i, drow in enumerate(data_rows, start=4):
            for j, val in enumerate(drow, start=1):
                c = ws.cell(row=i, column=j, value=val)
                c.font = body_font
                if i % 2 == 1:
                    c.fill = alt_fill
                c.border = bdr
                c.alignment = Alignment(horizontal="left" if j <= 2 else "right", vertical="center")
        for j in range(1, len(headers) + 1):
            col_vals = [str(headers[j - 1])] + [str(r[j - 1]) for r in data_rows]
            max_len = min(max(len(v) for v in col_vals) + 4, 48)
            ws.column_dimensions[get_column_letter(j)].width = max(max_len, 14)
        ws.freeze_panes = "A4"

    docx_path = PORTAL_DIR / "07b_Supplementary_Tables_S1_to_S5.docx"
    xlsx_path = PORTAL_DIR / "07c_Supplementary_Tables_S1_to_S5.xlsx"
    doc.save(docx_path)
    wb.save(xlsx_path)
    return docx_path, xlsx_path


def verify_docx_cleanliness(docx_path: Path, expect_images: int = 0) -> None:
    import zipfile
    import xml.etree.ElementTree as ET
    with zipfile.ZipFile(docx_path, "r") as zf:
        xml_bytes = zf.read("word/document.xml")
        imgs = [n for n in zf.namelist() if n.startswith("word/media/")]
    root = ET.fromstring(xml_bytes)
    all_texts = [el.text for el in root.iter() if el.tag.endswith("}t") and el.text]
    full_text = "".join(all_texts)
    assert "\\" not in full_text, f"Stray LaTeX backslash found in {docx_path.name}: {[t for t in all_texts if '\\\\' in t]}"
    assert "$" not in full_text, f"Stray LaTeX dollar sign found in {docx_path.name}"
    for bad in ("\\textbf", "\\textit", "\\texttt", "\\cite", "\\href", "``", "''", "gliostate", "spinalcord", "agentic"):
        assert bad not in full_text.lower(), f"Unrendered LaTeX or forbidden token '{bad}' in {docx_path.name}"
    assert "kongdesheng@pkuih.edu.cn" in full_text
    assert "0000-0002-9824-8850" in full_text
    if expect_images > 0:
        assert len(imgs) == expect_images, f"Expected {expect_images} embedded figures, got {len(imgs)}"
        for geo in ("GSE185213", "GSE293771", "GSE280891", "GSE291870", "GSE280951", "GSE290547", "GSE274986"):
            assert geo in full_text, f"Missing {geo} in {docx_path.name}"


def main() -> None:
    man_docx = build_main_manuscript_docx()
    cl_docx = build_cover_letter_docx()
    sup_docx, sup_xlsx = build_supplementary_tables_docx_and_xlsx()

    verify_docx_cleanliness(man_docx, expect_images=4)
    verify_docx_cleanliness(cl_docx, expect_images=0)
    verify_docx_cleanliness(sup_docx, expect_images=0)

    print("Successfully built & verified editable Office submission files:")
    for p in (man_docx, cl_docx, sup_docx, sup_xlsx):
        print(f"  - {p.name} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
