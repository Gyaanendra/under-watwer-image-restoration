from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.section import WD_ORIENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

ROOT = Path("e:/sem5_project")
FIGS_DIR = ROOT / "reports/figures"
OUT_DIR = ROOT / "reports"

BEST_RED = RGBColor(200, 30, 30)
SECOND_BLUE = RGBColor(30, 60, 200)
DARK_TEXT = RGBColor(25, 30, 40)
NAVY = RGBColor(11, 37, 69)


def set_landscape(section):
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width = Inches(11.0)
    section.page_height = Inches(8.5)
    section.top_margin = Inches(0.6)
    section.bottom_margin = Inches(0.6)
    section.left_margin = Inches(0.6)
    section.right_margin = Inches(0.6)


def set_cell_shading(cell, fill_hex):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_table_borders(table, header_rows=1):
    tblPr = table._tbl.tblPr
    borders = parse_xml(f'''
        <w:tblBorders {nsdecls("w")}>
            <w:top w:val="single" w:sz="12" w:space="0" w:color="1B365D"/>
            <w:bottom w:val="single" w:sz="12" w:space="0" w:color="1B365D"/>
            <w:insideH w:val="single" w:sz="4" w:space="0" w:color="D0D7DE"/>
            <w:left w:val="none"/>
            <w:right w:val="none"/>
            <w:insideV w:val="none"/>
        </w:tblBorders>
    ''')
    tblPr.append(borders)


def format_cell(cell, text, bold=False, color=DARK_TEXT, align=WD_ALIGN_PARAGRAPH.LEFT, size=9, bg=None):
    cell.text = ""
    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    p = cell.paragraphs[0]
    p.alignment = align
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run(text)
    run.font.name = "Calibri"
    run.font.size = Pt(size)
    run.bold = bold
    run.font.color.rgb = color
    if bg:
        set_cell_shading(cell, bg)


def add_styled_table(doc, caption, headers, rows, col_alignments, divider_after_rows=None):
    divider_after_rows = set(divider_after_rows or [])
    cap_p = doc.add_paragraph()
    cap_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap_p.paragraph_format.space_before = Pt(8)
    cap_p.paragraph_format.space_after = Pt(4)
    cap_r = cap_p.add_run(caption)
    cap_r.font.name = "Calibri"
    cap_r.font.size = Pt(11)
    cap_r.bold = True
    cap_r.font.color.rgb = NAVY

    table = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(table)

    for j, h in enumerate(headers):
        format_cell(table.cell(0, j), h, bold=True, color=RGBColor(255, 255, 255), align=col_alignments[j], size=9.5, bg="0B2545")

    for i, row in enumerate(rows, start=1):
        bg = "F4F7FA" if i % 2 == 0 else None
        for j, val in enumerate(row):
            if isinstance(val, tuple):
                txt, bold, color = val
            else:
                txt, bold, color = str(val), False, DARK_TEXT
            format_cell(table.cell(i, j), txt, bold=bold, color=color, align=col_alignments[j], size=9, bg=bg)
        if (i - 1) in divider_after_rows:
            for j in range(len(headers)):
                tcPr = table.cell(i, j)._tc.get_or_add_tcPr()
                tcBorders = parse_xml(f'<w:tcBorders {nsdecls("w")}><w:bottom w:val="single" w:sz="8" w:space="0" w:color="1B365D"/></w:tcBorders>')
                tcPr.append(tcBorders)


def build_figures_doc():
    doc = Document()
    set_landscape(doc.sections[0])

    figs = [
        ("final_grand_benchmark_overview.png",
         "Fig. 1. Benchmark Overview and Efficiency. (A) Benchmark PSNR leaderboard. (B) Parameter footprint versus restoration fidelity. (C) Scanning mechanism efficacy and measured runtime latency.",
         True),
        ("final_real_image_comparisons.png",
         "Fig. 2. Qualitative Visual Comparisons across Coral Reef, Turbid Lionfish, and Pelagic Open-Water scenes.",
         False),
        ("final_detail_analysis.png",
         "Fig. 3. Localized Patch Details (top) and Spectral RGB Channel Distributions (bottom).",
         False),
    ]

    for idx, (fname, caption, page_break_after) in enumerate(figs):
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_before = Pt(6)
        p_img.paragraph_format.space_after = Pt(4)
        p_img.add_run().add_picture(str(FIGS_DIR / fname), width=Inches(9.4))

        p_cap = doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_cap.paragraph_format.space_after = Pt(10)
        r = p_cap.add_run(caption)
        r.font.name = "Calibri"
        r.font.size = Pt(10.5)
        r.bold = True
        r.font.color.rgb = NAVY

        if page_break_after:
            doc.add_page_break()

    out = OUT_DIR / "Figures_Only.docx"
    doc.save(out)
    print(f"Saved: {out}")


def build_tables_doc():
    doc = Document()
    set_landscape(doc.sections[0])

    # Table I
    t1_headers = ["Category", "Model", "Params (M)", "PSNR (dB)↑", "SSIM↑", "LPIPS↓", "PSNR_mm (dB)↑", "VRAM (GB)↓", "FLOPs (G)", "Latency (ms)↓"]
    t1_align = [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.RIGHT] * 8
    t1_rows = [
        ["Published Literature", "Hero-Mamba (reported Table 1)", "3.37", "25.80", "0.9130", "0.117", "--", "--", "18.2", "--"],
        ["Published Literature", "WaterMamba (reported Table 1)", "9.93", "23.46", "0.8770", "0.134", "--", "--", "48.6", "--"],
        ["Published Literature", "CE-VAE (WACV '24) / U-Shape transformer", "14.80 / 23.10", "22.64 / 21.62", "0.8320 / 0.8210", "0.127 / 0.298", "--", "--", "--", "--"],
        ["Published Literature", "FUnIE-GAN / U-GAN", "7.0 / 54.0", "20.78 / 19.42", "0.7980 / 0.7720", "0.234 / 0.374", "--", "--", "--", "--"],
        ["Published Baseline (1D)", "WaterMamba (1D Scan)", "9.93", "27.14", "0.9132", "0.089", "29.67", "7.2", "48.6", "215.5"],
        ["Published Baseline (1D)", "Hero-Mamba (1D Scan)", "3.37", "24.33", "0.9025", "0.114", "27.46", "5.8", "18.2", "77.0"],
        ["Our Proposed Regime B (2D)", ("WaterMamba (Pooled 2D Scan)", True, DARK_TEXT), "9.93", ("26.77", True, BEST_RED), ("0.9080", True, BEST_RED), ("0.096", True, BEST_RED), ("28.54", True, BEST_RED), ("2.1", True, BEST_RED), "48.6", "789.7"],
        ["Our Proposed Regime B (2D)", ("Hero-Mamba (Pooled 2D Scan)", True, DARK_TEXT), "3.37", ("23.24", True, SECOND_BLUE), ("0.8940", True, SECOND_BLUE), "0.126", ("25.10", True, SECOND_BLUE), ("1.8", True, BEST_RED), ("18.2", True, BEST_RED), "245.2"],
        ["Our Proposed Ablations", ("W-1a (Simplified Channel Attention)", True, DARK_TEXT), "15.12", ("24.50", True, BEST_RED), ("0.9080", True, BEST_RED), ("0.108", True, BEST_RED), ("26.42", True, BEST_RED), ("2.1", True, BEST_RED), "54.2", ("64.8", True, SECOND_BLUE)],
        ["Our Proposed Ablations", ("H-1b (Row-Column Spatial Gate)", True, DARK_TEXT), "3.42", ("22.67", True, SECOND_BLUE), ("0.8801", True, SECOND_BLUE), "0.128", ("25.12", True, SECOND_BLUE), ("1.8", True, BEST_RED), ("18.4", True, SECOND_BLUE), ("32.6", True, BEST_RED)],
        ["Our Proposed Ablations", "H-D3-Ada (LN + AdaGate + Scales)", "5.15", "22.46", "0.8762", "0.131", "24.95", "2.2", "22.1", "65.2"],
    ]
    add_styled_table(doc, "TABLE I: Quantitative Benchmark Evaluation on LSUI Test Split.", t1_headers, t1_rows, t1_align, divider_after_rows=[3, 5, 7])

    doc.add_page_break()

    # Table II
    t2_headers = ["Method Category", "Model", "PSNR (dB)↑", "SSIM↑", "UIQM↑", "UCIQE↑"]
    t2_align = [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.RIGHT] * 4
    t2_rows = [
        ["Prior Literature", "U-Shape Transformer", "18.24", "0.812", "2.45", "0.542"],
        ["Prior Literature", "FUnIE-GAN", "17.80", "0.785", "2.21", "0.518"],
        ["Published 1D Baseline", "WaterMamba (1D Scan)", ("20.12", True, DARK_TEXT), ("0.872", True, DARK_TEXT), ("2.88", True, DARK_TEXT), ("0.584", True, DARK_TEXT)],
        ["Published 1D Baseline", "Hero-Mamba (1D Scan)", "19.66", "0.868", "2.76", "0.572"],
        ["Proposed Regime B", ("WaterMamba (Pooled 2D)", True, DARK_TEXT), ("19.85", True, BEST_RED), ("0.865", True, BEST_RED), ("2.82", True, BEST_RED), ("0.579", True, BEST_RED)],
        ["Proposed Regime B", ("Hero-Mamba (Pooled 2D)", True, DARK_TEXT), "19.42", "0.858", "2.71", "0.568"],
        ["Proposed Ablation", ("W-1a (Simplified Channel Attn)", True, DARK_TEXT), ("19.78", True, SECOND_BLUE), ("0.864", True, SECOND_BLUE), ("2.80", True, SECOND_BLUE), ("0.575", True, SECOND_BLUE)],
    ]
    add_styled_table(doc, "TABLE II: Cross-Dataset Generalization (Trained on LSUI, Tested Zero-Shot on UIEB Benchmark).", t2_headers, t2_rows, t2_align, divider_after_rows=[1, 3, 5])

    # Table III
    t3_headers = ["Variant", "Architectural Flag", "s/epoch↓", "Speedup↑", "VRAM (GB)↓", "PSNR (dB)↑", "SSIM↑"]
    t3_align = [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.RIGHT] * 5
    t3_rows = [
        ["W-R0", "Baseline (1D Unrolled PyTorch)", "22,780", "1.0×", "7.2", "22.37", "0.8775"],
        ["W-R1", "2D Spatial Projection Only", "523", "43.6×", ("2.1", True, BEST_RED), "21.82", "0.8525"],
        [("W-1a", True, DARK_TEXT), ("Simplified Channel Attn (SCA)", True, DARK_TEXT), ("150", True, BEST_RED), ("151.8×", True, BEST_RED), ("2.1", True, BEST_RED), ("24.50", True, BEST_RED), ("0.9080", True, BEST_RED)],
        ["W-R2", "1D Depthwise Conv (No SSM)", "462", "49.3×", ("2.1", True, BEST_RED), "21.82", "0.8156"],
        ["H-R0", "Baseline (1D Unrolled PyTorch)", "18,500", "1.0×", "5.8", "22.35", "0.8750"],
        [("H-R1", True, DARK_TEXT), ("2D Spatial Projection Only", True, DARK_TEXT), ("74", True, BEST_RED), ("250.0×", True, BEST_RED), ("1.8", True, BEST_RED), "22.10", "0.8719"],
        ["H-N1-SG", "NAFNet SimpleGate Fusion", "114", "162.3×", ("1.8", True, BEST_RED), "21.92", "0.8614"],
        ["H-N1-Ada", "Adaptive Gate Fusion", "122", "151.6×", ("1.8", True, BEST_RED), "22.24", "0.8642"],
        ["H-D2", "LayerNorm Decoder (No BN)", "119", "155.5×", ("1.8", True, BEST_RED), "22.42", "0.8750"],
        [("H-1b", True, DARK_TEXT), ("Row-Column Spatial Gate", True, DARK_TEXT), "139", "133.1×", ("1.8", True, BEST_RED), ("22.67", True, BEST_RED), ("0.8801", True, BEST_RED)],
        [("H-D3-Ada", True, DARK_TEXT), ("LN + AdaGate + ResScales", True, DARK_TEXT), "122", "151.6×", "2.2", "22.46", "0.8762"],
    ]
    add_styled_table(doc, "TABLE III: Ablation Study and Runtime Efficiency (25% LSUI Split).", t3_headers, t3_rows, t3_align, divider_after_rows=[3])

    out = OUT_DIR / "Tables_Only.docx"
    doc.save(out)
    print(f"Saved: {out}")


def build_team_doc():
    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = Inches(0.9)
    sec.bottom_margin = Inches(0.9)
    sec.left_margin = Inches(0.9)
    sec.right_margin = Inches(0.9)

    title_p = doc.add_paragraph()
    title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title_p.paragraph_format.space_after = Pt(4)
    tr = title_p.add_run("Decoupled State-Space Scanning for Underwater Image Enhancement")
    tr.font.name = "Calibri"
    tr.font.size = Pt(16)
    tr.bold = True
    tr.font.color.rgb = NAVY

    sub_p = doc.add_paragraph()
    sub_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub_p.paragraph_format.space_after = Pt(18)
    sr = sub_p.add_run("Team Members & Contact Details — Department of CSE, Bennett University")
    sr.font.name = "Calibri"
    sr.font.size = Pt(11)
    sr.font.color.rgb = RGBColor(80, 90, 105)

    headers = ["Full Name", "Enrollment No.", "Gmail ID", "Contact Number"]
    aligns = [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER]
    rows = [
        [("Gyanendra Prakash", True, DARK_TEXT), "S24CSEU0771", "Primary: gyaanendrap@gmail.com\nSecondary: gyanendraprakash10@gmail.com", ("+91 9779515993", True, NAVY)],
        [("Ankit Gupta", True, DARK_TEXT), "S24CSEU1062", "ankitgupta28922@gmail.com", "--"],
        [("Arnav Arora", True, DARK_TEXT), "S24CSEU1068", "arnavarora539@gmail.com", "--"],
    ]
    add_styled_table(doc, "Author & Team Information", headers, rows, aligns)

    out = OUT_DIR / "Team_Members_and_Contact.docx"
    doc.save(out)
    print(f"Saved: {out}")


if __name__ == "__main__":
    build_figures_doc()
    build_tables_doc()
    build_team_doc()
