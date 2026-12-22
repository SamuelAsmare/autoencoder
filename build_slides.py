"""Build the 5-slide widescreen presentation (`slides.pptx`) from saved experiment outputs."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
OUT_PPTX = ROOT / "slides.pptx"

# Consistent visual theme matching report.pdf.
NAVY = RGBColor(0x1B, 0x36, 0x5D)
ACCENT = RGBColor(0x00, 0x72, 0xB2)
ORANGE = RGBColor(0xD5, 0x5E, 0x00)
GREEN = RGBColor(0x00, 0x9E, 0x73)
DARK = RGBColor(0x1E, 0x24, 0x2B)
MUTED = RGBColor(0x5B, 0x67, 0x75)
LIGHT_BG = RGBColor(0xF2, 0xF5, 0xF9)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BORDER = RGBColor(0xC9, 0xD4, 0xE2)
WARN_BG = RGBColor(0xFF, 0xF7, 0xEE)
SLIDE_BG = RGBColor(0xFA, 0xFB, 0xFD)

FONT_NAME = "Times New Roman"


def add_bg(slide, color: RGBColor = SLIDE_BG) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, kicker: str, title: str, slide_num: int, total: int = 5) -> None:
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.95))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    accent_line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0.95), Inches(13.333), Inches(0.055))
    accent_line.fill.solid()
    accent_line.fill.fore_color.rgb = ACCENT
    accent_line.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.11), Inches(11.5), Inches(0.75))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p0 = tf.paragraphs[0]
    p0.text = kicker.upper()
    p0.font.name = FONT_NAME
    p0.font.size = Pt(9.5)
    p0.font.bold = True
    p0.font.color.rgb = RGBColor(0xB8, 0xD0, 0xEB)

    p1 = tf.add_paragraph()
    p1.text = title
    p1.font.name = FONT_NAME
    p1.font.size = Pt(22)
    p1.font.bold = True
    p1.font.color.rgb = WHITE

    # Slide number pill on bottom right + footer on bottom left.
    ft = slide.shapes.add_textbox(Inches(0.55), Inches(7.13), Inches(10.0), Inches(0.28))
    ftf = ft.text_frame
    ftf.margin_left = ftf.margin_top = 0
    fp = ftf.paragraphs[0]
    fp.text = "Learning Without Labels  |  Fully Connected Digit Autoencoder  (Seed 42 · CPU · PyTorch)"
    fp.font.name = FONT_NAME
    fp.font.size = Pt(8.5)
    fp.font.color.rgb = MUTED

    pn = slide.shapes.add_textbox(Inches(11.6), Inches(7.13), Inches(1.2), Inches(0.28))
    pntf = pn.text_frame
    pntf.margin_right = pntf.margin_top = 0
    pnp = pntf.paragraphs[0]
    pnp.alignment = PP_ALIGN.RIGHT
    pnp.text = f"{slide_num} / {total}"
    pnp.font.name = FONT_NAME
    pnp.font.size = Pt(8.5)
    pnp.font.bold = True
    pnp.font.color.rgb = NAVY


def add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    fill_color: RGBColor = WHITE,
    border_color: RGBColor = BORDER,
    border_pt: float = 0.9,
):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    shape.adjustments[0] = 0.035
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    shape.line.color.rgb = border_color
    shape.line.width = Pt(border_pt)
    return shape


def add_text_block(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    heading: str | None,
    bullets: list[tuple[str, str]] | list[str],
    font_size: float = 12.0,
    heading_color: RGBColor = NAVY,
    line_spacing: float = 1.18,
    space_after: float = 5.5,
) -> None:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.03)

    first = True
    if heading:
        p = tf.paragraphs[0]
        p.text = heading
        p.font.name = FONT_NAME
        p.font.size = Pt(font_size + 1.5)
        p.font.bold = True
        p.font.color.rgb = heading_color
        p.space_after = Pt(6)
        first = False

    for item in bullets:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.line_spacing = line_spacing
        p.space_after = Pt(space_after)
        if isinstance(item, tuple):
            lead, rest = item
            r0 = p.add_run()
            r0.text = f"• {lead}: "
            r0.font.name = FONT_NAME
            r0.font.size = Pt(font_size)
            r0.font.bold = True
            r0.font.color.rgb = DARK
            r1 = p.add_run()
            r1.text = rest
            r1.font.name = FONT_NAME
            r1.font.size = Pt(font_size)
            r1.font.color.rgb = DARK
        else:
            p.text = f"• {item}"
            p.font.name = FONT_NAME
            p.font.size = Pt(font_size)
            p.font.color.rgb = DARK


def add_scaled_pic(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float, center: bool = True):
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    w = iw * ratio
    h = ih * ratio
    x = left + (max_w - w) / 2.0 if center else left
    y = top + (max_h - h) / 2.0 if center else top
    return slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def set_cell(cell, text: str, font_size: float = 10.5, bold: bool = False, color: RGBColor = DARK, bg: RGBColor | None = None, align=PP_ALIGN.CENTER) -> None:
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    cell.margin_left = Inches(0.06)
    cell.margin_right = Inches(0.06)
    cell.margin_top = Inches(0.04)
    cell.margin_bottom = Inches(0.04)
    if bg is not None:
        cell.fill.solid()
        cell.fill.fore_color.rgb = bg
    tf = cell.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.alignment = align
    p.font.name = FONT_NAME
    p.font.size = Pt(font_size)
    p.font.bold = bold
    p.font.color.rgb = color


def add_notes(slide, text: str) -> None:
    ns = slide.notes_slide
    ns.notes_text_frame.text = text


def build_slides() -> None:
    with (RESULTS_DIR / "evaluation_summary.json").open("r", encoding="utf-8") as f:
        s = json.load(f)

    m2, m8, m16 = s["models"]
    cmp = s["comparisons"]
    ds = s["dataset"]
    fail0, fail1 = s["failure_details"]
    ref0, ref1 = s["reference_details"]

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ================= SLIDE 1: PROBLEM & DATA =================
    s1 = prs.slides.add_slide(blank)
    add_bg(s1)
    add_header(s1, "Slide 1 · Problem & Data", "How Small Can the Representation Be?", 1)

    # Top question banner
    qcard = add_card(s1, 0.55, 1.25, 12.23, 0.92, fill_color=LIGHT_BG, border_color=ACCENT, border_pt=1.4)
    qt = s1.shapes.add_textbox(Inches(0.82), Inches(1.40), Inches(11.7), Inches(0.66))
    qtf = qt.text_frame
    qtf.word_wrap = True
    qp = qtf.paragraphs[0]
    qp.text = "Research Question:  How accurately can a fully connected autoencoder reconstruct 8×8 handwritten digits from just 2, 8, or 16 latent numbers — without using any digit labels?"
    qp.font.name = FONT_NAME
    qp.font.size = Pt(14.5)
    qp.font.bold = True
    qp.font.color.rgb = NAVY

    # Left: Dataset splits table + verification
    add_card(s1, 0.55, 2.42, 6.25, 3.30)
    lbl = s1.shapes.add_textbox(Inches(0.80), Inches(2.58), Inches(5.8), Inches(0.36))
    lp = lbl.text_frame.paragraphs[0]
    lp.text = "Dataset: digits_autoencoder.csv (1,797 images)"
    lp.font.name = FONT_NAME
    lp.font.size = Pt(12.5)
    lp.font.bold = True
    lp.font.color.rgb = NAVY

    tbl_s1 = s1.shapes.add_table(4, 3, Inches(0.80), Inches(3.04), Inches(5.75), Inches(1.62)).table
    tbl_s1.columns[0].width = Inches(1.50)
    tbl_s1.columns[1].width = Inches(1.10)
    tbl_s1.columns[2].width = Inches(3.15)
    headers = ["Split", "Images", "Strict Role"]
    for c, h in enumerate(headers):
        set_cell(tbl_s1.cell(0, c), h, 11.0, True, WHITE, NAVY)
    rows_s1 = [
        ("train", f"{ds['split_counts']['train']:,}", "Update encoder & decoder weights"),
        ("validation", f"{ds['split_counts']['validation']}", "Monitor loss & select checkpoint"),
        ("test", f"{ds['split_counts']['test']}", "Final held-out evaluation only"),
    ]
    for r, row in enumerate(rows_s1, start=1):
        bg = WHITE if r % 2 == 1 else LIGHT_BG
        set_cell(tbl_s1.cell(r, 0), row[0], 11.0, True, DARK, bg)
        set_cell(tbl_s1.cell(r, 1), row[1], 11.0, False, DARK, bg)
        set_cell(tbl_s1.cell(r, 2), row[2], 10.5, False, DARK, bg, PP_ALIGN.LEFT)

    add_text_block(
        s1,
        0.78,
        4.78,
        5.80,
        0.86,
        None,
        [
            ("Verified", "0 missing values, 0 duplicate IDs, exact integer pixels [0, 16]."),
            ("Preprocessing", "64-D row-major float32 vector ÷ 16 → [0.0, 1.0]."),
        ],
        font_size=11.0,
        space_after=4,
    )

    # Right: Why no labels are needed + visual flow
    add_card(s1, 7.05, 2.42, 5.73, 3.30)
    add_text_block(
        s1,
        7.32,
        2.58,
        5.20,
        2.95,
        "Why Can We Train Without Digit Labels?",
        [
            ("Self-supervised target", "The normalized input image x IS the target — the model learns to copy x through a tight bottleneck."),
            ("Joint gradient signal", "Pixel-wise MSE compares reconstruction x' to x and backpropagates through both decoder and encoder."),
            ("Forced compression", "With d < 64, memorizing every pixel is impossible, so the latent code must capture shared stroke structure."),
        ],
        font_size=12.0,
        space_after=9,
    )

    # Bottom visual pipeline bar
    pipe_items = [
        ("Raw CSV Row", "64 integers [0, 16]", NAVY),
        ("Normalize", "float32 ÷ 16 → [0, 1]", ACCENT),
        ("Encoder", "Compress 64 → d", ORANGE),
        ("Decoder", "Rebuild d → 64", GREEN),
        ("Compare MSE", "Loss(x, x') updates both", NAVY),
    ]
    px = 0.55
    for idx, (pt, ps, col) in enumerate(pipe_items):
        box = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(px), Inches(6.00), Inches(2.18), Inches(0.84))
        box.adjustments[0] = 0.08
        box.fill.solid()
        box.fill.fore_color.rgb = col
        box.line.fill.background()
        tf = box.text_frame
        tf.word_wrap = True
        p0 = tf.paragraphs[0]
        p0.alignment = PP_ALIGN.CENTER
        p0.text = pt
        p0.font.name = FONT_NAME
        p0.font.size = Pt(12.0)
        p0.font.bold = True
        p0.font.color.rgb = WHITE
        p1 = tf.add_paragraph()
        p1.alignment = PP_ALIGN.CENTER
        p1.text = ps
        p1.font.name = FONT_NAME
        p1.font.size = Pt(9.8)
        p1.font.color.rgb = RGBColor(0xE8, 0xF0, 0xFA)
        if idx < len(pipe_items) - 1:
            arr = s1.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(px + 2.24), Inches(6.29), Inches(0.22), Inches(0.26))
            arr.fill.solid()
            arr.fill.fore_color.rgb = MUTED
            arr.line.fill.background()
        px += 2.51

    add_notes(
        s1,
        "Timing: ~1.5 min.\n"
        "- Open with the core question: how few numbers can represent an 8x8 digit?\n"
        "- Emphasize verified dataset counts (1,257 train / 270 validation / 270 test), integer range [0, 16], normalized to [0, 1].\n"
        "- Answer directly why labels are unnecessary: the input vector itself supplies the reconstruction target via MSE."
    )

    # ================= SLIDE 2: MODEL ARCHITECTURE =================
    s2 = prs.slides.add_slide(blank)
    add_bg(s2)
    add_header(s2, "Slide 2 · Model Architecture", "Symmetric MLP Autoencoder & Parameter Counts", 2)

    # Architecture block diagram inside top card
    add_card(s2, 0.55, 1.25, 12.23, 2.20)
    dt = s2.shapes.add_textbox(Inches(0.80), Inches(1.38), Inches(11.5), Inches(0.32))
    dp = dt.text_frame.paragraphs[0]
    dp.text = "Shared Architecture:   64  →  32 (ReLU)  →  d (Linear)  →  32 (ReLU)  →  64 (Sigmoid)"
    dp.font.name = FONT_NAME
    dp.font.size = Pt(12.0)
    dp.font.bold = True
    dp.font.color.rgb = NAVY

    blocks = [
        ("Input x", "64 pixels\n[batch, 64]", 0.90, 1.85, 1.55, 1.20, RGBColor(0x33, 0x4E, 0x68)),
        ("Hidden 1", "Linear(64→32)\n+ ReLU", 2.95, 1.98, 1.75, 0.94, ACCENT),
        ("Bottleneck z", "d ∈ {2, 8, 16}\nLinear (unbounded)", 5.20, 2.08, 1.95, 0.76, ORANGE),
        ("Hidden 2", "Linear(d→32)\n+ ReLU", 7.65, 1.98, 1.75, 0.94, ACCENT),
        ("Output x'", "Linear(32→64)\n+ Sigmoid ∈ (0,1)", 9.90, 1.85, 1.90, 1.20, GREEN),
    ]
    for title, sub, bx, by, bw, bh, col in blocks:
        sh = s2.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(bx), Inches(by), Inches(bw), Inches(bh))
        sh.adjustments[0] = 0.08
        sh.fill.solid()
        sh.fill.fore_color.rgb = col
        sh.line.fill.background()
        tf = sh.text_frame
        tf.word_wrap = True
        p0 = tf.paragraphs[0]
        p0.alignment = PP_ALIGN.CENTER
        p0.text = title
        p0.font.name = FONT_NAME
        p0.font.size = Pt(12.5)
        p0.font.bold = True
        p0.font.color.rgb = WHITE
        p1 = tf.add_paragraph()
        p1.alignment = PP_ALIGN.CENTER
        p1.text = sub
        p1.font.name = FONT_NAME
        p1.font.size = Pt(9.8)
        p1.font.color.rgb = RGBColor(0xF0, 0xF5, 0xFC)

    for ax in [2.52, 4.77, 7.22, 9.47]:
        ar = s2.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(ax), Inches(2.33), Inches(0.36), Inches(0.24))
        ar.fill.solid()
        ar.fill.fore_color.rgb = MUTED
        ar.line.fill.background()

    # Bracket note below diagram
    loss_lbl = s2.shapes.add_textbox(Inches(1.1), Inches(3.12), Inches(11.1), Inches(0.28))
    llp = loss_lbl.text_frame.paragraphs[0]
    llp.alignment = PP_ALIGN.CENTER
    llp.text = "Reconstruction Objective:  Exact MSE = (1 / (N · 64)) Σ (x − x')²  —  updates encoder & decoder jointly"
    llp.font.name = FONT_NAME
    llp.font.size = Pt(10.0)
    llp.font.bold = True
    llp.font.color.rgb = DARK

    # Bottom left: Design rationale
    add_card(s2, 0.55, 3.70, 6.05, 3.15)
    add_text_block(
        s2,
        0.82,
        3.86,
        5.55,
        2.85,
        "Key Design Decisions",
        [
            ("ReLU hidden layers", "Adds nonlinear expressive power while avoiding vanishing gradients and keeping CPU training fast."),
            ("Linear bottleneck", "Leaves latent coordinates unconstrained (positive or negative) instead of clipping at zero."),
            ("Sigmoid output", "Bounds reconstructions to (0, 1) to match normalized pixel range and fixed-scale visualization."),
            ("MSE loss", "Directly penalizes squared pixel intensity errors on the exact same scale across all three models."),
        ],
        font_size=12.0,
        space_after=8,
    )

    # Bottom right: Parameter counts table
    add_card(s2, 6.85, 3.70, 5.93, 3.15)
    pt_lbl = s2.shapes.add_textbox(Inches(7.12), Inches(3.86), Inches(5.4), Inches(0.35))
    plp = pt_lbl.text_frame.paragraphs[0]
    plp.text = "Trainable Parameter Counts  (4,224 + 65d)"
    plp.font.name = FONT_NAME
    plp.font.size = Pt(13.0)
    plp.font.bold = True
    plp.font.color.rgb = NAVY

    ptbl = s2.shapes.add_table(4, 5, Inches(7.08), Inches(4.32), Inches(5.47), Inches(1.65)).table
    p_widths = [0.88, 1.00, 1.00, 1.08, 1.51]
    for i, w in enumerate(p_widths):
        ptbl.columns[i].width = Inches(w)
    for c, h in enumerate(["Model", "Encoder", "Decoder", "Total", "Δ vs. d = 2"]):
        set_cell(ptbl.cell(0, c), h, 10.2, True, WHITE, NAVY)
    prows = [
        ("d = 2", f"{m2['encoder_params']:,}", f"{m2['decoder_params']:,}", f"{m2['total_params']:,}", "baseline (32×)"),
        ("d = 8", f"{m8['encoder_params']:,}", f"{m8['decoder_params']:,}", f"{m8['total_params']:,}", f"+{cmp['param_delta_d2_to_d8']} (+9.0%)"),
        ("d = 16", f"{m16['encoder_params']:,}", f"{m16['decoder_params']:,}", f"{m16['total_params']:,}", f"+{cmp['param_delta_d2_to_d16']} (+20.9%)"),
    ]
    for r, row in enumerate(prows, start=1):
        bg = WHITE if r % 2 == 1 else LIGHT_BG
        for c, val in enumerate(row):
            set_cell(ptbl.cell(r, c), val, 10.2, c in (0, 3), DARK, bg)

    note_p = s2.shapes.add_textbox(Inches(7.10), Inches(6.08), Inches(5.45), Inches(0.62))
    ntf = note_p.text_frame
    ntf.word_wrap = True
    np0 = ntf.paragraphs[0]
    np0.text = "Interpretability note: each added latent dimension adds 65 parameters (32+1 encoder + 32 decoder), so comparisons combine bottleneck width with a modest capacity increase."
    np0.font.name = FONT_NAME
    np0.font.size = Pt(9.8)
    np0.font.italic = True
    np0.font.color.rgb = MUTED

    add_notes(
        s2,
        "Timing: ~1.5 min.\n"
        "- Walk left-to-right through 64 -> 32 -> d -> 32 -> 64.\n"
        "- Explain why ReLU is used inside, linear at the bottleneck, and Sigmoid at the output.\n"
        "- Point out the parameter count table explicitly: widening d from 2 to 16 adds 910 parameters (+20.9%)."
    )

    # ================= SLIDE 3: COMPARISON PROTOCOL =================
    s3 = prs.slides.add_slide(blank)
    add_bg(s3)
    add_header(s3, "Slide 3 · Comparison Protocol", "Controlled Training & Validation-Only Selection", 3)

    # Left protocol card
    add_card(s3, 0.55, 1.25, 4.15, 5.60)
    add_text_block(
        s3,
        0.78,
        1.42,
        3.70,
        4.60,
        "Identical Settings Across Runs",
        [
            ("Epochs", "30 per model, trained from scratch"),
            ("Batch size", "64 images (20 updates/epoch)"),
            ("Random seed", "42 (deterministic CPU mode)"),
            ("Shuffle policy", "Dedicated Generator(seed=42) → identical batch order"),
            ("Optimizer", "Adam, lr = 0.005"),
            ("Checkpoint rule", "Lowest validation MSE (earliest epoch on ties)"),
            ("Test isolation", "train.py never accesses the test split"),
        ],
        font_size=10.5,
        space_after=4.8,
    )

    # Subtle lr-check callout inside bottom of left card
    lr_box = add_card(s3, 0.76, 5.42, 3.72, 1.24, fill_color=LIGHT_BG, border_color=ACCENT, border_pt=1.0)
    lrt = s3.shapes.add_textbox(Inches(0.90), Inches(5.52), Inches(3.45), Inches(1.06))
    lrtf = lrt.text_frame
    lrtf.word_wrap = True
    lp0 = lrtf.paragraphs[0]
    lp0.text = "Validation-only LR check (before freezing):"
    lp0.font.name = FONT_NAME
    lp0.font.size = Pt(9.8)
    lp0.font.bold = True
    lp0.font.color.rgb = NAVY
    lp1 = lrtf.add_paragraph()
    lp1.text = "Tested lr ∈ {1e-3, 2e-3, 3e-3, 5e-3} on val split only. At 1e-3, d=16 lagged d=8 (0.0366 vs 0.0355). Froze 5e-3 uniformly for all three models."
    lp1.font.name = FONT_NAME
    lp1.font.size = Pt(9.5)
    lp1.font.color.rgb = DARK

    # Right: Training curves plot + takeaway
    add_card(s3, 4.95, 1.25, 7.83, 4.25)
    add_scaled_pic(s3, RESULTS_DIR / "training_curves.png", 5.10, 1.40, 7.53, 3.85)

    add_card(s3, 4.95, 5.68, 7.83, 1.17, fill_color=LIGHT_BG, border_color=BORDER, border_pt=1.0)
    add_text_block(
        s3,
        5.18,
        5.82,
        7.40,
        0.95,
        None,
        [
            ("Clean convergence", "All three models decrease smoothly and achieve lowest validation MSE at epoch 30 (gold stars)."),
            ("No severe overfitting", "Final train–validation gaps stay tiny: 0.0028 (d=2), 0.0009 (d=8), and 0.0014 (d=16)."),
        ],
        font_size=11.0,
        space_after=4,
    )

    add_notes(
        s3,
        "Timing: ~1.5 min.\n"
        "- Emphasize experimental control: same architecture, preprocessing, loss, optimizer, lr, seed 42, and identical DataLoader shuffle generator.\n"
        "- Highlight that lr=0.005 was selected using validation loss only BEFORE freezing the setup and ever touching the test set.\n"
        "- Point to the gold stars: all three models select epoch 30 with tight train–val gaps, confirming good generalization."
    )

    # ================= SLIDE 4: HELD-OUT RESULTS =================
    s4 = prs.slides.add_slide(blank)
    add_bg(s4)
    add_header(s4, "Slide 4 · Held-Out Test Results", "Bigger Bottlenecks Cut Error — With Diminishing Returns", 4)

    # Top-left: test_mse.png
    add_card(s4, 0.55, 1.25, 7.05, 3.25)
    add_scaled_pic(s4, RESULTS_DIR / "test_mse.png", 0.68, 1.36, 6.79, 3.03)

    # Bottom-left: Summary metrics table
    add_card(s4, 0.55, 4.68, 7.05, 2.17)
    rtbl = s4.shapes.add_table(4, 6, Inches(0.75), Inches(4.88), Inches(6.65), Inches(1.52)).table
    r_widths = [0.80, 0.92, 1.00, 1.00, 1.03, 1.90]
    for i, w in enumerate(r_widths):
        rtbl.columns[i].width = Inches(w)
    for c, h in enumerate(["Model", "Params", "Val MSE", "Test MSE", "RMSE (0–16)", "Δ Test vs. d=2"]):
        set_cell(rtbl.cell(0, c), h, 9.8, True, WHITE, NAVY)
    rrows = [
        ("d = 2", f"{m2['total_params']:,}", f"{m2['best_val_mse']:.4f}", f"{m2['test_mse']:.4f}", f"{m2['test_rmse_raw_0_16']:.2f} px", "baseline (32×)"),
        ("d = 8", f"{m8['total_params']:,}", f"{m8['best_val_mse']:.4f}", f"{m8['test_mse']:.4f}", f"{m8['test_rmse_raw_0_16']:.2f} px", f"−{cmp['d2_to_d8_pct_reduction']:.1f}%  (8× comp.)"),
        ("d = 16", f"{m16['total_params']:,}", f"{m16['best_val_mse']:.4f}", f"{m16['test_mse']:.4f}", f"{m16['test_rmse_raw_0_16']:.2f} px", f"−{cmp['d2_to_d16_pct_reduction']:.1f}%  (4× comp.)"),
    ]
    for r, row in enumerate(rrows, start=1):
        bg = WHITE if r % 2 == 1 else LIGHT_BG
        for c, val in enumerate(row):
            col = ORANGE if (r == 1 and c == 3) else (ACCENT if (r == 2 and c == 3) else (GREEN if (r == 3 and c == 3) else DARK))
            set_cell(rtbl.cell(r, c), val, 10.0, c in (0, 3), col, bg)

    pct_captured = cmp["d2_to_d8_abs_reduction"] / cmp["d2_to_d16_abs_reduction"] * 100.0
    tk = s4.shapes.add_textbox(Inches(0.75), Inches(6.42), Inches(6.65), Inches(0.36))
    tkp = tk.text_frame.paragraphs[0]
    tkp.text = f"Key finding:  d = 8 captures {pct_captured:.1f}% of the total MSE reduction achieved by d = 16 (diminishing returns)."
    tkp.font.name = FONT_NAME
    tkp.font.size = Pt(9.4)
    tkp.font.bold = True
    tkp.font.color.rgb = NAVY

    # Right: Reference reconstructions + caption notes
    add_card(s4, 7.85, 1.25, 4.93, 5.60)
    rf_t = s4.shapes.add_textbox(Inches(8.10), Inches(1.40), Inches(4.45), Inches(0.35))
    rfp = rf_t.text_frame.paragraphs[0]
    rfp.text = f"Fixed Reference Test IDs: {ref0['sample_id']} & {ref1['sample_id']}"
    rfp.font.name = FONT_NAME
    rfp.font.size = Pt(13.0)
    rfp.font.bold = True
    rfp.font.color.rgb = NAVY

    add_scaled_pic(s4, RESULTS_DIR / "reference_reconstructions.png", 8.02, 1.82, 4.58, 2.75)

    add_text_block(
        s4,
        8.08,
        4.70,
        4.48,
        2.00,
        "What Changes Across Bottlenecks?",
        [
            (f"ID {ref0['sample_id']}", f"d=2 blurs curves ({ref0['models']['2']['mse']:.4f}); d=8 & d=16 restore sharp loops ({ref0['models']['8']['mse']:.4f} → {ref0['models']['16']['mse']:.4f})."),
            (f"ID {ref1['sample_id']}", f"Common shape fits d=2 decently ({ref1['models']['2']['mse']:.4f}); d=8 ({ref1['models']['8']['mse']:.4f}) slightly beats d=16 ({ref1['models']['16']['mse']:.4f})!"),
            ("Grayscale", "Identical [0, 1] scale used for every image & model."),
        ],
        font_size=10.8,
        space_after=7,
    )

    add_notes(
        s4,
        "Timing: ~2 min.\n"
        "- Answer directly: YES, increasing latent dimension improved held-out MSE monotonically (0.0401 -> 0.0189 -> 0.0141).\n"
        "- Highlight the diminishing return: d=8 captures 81.6% of the total MSE drop from d=2 to d=16.\n"
        "- Point out ID 13 as a great nuance: average MSE drops monotonically, yet individual images can still favor d=8 over d=16."
    )

    # ================= SLIDE 5: FAILURES, DOWNSTREAM & LIMITATIONS =================
    s5 = prs.slides.add_slide(blank)
    add_bg(s5)
    add_header(s5, "Slide 5 · Failures, Downstream Tasks & Limitations", "Where Small Codes Break — and What Evidence Is Still Missing", 5)

    # Left: failure_analysis.png
    add_card(s5, 0.55, 1.25, 6.20, 5.60)
    fl_t = s5.shapes.add_textbox(Inches(0.80), Inches(1.40), Inches(5.70), Inches(0.32))
    flp = fl_t.text_frame.paragraphs[0]
    flp.text = f"Two Worst d = 2 Test Failures: IDs {fail0['sample_id']} & {fail1['sample_id']}"
    flp.font.name = FONT_NAME
    flp.font.size = Pt(13.0)
    flp.font.bold = True
    flp.font.color.rgb = ORANGE
    add_scaled_pic(s5, RESULTS_DIR / "failure_analysis.png", 0.72, 1.78, 5.86, 4.92)

    # Right top: Two failure diagnosis card
    add_card(s5, 6.98, 1.25, 5.80, 1.96, fill_color=WARN_BG, border_color=ORANGE, border_pt=1.0)
    f0_drop = (1 - fail0["models"]["16"]["mse"] / fail0["models"]["2"]["mse"]) * 100
    f1_drop8 = (1 - fail1["models"]["8"]["mse"] / fail1["models"]["2"]["mse"]) * 100
    add_text_block(
        s5,
        7.22,
        1.36,
        5.35,
        1.78,
        "Failure Diagnoses (d = 2 → d = 8 → d = 16)",
        [
            (f"ID {fail0['sample_id']} (shift + narrow)", f"Sparse left-shifted stroke becomes a centered blur at d=2 (MSE {fail0['models']['2']['mse']:.4f}, max err 0.93). d=16 recovers it (−{f0_drop:.1f}%)."),
            (f"ID {fail1['sample_id']} (sharp angles)", f"Crossbar & tail smear into an oval at d=2 (MSE {fail1['models']['2']['mse']:.4f}). d=8 restores structure (−{f1_drop8:.1f}%)."),
        ],
        font_size=10.1,
        heading_color=ORANGE,
        space_after=4.5,
    )

    # Right middle: Downstream evaluation needed
    add_card(s5, 6.98, 3.38, 5.80, 1.48, fill_color=LIGHT_BG, border_color=ACCENT, border_pt=1.0)
    add_text_block(
        s5,
        7.22,
        3.50,
        5.35,
        1.28,
        "To Claim Downstream Utility (Beyond Reconstruction)",
        [
            ("Classification", "Freeze encoder → linear probe / k-NN on labeled splits vs. raw pixels & PCA."),
            ("Retrieval & Clustering", "Measure Precision@k / mAP for neighbors, or ARI / NMI for k-means."),
        ],
        font_size=10.1,
        heading_color=ACCENT,
        space_after=4.0,
    )

    # Right bottom: Limitations
    add_card(s5, 6.98, 5.02, 5.80, 1.83)
    add_text_block(
        s5,
        7.22,
        5.14,
        5.35,
        1.64,
        "Key Limitations & Takeaways",
        [
            ("Protocol", "Single seed (42), 30-epoch budget (still dropping), +20.9% params at d=16."),
            ("Modeling", "MSE blurs uncertain strokes; Sigmoid softens 0/1; flattened MLP loses 2D locality."),
            ("Recommendation", "Use d=8 for compact fidelity (8× smaller); d=2 for 2D inspection only."),
        ],
        font_size=10.1,
        heading_color=NAVY,
        space_after=4.5,
    )

    add_notes(
        s5,
        "Timing: ~1.5 min (total presentation ~8 min, then 8–12 min live/saved-output walkthrough).\n"
        "- Walk through ID 1264 (left-shifted narrow stroke hallucinated as centered blur) and ID 1505 (sharp crossbar smeared into oval).\n"
        "- Explain clearly why pixel MSE alone cannot prove downstream classification or retrieval performance — separate labeled evaluation is required.\n"
        "- Close with honest limitations and recommend d=8 as the best trade-off. Mention results/latent_space_2d.png is ready for Q&A walkthrough."
    )

    prs.save(str(OUT_PPTX))
    print(f"Generated {OUT_PPTX} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    build_slides()
