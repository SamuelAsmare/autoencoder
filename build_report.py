"""Build the 2-page PDF report (`report.pdf`) from saved experiment outputs."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
OUT_PDF = ROOT / "report.pdf"

NAVY = colors.black
SLATE = colors.black
ACCENT = colors.black
LIGHT_BG = colors.white
ALT_ROW = colors.white
BORDER = colors.black
TEXT_DARK = colors.black
MUTED = colors.black
WARN_BG = colors.white
WARN_BORDER = colors.black


def scaled_image(path: Path, max_w: float, max_h: float) -> RLImage:
    """Create a ReportLab Image preserving aspect ratio inside (max_w, max_h)."""
    with Image.open(path) as im:
        w, h = im.size
    ratio = min(max_w / w, max_h / h)
    return RLImage(str(path), width=w * ratio, height=h * ratio)


def build_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "kicker": ParagraphStyle(
            "kicker",
            parent=base["Normal"],
            fontName="Times-Bold",
            fontSize=7.2,
            leading=9,
            textColor=colors.black,
        ),
        "title": ParagraphStyle(
            "title",
            parent=base["Normal"],
            fontName="Times-Bold",
            fontSize=15.0,
            leading=17.5,
            textColor=colors.black,
        ),
        "subtitle": ParagraphStyle(
            "subtitle",
            parent=base["Normal"],
            fontName="Times-Roman",
            fontSize=8.0,
            leading=10.5,
            textColor=colors.black,
        ),
        "h1": ParagraphStyle(
            "h1",
            parent=base["Normal"],
            fontName="Times-Bold",
            fontSize=9.2,
            leading=10.8,
            textColor=NAVY,
            spaceBefore=3,
            spaceAfter=1.5,
        ),
        "body": ParagraphStyle(
            "body",
            parent=base["Normal"],
            fontName="Times-Roman",
            fontSize=7.3,
            leading=8.85,
            textColor=TEXT_DARK,
            alignment=TA_JUSTIFY,
            spaceAfter=1.8,
        ),
        "body_left": ParagraphStyle(
            "body_left",
            parent=base["Normal"],
            fontName="Times-Roman",
            fontSize=7.1,
            leading=8.65,
            textColor=TEXT_DARK,
            alignment=TA_LEFT,
            spaceAfter=1.2,
        ),
        "callout": ParagraphStyle(
            "callout",
            parent=base["Normal"],
            fontName="Times-Roman",
            fontSize=7.0,
            leading=8.55,
            textColor=TEXT_DARK,
        ),
        "caption": ParagraphStyle(
            "caption",
            parent=base["Normal"],
            fontName="Times-Italic",
            fontSize=6.95,
            leading=8.6,
            textColor=MUTED,
            alignment=TA_CENTER,
            spaceBefore=1.5,
            spaceAfter=3.0,
        ),
        "th": ParagraphStyle(
            "th",
            parent=base["Normal"],
            fontName="Times-Bold",
            fontSize=7.1,
            leading=8.5,
            textColor=colors.black,
            alignment=TA_CENTER,
        ),
        "kpi": ParagraphStyle(
            "kpi",
            parent=base["Normal"],
            fontName="Times-Roman",
            fontSize=7.1,
            leading=12.5,
            textColor=TEXT_DARK,
            alignment=TA_CENTER,
        ),
        "td": ParagraphStyle(
            "td",
            parent=base["Normal"],
            fontName="Times-Roman",
            fontSize=7.1,
            leading=8.5,
            textColor=TEXT_DARK,
            alignment=TA_CENTER,
        ),
        "td_left": ParagraphStyle(
            "td_left",
            parent=base["Normal"],
            fontName="Times-Roman",
            fontSize=7.1,
            leading=8.5,
            textColor=TEXT_DARK,
            alignment=TA_LEFT,
        ),
        "footer": ParagraphStyle(
            "footer",
            parent=base["Normal"],
            fontName="Times-Roman",
            fontSize=6.7,
            leading=8.0,
            textColor=MUTED,
        ),
    }


def section_bar(text: str, styles: dict[str, ParagraphStyle]) -> Table:
    t = Table([[Paragraph(text, styles["h1"])]], colWidths=[7.6 * inch])
    t.setStyle(
        TableStyle(
            [
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
                ("LINEBELOW", (0, 0), (-1, -1), 0.75, colors.black),
            ]
        )
    )
    return t


def build_report() -> None:
    with (RESULTS_DIR / "evaluation_summary.json").open("r", encoding="utf-8") as f:
        s = json.load(f)

    styles = build_styles()
    m2, m8, m16 = s["models"]
    cmp = s["comparisons"]
    ds = s["dataset"]
    cfg = s["config"]
    fail0, fail1 = s["failure_details"]
    ref0, ref1 = s["reference_details"]

    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=letter,
        leftMargin=0.45 * inch,
        rightMargin=0.45 * inch,
        topMargin=0.30 * inch,
        bottomMargin=0.38 * inch,
        title="How Small Can the Representation Be? — Digit Autoencoder Report",
    )
    W = 7.6 * inch
    story = []

    # -------------------- PAGE 1 --------------------
    banner = Table(
        [
            [
                Paragraph("LEARNING WITHOUT LABELS", styles["kicker"]),
            ],
            [
                Paragraph("How Small Can the Representation Be?", styles["title"]),
            ],
            [
                Paragraph(
                    "Controlled comparison of 2-, 8-, and 16-dimensional fully connected autoencoders on 8×8 unlabeled handwritten digits  |  PyTorch · CPU · Seed 42",
                    styles["subtitle"],
                ),
            ],
        ],
        colWidths=[W],
    )
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.white),
                ("LINEBELOW", (0, 2), (-1, 2), 1.0, colors.black),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (0, 0), 2),
                ("BOTTOMPADDING", (0, 0), (0, 0), 1),
                ("TOPPADDING", (0, 1), (0, 1), 0),
                ("BOTTOMPADDING", (0, 1), (0, 1), 1),
                ("TOPPADDING", (0, 2), (0, 2), 0),
                ("BOTTOMPADDING", (0, 2), (0, 2), 6),
            ]
        )
    )
    story.append(banner)
    story.append(Spacer(1, 5))

    # Executive Summary strip (3 KPI boxes)
    kpi = Table(
        [
            [
                Paragraph(
                    f"<font size='7.0'><b>d = 2 (32× compression)</b></font><br/>"
                    f"<font size='11.0'><b>{m2['test_mse']:.4f}</b></font> "
                    f"<font size='7.0'>test MSE  |  {m2['total_params']:,} params</font>",
                    styles["kpi"],
                ),
                Paragraph(
                    f"<font size='7.0'><b>d = 8 (8× compression)</b></font><br/>"
                    f"<font size='11.0'><b>{m8['test_mse']:.4f}</b></font> "
                    f"<font size='7.0'>test MSE (−{cmp['d2_to_d8_pct_reduction']:.1f}%)  |  {m8['total_params']:,} params</font>",
                    styles["kpi"],
                ),
                Paragraph(
                    f"<font size='7.0'><b>d = 16 (4× compression)</b></font><br/>"
                    f"<font size='11.0'><b>{m16['test_mse']:.4f}</b></font> "
                    f"<font size='7.0'>test MSE (−{cmp['d2_to_d16_pct_reduction']:.1f}%)  |  {m16['total_params']:,} params</font>",
                    styles["kpi"],
                ),
            ]
        ],
        colWidths=[W / 3.0] * 3,
    )
    kpi.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
                ("BOX", (0, 0), (-1, -1), 0.7, BORDER),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 3.2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
            ]
        )
    )
    story.append(kpi)
    story.append(Spacer(1, 3))

    story.append(
        Paragraph(
            f"<b>Summary.</b> Under identical architecture, preprocessing, optimizer, batch size, shuffle order, and random seed (42), "
            f"widening the autoencoder bottleneck from <b>2 → 8 → 16</b> monotonically reduced held-out test MSE from "
            f"<b>{m2['test_mse']:.6f}</b> to <b>{m8['test_mse']:.6f}</b> (−{cmp['d2_to_d8_pct_reduction']:.1f}%) and "
            f"<b>{m16['test_mse']:.6f}</b> (−{cmp['d8_to_d16_pct_reduction']:.1f}% vs. d=8; −{cmp['d2_to_d16_pct_reduction']:.1f}% overall), "
            f"with strongly diminishing returns after <i>d</i>=8. A 2-dimensional code captures broad ink layout but collapses sharp corners "
            f"and off-center strokes into blurry prototypes; 8 dimensions already preserve most recognizable digit structure.",
            styles["body"],
        )
    )

    # Section 1: Data & Preprocessing
    story.append(section_bar("1. Dataset Verification, Preprocessing &amp; Label-Free Training", styles))
    story.append(
        Paragraph(
            f"<b>Data checks.</b> Programmatic verification in <font name='Times-Roman'>train.py</font> confirmed "
            f"<b>{ds['total_images']:,}</b> rows in <font name='Times-Roman'>digits_autoencoder.csv</font>, each containing metadata "
            f"(<font name='Times-Roman'>sample_id</font> 0–{ds['sample_id_max']}, <font name='Times-Roman'>split</font>) and 64 row-major "
            f"pixel columns (<font name='Times-Roman'>pixel_00</font>–<font name='Times-Roman'>pixel_63</font>) forming an 8×8 image. "
            f"Integrity checks found <b>0 missing values</b>, <b>0 duplicate IDs</b>, exact integer pixels in "
            f"<b>[{ds['raw_pixel_min']}, {ds['raw_pixel_max']}]</b>, and exact split counts: "
            f"<b>train = {ds['split_counts']['train']:,}</b> (weight updates), "
            f"<b>validation = {ds['split_counts']['validation']}</b> (monitoring &amp; checkpoint selection), and "
            f"<b>test = {ds['split_counts']['test']}</b> (final evaluation only; never accessed during training or tuning). "
            f"Each image was cast to <font name='Times-Roman'>float32</font> and divided by 16 to map intensities to "
            f"<b>[{ds['normalized_pixel_min']:.1f}, {ds['normalized_pixel_max']:.1f}]</b> (train pixel mean {ds['train_pixel_mean']:.3f}, std {ds['train_pixel_std']:.3f}).",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "<b>Why digit labels are unnecessary.</b> An autoencoder is <i>self-supervised</i>: the normalized input vector <b>x</b> "
            "serves simultaneously as the encoder input and the decoder's reconstruction target. Minimizing mean squared error "
            "L(<b>x</b>, <b>x'</b>) = (1/64) Σ (x<sub>i</sub> − x'<sub>i</sub>)<sup>2</sup> supplies a differentiable pixel-level error signal that "
            "backpropagates jointly through both decoder and encoder weights, forcing the <i>d</i>-dimensional bottleneck to retain the "
            "most informative variance needed to rebuild the image—without class labels.",
            styles["body"],
        )
    )

    # Section 2: Architecture & Protocol
    story.append(section_bar("2. Architecture, Parameter Counts &amp; Controlled Comparison Protocol", styles))
    arch_data = [
        [
            Paragraph("Model / Component", styles["th"]),
            Paragraph("Layer Pipeline", styles["th"]),
            Paragraph("Code Size", styles["th"]),
            Paragraph("Enc Params", styles["th"]),
            Paragraph("Dec Params", styles["th"]),
            Paragraph("Total Params", styles["th"]),
            Paragraph("Δ vs. d = 2", styles["th"]),
        ],
        [
            Paragraph("<b>AE-2</b> (d = 2)", styles["td"]),
            Paragraph("64 → 32 → 2 → 32 → 64", styles["td"]),
            Paragraph("3.1% (32×)", styles["td"]),
            Paragraph(f"{m2['encoder_params']:,}", styles["td"]),
            Paragraph(f"{m2['decoder_params']:,}", styles["td"]),
            Paragraph(f"<b>{m2['total_params']:,}</b>", styles["td"]),
            Paragraph("baseline", styles["td"]),
        ],
        [
            Paragraph("<b>AE-8</b> (d = 8)", styles["td"]),
            Paragraph("64 → 32 → 8 → 32 → 64", styles["td"]),
            Paragraph("12.5% (8×)", styles["td"]),
            Paragraph(f"{m8['encoder_params']:,}", styles["td"]),
            Paragraph(f"{m8['decoder_params']:,}", styles["td"]),
            Paragraph(f"<b>{m8['total_params']:,}</b>", styles["td"]),
            Paragraph(f"+{cmp['param_delta_d2_to_d8']} (+{cmp['param_delta_d2_to_d8']/m2['total_params']*100:.1f}%)", styles["td"]),
        ],
        [
            Paragraph("<b>AE-16</b> (d = 16)", styles["td"]),
            Paragraph("64 → 32 → 16 → 32 → 64", styles["td"]),
            Paragraph("25.0% (4×)", styles["td"]),
            Paragraph(f"{m16['encoder_params']:,}", styles["td"]),
            Paragraph(f"{m16['decoder_params']:,}", styles["td"]),
            Paragraph(f"<b>{m16['total_params']:,}</b>", styles["td"]),
            Paragraph(f"+{cmp['param_delta_d2_to_d16']} (+{cmp['param_delta_d2_to_d16']/m2['total_params']*100:.1f}%)", styles["td"]),
        ],
    ]
    arch_tbl = Table(arch_data, colWidths=[1.05 * inch, 1.58 * inch, 0.85 * inch, 0.86 * inch, 0.86 * inch, 0.90 * inch, 1.50 * inch])
    arch_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.white),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.white, colors.white]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.black),
                ("LINEBELOW", (0, 0), (-1, 0), 0.9, colors.black),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 2.1),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.1),
            ]
        )
    )
    story.append(arch_tbl)
    story.append(Spacer(1, 3))

    story.append(
        Paragraph(
            "<b>Design rationale &amp; shared settings.</b> All three models use a symmetric fully connected MLP with a 32-unit hidden layer "
            "on both sides (<font name='Times-Roman'>Linear(64,32) → ReLU → Linear(32,d)</font> encoder; "
            "<font name='Times-Roman'>Linear(d,32) → ReLU → Linear(32,64) → Sigmoid</font> decoder). "
            "<b>ReLU</b> provides nonlinear capacity without vanishing gradients in hidden units; the latent layer is kept <b>linear</b> so "
            "coordinates remain unconstrained; <b>Sigmoid</b> maps outputs to (0, 1), matching the normalized pixel range and ensuring valid "
            "fixed-scale grayscale rendering. Total parameters follow 4,224 + 65<i>d</i>—because widening <i>d</i> also adds 65 weights per "
            "dimension (encoder projection + decoder input), performance gains reflect both <i>latent bandwidth</i> and a modest <i>capacity increase</i> "
            "(+20.9% parameters from <i>d</i>=2 to <i>d</i>=16). Training uses exact dataset-level MSE loss (averaging squared errors over all images "
            "and 64 pixels), <b>Adam (lr = 0.005)</b>, batch size <b>64</b>, <b>30 epochs</b> from scratch, and seed <b>42</b> with a dedicated "
            "<font name='Times-Roman'>torch.Generator().manual_seed(42)</font> so every model receives the exact same mini-batch shuffle order. "
            "The learning rate (0.005) was selected uniformly from {0.001, 0.002, 0.003, 0.005} using <b>validation loss only</b> "
            "(at lr=0.001, <i>d</i>=16 remained under-converged at 0.0366 vs. <i>d</i>=8 at 0.0355 after 30 epochs) before freezing the setup "
            "and evaluating the test split. Each checkpoint was selected strictly by lowest validation MSE (earliest epoch on ties).",
            styles["body"],
        )
    )

    # Section 3: Training Curves & Quantitative Test Results
    story.append(section_bar("3. Training Curves &amp; Held-Out Test Reconstruction Metrics", styles))
    story.append(scaled_image(RESULTS_DIR / "training_curves.png", max_w=W, max_h=1.38 * inch))
    story.append(
        Paragraph(
            "<b>Figure 1.</b> Training (solid) and validation (dashed) exact MSE across 30 epochs on identical mini-batch order (seed 42). "
            "Gold stars mark each model's selected lowest-validation-loss checkpoint; all three hit their minimum at epoch 30 with small train–val gaps.",
            styles["caption"],
        )
    )

    res_data = [
        [
            Paragraph("Model", styles["th"]),
            Paragraph("Best Ep", styles["th"]),
            Paragraph("Best Val MSE", styles["th"]),
            Paragraph("Test MSE<br/>(norm [0,1])", styles["th"]),
            Paragraph("Test RMSE<br/>(0–16 px)", styles["th"]),
            Paragraph("Median Img<br/>MSE", styles["th"]),
            Paragraph("Std / P95<br/>Img MSE", styles["th"]),
            Paragraph("Max Img<br/>MSE", styles["th"]),
            Paragraph("Δ Test MSE<br/>vs. d = 2", styles["th"]),
        ],
        [
            Paragraph("<b>d = 2</b>", styles["td"]),
            Paragraph(f"{m2['best_epoch']}", styles["td"]),
            Paragraph(f"{m2['best_val_mse']:.6f}", styles["td"]),
            Paragraph(f"<b>{m2['test_mse']:.6f}</b>", styles["td"]),
            Paragraph(f"{m2['test_rmse_raw_0_16']:.3f}", styles["td"]),
            Paragraph(f"{m2['per_image_mse_median']:.6f}", styles["td"]),
            Paragraph(f"{m2['per_image_mse_std']:.4f} / {m2['per_image_mse_p95']:.4f}", styles["td"]),
            Paragraph(f"{m2['per_image_mse_max']:.6f}", styles["td"]),
            Paragraph("—", styles["td"]),
        ],
        [
            Paragraph("<b>d = 8</b>", styles["td"]),
            Paragraph(f"{m8['best_epoch']}", styles["td"]),
            Paragraph(f"{m8['best_val_mse']:.6f}", styles["td"]),
            Paragraph(f"<b>{m8['test_mse']:.6f}</b>", styles["td"]),
            Paragraph(f"{m8['test_rmse_raw_0_16']:.3f}", styles["td"]),
            Paragraph(f"{m8['per_image_mse_median']:.6f}", styles["td"]),
            Paragraph(f"{m8['per_image_mse_std']:.4f} / {m8['per_image_mse_p95']:.4f}", styles["td"]),
            Paragraph(f"{m8['per_image_mse_max']:.6f}", styles["td"]),
            Paragraph(f"−{cmp['d2_to_d8_pct_reduction']:.1f}%", styles["td"]),
        ],
        [
            Paragraph("<b>d = 16</b>", styles["td"]),
            Paragraph(f"{m16['best_epoch']}", styles["td"]),
            Paragraph(f"{m16['best_val_mse']:.6f}", styles["td"]),
            Paragraph(f"<b>{m16['test_mse']:.6f}</b>", styles["td"]),
            Paragraph(f"{m16['test_rmse_raw_0_16']:.3f}", styles["td"]),
            Paragraph(f"{m16['per_image_mse_median']:.6f}", styles["td"]),
            Paragraph(f"{m16['per_image_mse_std']:.4f} / {m16['per_image_mse_p95']:.4f}", styles["td"]),
            Paragraph(f"{m16['per_image_mse_max']:.6f}", styles["td"]),
            Paragraph(f"−{cmp['d2_to_d16_pct_reduction']:.1f}%", styles["td"]),
        ],
    ]
    res_tbl = Table(res_data, colWidths=[0.58 * inch, 0.52 * inch, 0.85 * inch, 0.88 * inch, 0.78 * inch, 0.86 * inch, 1.25 * inch, 0.88 * inch, 1.00 * inch])
    res_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.white),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.white, colors.white]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.black),
                ("LINEBELOW", (0, 0), (-1, 0), 0.9, colors.black),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 2.0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.0),
            ]
        )
    )
    story.append(res_tbl)
    story.append(Spacer(1, 3))

    story.append(scaled_image(RESULTS_DIR / "test_mse.png", max_w=W, max_h=1.48 * inch))
    story.append(
        Paragraph(
            "<b>Figure 2.</b> (a) Best validation MSE vs. held-out test MSE across 270 images × 64 pixels. "
            "(b) Per-image test MSE distribution; triangle and square highlight the two worst <i>d</i>=2 test failures (IDs 1264 and 1505) across all models.",
            styles["caption"],
        )
    )

    story.append(
        Paragraph(
            f"<b>Did a larger latent dimension improve held-out reconstruction?</b> <b>Yes, monotonically in aggregate—with diminishing returns.</b> "
            f"Moving from 2 → 8 dimensions cut test MSE by <b>{cmp['d2_to_d8_abs_reduction']:.6f}</b> (−{cmp['d2_to_d8_pct_reduction']:.1f}%, "
            f"reducing average pixel error from {m2['test_rmse_raw_0_16']:.2f} to {m8['test_rmse_raw_0_16']:.2f} gray levels on the 0–16 scale) for only "
            f"+{cmp['param_delta_d2_to_d8']} parameters (+9.0%). Doubling again from 8 → 16 cut test MSE by a smaller "
            f"<b>{cmp['d8_to_d16_abs_reduction']:.6f}</b> (−{cmp['d8_to_d16_pct_reduction']:.1f}%, to {m16['test_rmse_raw_0_16']:.2f} gray levels) for "
            f"+{cmp['param_delta_d8_to_d16']} parameters (+11.0%). Close validation–test alignment (test slightly lower than validation by 0.0008–0.0033) "
            f"confirms the gains generalize rather than memorizing the training split.",
            styles["body"],
        )
    )

    # -------------------- PAGE 2 --------------------
    story.append(PageBreak())

    story.append(section_bar("4. Held-Out Reconstructions &amp; Two Failure Analyses (Fixed Grayscale [0, 1])", styles))

    # Side-by-side image table on Page 2: left = reference reconstructions, right = failure analysis
    ref_img = scaled_image(RESULTS_DIR / "reference_reconstructions.png", max_w=3.55 * inch, max_h=2.12 * inch)
    fail_img = scaled_image(RESULTS_DIR / "failure_analysis.png", max_w=3.92 * inch, max_h=2.38 * inch)
    imgs_tbl = Table(
        [
            [ref_img, fail_img],
            [
                Paragraph(
                    f"<b>Figure 3.</b> Fixed reference test IDs <b>{ref0['sample_id']}</b> and <b>{ref1['sample_id']}</b> "
                    f"(two smallest test IDs) reconstructed by all three models on identical grayscale [0, 1].",
                    styles["caption"],
                ),
                Paragraph(
                    f"<b>Figure 4.</b> Two highest per-image MSE test examples under <i>d</i>=2 "
                    f"(IDs <b>{fail0['sample_id']}</b> and <b>{fail1['sample_id']}</b>), with absolute pixel error maps |x − x'| on [0, 1].",
                    styles["caption"],
                ),
            ],
        ],
        colWidths=[3.62 * inch, 3.98 * inch],
    )
    imgs_tbl.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, 0), "MIDDLE"),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("LEFTPADDING", (0, 0), (-1, -1), 2),
                ("RIGHTPADDING", (0, 0), (-1, -1), 2),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
            ]
        )
    )
    story.append(imgs_tbl)
    story.append(Spacer(1, 3))

    story.append(
        Paragraph(
            f"<b>Fixed reference images (what smaller codes preserve vs. lose).</b> Test ID <b>{ref0['sample_id']}</b> has curved upper and lower "
            f"loops with a bright right-side descending stroke. At <i>d</i>=2 (MSE {ref0['models']['2']['mse']:.4f}), the model keeps the global vertical "
            f"span and rough brightness balance, but washes out the crisp upper-left border and blurs the middle cavity into gray; "
            f"<i>d</i>=8 ({ref0['models']['8']['mse']:.4f}) restores the sharp curve contrast, and <i>d</i>=16 ({ref0['models']['16']['mse']:.4f}) "
            f"refines stroke thickness and dark background edges. Test ID <b>{ref1['sample_id']}</b> exhibits sharp horizontal top/bottom bars and a deep "
            f"left-side gap. Even at <i>d</i>=2 ({ref1['models']['2']['mse']:.4f}) it is roughly recognizable, showing that a common centered shape fits "
            f"the 2D manifold well—though its sharp contrast blurs slightly. Remarkably, <i>d</i>=8 ({ref1['models']['8']['mse']:.4f}) beats "
            f"<i>d</i>=16 ({ref1['models']['16']['mse']:.4f}) on ID {ref1['sample_id']}, illustrating that <b>aggregate MSE improvement does not guarantee "
            f"monotonic improvement on every individual image</b>.",
            styles["body"],
        )
    )

    # Two Failure Analyses side-by-side cards
    f0_drop_8 = (1 - fail0["models"]["8"]["mse"] / fail0["models"]["2"]["mse"]) * 100
    f0_drop_16 = (1 - fail0["models"]["16"]["mse"] / fail0["models"]["2"]["mse"]) * 100
    f1_drop_8 = (1 - fail1["models"]["8"]["mse"] / fail1["models"]["2"]["mse"]) * 100
    f1_drop_16 = (1 - fail1["models"]["16"]["mse"] / fail1["models"]["2"]["mse"]) * 100

    fail_cards = Table(
        [
            [
                Paragraph(
                    f"<b>Failure Analysis 1 — Test ID {fail0['sample_id']} (Worst d = 2 MSE: {fail0['models']['2']['mse']:.4f})</b><br/>"
                    f"<b>Shape &amp; stats:</b> Sparse ({fail0['active_pixels_gt_0_5']}/64 pixels &gt; 0.5; mean intensity {fail0['mean_intensity']:.3f}), "
                    f"unusually narrow, and strongly <b>shifted left</b> with a completely empty right side.<br/>"
                    f"<b>What fails at d = 2:</b> Lacking coordinates for horizontal shift and narrow stroke width, AE-2 outputs a centered, wide blur—"
                    f"missing the bright upper-left hook while hallucinating phantom ink down the center-right "
                    f"(max |error| = <b>{fail0['models']['2']['max_abs_error']:.2f}</b> at row {fail0['models']['2']['worst_pixel_rc'][0]}, "
                    f"col {fail0['models']['2']['worst_pixel_rc'][1]}).<br/>"
                    f"<b>Across bottlenecks:</b> d = 8 partially shifts ink left (MSE {fail0['models']['8']['mse']:.4f}, <b>−{f0_drop_8:.1f}%</b>) "
                    f"but retains faint center-right error; d = 16 recovers the narrow left-shifted stroke cleanly "
                    f"(MSE {fail0['models']['16']['mse']:.4f}, <b>−{f0_drop_16:.1f}%</b> vs. d = 2; max |err| {fail0['models']['16']['max_abs_error']:.2f}).",
                    styles["callout"],
                ),
                Paragraph(
                    f"<b>Failure Analysis 2 — Test ID {fail1['sample_id']} (2nd-Worst d = 2 MSE: {fail1['models']['2']['mse']:.4f})</b><br/>"
                    f"<b>Shape &amp; stats:</b> Bright, angular geometry ({fail1['active_pixels_gt_0_5']}/64 pixels &gt; 0.5; mean intensity {fail1['mean_intensity']:.3f}) "
                    f"with a crisp horizontal crossbar, sharp upper-left diagonal corner, right vertical stem, and small bottom-right tail.<br/>"
                    f"<b>What fails at d = 2:</b> AE-2 collapses the sharp T-junction and right stem into a rounded, smeared oval—"
                    f"losing the dark gap below the crossbar and erasing the bright bottom-right tail "
                    f"(max |error| = <b>{fail1['models']['2']['max_abs_error']:.2f}</b> at row {fail1['models']['2']['worst_pixel_rc'][0]}, "
                    f"col {fail1['models']['2']['worst_pixel_rc'][1]}).<br/>"
                    f"<b>Across bottlenecks:</b> Just adding 6 latent dimensions yields a dramatic recovery: d = 8 restores the crossbar and stem "
                    f"(MSE {fail1['models']['8']['mse']:.4f}, <b>−{f1_drop_8:.1f}%</b>, max |err| {fail1['models']['8']['max_abs_error']:.2f}). "
                    f"d = 16 sharpens background contrast further (MSE {fail1['models']['16']['mse']:.4f}, <b>−{f1_drop_16:.1f}%</b> vs. d = 2).",
                    styles["callout"],
                ),
            ]
        ],
        colWidths=[W / 2.0 - 0.04 * inch, W / 2.0 - 0.04 * inch],
    )
    fail_cards.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), WARN_BG),
                ("BOX", (0, 0), (0, 0), 0.75, WARN_BORDER),
                ("BOX", (1, 0), (1, 0), 0.75, WARN_BORDER),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    story.append(fail_cards)
    story.append(Spacer(1, 5))

    # Bonus unsupervised 2D latent inspection alongside interpretation
    story.append(section_bar("5. Unsupervised Latent Space Inspection &amp; Evidence for Downstream Tasks", styles))
    latent_row = Table(
        [
            [
                scaled_image(RESULTS_DIR / "latent_space_2d.png", max_w=2.90 * inch, max_h=1.74 * inch),
                Paragraph(
                    "<b>What the 2D latent plot shows (Figure 5).</b> Without digit labels, encoding the 270 test images into "
                    "(<i>z</i><sub>1</sub>, <i>z</i><sub>2</sub>) reveals structured density regions rather than a uniform cloud—yet "
                    "coloring by mean pixel intensity (ink density) shows that brightness alone does not separate the space. "
                    "Notably, <b>both worst failure cases (IDs 1264 and 1505) sit inside populated interior regions</b> rather than "
                    "isolated far corners: because 2 coordinates cannot segregate rare off-center or sharp-cornered shapes from "
                    "common ones, their codes collide with neighbors and the decoder emits an averaged prototype.<br/><br/>"
                    "<b>What separate evaluation is needed for downstream claims.</b> Low reconstruction MSE proves only that the "
                    "decoder recovers pixels—it does <i>not</i> prove that latent vectors are useful for semantic tasks. To claim "
                    "downstream utility, we would freeze the trained encoder (preventing target leakage into weights) and run "
                    "separate labeled evaluations on the fixed train/validation/test splits:<br/>"
                    "• <b>Classification:</b> Train a simple linear probe (logistic regression) or <i>k</i>-NN classifier on frozen "
                    "latent vectors using training labels; compare test accuracy and macro-F1 against raw 64-pixel and PCA baselines.<br/>"
                    "• <b>Retrieval:</b> Rank test or training neighbors by cosine/Euclidean distance in latent space and measure "
                    "Precision@<i>k</i>, Recall@<i>k</i>, or mAP against true class relevance.<br/>"
                    "• <b>Clustering:</b> Run <i>k</i>-means (<i>k</i>=10) on latent codes and evaluate ARI/NMI against hidden ground-truth labels.",
                    styles["body_left"],
                ),
            ],
            [
                Paragraph(
                    "<b>Figure 5.</b> Held-out 2D latent codes (no digit labels used), colored by ink density. "
                    "Ref. IDs (blue) and worst <i>d</i>=2 failures (orange) are circled.",
                    styles["caption"],
                ),
                Spacer(1, 1),
            ],
        ],
        colWidths=[3.30 * inch, 4.30 * inch],
    )
    latent_row.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("SPAN", (1, 0), (1, 1)),
                ("ALIGN", (0, 0), (0, 1), "CENTER"),
                ("LEFTPADDING", (0, 0), (0, 1), 0),
                ("RIGHTPADDING", (0, 0), (0, 1), 6),
                ("LEFTPADDING", (1, 0), (1, 1), 4),
                ("RIGHTPADDING", (1, 0), (1, 1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 1),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
            ]
        )
    )
    story.append(latent_row)
    story.append(Spacer(1, 2))

    # Section 6: Limitations & Reproducibility
    story.append(section_bar("6. Limitations, Reproducibility &amp; Disclosures", styles))
    lim_tbl = Table(
        [
            [
                Paragraph(
                    "<b>Key Limitations</b><br/>"
                    "• <b>Single seed (42):</b> One run per dimension cannot quantify variance across random initializations or batch orders.<br/>"
                    "• <b>30-epoch budget:</b> All three models reached best validation MSE at epoch 30, indicating additional epochs would likely lower MSE further.<br/>"
                    "• <b>Confounded capacity:</b> Widening <i>d</i> from 2→16 also adds 910 trainable parameters (+20.9%), so improvements combine bottleneck width and network capacity.<br/>"
                    "• <b>MSE &amp; Sigmoid bias:</b> Pixel-wise MSE blurs uncertain strokes toward the mean and ignores perceptual similarity; Sigmoid saturates smoothly near 0 and 1, making pure black/white corners slightly harder to hit.<br/>"
                    "• <b>MLP spatial blindness:</b> Flattening 8×8 images discards 2D locality—shifts like ID 1264 force the dense layer to relearn separate weights per position (unlike CNNs).",
                    styles["body_left"],
                ),
                Paragraph(
                    "<b>Practical Takeaway</b><br/>"
                    f"For 8×8 unlabeled digits, <b><i>d</i> = 8</b> offers the strongest compression–quality trade-off: an 8× reduction "
                    f"from 64 pixels that captures <b>{cmp['d2_to_d8_abs_reduction']/cmp['d2_to_d16_abs_reduction']*100:.1f}%</b> of the total MSE improvement achieved by <i>d</i>=16 "
                    f"({cmp['d2_to_d8_abs_reduction']:.4f} of {cmp['d2_to_d16_abs_reduction']:.4f}). <i>d</i>=2 is best reserved for "
                    "2D visual exploration, while <i>d</i>=16 mainly polishes thin strokes, sharp corners, and rare spatial shifts.<br/><br/>"
                    "<b>Reproducibility &amp; Environment</b><br/>"
                    f"Python 3.14 · PyTorch {cfg['torch_version']} · NumPy {cfg['numpy_version']} · Matplotlib {s['matplotlib_version']} · CPU deterministic mode.<br/>"
                    "Commands: <font name='Times-Roman'>python train.py</font> then <font name='Times-Roman'>python evaluate.py</font> (full logs in <font name='Times-Roman'>results/</font>, checkpoints in <font name='Times-Roman'>models/</font>).",
                    styles["body_left"],
                ),
            ]
        ],
        colWidths=[W * 0.56, W * 0.44],
    )
    lim_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
                ("BOX", (0, 0), (-1, -1), 0.6, BORDER),
                ("LINEBEFORE", (1, 0), (1, 0), 0.5, BORDER),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    story.append(lim_tbl)
    story.append(Spacer(1, 5))

    story.append(
        Paragraph(
            "<b>References &amp; Disclosure.</b> "
            "[1] scikit-learn Optical Recognition of Handwritten Digits dataset (<font name='Times-Roman'>load_digits</font>, Alpaydin &amp; Kaynak, 1998). "
            "[2] PyTorch Official Optimization Tutorial (<i>pytorch.org/tutorials</i>). "
            "[3] Course lecture: <i>Learning Without Labels — Autoencoders and Representation Learning</i> (Birhane Gulilat, Dec 2026). "
            "<b>AI Assistance Disclosure:</b> An AI coding assistant (Antigravity / Gemini) was used to help implement the PyTorch training/evaluation scripts, "
            "generate figures, and format this report and accompanying slides. All reported metrics, checkpoints, and visual diagnostics were produced by "
            "executing the submitted reproducible code on the supplied <font name='Times-Roman'>digits_autoencoder.csv</font> dataset.",
            ParagraphStyle("refs", parent=styles["body_left"], fontSize=6.85, leading=8.9, textColor=MUTED),
        )
    )

    doc.build(story)
    print(f"Generated {OUT_PDF}")


if __name__ == "__main__":
    build_report()
