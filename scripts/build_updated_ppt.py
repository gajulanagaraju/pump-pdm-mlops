"""Build Parinitha's updated PowerPoint deck using Programmed's exact slide master.

Uses `docs/templates/Check_In_6_Dec_9.pptx` as the base template so all corporate
Programmed branding, slide masters, logos, and closing page are preserved 100%,
while incorporating all production MLOps, correlation, Google Colab GPU, holdout,
live console, drift monitoring, and real-SCADA onboarding updates.
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(r"R:\vashista\pump-pdm-mlops")
TEMPLATE = ROOT / "docs" / "templates" / "Check_In_6_Dec_9.pptx"
ASSETS = ROOT / "video" / "assets"
OUT_PPTX = ROOT / "docs" / "Pump_Failure_Prediction_Update_Dec_28_MLOps.pptx"

# Brand-aligned clean accents (high readability on Programmed light canvas)
NAVY = RGBColor(0x0F, 0x29, 0x4A)
BLUE = RGBColor(0x1D, 0x4E, 0xD8)
TEAL = RGBColor(0x0F, 0x76, 0x6E)
GREEN = RGBColor(0x05, 0x96, 0x69)
AMBER = RGBColor(0xB4, 0x53, 0x09)
RED = RGBColor(0xB9, 0x1C, 0x1C)
SLATE = RGBColor(0x33, 0x41, 0x55)
MUTED = RGBColor(0x64, 0x74, 0x8B)
CARD_BG = RGBColor(0xF1, 0xF5, 0xF9)
CARD_BORDER = RGBColor(0xCB, 0xD5, 0xE1)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
SOFT_GREEN_BG = RGBColor(0xEC, 0xFD, 0xF5)
SOFT_BLUE_BG = RGBColor(0xEF, 0xF6, 0xFF)
SOFT_RED_BG = RGBColor(0xFE, 0xF2, 0xF2)


def clear_all_slides(prs: Presentation) -> None:
    """Remove existing slides while keeping the corporate slide master & layouts intact."""
    xml_slides = prs.slides._sldIdLst
    for sldId in list(xml_slides):
        rId = sldId.rId
        prs.part.drop_rel(rId)
        xml_slides.remove(sldId)


def set_bullets(tf, heading: str | None, items: list[str], font_size: float = 13.5, heading_color: RGBColor = NAVY) -> None:
    tf.clear()
    tf.word_wrap = True
    first = True
    if heading:
        p = tf.paragraphs[0]
        r = p.add_run()
        r.text = heading
        r.font.bold = True
        r.font.size = Pt(font_size + 2)
        r.font.color.rgb = heading_color
        p.space_after = Pt(6)
        first = False

    for item in items:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        r = p.add_run()
        r.text = f"•  {item}"
        r.font.size = Pt(font_size)
        r.font.color.rgb = SLATE
        p.space_after = Pt(5)


def add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str,
    body_lines: list[str],
    accent: RGBColor = NAVY,
    bg: RGBColor = CARD_BG,
    title_size: float = 13.5,
    body_size: float = 11.5,
) -> None:
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.fill.solid()
    box.fill.fore_color.rgb = bg
    box.line.color.rgb = CARD_BORDER
    box.line.width = Pt(1.0)

    # Top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.14), Inches(top + 0.14), Inches(width - 0.28), Inches(height - 0.22))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    r0 = p0.add_run()
    r0.text = title
    r0.font.bold = True
    r0.font.size = Pt(title_size)
    r0.font.color.rgb = accent
    p0.space_after = Pt(5)

    for line in body_lines:
        p = tf.add_paragraph()
        r = p.add_run()
        r.text = line
        r.font.size = Pt(body_size)
        r.font.color.rgb = SLATE
        p.space_after = Pt(3.5)


def add_subtitle_bar(slide, text: str, top: float = 1.48) -> None:
    tb = slide.shapes.add_textbox(Inches(0.40), Inches(top), Inches(12.50), Inches(0.45))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = text
    r.font.size = Pt(14)
    r.font.color.rgb = MUTED


def add_picture_fit(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float) -> None:
    """Insert image scaled proportionally to fit cleanly inside (max_w, max_h)."""
    from PIL import Image

    with Image.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / max(ih, 1)
    if max_w / max_h > aspect:
        h = max_h
        w = h * aspect
    else:
        w = max_w
        h = w / aspect
    x = left + (max_w - w) / 2.0
    y = top + (max_h - h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def style_table(table, col_widths: list[float], font_size: float = 11.5) -> None:
    for idx, w in enumerate(col_widths):
        table.columns[idx].width = Inches(w)

    for r_idx, row in enumerate(table.rows):
        for c_idx, cell in enumerate(row.cells):
            cell.vertical_anchor = 3  # middle
            cell.fill.solid()
            if r_idx == 0:
                cell.fill.fore_color.rgb = NAVY
            elif r_idx % 2 == 1:
                cell.fill.fore_color.rgb = WHITE
            else:
                cell.fill.fore_color.rgb = CARD_BG

            for p in cell.text_frame.paragraphs:
                p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
                for run in p.runs:
                    run.font.size = Pt(font_size)
                    if r_idx == 0:
                        run.font.bold = True
                        run.font.color.rgb = WHITE
                    else:
                        run.font.color.rgb = SLATE


def get_body_placeholders(slide) -> tuple[object | None, list[object]]:
    """Return (subtitle_placeholder_or_None, column_placeholders_sorted_left_to_right)."""
    body = [
        sh
        for sh in slide.placeholders
        if sh.placeholder_format.idx not in (0, 10, 11, 12) and sh != slide.shapes.title
        and sh.height.inches > 0.45 and sh.width.inches > 1.5
    ]
    # Subtitle bar sits above y=2.1 in and spans wide (> 9 in)
    sub = None
    cols = []
    for sh in body:
        if sh.top.inches < 2.2 and sh.width.inches > 9.0 and sh.height.inches < 1.2:
            sub = sh
        else:
            cols.append(sh)
    cols.sort(key=lambda s: s.left)
    return sub, cols


def build_deck() -> Path:
    prs = Presentation(str(TEMPLATE))
    clear_all_slides(prs)

    L_TITLE = prs.slide_layouts[1]      # Title slide B
    L_CONTENT = prs.slide_layouts[28]   # Title and Content
    L_TWO_COL = prs.slide_layouts[29]   # Two column content
    L_THREE_COL = prs.slide_layouts[30] # Three column content
    L_BACK = prs.slide_layouts[44]      # Back Page B
    L_TITLE_ONLY = prs.slide_layouts[46]# Title Only

    # ------------------------------------------------------------------
    # SLIDE 1: Title Slide
    # ------------------------------------------------------------------
    s1 = prs.slides.add_slide(L_TITLE)
    for sh in s1.shapes:
        if sh.name.startswith("Title"):
            sh.text_frame.text = "AI in Predictive Maintenance"
        elif sh.name.startswith("Subtitle"):
            sh.text_frame.text = "Production MLOps & GPU Update  |  Parinitha Gurram  |  28 December 2026"

    # ------------------------------------------------------------------
    # SLIDE 2: What's New Since Check-In 6 (Weeks 12-14)
    # ------------------------------------------------------------------
    s2 = prs.slides.add_slide(L_TWO_COL)
    s2.shapes.title.text = "Progress Since Check-In 6: Production MLOps Upgrade"
    sub2, cols2 = get_body_placeholders(s2)
    if sub2 is not None:
        sub2.text_frame.text = (
            "Moved from offline baseline scripts (train.py) to a verified, end-to-end MLOps platform with Google GPU acceleration."
        )
    set_bullets(
        cols2[0].text_frame,
        "ML Engineering & Google Colab GPU",
        [
            "Built unified offline/online feature engine (132 features + physics ratios) with verified zero training-serving skew.",
            "Added Optuna hyperparameter tuning + Platt probability calibration (fixes LogReg 0/1 score jumps; Brier 0.0005).",
            "Unlocked Google Colab NVIDIA T4/L4 GPU training: CUDA XGBoost, PyTorch TransformerFusionLite & normal-only LSTM-Autoencoder.",
            "Added automated Correlation & Granger Causality engine proving which failure modes work on flow-only pumps.",
            "Packaged into GitHub (gajulanagaraju/pump-pdm-mlops) with automated pytest leakage & API CI.",
        ],
        font_size=13,
        heading_color=NAVY,
    )
    set_bullets(
        cols2[1].text_frame,
        "Live Serving, Explainability & Drift MLOps",
        [
            "Upgraded FastAPI + WebSocket Live Operations Console with one-click Replay, Drift Check & Operator Ack.",
            "Added SHAP / sensor attribution mapping every alert directly to FM-01..FM-08 maintenance inspection playbooks.",
            "Implemented 4-state alert machine (NORMAL → WATCH → WARNING → ALERT) with k=2 consecutive persistence.",
            "Built Statistical Drift Monitor (PSI, KS-test, Wasserstein, missingness) pushing live gauges to Prometheus & Grafana.",
            "Replaced manual CSV/Excel tracking with MLflow experiment tracking + local Docker Compose MLOps stack.",
        ],
        font_size=13,
        heading_color=TEAL,
    )

    # ------------------------------------------------------------------
    # SLIDE 3: End-to-End 6-Block Production Architecture
    # ------------------------------------------------------------------
    s3 = prs.slides.add_slide(L_TITLE_ONLY)
    s3.shapes.title.text = "End-to-End Production MLOps Architecture"
    add_subtitle_bar(s3, "Six modular, 100% open-source blocks bridging Google Colab GPU bursts and local real-time serving.")

    blocks = [
        ("1. Telemetry & Synthetic Fleet", [
            "• 1-min SCADA ticks or synthetic Parquet",
            "• 10 pumps × 60 days (864k rows/mode)",
            "• All 8 FMs + stops, dropouts & freezes",
            "• Tools: Parquet, Redpanda (Kafka API)",
        ], BLUE),
        ("2. Quality & Unified Features", [
            "• Physical bounds & frozen-sensor flags",
            "• 60m window, 6h trend, 24h causal base_z",
            "• Physics: head_delta, hyd_eff_proxy",
            "• Verified offline == online parity",
        ], NAVY),
        ("3. Correlation & Causality", [
            "• Normal vs. Fault Spearman regime shift",
            "• Lagged CCF precursor lead times",
            "• Granger causality F-test & VIF",
            "• Flow-only site feasibility scoring",
        ], TEAL),
        ("4. Google Colab GPU Training", [
            "• Pump-rotation CV + Holdout P-01",
            "• Optuna HPO + Platt calibration",
            "• CUDA XGBoost + PyTorch Transformer",
            "• Normal-only IForest & LSTM-AE",
        ], GREEN),
        ("5. FastAPI + SHAP Serving", [
            "• <10ms inference + WebSocket console",
            "• SHAP drivers → FM-01..FM-08 playbooks",
            "• NORMAL→WATCH→WARNING→ALERT",
            "• k=2 persistence + Operator Ack",
        ], AMBER),
        ("6. MLOps, Drift & Retraining", [
            "• MLflow tracking & Champion registry",
            "• PSI, KS & Wasserstein drift monitor",
            "• Prometheus + Grafana dashboards",
            "• Auto-retrain policy on drift alert",
        ], RED),
    ]
    for idx, (title, lines, col) in enumerate(blocks):
        r, c = divmod(idx, 3)
        add_card(s3, 0.40 + c * 4.25, 2.05 + r * 2.45, 4.02, 2.22, title, lines, accent=col, body_size=11.5)

    # ------------------------------------------------------------------
    # SLIDE 4: Correlation Establishment & Site Feasibility (Real Charts)
    # ------------------------------------------------------------------
    s4 = prs.slides.add_slide(L_TITLE_ONLY)
    s4.shapes.title.text = "Correlation Analysis & Programmed Site Sensor Feasibility"
    add_subtitle_bar(s4, "Real Colab GPU correlation runs prove which failure modes work on flow-only sites vs. where vibration retrofits are required.")

    corr_items = [
        ("FM-01 Cavitation — Flow-Only: 24.5% (FEASIBLE)", ASSETS / "fm01_corr.png", GREEN, SOFT_GREEN_BG,
         "vibration (+0.794) & suction (-0.609), 120m lead (Granger p=0). Regime shift: suction↔discharge jumps -0.19 → +0.71 (0.893)."),
        ("FM-06 Blockage — Flow-Only: 57.4% (HIGH)", ASSETS / "fm06_corr.png", BLUE, SOFT_BLUE_BG,
         "suction (-0.620), discharge (+0.565), flow (-0.452), 120m lead. Strong hydraulic signature—ideal for immediate flow-only deployment."),
        ("FM-03 Bearing — Flow-Only: 3.6% (NEEDS RETROFIT)", ASSETS / "fm03_corr.png", RED, SOFT_RED_BG,
         "vib_axial (+0.893), vibration (+0.892), bearing_temp (+0.739). Proves clip-on vibration/temp sensors are essential for bearing faults."),
    ]
    for idx, (cap, img_p, col, bg, note) in enumerate(corr_items):
        x = 0.40 + idx * 4.25
        add_card(s4, x, 2.05, 4.02, 4.78, cap, [], accent=col, bg=bg, title_size=11.5)
        if img_p.exists():
            add_picture_fit(s4, img_p, x + 0.08, 2.58, 3.86, 2.85)
        tb = s4.shapes.add_textbox(Inches(x + 0.14), Inches(5.52), Inches(3.74), Inches(1.20))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        r = p.add_run()
        r.text = note
        r.font.size = Pt(10.5)
        r.font.color.rgb = SLATE

    # ------------------------------------------------------------------
    # SLIDE 5: Verified Colab GPU Results Table
    # ------------------------------------------------------------------
    s5 = prs.slides.add_slide(L_TITLE_ONLY)
    s5.shapes.title.text = "Verified Colab GPU Results (FM-01 Cavitation, 60-Min Horizon)"
    add_subtitle_bar(s5, "10 pumps × 60 days · Leakage-guarded 5-round pump rotation + strictly untouched Holdout P-01 · Platt calibrated + k=2 persistence.")

    rows_data = [
        ["Sensor Profile / Model", "Features", "CV Caught", "CV Avg Lead", "CV FA / Pump-Wk", "Holdout P-01 Caught", "Holdout Event F1"],
        ["Full 9-Sensor (Champion RF)", "132", "33 / 33 (100%)", "64.0 min", "0.039", "5 / 5 (100%, 46m lead)", "1.000 (0 FA)"],
        ["Site Flow-Only (3 Sensors!)", "72", "33 / 33 (100%)", "61.5 min", "0.000", "5 / 5 (100%, 60m lead)", "1.000 (0 FA)"],
        ["XGBoost CUDA (Optuna 25t)", "132", "Window F1: 0.846", "PR-AUC: 0.893", "Brier: 0.00057", "Calibrated (Platt)", "GPU 5x–15x faster"],
        ["LogReg (Clipped + Calibrated)", "132", "Window F1: 0.843", "PR-AUC: 0.950", "Brier: 0.00050", "Stable thresholds", "Fixed 0/1 jumps"],
        ["PyTorch TransformerFusionLite", "60×9 seq", "Recall: 81.8%", "Window F1: 0.616", "Brier: 0.00148", "Trained on Colab GPU", "FP16 AMP enabled"],
    ]
    tbl_shape = s5.shapes.add_table(len(rows_data), 7, Inches(0.40), Inches(2.05), Inches(12.50), Inches(3.20))
    tbl = tbl_shape.table
    for r_i, row in enumerate(rows_data):
        for c_i, val in enumerate(row):
            tbl.cell(r_i, c_i).text = val
    style_table(tbl, [2.75, 1.05, 1.85, 1.55, 1.65, 2.15, 1.50], font_size=11)

    add_card(
        s5, 0.40, 5.45, 12.50, 1.35,
        "Key Engineering Takeaway",
        [
            "• Even with Programmed's 3-sensor site profile (flow, discharge_pressure, motor_current), physics-engineered ratios + Platt calibration caught 100% of cavitation failures on unseen Holdout P-01 with 60 min average warning and 0 false alarms.",
            "• Unsupervised IsolationForest & PyTorch LSTM-Autoencoder are trained alongside supervised models as zero-label fallbacks for unlabelled real SCADA feeds.",
        ],
        accent=GREEN, bg=SOFT_GREEN_BG, title_size=12.5, body_size=11.5,
    )

    # ------------------------------------------------------------------
    # SLIDE 6: Holdout P-01 Timelines (Full vs. Flow-Only)
    # ------------------------------------------------------------------
    s6 = prs.slides.add_slide(L_TITLE_ONLY)
    s6.shapes.title.text = "Unseen Holdout Pump P-01: Full vs. Flow-Only Timelines"
    add_subtitle_bar(s6, "Pump P-01 was completely excluded from all training, tuning, and calibration folds—proving genuine cross-pump generalization.")

    add_card(s6, 0.40, 2.05, 6.10, 4.75, "Full 9-Sensor Champion (RF) — 5/5 Caught, 46m Avg Lead, 0 FA", [], accent=NAVY)
    if (ASSETS / "fm01_full_timeline.png").exists():
        add_picture_fit(s6, ASSETS / "fm01_full_timeline.png", 0.50, 2.65, 5.90, 4.00)

    add_card(s6, 6.80, 2.05, 6.10, 4.75, "Site Flow-Only Champion (3 Sensors) — 5/5 Caught, 60m Avg Lead, 0 FA", [], accent=GREEN, bg=SOFT_GREEN_BG)
    if (ASSETS / "fm01_flow_timeline.png").exists():
        add_picture_fit(s6, ASSETS / "fm01_flow_timeline.png", 6.90, 2.65, 5.90, 4.00)

    # ------------------------------------------------------------------
    # SLIDE 7: Hybrid Compute (Google Colab GPU + Local Docker MLOps)
    # ------------------------------------------------------------------
    s7 = prs.slides.add_slide(L_TWO_COL)
    s7.shapes.title.text = "Hybrid Compute: Google Colab GPU + Local MLOps Stack"
    sub7, cols7 = get_body_placeholders(s7)
    if sub7 is not None:
        sub7.text_frame.text = (
            "Overcomes the 'No GPU on laptop' constraint at near-zero cost while keeping serving & monitoring 100% local and portable."
        )
    set_bullets(
        cols7[0].text_frame,
        "Google Colab GPU (NVIDIA T4 / L4 / A100)",
        [
            "Runs heavy Optuna hyperparameter & horizon sweeps (25–100 trials).",
            "CUDA XGBoost (device='cuda', tree_method='hist') — 5×–15× speedup.",
            "PyTorch TransformerFusionLite & LSTM-Autoencoder with FP16 AMP (20×–60× faster).",
            "One-click notebook synced via GitHub (colab_gpu_training_and_tuning.ipynb).",
            "Exports colab_mlops_bundle.zip (or logs live via Cloudflare Tunnel to local MLflow).",
        ],
        font_size=13,
        heading_color=GREEN,
    )
    set_bullets(
        cols7[1].text_frame,
        "Local Docker Compose / .venv Stack ($0 Idle Cost)",
        [
            "FastAPI + Live Operations Console (:8000) — <10ms inference + WebSocket updates.",
            "MLflow Tracking & Model Registry (:5000) — versioned Champion artifacts & metrics.",
            "Redpanda (:19092) — lightweight Kafka-compatible real-time telemetry broker.",
            "Prometheus (:9090) & Grafana (:3000) — live risk, latency & PSI drift dashboards.",
            "Pinned scikit-learn 1.10.x guarantees seamless Colab → Local model hot-reload.",
        ],
        font_size=13,
        heading_color=BLUE,
    )

    # ------------------------------------------------------------------
    # SLIDE 8: Live MLOps Console & SHAP Explainability (Real Screenshot)
    # ------------------------------------------------------------------
    s8 = prs.slides.add_slide(L_TITLE_ONLY)
    s8.shapes.title.text = "Live Operations Console & Per-Alert Sensor Attribution"
    add_subtitle_bar(s8, "Real screenshot of localhost:8000 showing WebSocket telemetry, calibrated risk, SHAP drivers, and interactive demo controls.")

    add_card(s8, 0.40, 2.02, 8.20, 4.82, "Live FastAPI + WebSocket Console (localhost:8000)", [], accent=NAVY)
    if (ASSETS / "dashboard_live.png").exists():
        add_picture_fit(s8, ASSETS / "dashboard_live.png", 0.50, 2.55, 8.00, 4.18)

    add_card(
        s8, 8.82, 2.02, 4.08, 2.30,
        "4-State Alert Machine + Playbooks",
        [
            "• NORMAL → WATCH → WARNING → ALERT",
            "• k=2 consecutive window persistence",
            "• SHAP aggregates feature drivers back to physical sensors",
            "• Maps directly to FM-01..FM-08 inspection actions for site crews",
        ],
        accent=TEAL, bg=SOFT_BLUE_BG, body_size=11.5,
    )
    add_card(
        s8, 8.82, 4.50, 4.08, 2.34,
        "Built-In Interactive Demo Controls",
        [
            "• ▶ Replay Holdout P-01 (2–8 ticks/sec)",
            "• ✓ Check Clean Drift (P-01 vs Reference)",
            "• ⚠ Inject Calibration Drift (+10/18/30%)",
            "• Acknowledge Alert (operator workflow)",
        ],
        accent=BLUE, body_size=11.5,
    )

    # ------------------------------------------------------------------
    # SLIDE 9: Production Drift Detection & Closed-Loop Retraining
    # ------------------------------------------------------------------
    s9 = prs.slides.add_slide(L_TITLE_ONLY)
    s9.shapes.title.text = "Automated Sensor Drift Detection & Retraining Policy"
    add_subtitle_bar(s9, "Prevents silent model decay from sensor recalibration, seasonal temperature shifts, or frozen/missing SCADA tags.")

    add_card(s9, 0.40, 2.02, 8.20, 4.82, "Live Drift Report (+18% Calibration Shift Injected on P-01)", [], accent=RED, bg=SOFT_RED_BG)
    if (ASSETS / "drift_report_live.png").exists():
        add_picture_fit(s9, ASSETS / "drift_report_live.png", 0.50, 2.55, 8.00, 4.18)

    add_card(
        s9, 8.82, 2.02, 4.08, 4.82,
        "Drift Detection Policy & MLOps Loop",
        [
            "• Compares live rolling windows against 20,000-row training reference baseline.",
            "• Computes PSI, 2-sample KS test, Wasserstein distance, sigma shift & missingness.",
            "• Policy: flags DRIFT ALERT & sets retrain_recommended=True if max PSI ≥ 0.25 or ≥30% sensors drift.",
            "• Live +18% shift test: 9/9 sensors CRITICAL (flow PSI 8.28, suction PSI 7.79).",
            "• Exports pdm_sensor_drift_psi gauges live to Prometheus & Grafana.",
        ],
        accent=NAVY, body_size=11.5,
    )

    # ------------------------------------------------------------------
    # SLIDE 10: Problems Solved vs. Remaining Constraints
    # ------------------------------------------------------------------
    s10 = prs.slides.add_slide(L_THREE_COL)
    s10.shapes.title.text = "Constraints Resolved & Current Readiness"
    sub10, cols10 = get_body_placeholders(s10)
    if sub10 is not None:
        sub10.text_frame.text = (
            "Direct resolution of every key technical limitation identified during the November review and Check-In 6."
        )
    set_bullets(
        cols10[0].text_frame,
        "Resolved Since Nov / Dec",
        [
            "No GPU → Solved via Google Colab T4/L4 workflow.",
            "LogReg 0/1 score jumps → Solved via Platt calibration (Brier 0.0005).",
            "Transient false alarms → Solved via k=2 persistence state machine.",
            "Manual CSV/Excel logs → Replaced with MLflow + GitHub CI pytest.",
        ],
        font_size=12.5,
        heading_color=GREEN,
    )
    set_bullets(
        cols10[1].text_frame,
        "Site-Ready Capabilities",
        [
            "3-sensor site_flow_only profile achieves 100% holdout catch on FM-01 & 57.4% coverage on FM-06.",
            "Normal-only IsolationForest & GPU LSTM-Autoencoder ready when real failure labels are sparse.",
            "SHAP sensor attribution + FM inspection playbooks built into live dashboard.",
        ],
        font_size=12.5,
        heading_color=BLUE,
    )
    set_bullets(
        cols10[2].text_frame,
        "Honest Remaining Limits",
        [
            "Still validated on synthetic datasets pending real Programmed SCADA/CMMS export.",
            "FM-03 Bearing Degradation has only 3.6% flow-only coverage (needs vibration/temp retrofit).",
            "Live production SCADA integration requires a 2–4 week Shadow Mode validation period.",
        ],
        font_size=12.5,
        heading_color=AMBER,
    )

    # ------------------------------------------------------------------
    # SLIDE 11: Real SCADA Onboarding & Roadmap to 9 March 2027
    # ------------------------------------------------------------------
    s11 = prs.slides.add_slide(L_TITLE_ONLY)
    s11.shapes.title.text = "Real SCADA Onboarding & Roadmap to Final Handover"
    add_subtitle_bar(s11, "Zero core code rewrites required when Programmed site exports arrive—5-step path to 9 March 2027 presentation.")

    steps = [
        ("Step 1 · Wk 15–16", "Map SCADA Tags", "Export 6+ mo 1-min historian data; map to site_flow_only schema in fm_catalog.yaml.", BLUE),
        ("Step 2 · Wk 17–18", "Alarm/CMMS Labels", "Build events from Red Critical SCADA alarms + unplanned stops; flag prevented stops.", NAVY),
        ("Step 3 · Wk 19–20", "Correlation Audit", "Run correlation.py & quality checks on real data; confirm feasible failure modes.", TEAL),
        ("Step 4 · Wk 21–23", "Train & Shadow Mode", "Run Colab GPU training (supervised or normal-only AE); validate 2–4 wks in shadow mode.", GREEN),
        ("Step 5 · Wk 24–26", "Final Demo (9 Mar)", "Deliver retrospective validation, live MLOps demo, explainer video & NotebookLM guide.", AMBER),
    ]
    for idx, (wk, title, desc, col) in enumerate(steps):
        add_card(s11, 0.40 + idx * 2.54, 2.25, 2.38, 4.35, f"{wk}\n{title}", ["", desc], accent=col, title_size=13, body_size=12)

    # ------------------------------------------------------------------
    # SLIDE 12: Closing Back Page (Corporate Brand)
    # ------------------------------------------------------------------
    s12 = prs.slides.add_slide(L_BACK)
    for sh in s12.shapes:
        if sh.name.startswith("Title"):
            sh.text_frame.text = "Thank you"
    tb_end = s12.shapes.add_textbox(Inches(0.40), Inches(3.75), Inches(6.50), Inches(2.20))
    tf_end = tb_end.text_frame
    tf_end.word_wrap = True
    for line in [
        "GitHub: github.com/gajulanagaraju/pump-pdm-mlops",
        "Colab GPU Notebook: notebooks/colab_gpu_training_and_tuning.ipynb",
        "Explainer Video: video/Pump_PdM_MLOps_Explainer.mp4",
        "Training Manual: docs/Pump_PdM_MLOps_Training_Manual.md",
    ]:
        p = tf_end.add_paragraph() if tf_end.paragraphs[0].text else tf_end.paragraphs[0]
        r = p.add_run()
        r.text = line
        r.font.size = Pt(13)
        r.font.color.rgb = SLATE
        p.space_after = Pt(6)

    prs.save(str(OUT_PPTX))
    print(f"[build_updated_ppt] Saved 12-slide branded deck -> {OUT_PPTX} ({OUT_PPTX.stat().st_size / 1024:.1f} KB)")
    return OUT_PPTX


if __name__ == "__main__":
    build_deck()
