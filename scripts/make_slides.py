"""Generate the project pitch deck (~15 slides) via python-pptx.

Usage:
    python scripts/make_slides.py --out report/TaskCondDiff_Slides.pptx

Designed to look clean on a dark theme that matches the web UI palette
(cyan #58F3FF / violet #8F6BFF / pink #FF7AB8 on near-black #0C1124).

The deck is regeneratable from this script — re-run after every results update.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN

# ---- Palette ---------------------------------------------------------------
BG       = RGBColor(0x0C, 0x11, 0x24)
SURFACE  = RGBColor(0x14, 0x1D, 0x3D)
TEXT     = RGBColor(0xE9, 0xEE, 0xFF)
MUTED    = RGBColor(0x9B, 0xA8, 0xD3)
ACCENT   = RGBColor(0x58, 0xF3, 0xFF)
VIOLET   = RGBColor(0x8F, 0x6B, 0xFF)
PINK     = RGBColor(0xFF, 0x7A, 0xB8)
SUCCESS  = RGBColor(0x54, 0xE2, 0x9F)
LINE     = RGBColor(0x2A, 0x35, 0x5C)

W, H = Inches(13.333), Inches(7.5)


# ---- Helpers ---------------------------------------------------------------
def set_bg(slide, color=BG):
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, H)
    bg.fill.solid()
    bg.fill.fore_color.rgb = color
    bg.line.fill.background()
    bg.shadow.inherit = False
    return bg


def add_text(slide, x, y, w, h, text, *, size=18, bold=False, color=TEXT,
             align=PP_ALIGN.LEFT, font="Calibri"):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color
    r.font.name = font
    return tb


def add_chip(slide, x, y, label, color=ACCENT):
    h = Inches(0.32)
    w = Inches(max(1.4, 0.13 * len(label)))
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h)
    sh.adjustments[0] = 0.5
    sh.fill.solid()
    sh.fill.fore_color.rgb = SURFACE
    sh.line.color.rgb = color
    tf = sh.text_frame
    tf.margin_left = Inches(0.12)
    tf.margin_right = Inches(0.12)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = label
    r.font.size = Pt(10)
    r.font.color.rgb = color
    r.font.bold = True
    return sh


def add_divider(slide, y=Inches(1.05)):
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6), y, Inches(12.1), Emu(20000))
    line.fill.solid()
    line.fill.fore_color.rgb = LINE
    line.line.fill.background()


def add_title(slide, eyebrow, title):
    add_text(slide, Inches(0.6), Inches(0.4), Inches(12), Inches(0.36),
             eyebrow, size=11, bold=True, color=ACCENT)
    add_text(slide, Inches(0.6), Inches(0.6), Inches(12.1), Inches(0.7),
             title, size=30, bold=True, color=TEXT)
    add_divider(slide)


def add_image(slide, path, x, y, w=None, h=None):
    p = Path(path)
    if not p.exists():
        return None
    try:
        return slide.shapes.add_picture(str(p), x, y, width=w, height=h)
    except Exception:
        return None


def add_card(slide, x, y, w, h, title, body, *, accent=ACCENT):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h)
    sh.adjustments[0] = 0.05
    sh.fill.solid()
    sh.fill.fore_color.rgb = SURFACE
    sh.line.color.rgb = LINE
    pad = Inches(0.18)
    add_text(slide, x + pad, y + Inches(0.15), w - 2 * pad, Inches(0.4),
             title, size=16, bold=True, color=accent)
    add_text(slide, x + pad, y + Inches(0.6), w - 2 * pad, h - Inches(0.7),
             body, size=12, color=TEXT)
    return sh


def add_bullets(slide, x, y, w, h, items, *, size=14):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.space_after = Pt(6)
        run = p.add_run()
        run.text = "•  " + item
        run.font.size = Pt(size)
        run.font.color.rgb = TEXT


# ---- Slide builders --------------------------------------------------------
def slide_cover(prs, repo_root: Path):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide)
    glow = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(-2), Inches(-2.5), Inches(8), Inches(8))
    glow.fill.solid(); glow.fill.fore_color.rgb = SURFACE
    glow.line.fill.background()
    add_text(slide, Inches(0.7), Inches(2.0), Inches(12), Inches(0.5),
             "// Task-Conditioned Diffusion · IISc AIP Sem-4", size=14, bold=True, color=ACCENT)
    add_text(slide, Inches(0.7), Inches(2.5), Inches(12), Inches(1.6),
             "TaskCondDiff", size=64, bold=True, color=TEXT)
    add_text(slide, Inches(0.7), Inches(3.7), Inches(12), Inches(1.0),
             "One diffusion model. Four restoration tasks.", size=24, color=MUTED)
    add_text(slide, Inches(0.7), Inches(4.2), Inches(12), Inches(1.0),
             "Switched at inference time by a 4-way task token.", size=24, color=MUTED)
    add_chip(slide, Inches(0.7), Inches(5.6), "Palette base · Saharia 2022", ACCENT)
    add_chip(slide, Inches(3.4), Inches(5.6), "DDPM T=2000 · DDIM K=100", VIOLET)
    add_chip(slide, Inches(6.4), Inches(5.6), "Charbonnier + FFL + VGG", PINK)
    add_chip(slide, Inches(9.6), Inches(5.6), "RTX 5090 · AMP · TF32", SUCCESS)
    add_text(slide, Inches(0.7), Inches(6.8), Inches(12), Inches(0.5),
             "Ganesh · Ravula Chandrakiran   |   github.com/blacknirchinblade/task-cond-diffusion",
             size=12, color=MUTED)


def slide_problem(prs, repo_root):
    slide = prs.slides.add_slide(prs.slide_layouts[6]); set_bg(slide)
    add_title(slide, "// PROBLEM", "Restoration networks don't share knowledge across tasks")
    add_bullets(slide, Inches(0.7), Inches(1.5), Inches(7.6), Inches(5),
                ["Most restoration models are single-task — one for denoise, one for deblur, etc.",
                 "Real images often have mixed degradations (e.g. low-light + motion blur).",
                 "Per-task models triple the compute and inference cost.",
                 "Goal: a single model that switches behaviour at inference via a task token,",
                 "    with no fine-tuning and no per-task heads.",
                 "Tasks: denoise (τ=0), deblur (τ=1), super-resolution (τ=2), low-light (τ=3)."])
    add_card(slide, Inches(8.6), Inches(1.5), Inches(4.1), Inches(5),
             "What the model takes",
             "Input  : x_t  (noisy)  ||  y  (degraded)\n"
             "Cond.  : t  (timestep) +  τ  (task)\n"
             "Output : ε̂_θ  (predicted noise)\n\n"
             "We learn a conditional reverse diffusion that turns y into a clean x_0 — and τ picks which way.",
             accent=ACCENT)


def slide_approach(prs, repo_root):
    slide = prs.slides.add_slide(prs.slide_layouts[6]); set_bg(slide)
    add_title(slide, "// APPROACH", "Conditional reverse diffusion + 4-task FiLM/AdaGN")
    add_bullets(slide, Inches(0.7), Inches(1.5), Inches(7.6), Inches(5),
                ["Forward q(x_t | x_0) is fixed and closed-form (cosine schedule, T = 2000).",
                 "Reverse p_θ(x_{t-1} | x_t, y, τ) is a Task-Conditioned U-Net.",
                 "Input is 6-channel: x_t stacked with y (Palette construction).",
                 "(t, τ) → embedding → MLP → per-block (scale, shift) via AdaGN.",
                 "Same backbone serves all tasks — task token gates features.",
                 "Sampling: DDPM (T) · DDIM (K=100) · confidence-adaptive early stop."])
    add_image(slide, repo_root / "web_ui/static/img/diffusion-flow.svg",
              Inches(8.4), Inches(1.5), w=Inches(4.4))


def slide_unet(prs, repo_root):
    slide = prs.slides.add_slide(prs.slide_layouts[6]); set_bg(slide)
    add_title(slide, "// ARCHITECTURE", "Task-Conditioned U-Net (ε prediction)")
    img = add_image(slide, repo_root / "web_ui/static/img/architecture-unet.svg",
                    Inches(0.7), Inches(1.4), w=Inches(12.0))
    add_text(slide, Inches(0.7), Inches(6.5), Inches(12),  Inches(0.6),
             "Encoder/decoder with skip connections; conditioning rail injects (t, τ) at every block via FiLM/AdaGN.",
             size=12, color=MUTED)


def slide_math(prs, repo_root):
    slide = prs.slides.add_slide(prs.slide_layouts[6]); set_bg(slide)
    add_title(slide, "// THE MATH", "Forward, reverse, training objective")
    cards = [
        ("Forward (closed form)",
         "x_t = √(ᾱ_t)·x_0 + √(1−ᾱ_t)·ε,    ε ~ N(0, I)\n\n"
         "Cosine schedule, T = 2000, ᾱ_t = ∏(1 − β_s)."),
        ("Training objective",
         "L_simple = E[ ‖ε − ε_θ(x_t, t, y, τ)‖² ]\n\n"
         "Plus Charbonnier (1.0), Focal Frequency (0.1), VGG perceptual (0.05)."),
        ("Reverse mean (DDPM)",
         "μ_θ = (1/√α_t) [ x_t − (1−α_t)/√(1−ᾱ_t) · ε_θ ]\n\n"
         "Sample with σ_t² = β_t."),
        ("DDIM (η = 0)",
         "x_{t−1} = √(ᾱ_{t−1})·x̂_0 + √(1−ᾱ_{t−1})·ε_θ\n\n"
         "Deterministic; K << T (default K = 100, ~20× faster).")
    ]
    x0, y0 = Inches(0.7), Inches(1.5)
    cw, ch = Inches(6.0), Inches(2.6)
    pad = Inches(0.3)
    for i, (t, b) in enumerate(cards):
        x = x0 + (cw + pad) * (i % 2)
        y = y0 + (ch + pad) * (i // 2)
        add_card(slide, x, y, cw, ch, t, b)


def slide_data(prs, repo_root):
    slide = prs.slides.add_slide(prs.slide_layouts[6]); set_bg(slide)
    add_title(slide, "// DATA", "Trimmed datasets — one canonical set per task")
    rows = [
        ("τ=0 Denoise",          "BSD400 (synthetic σ ∈ [10,50])",                  "BSD68 + SIDD val"),
        ("τ=1 Deblur",           "GoPro (paired sharp/blur, real)",                 "GoPro test"),
        ("τ=2 Super-Resolution", "DIV2K (×4 bicubic LR)",                           "Set5 + Set14 + Urban100 + BSDS100"),
        ("τ=3 Low-Light",        "LOL v1 (paired low/high, real)",                  "LOL eval15"),
    ]
    add_text(slide, Inches(0.7), Inches(1.5), Inches(3.0), Inches(0.4),
             "Task",   size=12, bold=True, color=ACCENT)
    add_text(slide, Inches(3.8), Inches(1.5), Inches(4.0), Inches(0.4),
             "Train",  size=12, bold=True, color=ACCENT)
    add_text(slide, Inches(8.0), Inches(1.5), Inches(4.7), Inches(0.4),
             "Test",   size=12, bold=True, color=ACCENT)
    for i, (a, b, c) in enumerate(rows):
        y = Inches(1.95 + i * 0.55)
        add_text(slide, Inches(0.7), y, Inches(3.0), Inches(0.4), a, size=13, color=TEXT, bold=True)
        add_text(slide, Inches(3.8), y, Inches(4.2), Inches(0.4), b, size=12, color=MUTED)
        add_text(slide, Inches(8.0), y, Inches(4.7), Inches(0.4), c, size=12, color=MUTED)
    add_text(slide, Inches(0.7), Inches(5.0), Inches(12), Inches(2),
             "Sampling: weighted [0.3, 0.3, 0.2, 0.2] over (denoise, deblur, sr, lowlight).\n"
             "Mode = adaptive_loss — re-balanced every epoch via per-task EMA loss to prevent any task from dominating.",
             size=13, color=MUTED)


def slide_training(prs, repo_root):
    slide = prs.slides.add_slide(prs.slide_layouts[6]); set_bg(slide)
    add_title(slide, "// TRAINING", "Recipe and engineering")
    items = [
        "Optimizer: AdamW (lr 1e-4, wd 0, betas 0.9/0.999)",
        "Schedule: cosine warmup, 10 epochs warmup, min_lr 1e-6",
        "Batch / accum: 12 × 2 (effective batch 24)",
        "Mixed precision (fp16 AMP), grad clip 1.0",
        "EMA 0.9999, torch.compile (default mode), channels-last, TF32",
        "Checkpoint: save_best on val_psnr, mode = max",
        "Early stopping: patience = 4 on val_psnr, min_delta = 0.01 dB",
        "Resume: latest.pt + WandB run_id persisted across crashes",
    ]
    add_bullets(slide, Inches(0.7), Inches(1.5), Inches(7.5), Inches(5.5), items)
    add_card(slide, Inches(8.6), Inches(1.5), Inches(4.1), Inches(2.6),
             "Combined loss",
             "L = L_simple\n  + 1.0 · Charbonnier(x̂_0)\n  + 0.1 · FFL(x̂_0)\n  + 0.05 · VGG(x̂_0)",
             accent=ACCENT)
    add_card(slide, Inches(8.6), Inches(4.3), Inches(4.1), Inches(2.6),
             "Hardware",
             "RTX 5090 · 24 GB VRAM\nbatch 12 × accum 2\n~5 min / epoch (trimmed dataset)\nFits 46h April-30 budget",
             accent=VIOLET)


def slide_pipeline(prs, repo_root):
    slide = prs.slides.add_slide(prs.slide_layouts[6]); set_bg(slide)
    add_title(slide, "// PIPELINE", "scripts/run_all.ps1 — six phases, end-to-end")
    phases = [
        ("0. Env",     "Python + GPU probe, WandB key, WANDB_RESUME=allow"),
        ("1. Train",   "multitask_v2.yaml · auto-resume · early-stop on val_psnr"),
        ("2. Eval",    "DDIM K=100 across all 4 task test sets"),
        ("3. Sampling ablation", "DDIM K = 50 / 100 / 200 (eval only)"),
        ("4. Architectural ablation", "A/B/C/D variants (task-cond, freq, perceptual)"),
        ("5. Baselines", "single-task models for comparison (50 epochs)"),
        ("6. UI",       "web_ui/app.py background launch on port 5000"),
    ]
    cw, ch = Inches(2.8), Inches(2.4)
    pad = Inches(0.2)
    for i, (t, b) in enumerate(phases):
        col = i % 4
        row = i // 4
        x = Inches(0.7) + (cw + pad) * col
        y = Inches(1.5) + (ch + pad) * row
        add_card(slide, x, y, cw, ch, t, b)


def slide_inference(prs, repo_root):
    slide = prs.slides.add_slide(prs.slide_layouts[6]); set_bg(slide)
    add_title(slide, "// INFERENCE", "DDIM step policy + UI modes")
    rows = [
        ("DDPM full",        "T = 2000",                 "Reference quality"),
        ("DDIM",             "K user-selected (10–200)", "Manual quality/speed trade"),
        ("DDIM auto-policy", "80 / 120 / 160 / 100",     "Per-task default in the UI"),
        ("Confidence stop",  "early-out at c_φ ≥ τ_c",   "Adaptive checkpoints only"),
    ]
    add_text(slide, Inches(0.7), Inches(1.5), Inches(3.5), Inches(0.4), "Mode",     size=12, bold=True, color=ACCENT)
    add_text(slide, Inches(4.4), Inches(1.5), Inches(4.0), Inches(0.4), "Steps",    size=12, bold=True, color=ACCENT)
    add_text(slide, Inches(8.6), Inches(1.5), Inches(4.1), Inches(0.4), "Use case", size=12, bold=True, color=ACCENT)
    for i, (a, b, c) in enumerate(rows):
        y = Inches(2.0 + i * 0.55)
        add_text(slide, Inches(0.7), y, Inches(3.5), Inches(0.4), a, size=13, bold=True, color=TEXT)
        add_text(slide, Inches(4.4), y, Inches(4.2), Inches(0.4), b, size=12, color=MUTED)
        add_text(slide, Inches(8.6), y, Inches(4.1), Inches(0.4), c, size=12, color=MUTED)
    add_text(slide, Inches(0.7), Inches(5.0), Inches(12), Inches(2),
             "UI exposes all four modes from one settings panel + a 'run all 4 tasks' button that produces a comparison panel.",
             size=13, color=MUTED)


def slide_results(prs, repo_root):
    slide = prs.slides.add_slide(prs.slide_layouts[6]); set_bg(slide)
    add_title(slide, "// RESULTS", "Quantitative benchmarks")
    rows = [
        ("Denoise",          "BSD68 σ=25", "_TBD_", "_TBD_", "_TBD_"),
        ("Deblur",           "GoPro test", "_TBD_", "_TBD_", "_TBD_"),
        ("Super-Resolution", "Set5 ×4",    "_TBD_", "_TBD_", "_TBD_"),
        ("Low-Light",        "LOL eval15", "_TBD_", "_TBD_", "_TBD_"),
    ]
    headers = ["Task", "Test set", "PSNR ↑", "SSIM ↑", "LPIPS ↓"]
    cols = [Inches(0.7), Inches(3.4), Inches(6.4), Inches(8.6), Inches(10.8)]
    for h, x in zip(headers, cols):
        add_text(slide, x, Inches(1.5), Inches(2.5), Inches(0.4), h, size=12, bold=True, color=ACCENT)
    for i, row in enumerate(rows):
        y = Inches(2.0 + i * 0.55)
        for v, x in zip(row, cols):
            add_text(slide, x, y, Inches(2.5), Inches(0.4), v, size=13, color=TEXT)
    add_text(slide, Inches(0.7), Inches(5.0), Inches(12), Inches(0.5),
             "Numbers populated automatically from results/v2_multitask_base/metrics.json after the v2 retrain.",
             size=11, color=MUTED)


def slide_ablation(prs, repo_root):
    slide = prs.slides.add_slide(prs.slide_layouts[6]); set_bg(slide)
    add_title(slide, "// ABLATIONS", "Which components matter?")
    cards = [
        ("A: w/o task-cond",     "Single shared U-Net, no task token. Tests whether conditioning actually helps."),
        ("B: + task-cond only",  "Add 4-way embedding. Should beat A on harder tasks (deblur, lowlight)."),
        ("C: + Focal Frequency", "Adds spectral loss — sharper edges, fewer ringing artefacts."),
        ("D: + VGG perceptual",  "Adds perceptual loss — better LPIPS / texture realism. This is multitask_v2."),
    ]
    cw, ch = Inches(6.0), Inches(2.6)
    pad = Inches(0.3)
    for i, (t, b) in enumerate(cards):
        x = Inches(0.7) + (cw + pad) * (i % 2)
        y = Inches(1.5) + (ch + pad) * (i // 2)
        add_card(slide, x, y, cw, ch, t, b, accent=[ACCENT, VIOLET, PINK, SUCCESS][i])


def slide_ui(prs, repo_root):
    slide = prs.slides.add_slide(prs.slide_layouts[6]); set_bg(slide)
    add_title(slide, "// PRODUCT", "Web UI for live demos")
    add_bullets(slide, Inches(0.7), Inches(1.5), Inches(7.6), Inches(5),
                ["Flask app at web_ui/app.py — opens on http://localhost:5000.",
                 "Pages: Overview · Inference (drag-drop upload) · Training monitor · Results.",
                 "Sampler controls: DDIM auto / manual / DDPM / confidence-adaptive.",
                 "'Run all 4 tasks' produces a per-task comparison panel from one upload.",
                 "Recent inferences saved to inference_history.jsonl for replay.",
                 "Theme toggle (dark / light), responsive down to mobile."])
    add_card(slide, Inches(8.6), Inches(1.5), Inches(4.1), Inches(5.0),
             "Cyber-clean palette",
             "Cyan #58F3FF\nViolet #8F6BFF\nPink #FF7AB8\n\n"
             "Fonts: Sora + IBM Plex Mono\n"
             "Glassmorphism panels, gradient typography, animated diffusion bands on the landing hero.",
             accent=PINK)


def slide_engineering(prs, repo_root):
    slide = prs.slides.add_slide(prs.slide_layouts[6]); set_bg(slide)
    add_title(slide, "// ENGINEERING", "Reproducible by one command")
    add_bullets(slide, Inches(0.7), Inches(1.5), Inches(12), Inches(5),
                ["OmegaConf-based hierarchical configs (configs/base + configs/experiments).",
                 "Atomic checkpoint saves (write tmp → rename) — survives mid-write crashes.",
                 "WandB run_id persisted in checkpoint state — same run on resume.",
                 "torch.compile (default mode), channels-last, AMP, TF32 — RTX 5090 friendly.",
                 "Adaptive task sampling weights via per-task EMA loss.",
                 "scripts/run_all.ps1: env → train → eval → ablation → UI in one command.",
                 "Auto-resume: detects checkpoints/latest.pt before starting a new run."])


def slide_timeline(prs, repo_root):
    slide = prs.slides.add_slide(prs.slide_layouts[6]); set_bg(slide)
    add_title(slide, "// TIMELINE", "From proposal to demo")
    items = [
        ("Mar 2026", "Proposal · base Palette setup · single-task sanity"),
        ("Apr 1–14", "Multi-task training v1 · adaptive task sampling"),
        ("Apr 15–22", "Confidence head · DDIM sampler · sampling-step ablation"),
        ("Apr 23–28", "v1 results audit (val_psnr regression) · combined loss design"),
        ("Apr 29",    "v2 retrain (multitask_v2.yaml) · Focal Freq + VGG perceptual · UI redesign"),
        ("Apr 30",    "Final eval · ablations · slides · report submission"),
    ]
    for i, (when, what) in enumerate(items):
        y = Inches(1.5 + i * 0.6)
        add_text(slide, Inches(0.7), y, Inches(2.0), Inches(0.4), when, size=14, bold=True, color=ACCENT)
        add_text(slide, Inches(2.8), y, Inches(10), Inches(0.4), what, size=14, color=TEXT)


def slide_thanks(prs, repo_root):
    slide = prs.slides.add_slide(prs.slide_layouts[6]); set_bg(slide)
    add_text(slide, Inches(0.7), Inches(2.4), Inches(12), Inches(1.2),
             "Thank you.", size=66, bold=True, color=TEXT)
    add_text(slide, Inches(0.7), Inches(3.6), Inches(12), Inches(0.6),
             "Questions?", size=22, color=MUTED)
    add_text(slide, Inches(0.7), Inches(5.4), Inches(12), Inches(0.5),
             "github.com/blacknirchinblade/task-cond-diffusion",
             size=14, color=ACCENT)
    add_text(slide, Inches(0.7), Inches(5.9), Inches(12), Inches(0.5),
             "TaskCondDiff · IISc Advanced Image Processing · Sem-4 Final Project",
             size=12, color=MUTED)


# ---- Driver ----------------------------------------------------------------
def build(out_path: Path, repo_root: Path):
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H
    builders = [
        slide_cover,
        slide_problem,
        slide_approach,
        slide_unet,
        slide_math,
        slide_data,
        slide_training,
        slide_pipeline,
        slide_inference,
        slide_results,
        slide_ablation,
        slide_ui,
        slide_engineering,
        slide_timeline,
        slide_thanks,
    ]
    for fn in builders:
        fn(prs, repo_root)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(out_path)
    print(f"Wrote {out_path}  ({len(builders)} slides)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("report/TaskCondDiff_Slides.pptx"))
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parent.parent
    build(args.out, repo_root)


if __name__ == "__main__":
    main()
