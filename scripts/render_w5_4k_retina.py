#!/usr/bin/env python3
"""Render the Bonelli Systems 4K Retina Card (1280x720 logical @ 3x = 3840x2160) for DeepSeek-V4.1-Flash-1214 Wave 5.
100% fresh Wave 5 (5b4b673 / engine f02a091) measurements across all 10 Frontier IQ v2 pillars (1,638 items),
uniform Thinking-OFF Solo C=1, and full side-by-side runtime MXFP4+OEA vs Pure-FP8 Exact-MoE disclosure."""
import os
import shutil
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright

REPO = Path(__file__).resolve().parent.parent
HTML_PATH = REPO / "assets" / "ds1214-4x-spark-w5-4k-retina.html"
PNG_PATH = REPO / "assets" / "ds1214-4x-spark-w5-retina-card.png"
ART_PATH = Path(os.environ["RETINA_ART_OUT"]) if os.environ.get("RETINA_ART_OUT") else None

PILLARS = [
    ("BBEH Extra Hard",   80.00, "W5 Full 230 (184/230)", "ice"),
    ("LiveBench",         91.52, "W5 Full 150 (0 cut)",   "gold"),
    ("MuSR Deductive",    70.67, "W5 Full 150 (0 leak)",  "ice"),
    ("AIME 25+26",       100.00, "W5 60/60 ★ PERFECT!",   "gold"),
    ("GPQA Diamond",      90.91, "W5 180/198 (0 cut)",    "gold"),
    ("APPS-Competition",  86.67, "W5 26/30 ★ (+6.7pp)",   "gold"),
    ("IFEval Strict",     97.95, "W5 Full 200 (+0.2pp)",  "gold"),
    ("MMLU-Pro",          89.50, "W5 179/200 (+0.5pp)",   "gold"),
    ("BFCL v3 Tools",     84.38, "W5 216/256 (0 leak)",   "ice"),
]

def render_pillars() -> str:
    out = []
    for name, pct, tag, tone in PILLARS:
        cls = "fill-gold" if tone == "gold" else "fill-ice"
        val_cls = "gold" if tone == "gold" else "ice"
        out.append(f"""
          <div class="bar-row">
            <div class="bar-head">
              <span class="bar-name">{name}</span>
              <span class="bar-right mono"><span class="bar-tag">{tag}</span><span class="bar-val {val_cls}">{pct:.2f}%</span></span>
            </div>
            <div class="bar-track"><div class="bar-fill {cls}" style="width:{pct:.2f}%;"></div></div>
          </div>""")
    return "\n".join(out)

HTML = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=1280, initial-scale=1.0" />
<title>Bonelli Systems — DeepSeek-V4.1-Flash-1214 · 4× DGX Spark · Wave 5 4K Retina Card</title>
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700;800&display=swap" rel="stylesheet" />
<style>
  :root {{
    --bg: #020812;
    --panel: #07101E;
    --card: #0B1628;
    --gold: #E7CA70;
    --gold-bright: #F4DD94;
    --gold-dim: rgba(231, 202, 112, 0.30);
    --gold-soft: rgba(231, 202, 112, 0.10);
    --gold-line: rgba(231, 202, 112, 0.42);
    --ice: #6EC1E2;
    --ice-bright: #99D9F2;
    --ice-dim: rgba(110, 193, 226, 0.30);
    --ice-soft: rgba(110, 193, 226, 0.10);
    --ink: #F4F6F9;
    --ink-2: #C2CEDE;
    --ink-3: #8394AB;
    --border: rgba(255, 255, 255, 0.12);
    --border-soft: rgba(255, 255, 255, 0.07);
  }}

  * {{ box-sizing: border-box; margin: 0; padding: 0; }}

  html, body, .wrap {{
    width: 1280px;
    height: 720px;
    overflow: hidden;
    background: var(--bg);
    color: var(--ink);
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    -webkit-font-smoothing: antialiased;
  }}

  .mono {{
    font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
    font-variant-numeric: tabular-nums;
  }}

  .gold {{ color: var(--gold-bright); }}
  .ice  {{ color: var(--ice-bright); }}

  .wrap {{
    padding: 14px 18px 11px 18px;
    display: flex;
    flex-direction: column;
    gap: 9px;
    background:
      radial-gradient(680px 320px at 12% 0%, rgba(231, 202, 112, 0.11), transparent 62%),
      radial-gradient(620px 320px at 88% 100%, rgba(110, 193, 226, 0.10), transparent 62%),
      var(--bg);
  }}

  /* HEADER */
  .header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding-bottom: 9px;
    border-bottom: 1px solid var(--gold-line);
    gap: 12px;
  }}

  .hdr-left {{
    display: flex;
    align-items: center;
    gap: 11px;
    min-width: 0;
  }}

  .brand {{
    display: flex;
    align-items: center;
    gap: 8px;
    flex-shrink: 0;
  }}

  .wordmark {{
    display: flex;
    flex-direction: column;
    line-height: 1;
  }}

  .wm-top {{
    font-size: 13px;
    font-weight: 800;
    letter-spacing: 0.22em;
    color: var(--ink);
  }}

  .wm-sub {{
    font-size: 7.5px;
    font-weight: 600;
    letter-spacing: 0.34em;
    color: var(--gold);
    margin-top: 3px;
  }}

  .hdr-sep {{
    width: 1px;
    height: 34px;
    background: var(--gold-dim);
    flex-shrink: 0;
  }}

  .title-block {{
    display: flex;
    flex-direction: column;
    gap: 3px;
    min-width: 0;
  }}

  .title-line {{
    display: flex;
    align-items: center;
    gap: 8px;
    white-space: nowrap;
  }}

  .title-text {{
    font-size: 18px;
    font-weight: 800;
    letter-spacing: -0.02em;
    line-height: 1;
    color: var(--ink);
  }}

  .title-text .g {{ color: var(--gold); }}

  .engine-pill {{
    font-size: 9px;
    font-weight: 700;
    letter-spacing: 0.08em;
    color: var(--gold-bright);
    background: var(--gold-soft);
    border: 1px solid var(--gold-dim);
    padding: 3px 7px;
    border-radius: 4px;
    white-space: nowrap;
  }}

  .subtitle {{
    font-size: 8.2px;
    font-weight: 500;
    color: var(--ink-2);
    white-space: nowrap;
  }}

  .hdr-pills {{
    display: flex;
    gap: 7px;
    flex-shrink: 0;
  }}

  .pill {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 4px 9px;
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    line-height: 1.15;
    white-space: nowrap;
  }}

  .pill.p-gold {{ border-color: var(--gold-dim); background: rgba(231, 202, 112, 0.06); }}
  .pill.p-ice  {{ border-color: var(--ice-dim);  background: rgba(110, 193, 226, 0.06); }}

  .pill-v {{ font-size: 11px; font-weight: 800; color: var(--ink); }}
  .pill.p-gold .pill-v {{ color: var(--gold-bright); }}
  .pill.p-ice  .pill-v {{ color: var(--ice-bright); }}
  .pill-l {{ font-size: 7.3px; font-weight: 600; letter-spacing: 0.05em; color: var(--ink-3); text-transform: uppercase; }}

  /* TOP 4 KPI CARDS */
  .kpi-row {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
  }}

  .kpi {{
    min-width: 0;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 8px 11px 7px 11px;
    display: flex;
    flex-direction: column;
    gap: 3px;
  }}

  .kpi.k-gold {{ border-top: 2.5px solid var(--gold); }}
  .kpi.k-ice  {{ border-top: 2.5px solid var(--ice); }}

  .kpi-top {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 6px;
  }}

  .kpi-title {{
    font-size: 8.4px;
    font-weight: 700;
    letter-spacing: 0.07em;
    color: var(--ink-3);
    text-transform: uppercase;
    white-space: nowrap;
  }}

  .kpi-badge {{
    font-size: 7.8px;
    font-weight: 700;
    padding: 1.5px 5.5px;
    border-radius: 3px;
    white-space: nowrap;
    flex-shrink: 0;
  }}

  .k-gold .kpi-badge {{ color: var(--gold-bright); background: var(--gold-soft); border: 1px solid var(--gold-dim); }}
  .k-ice  .kpi-badge {{ color: var(--ice-bright);  background: var(--ice-soft);  border: 1px solid var(--ice-dim); }}

  .kpi-main {{
    display: flex;
    align-items: baseline;
    gap: 6px;
    white-space: nowrap;
  }}

  .kpi-val {{
    font-size: 29px;
    font-weight: 800;
    letter-spacing: -0.03em;
    line-height: 1.02;
  }}

  .k-gold .kpi-val {{ color: var(--gold-bright); }}
  .k-ice  .kpi-val {{ color: var(--ice-bright); }}

  .kpi-unit {{
    font-size: 10.6px;
    font-weight: 700;
    color: var(--ink-2);
  }}

  .kpi-sub {{
    font-size: 8.0px;
    font-weight: 500;
    color: var(--ink-2);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }}

  /* 3-COLUMN BODY */
  .body-grid {{
    flex: 1;
    min-height: 0;
    display: grid;
    grid-template-columns: 1.04fr 1.12fr 0.98fr;
    gap: 11px;
  }}

  .col-panel {{
    min-width: 0;
    min-height: 0;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 11px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 7px;
  }}

  .col-hdr {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    padding-bottom: 5px;
    border-bottom: 1px solid var(--gold-line);
    gap: 6px;
    white-space: nowrap;
  }}

  .col-title {{
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: var(--ink);
    white-space: nowrap;
  }}

  .col-sub {{
    font-size: 8.2px;
    font-weight: 600;
    color: var(--ink-3);
    white-space: nowrap;
  }}

  /* LEFT COLUMN TABLES & STRIPS */
  .slo-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 8.9px;
  }}

  .slo-table th {{
    text-align: left;
    font-size: 7.4px;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--ink-3);
    padding: 2px 3px 4px 3px;
    border-bottom: 1px solid var(--border);
  }}

  .slo-table th.r, .slo-table td.r {{ text-align: right; }}

  .slo-table td {{
    padding: 3.2px 3px;
    border-bottom: 1px solid var(--border-soft);
    color: var(--ink-2);
    white-space: nowrap;
  }}

  .slo-table td.c-lbl {{ color: var(--ink); font-weight: 700; }}
  .slo-table tr.hi td {{ background: var(--gold-soft); color: var(--ink); }}
  .slo-table tr.hi td.agg {{ color: var(--gold-bright); font-weight: 800; }}
  .slo-table td.st-gold {{ color: var(--gold-bright); font-weight: 800; }}
  .slo-table td.st-ice  {{ color: var(--ice-bright);  font-weight: 700; }}

  .sub-lbl {{
    font-size: 7.9px;
    font-weight: 700;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: var(--ink-3);
    margin-bottom: 3px;
  }}

  .pf-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 8.7px;
  }}

  .pf-table td {{
    padding: 2.8px 3px;
    border-bottom: 1px solid var(--border-soft);
    white-space: nowrap;
  }}

  .pf-table td.pf-d {{ color: var(--ink); font-weight: 700; width: 74px; }}
  .pf-table td.pf-v {{ color: var(--ice-bright); font-weight: 800; text-align: right; width: 84px; padding-right: 7px; }}
  .pf-table td.pf-n {{ color: var(--ink-2); font-size: 7.9px; }}
  .pf-table tr.hi td {{ background: var(--gold-soft); }}
  .pf-table tr.hi td.pf-d, .pf-table tr.hi td.pf-v {{ color: var(--gold-bright); }}

  .solo-strip {{
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 5px;
  }}

  .solo-tile {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 5px;
    padding: 4px 3px;
    text-align: center;
    min-width: 0;
  }}

  .solo-k {{ font-size: 7px; font-weight: 700; letter-spacing: 0.05em; color: var(--ink-3); }}
  .solo-v {{ font-size: 12px; font-weight: 800; color: var(--gold-bright); line-height: 1.15; }}
  .solo-s {{ font-size: 6.7px; color: var(--ink-2); white-space: nowrap; }}

  .roof-strip {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 6px;
  }}

  .roof-tile {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 5px;
    padding: 4.5px 6px;
    min-width: 0;
  }}

  .roof-k {{ font-size: 7px; font-weight: 700; letter-spacing: 0.05em; color: var(--ink-3); text-transform: uppercase; white-space: nowrap; }}
  .roof-v {{ font-size: 10.8px; font-weight: 800; color: var(--ink); line-height: 1.15; white-space: nowrap; }}
  .roof-s {{ font-size: 7.0px; color: var(--ice-bright); white-space: nowrap; }}

  /* CENTER COLUMN: 9 IQ BARS */
  .bars-wrap {{
    display: flex;
    flex-direction: column;
    gap: 6.5px;
  }}

  .bar-row {{
    display: flex;
    flex-direction: column;
    gap: 2.5px;
  }}

  .bar-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 6px;
  }}

  .bar-name {{
    font-size: 10px;
    font-weight: 700;
    color: var(--ink);
    white-space: nowrap;
  }}

  .bar-right {{
    display: flex;
    align-items: baseline;
    gap: 7px;
    white-space: nowrap;
  }}

  .bar-tag {{
    font-size: 7.9px;
    font-weight: 600;
    color: var(--ink-3);
  }}

  .bar-val {{
    font-size: 10.5px;
    font-weight: 800;
    min-width: 48px;
    text-align: right;
  }}

  .bar-track {{
    height: 7px;
    width: 100%;
    background: rgba(255, 255, 255, 0.07);
    border-radius: 3.5px;
    overflow: hidden;
  }}

  .bar-fill {{
    height: 100%;
    border-radius: 3.5px;
  }}

  .fill-gold {{ background: linear-gradient(90deg, #C7A243, #E7CA70, #F7E5A8); }}
  .fill-ice  {{ background: linear-gradient(90deg, #3B8FB5, #6EC1E2, #B4E6F9); }}

  .voxel-strip {{
    background: var(--card);
    border: 1px solid var(--gold-dim);
    border-radius: 5px;
    padding: 5px 8px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 7.8px;
    white-space: nowrap;
    gap: 5px;
  }}

  .vx-lbl {{ font-weight: 800; color: var(--gold-bright); letter-spacing: 0.04em; }}
  .vx-val {{ color: var(--ink); font-weight: 600; }}

  .iq-modes {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 6px;
  }}

  .mode-tile {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 5px;
    padding: 5px 4px;
    text-align: center;
    min-width: 0;
  }}

  .mode-tile.m-gold {{ border-color: var(--gold-dim); }}
  .mode-tile.m-ice  {{ border-color: var(--ice-dim); }}

  .mode-k {{ font-size: 7px; font-weight: 700; letter-spacing: 0.04em; color: var(--ink-3); text-transform: uppercase; white-space: nowrap; }}
  .mode-v {{ font-size: 13px; font-weight: 800; line-height: 1.15; white-space: nowrap; }}
  .m-gold .mode-v {{ color: var(--gold-bright); }}
  .m-ice  .mode-v {{ color: var(--ice-bright); }}
  .mode-s {{ font-size: 6.7px; color: var(--ink-2); white-space: nowrap; }}

  /* RIGHT COLUMN: KERNELS & FIDELITY GATE */
  .kw-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 6px;
  }}

  .kw {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 5px;
    padding: 6px 7px;
    min-width: 0;
  }}

  .kw.kw-gold {{ border-left: 3px solid var(--gold); }}
  .kw.kw-ice  {{ border-left: 3px solid var(--ice); }}

  .kw-top {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 4px;
    margin-bottom: 2.5px;
  }}

  .kw-t {{ font-size: 7.7px; font-weight: 800; color: var(--ink); letter-spacing: 0.03em; white-space: nowrap; }}
  .kw-m {{ font-size: 7.7px; font-weight: 800; white-space: nowrap; }}
  .kw-gold .kw-m {{ color: var(--gold-bright); }}
  .kw-ice  .kw-m {{ color: var(--ice-bright); }}
  .kw-d {{ font-size: 7.4px; color: var(--ink-2); line-height: 1.3; }}

  .gate-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 8.1px;
  }}

  .gate-table td {{
    padding: 3.3px 2px;
    border-bottom: 1px solid var(--border-soft);
    white-space: nowrap;
  }}

  .gate-table td.g-k {{ color: var(--ink-2); font-weight: 500; }}
  .gate-table td.g-v {{ text-align: right; font-weight: 800; }}

  .callout {{
    background: rgba(231, 202, 112, 0.06);
    border: 1px solid var(--gold-dim);
    border-left: 3px solid var(--gold);
    border-radius: 5px;
    padding: 6px 8px;
    font-size: 7.7px;
    color: var(--ink-2);
    line-height: 1.35;
  }}

  .callout strong {{ color: var(--gold-bright); font-weight: 700; }}

  .badge-strip {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 5px;
  }}

  .b-tile {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 5px;
    padding: 4.5px 4px;
    text-align: center;
    min-width: 0;
  }}

  .b-tile.bt-gold {{ border-color: var(--gold-dim); }}
  .b-tile.bt-ice  {{ border-color: var(--ice-dim); }}

  .b-v {{ font-size: 10.4px; font-weight: 800; line-height: 1.15; white-space: nowrap; }}
  .bt-gold .b-v {{ color: var(--gold-bright); }}
  .bt-ice  .b-v {{ color: var(--ice-bright); }}
  .b-l {{ font-size: 6.4px; font-weight: 700; letter-spacing: 0.03em; color: var(--ink-3); text-transform: uppercase; white-space: nowrap; }}

  /* FOOTER */
  .footer {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding-top: 6px;
    border-top: 1px solid var(--border);
    font-size: 8.2px;
    color: var(--ink-3);
    white-space: nowrap;
  }}

  .footer strong {{ color: var(--ink-2); font-weight: 600; }}
</style>
</head>
<body>
<div class="wrap">

  <!-- HEADER -->
  <header class="header">
    <div class="hdr-left">
      <div class="brand">
        <svg width="34" height="34" viewBox="0 0 64 64" fill="none">
          <polygon points="32,4 56,18 56,46 32,60 8,46 8,18" stroke="#E7CA70" stroke-width="3.6" fill="none"/>
          <polygon points="32,14 48,23 48,41 32,50 16,41 16,23" stroke="#E7CA70" stroke-width="2.6" fill="none"/>
          <polyline points="20,25 32,32 44,25" stroke="#E7CA70" stroke-width="2.8" fill="none"/>
          <line x1="32" y1="32" x2="32" y2="50" stroke="#E7CA70" stroke-width="2.8"/>
        </svg>
        <div class="wordmark">
          <span class="wm-top">BONELLI</span>
          <span class="wm-sub">SYSTEMS</span>
        </div>
      </div>
      <div class="hdr-sep"></div>
      <div class="title-block">
        <div class="title-line">
          <span class="title-text">DEEPSEEK-V4.1-FLASH-<span class="g">1214</span> · 4× SPARK · <span class="g">WAVE 5</span></span>
          <span class="engine-pill mono">PICO V2 · 5B4B673</span>
        </div>
        <div class="subtitle">Stock 1214 Weights · Runtime MXFP4 (H32·MSE=2) + PF_FP4/TMA + IDX_PRUNE=2 + OEA (TE=7) · CUDA 13.0 nvcc · KL .0109 (FP8 .0051)</div>
      </div>
    </div>
    <div class="hdr-pills">
      <div class="pill p-ice">
        <span class="pill-v mono">512 GB · 1,092 GB/s</span>
        <span class="pill-l mono">4× GB10 · 224 SLOTS · 3003 MHz</span>
      </div>
      <div class="pill p-gold">
        <span class="pill-v mono">10,000 / 10K PASS</span>
        <span class="pill-l mono">KL .0109 (49%) · FP8 .0051</span>
      </div>
      <div class="pill p-gold">
        <span class="pill-v mono">89.04 v2 · 92.60 v1</span>
        <span class="pill-l mono">FRESH W5 (1,638) · 60/60 AIME</span>
      </div>
    </div>
  </header>

  <!-- TOP 4 KPI CARDS -->
  <section class="kpi-row">
    <div class="kpi k-gold">
      <div class="kpi-top">
        <span class="kpi-title">MAX GOODPUT SLO (224 SLOTS)</span>
        <span class="kpi-badge mono">2,863 PK ★ +93</span>
      </div>
      <div class="kpi-main">
        <span class="kpi-val mono">176</span>
        <span class="kpi-unit mono">OFF · 2,679 t/s</span>
      </div>
      <div class="kpi-sub mono">p95 0.218s (-22%) · low T=1 c=104 (1,608) · FP8 144/64</div>
    </div>
    <div class="kpi k-ice">
      <div class="kpi-top">
        <span class="kpi-title">COLD PREFILL (4K → 1.048M)</span>
        <span class="kpi-badge mono">+56% vs Pure-FP8</span>
      </div>
      <div class="kpi-main">
        <span class="kpi-val mono">19,593</span>
        <span class="kpi-unit mono">pk ★ · 17.3K 1M</span>
      </div>
      <div class="kpi-sub mono">Pure-FP8: 12.6K pk / 11.7K 1M · 1M warm 68.3ms (2.2×!)</div>
    </div>
    <div class="kpi k-ice">
      <div class="kpi-top">
        <span class="kpi-title">SOLO C=1 (THINK OFF)</span>
        <span class="kpi-badge mono">UNIFORM OFF · 5W</span>
      </div>
      <div class="kpi-main">
        <span class="kpi-val mono">160.4</span>
        <span class="kpi-unit mono">JSON · 159 Agent</span>
      </div>
      <div class="kpi-sub mono">OFF: Code 156 · Chat 111 · Prose 96 (Agent TTFT 200ms)</div>
    </div>
    <div class="kpi k-gold">
      <div class="kpi-top">
        <span class="kpi-title">FRONTIER IQ v2 &amp; v1 (FRESH W5)</span>
        <span class="kpi-badge mono">615 t/s (+44%) ★</span>
      </div>
      <div class="kpi-main">
        <span class="kpi-val mono">89.04</span>
        <span class="kpi-unit mono">v2 · 92.60 v1 ★</span>
      </div>
      <div class="kpi-sub mono">60/60 AIME ★ · 86.7% APPS · 98.0% IFEval · 0 leak/cut</div>
    </div>
  </section>

  <!-- MAIN 3-COLUMN BODY -->
  <main class="body-grid">

    <!-- LEFT COLUMN: GOODPUT SLO & PREFILL -->
    <section class="col-panel">
      <div>
        <div class="col-hdr">
          <h2 class="col-title">GOODPUT SLO &amp; PREFILL</h2>
          <span class="col-sub mono">224 Slots · p95 &lt; 2.0s &amp; &ge; 15/u</span>
        </div>
        <table class="slo-table mono">
          <thead>
            <tr>
              <th>Conc</th>
              <th class="r">Agg t/s</th>
              <th class="r">Per-u</th>
              <th class="r">p95</th>
              <th class="r">Delta</th>
              <th class="r">Status</th>
            </tr>
          </thead>
          <tbody>
            <tr><td class="c-lbl">c=64 OFF</td><td class="r">1,988.8</td><td class="r">31.1</td><td class="r">0.18s</td><td class="r">FP8 1.71K</td><td class="r st-ice">PASS</td></tr>
            <tr><td class="c-lbl">c=128 OFF</td><td class="r">2,480.9</td><td class="r">19.4</td><td class="r">0.41s</td><td class="r">FP8 2.16K</td><td class="r st-ice">PASS</td></tr>
            <tr class="hi"><td class="c-lbl">c=176 OFF</td><td class="r agg">2,678.8</td><td class="r">15.2</td><td class="r">0.22s</td><td class="r">-22% p95</td><td class="r st-gold">MAX OFF ★</td></tr>
            <tr><td class="c-lbl">c=224 OFF</td><td class="r">2,862.8</td><td class="r">12.8</td><td class="r">0.23s</td><td class="r">+93 W4 ★</td><td class="r st-ice">PEAK 2.86K</td></tr>
            <tr class="hi"><td class="c-lbl">c=104 LOW</td><td class="r agg">1,608.1</td><td class="r">15.5</td><td class="r">0.82s</td><td class="r">+23 W4 ★</td><td class="r st-gold">MAX T=1 ★</td></tr>
            <tr class="hi"><td class="c-lbl">c=136 LOW</td><td class="r agg">2,050.7</td><td class="r">15.1</td><td class="r">1.00s</td><td class="r">-14% p95</td><td class="r st-gold">MAX T=0 ★</td></tr>
            <tr><td class="c-lbl">c=224 LOW</td><td class="r">2,253.3</td><td class="r">10.1</td><td class="r">1.59s</td><td class="r">+83 W4 ★</td><td class="r st-ice">PEAK T=0</td></tr>
          </tbody>
        </table>
      </div>

      <div>
        <div class="sub-lbl">COLD PREFILL LADDER (4K → 1.048M · 36/36 RULER NEEDLES)</div>
        <table class="pf-table mono">
          <tbody>
            <tr><td class="pf-d">4K / 8K</td><td class="pf-v">11.9 / 15.7K</td><td class="pf-n">0.35s / 0.52s (FP8: 9.5 / 10.7K)</td></tr>
            <tr><td class="pf-d">16K / 32K</td><td class="pf-v">17.8 / 19.2K</td><td class="pf-n">0.92s / 1.71s (FP8: 11.8 / 12.4K)</td></tr>
            <tr><td class="pf-d">64K / 128K</td><td class="pf-v">19.6★ / 19.4K</td><td class="pf-n">3.34s / 6.74s (153ms 128K warm)</td></tr>
            <tr><td class="pf-d">256K / 512K</td><td class="pf-v">19.2 / 18.5K</td><td class="pf-n">13.6s / 28.3s (RULER 157 / 150)</td></tr>
            <tr class="hi"><td class="pf-d">1.048M Ctx</td><td class="pf-v">17,336</td><td class="pf-n">60.5s (FP8 11.7K) · 68.3ms warm!</td></tr>
          </tbody>
        </table>
      </div>

      <div class="solo-strip mono">
        <div class="solo-tile"><div class="solo-k">JSON</div><div class="solo-v">160.4</div><div class="solo-s">OFF · low 153</div></div>
        <div class="solo-tile"><div class="solo-k">AGENTIC</div><div class="solo-v">159.2</div><div class="solo-s">OFF · low 163</div></div>
        <div class="solo-tile"><div class="solo-k">CODE</div><div class="solo-v">155.6</div><div class="solo-s">OFF · low 161</div></div>
        <div class="solo-tile"><div class="solo-k">CHAT</div><div class="solo-v">111.3</div><div class="solo-s">OFF · low 118</div></div>
        <div class="solo-tile"><div class="solo-k">PROSE</div><div class="solo-v">95.9</div><div class="solo-s">OFF · low 97</div></div>
      </div>

      <div class="roof-strip mono">
        <div class="roof-tile"><div class="roof-k">POWER / THERM</div><div class="roof-v">186.9 W</div><div class="roof-s">FE 71° / HP 64°C</div></div>
        <div class="roof-tile"><div class="roof-k">SASS (791 KRN)</div><div class="roof-v">0 LOC · 27 TMA</div><div class="roof-s">0 hot STK · 52/52 occ</div></div>
        <div class="roof-tile"><div class="roof-k">1.045M DEC/WARM</div><div class="roof-v">127.3 t/s</div><div class="roof-s">68.3ms w (15.3M!)</div></div>
      </div>
    </section>

    <!-- CENTER COLUMN: FRONTIER IQ v2 (100% FRESH WAVE 5) -->
    <section class="col-panel">
      <div>
        <div class="col-hdr">
          <h2 class="col-title">FRONTIER IQ v2</h2>
          <span class="col-sub mono">UK AISI · 100% Fresh W5 (1,638 items)</span>
        </div>
        <div class="bars-wrap" style="margin-top:6px;">
          {render_pillars()}
        </div>
      </div>

      <div class="voxel-strip mono">
        <span class="vx-lbl">VOXEL (low+tools)</span>
        <span class="vx-val">8W: 8/8 (8m38, 785 pk) · 104W: 104/104 (27m55, 3.07K pk, 83GL!)</span>
      </div>

      <div class="iq-modes mono">
        <div class="mode-tile m-gold"><div class="mode-k">FRONTIER v2</div><div class="mode-v">89.04</div><div class="mode-s">Fresh W5 · 1,638 ★</div></div>
        <div class="mode-tile m-gold"><div class="mode-k">IQ v1 (W5)</div><div class="mode-v">92.60</div><div class="mode-s">Fresh W5 · &gt;FP8 ★</div></div>
        <div class="mode-tile m-ice"><div class="mode-k">HUMANEVAL</div><div class="mode-v">98.78%</div><div class="mode-s">162/164 · Fast 99.4%</div></div>
        <div class="mode-tile m-ice"><div class="mode-k">KL · GREEDY</div><div class="mode-v">0.0109</div><div class="mode-s">48.5% (FP8 .005/51%)</div></div>
      </div>
    </section>

    <!-- RIGHT COLUMN: STACK & FIDELITY GATE -->
    <section class="col-panel">
      <div>
        <div class="col-hdr">
          <h2 class="col-title">STACK &amp; FIDELITY GATE</h2>
          <span class="col-sub mono">MXFP4+OEA vs Pure-FP8</span>
        </div>
        <div class="kw-grid" style="margin-top:6px;">
          <div class="kw kw-gold">
            <div class="kw-top"><span class="kw-t">TMA + AR+mHC</span><span class="kw-m mono">19.6K PK</span></div>
            <div class="kw-d">sm_121a 27 TMA kernels + fused AR+mHC+H32 + KV L2 prefetch → 2.86K pk</div>
          </div>
          <div class="kw kw-gold">
            <div class="kw-top"><span class="kw-t">H32 + MSE=2</span><span class="kw-m mono">-16% KL</span></div>
            <div class="kw-d">Block-32 FWHT + AWQ α=0 + k128 CF-MLP batch → 48.5% match, 60/60 AIME</div>
          </div>
          <div class="kw kw-ice">
            <div class="kw-top"><span class="kw-t">BUG #17/#17B</span><span class="kw-m mono">0 VIOL</span></div>
            <div class="kw-d">Opt-in StrictJF &amp; --no-tool-schema-grammar → 10K chaos 2.23× faster</div>
          </div>
          <div class="kw kw-ice">
            <div class="kw-top"><span class="kw-t">PURE-FP8 MODE</span><span class="kw-m mono">144 / 64</span></div>
            <div class="kw-d">Same binary (ALL 5+PRUNE+OEA off): 2,482 pk · 12.6K PF · 0.0051 KL</div>
          </div>
        </div>
      </div>

      <div>
        <div class="sub-lbl">VERIFICATION &amp; FIDELITY GATE (FRESH WAVE 5)</div>
        <table class="gate-table mono">
          <tbody>
            <tr><td class="g-k">KL · Match (Spd · FP8)</td><td class="g-v gold">.0109 (2/8·49%) · .0051 (3/8·51%)</td></tr>
            <tr><td class="g-k">Pure-FP8 Exact (5b4b673)</td><td class="g-v ice">144 OFF · 64 low · 11.7K 1M</td></tr>
            <tr><td class="g-k">tool_audit · API Conformance</td><td class="g-v gold">7 / 7 · 20/20 API (0L)</td></tr>
            <tr><td class="g-k">10K Chaos (Phase B · 1,132s)</td><td class="g-v gold">10,000/10K (0 viol · 496/497 thk)</td></tr>
            <tr><td class="g-k">RULER 4K→1M · 36-Turn JSON</td><td class="g-v ice">36/36 (150–166 t/s) · 36/36</td></tr>
            <tr><td class="g-k">SASS (791) · Swap · Idle</td><td class="g-v ice">0 LOC · 0.0M swap · 99.5% id</td></tr>
          </tbody>
        </table>
      </div>

      <div class="callout">
        <strong>Wave 5 (5b4b673 / f02a091) Fresh Proof:</strong> 22-probe ablated MXFP4+H32+OEA (<strong>KL 0.0109</strong> vs Pure-FP8 <strong>0.0051</strong>) hits all-time records: <strong>89.04 v2 / 92.60 v1</strong> (<strong>60/60 AIME</strong>, <strong>86.7% APPS</strong>, <strong>615 t/s</strong> = +44%), <strong>2,863 OFF pk</strong>, <strong>19.6K PF</strong>, &amp; <strong>83/104 rich GL</strong> Voxel.
      </div>

      <div class="badge-strip mono">
        <div class="b-tile bt-gold"><div class="b-v">89.04 v2</div><div class="b-l">92.60 v1 · 60/60 A</div></div>
        <div class="b-tile bt-gold"><div class="b-v">2,863 PK</div><div class="b-l">176 OFF · 104 LOW</div></div>
        <div class="b-tile bt-ice"><div class="b-v">19.6K PF</div><div class="b-l">FP8 12.6K · 68ms 1M</div></div>
        <div class="b-tile bt-gold"><div class="b-v">83/104 GL</div><div class="b-l">97 CLEAN · 10K PASS</div></div>
      </div>
    </section>

  </main>

  <!-- FOOTER -->
  <footer class="footer">
    <div><strong>Bonelli Systems</strong> · Applied AI Engineering · <strong>bonellisystems.com</strong> · Standard: <strong>bonellisystems/openllms-bench</strong></div>
    <div class="mono">Pico v2 (5b4b673 / f02a091 · Stock 1214 + Runtime MXFP4/OEA · CUDA 13.0 nvcc) · 4K Retina (3840×2160)</div>
  </footer>

</div>
</body>
</html>
"""

def main() -> None:
    HTML_PATH.write_text(HTML, encoding="utf-8")
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", args=["--disable-gpu", "--font-render-hinting=none"])
        page = browser.new_page(viewport={"width": 1280, "height": 720}, device_scale_factor=3)
        page.goto(HTML_PATH.as_uri(), wait_until="networkidle")
        page.evaluate("() => document.fonts.ready")
        page.wait_for_timeout(500)
        page.screenshot(path=str(PNG_PATH), full_page=False)
        browser.close()
    im = Image.open(PNG_PATH)
    assert im.size == (3840, 2160), f"Expected 3840x2160, got {im.size}"
    if ART_PATH:
        shutil.copy2(PNG_PATH, ART_PATH)
    print(f"OK: {PNG_PATH} ({im.size[0]}x{im.size[1]}, {PNG_PATH.stat().st_size:,} bytes)")

if __name__ == "__main__":
    main()
