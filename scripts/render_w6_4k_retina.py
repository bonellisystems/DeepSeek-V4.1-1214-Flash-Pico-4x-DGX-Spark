#!/usr/bin/env python3
"""Render the Bonelli Systems 4K Retina Card (1280x720 logical @ 3x = 3840x2160) for DeepSeek-V4.1-Flash-1214 Wave 6 Native.
100% fresh Wave 6 (6f46f96, CUDA 13.5.79, CUBIT_OPT_ENABLE=0) measurements across all 10 Frontier IQ v2 pillars (1,638 items),
uniform Thinking-OFF Solo C=1, and full side-by-side Native (0 FP4 target acts, OEA=off) vs opt-in --turbo disclosure."""
import os
import shutil
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright

REPO = Path(__file__).resolve().parent.parent
HTML_PATH = REPO / "assets" / "ds1214-4x-spark-w6-4k-retina.html"
PNG_PATH = REPO / "assets" / "ds1214-4x-spark-w6-retina-card.png"
ART_PATH = Path(os.environ["RETINA_ART_OUT"]) if os.environ.get("RETINA_ART_OUT") else None

PILLARS = [
    ("BBEH Extra Hard",   79.13, "W6 Full 230 (182/230)", "ice"),
    ("LiveBench",         91.54, "W6 Full 150 ★ RECORD",  "gold"),
    ("MuSR Deductive",    68.00, "W6 Full 150 (0 leak)",  "ice"),
    ("AIME 25+26",       100.00, "W6 60/60 ★ PERFECT!",   "gold"),
    ("GPQA Diamond",      90.40, "W6 179/198 (0 cut)",    "gold"),
    ("APPS-Competition",  86.67, "W6 26/30 (0 leak/cut)", "gold"),
    ("IFEval Strict",     95.89, "W6 Full 200 (0 cut)",   "gold"),
    ("MMLU-Pro",          89.50, "W6 179/200 (ties REC)", "gold"),
    ("BFCL v3 Tools",     82.81, "W6 212/256 (0 leak)",   "ice"),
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
<title>Bonelli Systems — DeepSeek-V4.1-Flash-1214 · 4× DGX Spark · Wave 6 Native 4K Retina Card</title>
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
          <span class="title-text">DEEPSEEK-V4.1-FLASH-<span class="g">1214</span> · 4× SPARK · <span class="g">WAVE 6</span></span>
          <span class="engine-pill mono">PICO V2 · 6F46F96</span>
        </div>
        <div class="subtitle">Stock 1214 Weights · Native FP8 + W73 Routed (0 FP4 Target Acts, OEA=off, W2 FP32) · CUDA 13.5.79 · KL .0041 (Turbo .0102)</div>
      </div>
    </div>
    <div class="hdr-pills">
      <div class="pill p-ice">
        <span class="pill-v mono">512 GB · 1,092 GB/s</span>
        <span class="pill-l mono">4× GB10 · 224 SLOTS · VISION ON</span>
      </div>
      <div class="pill p-gold">
        <span class="pill-v mono">KL .0041 · 65.1%</span>
        <span class="pill-l mono">4/8 EXACT · 7/7 TOOLS · 0 5XX</span>
      </div>
      <div class="pill p-gold">
        <span class="pill-v mono">88.33 v2 · 92.09 v1</span>
        <span class="pill-l mono">FRESH W6 (1,638) · FAST 89.93 ★</span>
      </div>
    </div>
  </header>

  <!-- TOP 4 KPI CARDS -->
  <section class="kpi-row">
    <div class="kpi k-gold">
      <div class="kpi-top">
        <span class="kpi-title">MAX GOODPUT SLO (NATIVE)</span>
        <span class="kpi-badge mono">TURBO: 184 / 2,771 ★</span>
      </div>
      <div class="kpi-main">
        <span class="kpi-val mono">152</span>
        <span class="kpi-unit mono">OFF · 2,306 t/s</span>
      </div>
      <div class="kpi-sub mono">p95 0.43s (+8 vs W5 FP8) · low T=1 c=56 (915) · T=0 c=112</div>
    </div>
    <div class="kpi k-ice">
      <div class="kpi-top">
        <span class="kpi-title">COLD PREFILL (4K → 1.048M)</span>
        <span class="kpi-badge mono">+47% vs W5 FP8 ★</span>
      </div>
      <div class="kpi-main">
        <span class="kpi-val mono">18,557</span>
        <span class="kpi-unit mono">128K · 17.1K 1M</span>
      </div>
      <div class="kpi-sub mono">SMB 19.4K pk · 1M 59.7s (1.02M) · Turbo 20.6K / 56.8s 1M!</div>
    </div>
    <div class="kpi k-ice">
      <div class="kpi-top">
        <span class="kpi-title">SOLO C=1 (THINK OFF)</span>
        <span class="kpi-badge mono">UNIFORM OFF · 5W</span>
      </div>
      <div class="kpi-main">
        <span class="kpi-val mono">150.6</span>
        <span class="kpi-unit mono">Agent · 150 JSON</span>
      </div>
      <div class="kpi-sub mono">OFF: Code 140 · Chat 93 · Prose 81 (Trb: Ag 197 · Cd 165)</div>
    </div>
    <div class="kpi k-gold">
      <div class="kpi-top">
        <span class="kpi-title">FRONTIER IQ v2 &amp; v1 (FRESH W6)</span>
        <span class="kpi-badge mono">FAST 89.93 ★ REC</span>
      </div>
      <div class="kpi-main">
        <span class="kpi-val mono">88.33</span>
        <span class="kpi-unit mono">v2 · 92.09 v1</span>
      </div>
      <div class="kpi-sub mono">60/60 AIME ★ · 99.4% HE · 91.5% Live ★ · 0 leak/cut</div>
    </div>
  </section>

  <!-- MAIN 3-COLUMN BODY -->
  <main class="body-grid">

    <!-- LEFT COLUMN: GOODPUT SLO & PREFILL -->
    <section class="col-panel">
      <div>
        <div class="col-hdr">
          <h2 class="col-title">GOODPUT SLO &amp; PREFILL</h2>
          <span class="col-sub mono">Native (0 FP4) · Turbo Ref</span>
        </div>
        <table class="slo-table mono">
          <thead>
            <tr>
              <th>Conc</th>
              <th class="r">Agg t/s</th>
              <th class="r">Per-u</th>
              <th class="r">p95</th>
              <th class="r">Turbo</th>
              <th class="r">Status</th>
            </tr>
          </thead>
          <tbody>
            <tr><td class="c-lbl">c=64 OFF</td><td class="r">1,666.1</td><td class="r">26.0</td><td class="r">0.33s</td><td class="r">1,953.6</td><td class="r st-ice">PASS</td></tr>
            <tr><td class="c-lbl">c=136 OFF</td><td class="r">2,312.6</td><td class="r">17.0</td><td class="r">0.17s</td><td class="r">2,566 @128</td><td class="r st-ice">PEAK NAT</td></tr>
            <tr class="hi"><td class="c-lbl">c=152 OFF</td><td class="r agg">2,306.2</td><td class="r">15.2</td><td class="r">0.43s</td><td class="r">2,771 @184★</td><td class="r st-gold">MAX OFF ★</td></tr>
            <tr><td class="c-lbl">c=224 OFF</td><td class="r">2,259.5</td><td class="r">10.1</td><td class="r">1.15s</td><td class="r">2,805.2</td><td class="r st-ice">CLIFF 160</td></tr>
            <tr class="hi"><td class="c-lbl">c=56 LOW</td><td class="r agg">915.2</td><td class="r">16.3</td><td class="r">0.52s</td><td class="r">1,707 @104★</td><td class="r st-gold">MAX T=1 ★</td></tr>
            <tr class="hi"><td class="c-lbl">c=112 LOW</td><td class="r agg">1,680.3</td><td class="r">15.0</td><td class="r">1.08s</td><td class="r">—</td><td class="r st-gold">MAX T=0 ★</td></tr>
            <tr><td class="c-lbl">c=224 LOW</td><td class="r">1,582.1</td><td class="r">7.1</td><td class="r">1.60s</td><td class="r">1,774.9</td><td class="r st-ice">PK T=1</td></tr>
          </tbody>
        </table>
      </div>

      <div>
        <div class="sub-lbl">COLD PREFILL LADDER (4K → 1.048M · 36/36 RULER NEEDLES)</div>
        <table class="pf-table mono">
          <tbody>
            <tr><td class="pf-d">4K / 8K</td><td class="pf-v">10.4 / 14.4K</td><td class="pf-n">0.38s / 0.55s (Turbo: 12.4 / 16.3K)</td></tr>
            <tr><td class="pf-d">16K / 32K</td><td class="pf-v">16.0 / 17.3K</td><td class="pf-n">0.98s / 1.89s (Turbo: 18.3 / 20.1K)</td></tr>
            <tr><td class="pf-d">64K / 128K</td><td class="pf-v">18.3 / 18.6K★</td><td class="pf-n">3.57s / 7.04s (SMB 19.4K · 156ms w)</td></tr>
            <tr><td class="pf-d">256K / 512K</td><td class="pf-v">18.4 / 17.9K</td><td class="pf-n">14.3s / 29.2s (Turbo 20.4 / 19.8K)</td></tr>
            <tr class="hi"><td class="pf-d">1.048M Ctx</td><td class="pf-v">17,119 ★</td><td class="pf-n">59.7s (1.02M) · 73.1ms w · Trb 56.8s!</td></tr>
          </tbody>
        </table>
      </div>

      <div class="solo-strip mono">
        <div class="solo-tile"><div class="solo-k">AGENTIC</div><div class="solo-v">150.6</div><div class="solo-s">OFF · low 153</div></div>
        <div class="solo-tile"><div class="solo-k">JSON</div><div class="solo-v">149.5</div><div class="solo-s">OFF · low 151</div></div>
        <div class="solo-tile"><div class="solo-k">CODE</div><div class="solo-v">139.6</div><div class="solo-s">OFF · low 148</div></div>
        <div class="solo-tile"><div class="solo-k">CHAT</div><div class="solo-v">93.4</div><div class="solo-s">OFF · low 101</div></div>
        <div class="solo-tile"><div class="solo-k">PROSE</div><div class="solo-v">80.9</div><div class="solo-s">OFF · low 81</div></div>
      </div>

      <div class="roof-strip mono">
        <div class="roof-tile"><div class="roof-k">POWER / THERM</div><div class="roof-v">196.2 W</div><div class="roof-s">FE 71° / HP 64°C</div></div>
        <div class="roof-tile"><div class="roof-k">SASS (855 KRN)</div><div class="roof-v">0 LOC · 44 TMA</div><div class="roof-s">0 fence · 52/52 occ</div></div>
        <div class="roof-tile"><div class="roof-k">1.045M DEC/WARM</div><div class="roof-v">107.6 t/s</div><div class="roof-s">73.1ms w (14.3M!)</div></div>
      </div>
    </section>

    <!-- CENTER COLUMN: FRONTIER IQ v2 (100% FRESH WAVE 6 NATIVE) -->
    <section class="col-panel">
      <div>
        <div class="col-hdr">
          <h2 class="col-title">FRONTIER IQ v2</h2>
          <span class="col-sub mono">UK AISI · 100% Fresh W6 (1,638 items)</span>
        </div>
        <div class="bars-wrap" style="margin-top:6px;">
          {render_pillars()}
        </div>
      </div>

      <div class="voxel-strip mono">
        <span class="vx-lbl">VOXEL (low+tools)</span>
        <span class="vx-val">8W: 8/8 (10m28, 8/8 cln, 6GL) · 56W: 56/56 (28m54, 1.60K pk, 42GL)</span>
      </div>

      <div class="iq-modes mono">
        <div class="mode-tile m-gold"><div class="mode-k">FRONTIER v2</div><div class="mode-v">88.33</div><div class="mode-s">Fresh W6 · 1,638</div></div>
        <div class="mode-tile m-gold"><div class="mode-k">FAST GATE (443)</div><div class="mode-v">89.93</div><div class="mode-s">+1.12pp REC ★</div></div>
        <div class="mode-tile m-ice"><div class="mode-k">HUMANEVAL</div><div class="mode-v">99.39%</div><div class="mode-s">163/164 · 179s ★</div></div>
        <div class="mode-tile m-ice"><div class="mode-k">KL · GREEDY</div><div class="mode-v">0.0041</div><div class="mode-s">4/8 · 65.1% match ★</div></div>
      </div>
    </section>

    <!-- RIGHT COLUMN: STACK & FIDELITY GATE -->
    <section class="col-panel">
      <div>
        <div class="col-hdr">
          <h2 class="col-title">STACK &amp; FIDELITY GATE</h2>
          <span class="col-sub mono">Native W73 + Opt-In Turbo</span>
        </div>
        <div class="kw-grid" style="margin-top:6px;">
          <div class="kw kw-gold">
            <div class="kw-top"><span class="kw-t">W73 + MULTI-W2</span><span class="kw-m mono">+47% FP8 PF</span></div>
            <div class="kw-d">Unified 32K W13 + 4-part W2 (B=4 16M L2) + WS128 S3 → 18.6K/59.7s 1M</div>
          </div>
          <div class="kw kw-gold">
            <div class="kw-top"><span class="kw-t">PF_IDX_MODE=2</span><span class="kw-m mono">0-ULP PARITY</span></div>
            <div class="kw-d">3-wave FP4 idx scan + 8M/4-slice AG + 0-drop RoCE → 0-diff 26K/78K/157K</div>
          </div>
          <div class="kw kw-ice">
            <div class="kw-top"><span class="kw-t">NATIVE FIDELITY</span><span class="kw-m mono">KL 0.0041</span></div>
            <div class="kw-d">0 FP4 target acts, OEA=off, FP32 W2 → 65.1% match, 0.87113 NLL, 8× less thk</div>
          </div>
          <div class="kw kw-ice">
            <div class="kw-top"><span class="kw-t">OPT-IN --TURBO</span><span class="kw-m mono">20.6K / 184</span></div>
            <div class="kw-d">Same binary: 184 OFF (2,771), 104 low (1,707), 56.8s 1M, KL 0.0102</div>
          </div>
        </div>
      </div>

      <div>
        <div class="sub-lbl">VERIFICATION &amp; FIDELITY GATE (FRESH WAVE 6)</div>
        <table class="gate-table mono">
          <tbody>
            <tr><td class="g-k">KL · Match (Nat · Trb)</td><td class="g-v gold">.0041 (4/8·65%) · .0102 (3/8·51%)</td></tr>
            <tr><td class="g-k">SMB 7-Lane (Native)</td><td class="g-v gold">19.4K PF · 11/12 Q · .87113 NLL</td></tr>
            <tr><td class="g-k">tool_audit · API · Vision</td><td class="g-v gold">7 / 7 · 20/20 API · Vision OK</td></tr>
            <tr><td class="g-k">10K Chaos (224 slots)</td><td class="g-v ice">9,990/10K (0 5xx/viol · 62/497 thk)</td></tr>
            <tr><td class="g-k">RULER 4K→1M · JSON-36</td><td class="g-v ice">36/36 (141–162 t/s) · 36/36 (0L)</td></tr>
            <tr><td class="g-k">SASS · Rust · RoCE · Swap</td><td class="g-v ice">0 LOC · 117/117 · 0 drop · 0 kB</td></tr>
          </tbody>
        </table>
      </div>

      <div class="callout">
        <strong>Wave 6 Native (6f46f96):</strong> Brings <strong>+47%</strong> native prefill (<strong>18.6K</strong> aligned / <strong>19.4K</strong> SMB / <strong>59.7s 1M</strong>) with <strong>0 FP4 target acts, OEA=off, Vision ON, KL 0.0041</strong> (65.1% match), <strong>89.93</strong> Fast IQ record, &amp; <strong>60/60 AIME</strong>. Opt-in <strong>--turbo</strong> hits <strong>20.6K PF</strong>, <strong>56.8s 1M</strong>, &amp; <strong>184 OFF SLO</strong>.
      </div>

      <div class="badge-strip mono">
        <div class="b-tile bt-gold"><div class="b-v">18.6K PF</div><div class="b-l">59.7s 1M · 19.4K</div></div>
        <div class="b-tile bt-gold"><div class="b-v">KL 0.0041</div><div class="b-l">4/8 · 65.1% · 0 FP4</div></div>
        <div class="b-tile bt-ice"><div class="b-v">89.93 FAST</div><div class="b-l">60/60 A · 99.4% HE</div></div>
        <div class="b-tile bt-gold"><div class="b-v">20.6K / 184</div><div class="b-l">SAME-BIN --TURBO ★</div></div>
      </div>
    </section>

  </main>

  <!-- FOOTER -->
  <footer class="footer">
    <div><strong>Bonelli Systems</strong> · Applied AI Engineering · <strong>bonellisystems.com</strong> · Standard: <strong>bonellisystems/openllms-bench</strong></div>
    <div class="mono">Pico v2 (6f46f96 · Stock 1214 · Native FP8+W73 / Opt-in Turbo · CUDA 13.5.79) · 4K Retina (3840×2160)</div>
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
