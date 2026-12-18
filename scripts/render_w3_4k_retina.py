#!/usr/bin/env python3
"""Render the Bonelli Systems 4K Retina Card (1280x720 logical @ 3x = 3840x2160) for DeepSeek-V4.1-Flash-1214 Wave 3."""
import os
import shutil
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright

REPO = Path(__file__).resolve().parent.parent
HTML_PATH = REPO / "assets" / "ds1214-4x-spark-w3-4k-retina.html"
PNG_PATH = REPO / "assets" / "ds1214-4x-spark-w3-retina-card.png"
ART_PATH = Path(os.environ["RETINA_ART_OUT"]) if os.environ.get("RETINA_ART_OUT") else None

PILLARS = [
    ("BBEH Extra Hard",  79.13, "W3 Fast 115 ★ · T2 73.0", "gold"),
    ("LiveBench",        91.62, "W2 T2 150 · W3 Fast 90.8", "gold"),
    ("MuSR Deductive",   72.00, "W2 T2 150 · -b3 72.7%",    "ice"),
    ("AIME 25+26",       95.00, "W2 T2 57/60 · 96.7% A26",  "gold"),
    ("GPQA Diamond",     89.90, "W2 T2 198 · -b3 92.2%*",   "ice"),
    ("APPS-Competition", 76.67, "W2 T2 23/30 · T=1 low",    "ice"),
    ("IFEval Strict",    98.36, "W2 T2 200 · Record",       "gold"),
    ("MMLU-Pro",         89.00, "W2 T2 178/200",            "gold"),
    ("BFCL v3 Tools",    85.94, "W3 Fast 64 · W2 T2 84.4",  "gold"),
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
<title>Bonelli Systems — DeepSeek-V4.1-Flash-1214 · 4× DGX Spark · Wave 3 4K Retina Card</title>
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
    font-size: 8.8px;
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
  .pill-l {{ font-size: 7.5px; font-weight: 600; letter-spacing: 0.06em; color: var(--ink-3); text-transform: uppercase; }}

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
    font-size: 8.5px;
    font-weight: 700;
    letter-spacing: 0.08em;
    color: var(--ink-3);
    text-transform: uppercase;
    white-space: nowrap;
  }}

  .kpi-badge {{
    font-size: 8px;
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
    font-size: 11px;
    font-weight: 700;
    color: var(--ink-2);
  }}

  .kpi-sub {{
    font-size: 8.4px;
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
    font-size: 8.5px;
    font-weight: 600;
    color: var(--ink-3);
    white-space: nowrap;
  }}

  /* LEFT COLUMN TABLES & STRIPS */
  .slo-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 9px;
  }}

  .slo-table th {{
    text-align: left;
    font-size: 7.5px;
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
    font-size: 8px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--ink-3);
    margin-bottom: 3px;
  }}

  .pf-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 8.8px;
  }}

  .pf-table td {{
    padding: 2.8px 3px;
    border-bottom: 1px solid var(--border-soft);
    white-space: nowrap;
  }}

  .pf-table td.pf-d {{ color: var(--ink); font-weight: 700; width: 76px; }}
  .pf-table td.pf-v {{ color: var(--ice-bright); font-weight: 800; text-align: right; width: 82px; padding-right: 8px; }}
  .pf-table td.pf-n {{ color: var(--ink-2); font-size: 8.1px; }}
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
    padding: 4px 4px;
    text-align: center;
    min-width: 0;
  }}

  .solo-k {{ font-size: 7px; font-weight: 700; letter-spacing: 0.06em; color: var(--ink-3); }}
  .solo-v {{ font-size: 12px; font-weight: 800; color: var(--gold-bright); line-height: 1.15; }}
  .solo-s {{ font-size: 7px; color: var(--ink-2); white-space: nowrap; }}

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
  .roof-v {{ font-size: 11px; font-weight: 800; color: var(--ink); line-height: 1.15; white-space: nowrap; }}
  .roof-s {{ font-size: 7.3px; color: var(--ice-bright); white-space: nowrap; }}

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
    font-size: 8px;
    font-weight: 600;
    color: var(--ink-3);
  }}

  .bar-val {{
    font-size: 10.5px;
    font-weight: 800;
    min-width: 44px;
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
    font-size: 8.3px;
    white-space: nowrap;
    gap: 6px;
  }}

  .vx-lbl {{ font-weight: 800; color: var(--gold-bright); letter-spacing: 0.05em; }}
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
    padding: 5px 6px;
    text-align: center;
    min-width: 0;
  }}

  .mode-tile.m-gold {{ border-color: var(--gold-dim); }}
  .mode-tile.m-ice  {{ border-color: var(--ice-dim); }}

  .mode-k {{ font-size: 7.2px; font-weight: 700; letter-spacing: 0.05em; color: var(--ink-3); text-transform: uppercase; white-space: nowrap; }}
  .mode-v {{ font-size: 13px; font-weight: 800; line-height: 1.15; white-space: nowrap; }}
  .m-gold .mode-v {{ color: var(--gold-bright); }}
  .m-ice  .mode-v {{ color: var(--ice-bright); }}
  .mode-s {{ font-size: 7.1px; color: var(--ink-2); white-space: nowrap; }}

  /* RIGHT COLUMN: KERNELS & PROOF GATE */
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

  .kw-t {{ font-size: 7.8px; font-weight: 800; color: var(--ink); letter-spacing: 0.03em; white-space: nowrap; }}
  .kw-m {{ font-size: 7.8px; font-weight: 800; white-space: nowrap; }}
  .kw-gold .kw-m {{ color: var(--gold-bright); }}
  .kw-ice  .kw-m {{ color: var(--ice-bright); }}
  .kw-d {{ font-size: 7.7px; color: var(--ink-2); line-height: 1.3; }}

  .gate-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 8.7px;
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
    font-size: 8.0px;
    color: var(--ink-2);
    line-height: 1.36;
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

  .b-v {{ font-size: 10.5px; font-weight: 800; line-height: 1.15; white-space: nowrap; }}
  .bt-gold .b-v {{ color: var(--gold-bright); }}
  .bt-ice  .b-v {{ color: var(--ice-bright); }}
  .b-l {{ font-size: 6.6px; font-weight: 700; letter-spacing: 0.03em; color: var(--ink-3); text-transform: uppercase; white-space: nowrap; }}

  /* FOOTER */
  .footer {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding-top: 6px;
    border-top: 1px solid var(--border);
    font-size: 8.5px;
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
          <span class="title-text">DEEPSEEK-V4.1-FLASH-<span class="g">1214</span> · 4× SPARK · <span class="g">WAVE 3</span></span>
          <span class="engine-pill mono">PICO V2 · 2BC497E</span>
        </div>
        <div class="subtitle">100% Unmodified Stock 552B MoE + 96G Engram + 1214 Vision · 0 Hot Stack / 0 Local · Stock CUDA 13.0 nvcc · 400G CX-7 · $0 API</div>
      </div>
    </div>
    <div class="hdr-pills">
      <div class="pill p-ice">
        <span class="pill-v mono">512 GB · 1,092 GB/s</span>
        <span class="pill-l mono">4× GB10 · 224 SLOTS · 3003 MHz</span>
      </div>
      <div class="pill p-gold">
        <span class="pill-v mono">10,000 / 10K PASS</span>
        <span class="pill-l mono">0.0130 KL · 0/0/0 SAN · 36/36 MN</span>
      </div>
      <div class="pill p-gold">
        <span class="pill-v mono">90.30 v1 · 86.88 v2</span>
        <span class="pill-l mono">88.52 FAST (443) · 0 LEAK</span>
      </div>
    </div>
  </header>

  <!-- TOP 4 KPI CARDS -->
  <section class="kpi-row">
    <div class="kpi k-gold">
      <div class="kpi-top">
        <span class="kpi-title">MAX GOODPUT SLO (224 SLOTS)</span>
        <span class="kpi-badge mono">+8 T=1 · 2,703 PK</span>
      </div>
      <div class="kpi-main">
        <span class="kpi-val mono">160</span>
        <span class="kpi-unit mono">OFF · 2,503 t/s</span>
      </div>
      <div class="kpi-sub mono">OFF pk 2,703 · low T=0 c=128 1,924 · T=1 c=96 1,467</div>
    </div>
    <div class="kpi k-ice">
      <div class="kpi-top">
        <span class="kpi-title">COLD PREFILL (4K → 1.048M)</span>
        <span class="kpi-badge mono">59.91s @ 1.045M!</span>
      </div>
      <div class="kpi-main">
        <span class="kpi-val mono">19,114</span>
        <span class="kpi-unit mono">pk · 17.5K @ 1M</span>
      </div>
      <div class="kpi-sub mono">128K 19.1K · 256K 18.9K · 512K 18.3K · 70.1ms warm</div>
    </div>
    <div class="kpi k-ice">
      <div class="kpi-top">
        <span class="kpi-title">SOLO DECODE (C=1 · 5W)</span>
        <span class="kpi-badge mono">214 PK · -43% TTFT</span>
      </div>
      <div class="kpi-main">
        <span class="kpi-val mono">186.1</span>
        <span class="kpi-unit mono">Agent · 181 Code</span>
      </div>
      <div class="kpi-sub mono">Code 181 (214pk) · JSON 178 · Agent 186 max · Prose 102</div>
    </div>
    <div class="kpi k-gold">
      <div class="kpi-top">
        <span class="kpi-title">FRONTIER IQ v2 &amp; v1</span>
        <span class="kpi-badge mono">88.52 FAST · 0 LEAK</span>
      </div>
      <div class="kpi-main">
        <span class="kpi-val mono">90.30</span>
        <span class="kpi-unit mono">v1 · 86.88 v2</span>
      </div>
      <div class="kpi-sub mono">Fast: 79.1% BBEH ★ · 85.9% BFCL · 98.2% HE · 90.8% Live</div>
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
            <tr><td class="c-lbl">c=64 OFF</td><td class="r">1,924.0</td><td class="r">30.1</td><td class="r">0.42s</td><td class="r">+178 W2</td><td class="r st-ice">PASS</td></tr>
            <tr><td class="c-lbl">c=128 OFF</td><td class="r">2,415.1</td><td class="r">18.9</td><td class="r">0.50s</td><td class="r">144: 2.48K</td><td class="r st-ice">PASS</td></tr>
            <tr class="hi"><td class="c-lbl">c=160 OFF</td><td class="r agg">2,502.7</td><td class="r">15.6</td><td class="r">0.63s</td><td class="r">-21% p95</td><td class="r st-gold">MAX OFF ★</td></tr>
            <tr><td class="c-lbl">c=224 OFF</td><td class="r">2,702.5</td><td class="r">12.1</td><td class="r">0.93s</td><td class="r">+127 W2</td><td class="r st-ice">PEAK 2.7K</td></tr>
            <tr class="hi"><td class="c-lbl">c=96 LOW</td><td class="r agg">1,466.8</td><td class="r">15.3</td><td class="r">1.04s</td><td class="r">+8 sl T=1</td><td class="r st-gold">MAX T=1 ★</td></tr>
            <tr class="hi"><td class="c-lbl">c=128 LOW</td><td class="r agg">1,924.1</td><td class="r">15.0</td><td class="r">1.40s</td><td class="r">+2 sl T=0</td><td class="r st-gold">MAX T=0 ★</td></tr>
            <tr><td class="c-lbl">c=224 LOW</td><td class="r">2,136.0</td><td class="r">9.5</td><td class="r">2.23s</td><td class="r">T=1: 1.84K</td><td class="r st-ice">PEAK +141</td></tr>
          </tbody>
        </table>
      </div>

      <div>
        <div class="sub-lbl">COLD PREFILL LADDER (4K → 1.048M · 36/36 RULER NEEDLES)</div>
        <table class="pf-table mono">
          <tbody>
            <tr><td class="pf-d">4K / 8K</td><td class="pf-v">10.3 / 12.4K</td><td class="pf-n">0.40s / 0.66s (RULER 8/8)</td></tr>
            <tr><td class="pf-d">16K / 32K</td><td class="pf-v">15.8 / 17.6K</td><td class="pf-n">1.03s / 1.86s (+1.2K vs W2)</td></tr>
            <tr><td class="pf-d">64K / 128K</td><td class="pf-v">18.6 / 19.1K ★</td><td class="pf-n">3.52s / 6.84s (All-Time Pk!)</td></tr>
            <tr><td class="pf-d">256K / 512K</td><td class="pf-v">18.9 / 18.3K</td><td class="pf-n">13.8s / 28.6s (RULER 8/8)</td></tr>
            <tr class="hi"><td class="pf-d">1.045M Ctx</td><td class="pf-v">17,450 ★</td><td class="pf-n">59.91s! · 70.1ms w · 109.4 dec</td></tr>
          </tbody>
        </table>
      </div>

      <div class="solo-strip mono">
        <div class="solo-tile"><div class="solo-k">AGENTIC</div><div class="solo-v">186.1</div><div class="solo-s">194 pk max</div></div>
        <div class="solo-tile"><div class="solo-k">CODE</div><div class="solo-v">181.1</div><div class="solo-s">214 pk low</div></div>
        <div class="solo-tile"><div class="solo-k">JSON</div><div class="solo-v">177.5</div><div class="solo-s">194 pk off</div></div>
        <div class="solo-tile"><div class="solo-k">CHAT</div><div class="solo-v">118.2</div><div class="solo-s">124 pk max</div></div>
        <div class="solo-tile"><div class="solo-k">PROSE</div><div class="solo-v">101.8</div><div class="solo-s">109 pk max</div></div>
      </div>

      <div class="roof-strip mono">
        <div class="roof-tile"><div class="roof-k">POWER / THERM</div><div class="roof-v">191.3 W</div><div class="roof-s">67.2°C · 14.1 t/s/W</div></div>
        <div class="roof-tile"><div class="roof-k">ZERO HOT SPILL</div><div class="roof-v">0 / 634</div><div class="roof-s">0 LOC · 0 Hot STK</div></div>
        <div class="roof-tile"><div class="roof-k">1.045M WARM/DEC</div><div class="roof-v">70.1 ms</div><div class="roof-s">14.9M eff · 109.4 t/s</div></div>
      </div>
    </section>

    <!-- CENTER COLUMN: FRONTIER IQ v2 -->
    <section class="col-panel">
      <div>
        <div class="col-hdr">
          <h2 class="col-title">FRONTIER IQ v2</h2>
          <span class="col-sub mono">UK AISI · W3 Fast (443) + W2 Full T2</span>
        </div>
        <div class="bars-wrap" style="margin-top:6px;">
          {render_pillars()}
        </div>
      </div>

      <div class="voxel-strip mono">
        <span class="vx-lbl">VOXEL (low+tools)</span>
        <span class="vx-val">8W: 8/8 (7m26, 670 pk) · 96W: 96/96 (26m05, 2.93K pk)</span>
      </div>

      <div class="iq-modes mono">
        <div class="mode-tile m-gold"><div class="mode-k">FRONTIER v2</div><div class="mode-v">86.88</div><div class="mode-s">W2 T2 · 88.52 Fast</div></div>
        <div class="mode-tile m-gold"><div class="mode-k">IQ v1 (W2)</div><div class="mode-v">90.30</div><div class="mode-s">0 leak · 560 Fast</div></div>
        <div class="mode-tile m-ice"><div class="mode-k">HUMANEVAL</div><div class="mode-v">98.17%</div><div class="mode-s">W3 Fast (W2 98.8)</div></div>
        <div class="mode-tile m-ice"><div class="mode-k">KL FIDELITY</div><div class="mode-v">0.0130</div><div class="mode-s">-21.3% vs W2 ★</div></div>
      </div>
    </section>

    <!-- RIGHT COLUMN: STACK & PROOF GATE -->
    <section class="col-panel">
      <div>
        <div class="col-hdr">
          <h2 class="col-title">STACK &amp; PROOF GATE</h2>
          <span class="col-sub mono">Stock nvcc · 100% Stock 1214</span>
        </div>
        <div class="kw-grid" style="margin-top:6px;">
          <div class="kw kw-gold">
            <div class="kw-top"><span class="kw-t">PF + 59.91s 1M</span><span class="kw-m mono">19.1K PK</span></div>
            <div class="kw-d">Replay elimination + 4K→1M sweep → 19.1K @ 128K · 70.1ms warm</div>
          </div>
          <div class="kw kw-gold">
            <div class="kw-top"><span class="kw-t">COMPACT PACKING</span><span class="kw-m mono">2,703 PK</span></div>
            <div class="kw-d">Compact row packing + wide kernels → +127 OFF, +141 low, +8 T=1</div>
          </div>
          <div class="kw kw-ice">
            <div class="kw-top"><span class="kw-t">BUG #14C + CED</span><span class="kw-m mono">0 FAULT</span></div>
            <div class="kw-d">Per-entry needs_ced split + NaN clamp + fail-fast wait (9/9 Test)</div>
          </div>
          <div class="kw kw-ice">
            <div class="kw-top"><span class="kw-t">36/36 RULER/JSON</span><span class="kw-m mono">0.0130 KL</span></div>
            <div class="kw-d">-21.3% KL · 100% 4K→1M needles · 36/36 JSON · -43% Agent TTFT</div>
          </div>
        </div>
      </div>

      <div>
        <div class="sub-lbl">ZERO-COMPROMISE VERIFICATION GATE</div>
        <table class="gate-table mono">
          <tbody>
            <tr><td class="g-k">KL Parity vs Pure-FP8 Gold</td><td class="g-v gold">0.0130 (-21.3% &lt; W2)</td></tr>
            <tr><td class="g-k">OpenAI + Anthropic tool_audit</td><td class="g-v gold">7 / 7 · 20/20 API (0L)</td></tr>
            <tr><td class="g-k">10K-Client Chaos Swarm (224s)</td><td class="g-v gold">10,000 / 10,000 PASS</td></tr>
            <tr><td class="g-k">RULER 4K→1M · 36-Turn JSON</td><td class="g-v ice">36/36 (100%) · 36/36</td></tr>
            <tr><td class="g-k">SASS (634) · Inv · Sanitizer</td><td class="g-v ice">0 LOC · 0 Hot · 0/0/0</td></tr>
            <tr><td class="g-k">Thermals · Power · Swap</td><td class="g-v ice">67.2°C · 191W · 0.0M</td></tr>
          </tbody>
        </table>
      </div>

      <div class="callout">
        <strong>Wave 3 Post-Wave Ratchet (2bc497e)</strong> hits <strong>19,114 pk @ 128K</strong>, <strong>59.91s @ 1.045M</strong> (70.1ms warm, <strong>109.4 dec</strong>), <strong>2,703 OFF / 2,136 low pk</strong>, <strong>c=96 T=1 (+8)</strong> &amp; <strong>c=128 T=0 (+2)</strong> SLO, <strong>-21.3% KL</strong> (0.0130), <strong>36/36 RULER</strong>, <strong>79.1% BBEH Fast</strong>, <strong>96/96 Voxel (2.93K pk)</strong>, and locks <strong>Bug #14C</strong> at 0/0/0 sanitizer.
      </div>

      <div class="badge-strip mono">
        <div class="b-tile bt-gold"><div class="b-v">10K PASS</div><div class="b-l">0 5XX · 0 RESTART</div></div>
        <div class="b-tile bt-gold"><div class="b-v">160 / 96</div><div class="b-l">OFF · LOW T=1 SLO</div></div>
        <div class="b-tile bt-ice"><div class="b-v">59.91s 1M</div><div class="b-l">19.1K PK · 70ms W</div></div>
        <div class="b-tile bt-gold"><div class="b-v">0.0130 KL</div><div class="b-l">36/36 MN · 0 SPILL</div></div>
      </div>
    </section>

  </main>

  <!-- FOOTER -->
  <footer class="footer">
    <div><strong>Bonelli Systems</strong> · Applied AI Engineering · <strong>bonellisystems.com</strong> · Standard: <strong>bonellisystems/openllms-bench</strong></div>
    <div class="mono">Pico v2 (ds41f-4xgx10-switchless · Wave 3 2bc497e · Stock CUDA 13.0 nvcc) · 4K Retina Edition (3840×2160)</div>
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
