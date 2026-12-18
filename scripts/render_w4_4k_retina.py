#!/usr/bin/env python3
"""Render the Bonelli Systems 4K Retina Card (1280x720 logical @ 3x = 3840x2160) for DeepSeek-V4.1-Flash-1214 Wave 4."""
import os
import shutil
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright

REPO = Path(__file__).resolve().parent.parent
HTML_PATH = REPO / "assets" / "ds1214-4x-spark-w4-4k-retina.html"
PNG_PATH = REPO / "assets" / "ds1214-4x-spark-w4-retina-card.png"
ART_PATH = Path(os.environ["RETINA_ART_OUT"]) if os.environ.get("RETINA_ART_OUT") else None

PILLARS = [
    ("BBEH Extra Hard",  81.74, "W4 Fast 115 ★ · +2.6pp",   "gold"),
    ("LiveBench",        91.62, "W2 T2 150 · W4 Fast 90.1", "gold"),
    ("MuSR Deductive",   72.00, "W2 T2 150 · -b3 72.7%",    "ice"),
    ("AIME 25+26",       95.00, "W2 T2 57/60 · 96.7% A26",  "gold"),
    ("GPQA Diamond",     89.90, "W2 T2 198 · -b3 92.2%*",   "ice"),
    ("APPS-Competition", 76.67, "W2 T2 23/30 · T=1 low",    "ice"),
    ("IFEval Strict",    98.36, "W2 T2 200 · Record",       "gold"),
    ("MMLU-Pro",         89.00, "W2 T2 178/200",            "gold"),
    ("BFCL v3 Tools",    84.38, "W4 Fast 64 · W2 T2 84.4",  "gold"),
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
<title>Bonelli Systems — DeepSeek-V4.1-Flash-1214 · 4× DGX Spark · Wave 4 4K Retina Card</title>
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
    font-size: 8.1px;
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
          <span class="title-text">DEEPSEEK-V4.1-FLASH-<span class="g">1214</span> · 4× SPARK · <span class="g">WAVE 4</span></span>
          <span class="engine-pill mono">PICO V2 · 79A64C4</span>
        </div>
        <div class="subtitle">100% Unmodified Stock 552B MoE + 96G Engram + 1214 Vision · 0 Local / 0 Hot Stack · Stock CUDA 13.0 nvcc · 400G CX-7 · $0 API</div>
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
        <span class="pill-l mono">88.75 FAST (443) · 0 LEAK</span>
      </div>
    </div>
  </header>

  <!-- TOP 4 KPI CARDS -->
  <section class="kpi-row">
    <div class="kpi k-gold">
      <div class="kpi-top">
        <span class="kpi-title">MAX GOODPUT SLO (224 SLOTS)</span>
        <span class="kpi-badge mono">+16 OFF · +8 LOW</span>
      </div>
      <div class="kpi-main">
        <span class="kpi-val mono">176</span>
        <span class="kpi-unit mono">OFF · 2,687 t/s</span>
      </div>
      <div class="kpi-sub mono">OFF pk 2,770 · low T=0 c=136 2,057 · T=1 c=104 1,585</div>
    </div>
    <div class="kpi k-ice">
      <div class="kpi-top">
        <span class="kpi-title">COLD PREFILL (4K → 1.048M)</span>
        <span class="kpi-badge mono">+8..26% 4K–64K</span>
      </div>
      <div class="kpi-main">
        <span class="kpi-val mono">19,399</span>
        <span class="kpi-unit mono">pk · 17.4K @ 1M</span>
      </div>
      <div class="kpi-sub mono">64K 19.4K ★ · 128K 19.2K · 1M 125/128 dec (+36%)</div>
    </div>
    <div class="kpi k-ice">
      <div class="kpi-top">
        <span class="kpi-title">SOLO DECODE (C=1 · 5W)</span>
        <span class="kpi-badge mono">206 PK · +36% @1M</span>
      </div>
      <div class="kpi-main">
        <span class="kpi-val mono">191.7</span>
        <span class="kpi-unit mono">Agent · 174 JSON</span>
      </div>
      <div class="kpi-sub mono">Agent 192 max (206pk) · Code 174 (198pk) · 1M 128.4</div>
    </div>
    <div class="kpi k-gold">
      <div class="kpi-top">
        <span class="kpi-title">FRONTIER IQ v2 &amp; v1</span>
        <span class="kpi-badge mono">88.75 FAST · 0 LEAK</span>
      </div>
      <div class="kpi-main">
        <span class="kpi-val mono">90.30</span>
        <span class="kpi-unit mono">v1 · 86.88 v2</span>
      </div>
      <div class="kpi-sub mono">Fast: 81.7% BBEH ★ · 98.8% HE · 90.1% Live · 84.4% BFCL</div>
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
            <tr><td class="c-lbl">c=64 OFF</td><td class="r">2,055.7</td><td class="r">32.1</td><td class="r">0.31s</td><td class="r">+132 W3</td><td class="r st-ice">PASS</td></tr>
            <tr><td class="c-lbl">c=128 OFF</td><td class="r">2,512.3</td><td class="r">19.6</td><td class="r">0.37s</td><td class="r">144: 2.61K</td><td class="r st-ice">PASS</td></tr>
            <tr class="hi"><td class="c-lbl">c=176 OFF</td><td class="r agg">2,686.6</td><td class="r">15.3</td><td class="r">0.28s</td><td class="r">+16 slots!</td><td class="r st-gold">MAX OFF ★</td></tr>
            <tr><td class="c-lbl">c=224 OFF</td><td class="r">2,769.6</td><td class="r">12.4</td><td class="r">0.49s</td><td class="r">+67 / -47%</td><td class="r st-ice">PEAK 2.77K</td></tr>
            <tr class="hi"><td class="c-lbl">c=104 LOW</td><td class="r agg">1,585.2</td><td class="r">15.2</td><td class="r">0.80s</td><td class="r">+8 sl T=1</td><td class="r st-gold">MAX T=1 ★</td></tr>
            <tr class="hi"><td class="c-lbl">c=136 LOW</td><td class="r agg">2,056.8</td><td class="r">15.1</td><td class="r">1.15s</td><td class="r">+8 sl T=0</td><td class="r st-gold">MAX T=0 ★</td></tr>
            <tr><td class="c-lbl">c=224 LOW</td><td class="r">2,170.5</td><td class="r">9.7</td><td class="r">1.61s</td><td class="r">T=1: 1.80K</td><td class="r st-ice">PEAK +35</td></tr>
          </tbody>
        </table>
      </div>

      <div>
        <div class="sub-lbl">COLD PREFILL LADDER (4K → 1.048M · 36/36 RULER NEEDLES)</div>
        <table class="pf-table mono">
          <tbody>
            <tr><td class="pf-d">4K / 8K</td><td class="pf-v">11.9 / 15.6K</td><td class="pf-n">0.34s / 0.52s (+16–26% W3!)</td></tr>
            <tr><td class="pf-d">16K / 32K</td><td class="pf-v">17.7 / 19.0K</td><td class="pf-n">0.92s / 1.72s (+8–12% W3!)</td></tr>
            <tr><td class="pf-d">64K / 128K</td><td class="pf-v">19.4★ / 19.2K</td><td class="pf-n">3.37s / 6.81s (152ms 128K w)</td></tr>
            <tr><td class="pf-d">256K / 512K</td><td class="pf-v">19.0 / 18.3K</td><td class="pf-n">13.8s / 28.5s (RULER 173/167)</td></tr>
            <tr class="hi"><td class="pf-d">1.048M Ctx</td><td class="pf-v">17,371 ★</td><td class="pf-n">60.34s · 149ms w · 128.4 dec!</td></tr>
          </tbody>
        </table>
      </div>

      <div class="solo-strip mono">
        <div class="solo-tile"><div class="solo-k">AGENTIC</div><div class="solo-v">191.7</div><div class="solo-s">206 pk max</div></div>
        <div class="solo-tile"><div class="solo-k">JSON</div><div class="solo-v">173.8</div><div class="solo-s">186 pk off</div></div>
        <div class="solo-tile"><div class="solo-k">CODE</div><div class="solo-v">173.5</div><div class="solo-s">198 pk low</div></div>
        <div class="solo-tile"><div class="solo-k">CHAT</div><div class="solo-v">118.8</div><div class="solo-s">127 pk low</div></div>
        <div class="solo-tile"><div class="solo-k">PROSE</div><div class="solo-v">98.0</div><div class="solo-s">102 pk max</div></div>
      </div>

      <div class="roof-strip mono">
        <div class="roof-tile"><div class="roof-k">POWER / THERM</div><div class="roof-v">211.0 W</div><div class="roof-s">67.5°C · 13.1 t/s/W</div></div>
        <div class="roof-tile"><div class="roof-k">ZERO HOT SPILL</div><div class="roof-v">0 / 658</div><div class="roof-s">0 LOC · 52/52 occ</div></div>
        <div class="roof-tile"><div class="roof-k">1.045M DEC/WARM</div><div class="roof-v">128.4 t/s</div><div class="roof-s">+36% W3 · 149ms w</div></div>
      </div>
    </section>

    <!-- CENTER COLUMN: FRONTIER IQ v2 -->
    <section class="col-panel">
      <div>
        <div class="col-hdr">
          <h2 class="col-title">FRONTIER IQ v2</h2>
          <span class="col-sub mono">UK AISI · W4 Fast (443) + W2 Full T2</span>
        </div>
        <div class="bars-wrap" style="margin-top:6px;">
          {render_pillars()}
        </div>
      </div>

      <div class="voxel-strip mono">
        <span class="vx-lbl">VOXEL (low+tools)</span>
        <span class="vx-val">8W: 8/8 (6m18, 869 pk) · 104W: 104/104 (27m18, 3.11K pk!)</span>
      </div>

      <div class="iq-modes mono">
        <div class="mode-tile m-gold"><div class="mode-k">FRONTIER v2</div><div class="mode-v">86.88</div><div class="mode-s">W2 T2 · 88.75 Fast</div></div>
        <div class="mode-tile m-gold"><div class="mode-k">IQ v1 (W2)</div><div class="mode-v">90.30</div><div class="mode-s">0 leak · 580 Fast</div></div>
        <div class="mode-tile m-ice"><div class="mode-k">HUMANEVAL</div><div class="mode-v">98.78%</div><div class="mode-s">162/164 · 247s (-32s)</div></div>
        <div class="mode-tile m-ice"><div class="mode-k">KL FIDELITY</div><div class="mode-v">0.0130</div><div class="mode-s">Bit-Exact vs W3 ★</div></div>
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
            <div class="kw-top"><span class="kw-t">WIDE_CERT + ATTN</span><span class="kw-m mono">176 / 104</span></div>
            <div class="kw-d">Dense64 + R≥256 fast-path + 4B e2m1x8 attn → +16 OFF, +8 low SLO</div>
          </div>
          <div class="kw kw-gold">
            <div class="kw-top"><span class="kw-t">PF + 1M DECODE</span><span class="kw-m mono">19.4K PK</span></div>
            <div class="kw-d">Slice-pipelined agF + lazy-chord + evolved GEMV → +36% 1M dec</div>
          </div>
          <div class="kw kw-ice">
            <div class="kw-top"><span class="kw-t">CX-7 TD + SENSOR</span><span class="kw-m mono">-56% P95</span></div>
            <div class="kw-d">Lockless ibv_qp_ex (924B inline) + k+1/k+2 Engram → 0.28s c=176</div>
          </div>
          <div class="kw kw-ice">
            <div class="kw-top"><span class="kw-t">BUG #15/#16 LOCK</span><span class="kw-m mono">10K PASS</span></div>
            <div class="kw-d">Engram bounds + Session* lookup + big-slot fix (8/8 inv · 52/52)</div>
          </div>
        </div>
      </div>

      <div>
        <div class="sub-lbl">ZERO-COMPROMISE VERIFICATION GATE</div>
        <table class="gate-table mono">
          <tbody>
            <tr><td class="g-k">KL Parity vs Pure-FP8 Gold</td><td class="g-v gold">0.0130 (Bit-Exact W3)</td></tr>
            <tr><td class="g-k">OpenAI + Anthropic tool_audit</td><td class="g-v gold">7 / 7 · 20/20 API (0L)</td></tr>
            <tr><td class="g-k">10K-Client Chaos Swarm (224s)</td><td class="g-v gold">10,000 / 10,000 PASS</td></tr>
            <tr><td class="g-k">RULER 4K→1M · 36-Turn JSON</td><td class="g-v ice">36/36 (181 t/s) · 36/36</td></tr>
            <tr><td class="g-k">SASS (658) · Inv · Sanitizer</td><td class="g-v ice">0 LOC · 52/52 · 0/0/0</td></tr>
            <tr><td class="g-k">Thermals · Power · Swap</td><td class="g-v ice">67.5°C · 211W · 0.0M</td></tr>
          </tbody>
        </table>
      </div>

      <div class="callout">
        <strong>Wave 4 Post-Wave Ratchet (79a64c4)</strong> lifts MAX SLO to <strong>c=176 OFF (+16, 2,687 t/s, 0.28s p95)</strong>, <strong>c=104 low T=1 (+8)</strong> &amp; <strong>c=136 T=0 (+8)</strong>, <strong>2,770 OFF pk</strong>, <strong>19,399 64K cold PF</strong>, <strong>+36% 1M dec (128.4)</strong>, <strong>88.75 Fast IQ (81.7% BBEH ★)</strong>, and <strong>104/104 Voxel (3.11K pk!)</strong>.
      </div>

      <div class="badge-strip mono">
        <div class="b-tile bt-gold"><div class="b-v">10K PASS</div><div class="b-l">0 5XX · 0 RESTART</div></div>
        <div class="b-tile bt-gold"><div class="b-v">176 / 104</div><div class="b-l">OFF · LOW T=1 SLO</div></div>
        <div class="b-tile bt-ice"><div class="b-v">19.4K PF</div><div class="b-l">128.4 1M DEC (+36%)</div></div>
        <div class="b-tile bt-gold"><div class="b-v">3.11K VR</div><div class="b-l">104/104 · 81.7 BBEH</div></div>
      </div>
    </section>

  </main>

  <!-- FOOTER -->
  <footer class="footer">
    <div><strong>Bonelli Systems</strong> · Applied AI Engineering · <strong>bonellisystems.com</strong> · Standard: <strong>bonellisystems/openllms-bench</strong></div>
    <div class="mono">Pico v2 (ds41f-4xgx10-switchless · Wave 4 79a64c4 · Stock CUDA 13.0 nvcc) · 4K Retina Edition (3840×2160)</div>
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
