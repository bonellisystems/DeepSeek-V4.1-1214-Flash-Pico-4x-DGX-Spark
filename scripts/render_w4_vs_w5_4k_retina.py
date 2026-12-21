#!/usr/bin/env python3
"""Render the Bonelli Systems 4K Retina Comparison Card (1280x720 logical @ 3x = 3840x2160):
DeepSeek-V4.1-Flash-1214 Wave 4 (79a64c4) vs Wave 5 (5b4b673 / f02a091) on 4x NVIDIA DGX Spark.
Exact Bonelli Systems Monograph dual-comparison layout parity."""
import os
import shutil
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright

REPO = Path(__file__).resolve().parent.parent
HTML_PATH = REPO / "assets" / "ds1214-w4-vs-w5-4x-spark-4k-retina.html"
PNG_PATH = REPO / "assets" / "ds1214-w4-vs-w5-4x-spark-4k-retina.png"
ART_PATH = Path(os.environ["RETINA_ART_OUT"]) if os.environ.get("RETINA_ART_OUT") else None

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=1280, initial-scale=1.0" />
<title>Bonelli Systems — DeepSeek-V4.1-1214 Wave 4 vs Wave 5 (4× DGX Spark) 4K Retina Card</title>
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700;800&display=swap" rel="stylesheet" />
<style>
  :root {
    --bg: #020812;
    --card: #07101E;
    --card-2: #0B1628;
    --gold: #E7CA70;
    --gold-bright: #F4DD94;
    --gold-dim: rgba(231, 202, 112, 0.32);
    --gold-soft: rgba(231, 202, 112, 0.10);
    --ice: #6EC1E2;
    --ice-bright: #99D9F2;
    --ice-dim: rgba(110, 193, 226, 0.32);
    --ice-soft: rgba(110, 193, 226, 0.10);
    --ink: #F4F6F9;
    --ink-2: #C2CEDE;
    --ink-3: #8394AB;
    --rule: rgba(255, 255, 255, 0.12);
    --rule-gold: rgba(231, 202, 112, 0.42);
  }

  * { box-sizing: border-box; margin: 0; padding: 0; }

  html, body {
    width: 1280px;
    height: 720px;
    overflow: hidden;
    background:
      radial-gradient(680px 340px at 14% 0%, rgba(110, 193, 226, 0.12), transparent 62%),
      radial-gradient(660px 340px at 86% 100%, rgba(231, 202, 112, 0.11), transparent 62%),
      var(--bg);
    color: var(--ink);
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    -webkit-font-smoothing: antialiased;
  }

  .mono {
    font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
    font-variant-numeric: tabular-nums;
  }

  .wrap {
    width: 1280px;
    height: 720px;
    padding: 15px 20px 11px 20px;
    display: flex;
    flex-direction: column;
    gap: 9px;
  }

  /* HEADER */
  .hdr {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    padding-bottom: 8px;
    border-bottom: 1.5px solid var(--rule-gold);
  }

  .hdr-l {
    display: flex;
    align-items: center;
    gap: 12px;
    min-width: 0;
  }

  .brand-lockup {
    display: flex;
    align-items: center;
    gap: 9px;
    padding-right: 12px;
    border-right: 1px solid var(--rule);
    flex-shrink: 0;
  }

  .brand-txt {
    display: flex;
    flex-direction: column;
    line-height: 1;
  }
  .brand-name {
    font-size: 13px;
    font-weight: 800;
    letter-spacing: 0.22em;
    color: var(--ink);
  }
  .brand-sub {
    font-size: 7.5px;
    font-weight: 700;
    letter-spacing: 0.34em;
    color: var(--gold);
    margin-top: 3px;
  }

  .title-block {
    display: flex;
    flex-direction: column;
    gap: 3px;
    min-width: 0;
  }

  .title-row {
    display: flex;
    align-items: center;
    gap: 9px;
  }

  .hdr-title {
    font-size: 18.8px;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: var(--ink);
    white-space: nowrap;
  }
  .hdr-title .i { color: var(--ice-bright); }
  .hdr-title .g { color: var(--gold); }
  .hdr-title .m { color: var(--ink-3); font-weight: 600; font-size: 14px; margin: 0 2px; }

  .eng-pill {
    font-size: 9px;
    font-weight: 800;
    letter-spacing: 0.06em;
    padding: 3px 8px;
    border-radius: 999px;
    background: linear-gradient(90deg, var(--gold), var(--gold-bright));
    color: #020812;
    white-space: nowrap;
  }

  .hdr-sub {
    font-size: 9.6px;
    color: var(--ink-2);
    white-space: nowrap;
  }

  .hdr-pills {
    display: flex;
    gap: 7px;
    flex-shrink: 0;
  }

  .hpill {
    background: var(--card-2);
    border: 1px solid var(--rule);
    border-radius: 7px;
    padding: 4.5px 9px;
    text-align: right;
  }
  .hpill.gold { border-color: var(--gold-dim); background: rgba(231, 202, 112, 0.08); }
  .hpill.ice  { border-color: var(--ice-dim); background: rgba(110, 193, 226, 0.08); }

  .hpill-v {
    font-size: 11px;
    font-weight: 800;
    color: var(--ink);
    line-height: 1.15;
    white-space: nowrap;
  }
  .hpill.gold .hpill-v { color: var(--gold); }
  .hpill.ice  .hpill-v { color: var(--ice-bright); }
  .hpill-l {
    font-size: 7.5px;
    font-weight: 700;
    letter-spacing: 0.05em;
    color: var(--ink-3);
    margin-top: 2px;
    white-space: nowrap;
  }

  /* TOP 4 KPI STRIP */
  .kpi-row {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
  }

  .kpi {
    background: linear-gradient(180deg, rgba(11, 22, 40, 0.96), rgba(7, 16, 30, 0.96));
    border: 1px solid var(--rule);
    border-top: 2.5px solid var(--gold);
    border-radius: 9px;
    padding: 8px 11px 7px 11px;
    display: flex;
    flex-direction: column;
    gap: 3px;
    min-width: 0;
  }
  .kpi.ice { border-top-color: var(--ice); }

  .kpi-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 5px;
  }

  .kpi-title {
    font-size: 8.9px;
    font-weight: 800;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: var(--ink-2);
    white-space: nowrap;
  }

  .badge {
    font-size: 8.2px;
    font-weight: 800;
    letter-spacing: 0.03em;
    padding: 1.8px 5.5px;
    border-radius: 5px;
    background: var(--gold-soft);
    border: 1px solid var(--gold-dim);
    color: var(--gold);
    white-space: nowrap;
    flex-shrink: 0;
  }
  .kpi.ice .badge {
    background: var(--ice-soft);
    border-color: var(--ice-dim);
    color: var(--ice-bright);
  }

  .kpi-val {
    font-size: 24px;
    font-weight: 800;
    letter-spacing: -0.025em;
    line-height: 1.08;
    white-space: nowrap;
  }
  .v-ice  { color: var(--ice-bright); }
  .v-gold { color: var(--gold); }
  .v-vs   { font-size: 12.5px; font-weight: 600; color: var(--ink-3); margin: 0 3px; }
  .kpi-unit {
    font-size: 10.5px;
    font-weight: 700;
    color: var(--ink-2);
    letter-spacing: 0;
    margin-left: 4px;
  }

  .kpi-sub {
    font-size: 9.0px;
    color: var(--ink-2);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  /* 3-COLUMN BODY */
  .body-grid {
    flex: 1;
    display: grid;
    grid-template-columns: 1.06fr 1.15fr 0.96fr;
    gap: 11px;
    min-height: 0;
  }

  .panel {
    background: linear-gradient(180deg, rgba(8, 17, 32, 0.96), rgba(4, 11, 22, 0.98));
    border: 1px solid var(--rule);
    border-radius: 10px;
    padding: 10px 12px 9px 12px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    min-height: 0;
    min-width: 0;
  }

  .panel-hdr {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding-bottom: 5.5px;
    border-bottom: 1px solid var(--rule-gold);
    margin-bottom: 6px;
    gap: 6px;
  }

  .panel-title {
    font-size: 10.8px;
    font-weight: 800;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--ink);
    display: flex;
    align-items: center;
    gap: 6px;
    white-space: nowrap;
  }

  .dot-gold {
    width: 7px; height: 7px; border-radius: 50%;
    background: var(--gold); display: inline-block; flex-shrink: 0;
  }
  .dot-ice {
    width: 7px; height: 7px; border-radius: 50%;
    background: var(--ice); display: inline-block; flex-shrink: 0;
  }

  .panel-sub {
    font-size: 9.0px;
    font-weight: 600;
    color: var(--ink-3);
    white-space: nowrap;
  }

  /* COMPARISON TABLES (LEFT) */
  table.cmp {
    width: 100%;
    border-collapse: collapse;
    margin-bottom: 5px;
  }
  table.cmp th {
    font-size: 8.2px;
    font-weight: 800;
    letter-spacing: 0.06em;
    color: var(--ink-3);
    text-transform: uppercase;
    text-align: right;
    padding: 0 3.5px 3.5px 3.5px;
    border-bottom: 1px solid var(--rule);
    white-space: nowrap;
  }
  table.cmp th:first-child { text-align: left; padding-left: 2px; }
  table.cmp th.ci { color: var(--ice-bright); }
  table.cmp th.cg { color: var(--gold); }
  table.cmp td {
    font-size: 9.8px;
    font-weight: 600;
    text-align: right;
    padding: 4.1px 3.5px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.055);
    color: var(--ink-2);
    white-space: nowrap;
  }
  table.cmp td:first-child { text-align: left; padding-left: 2px; color: var(--ink); font-weight: 700; }
  table.cmp td.ci { color: var(--ice-bright); font-weight: 800; }
  table.cmp td.cg { color: var(--gold); font-weight: 800; }
  table.cmp td.rat { font-size: 9.2px; font-weight: 800; color: var(--ink); }
  table.cmp tr.row-hi-gold {
    background: rgba(231, 202, 112, 0.11);
  }
  table.cmp tr.row-hi-gold td { color: var(--ink); }
  table.cmp tr.row-hi-gold td.rat { color: var(--gold); }

  /* SUBSECTION LABELS */
  .sub-lbl {
    font-size: 8.6px;
    font-weight: 800;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--gold);
    margin: 4px 0 4px 0;
    display: flex;
    justify-content: space-between;
    align-items: center;
    white-space: nowrap;
  }
  .sub-lbl.ice { color: var(--ice-bright); }
  .sub-lbl span.mini { color: var(--ink-3); font-weight: 600; letter-spacing: 0.03em; text-transform: none; }

  /* SOLO C=1 DUAL 5-WORKLOADS */
  .solo-grid {
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 5px;
  }
  .solo-box {
    background: var(--card-2);
    border: 1px solid var(--rule);
    border-radius: 6px;
    padding: 4.5px 3px;
    text-align: center;
  }
  .solo-k { font-size: 8.2px; font-weight: 800; letter-spacing: 0.05em; color: var(--ink-3); }
  .solo-i { font-size: 11.8px; font-weight: 700; color: var(--ice-bright); line-height: 1.15; margin-top: 2px; }
  .solo-g { font-size: 13px; font-weight: 800; color: var(--gold); line-height: 1.15; margin-top: 1px; }
  .solo-r { font-size: 7.4px; font-weight: 700; color: var(--ink-3); margin-top: 2px; white-space: nowrap; }

  /* ROOFLINE STRIP (LEFT BOTTOM) */
  .roof-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 5.5px;
    margin-top: 5px;
  }
  .roof-box {
    background: var(--card-2);
    border: 1px solid var(--rule);
    border-radius: 6px;
    padding: 4.5px 6px;
  }
  .roof-box.ice  { border-color: var(--ice-dim); }
  .roof-box.gold { border-color: var(--gold-dim); }
  .roof-k { font-size: 7.5px; font-weight: 800; letter-spacing: 0.05em; color: var(--ink-3); white-space: nowrap; }
  .roof-v { font-size: 11.0px; font-weight: 800; color: var(--ink); margin-top: 1.5px; white-space: nowrap; }
  .roof-v .i { color: var(--ice-bright); }
  .roof-v .g { color: var(--gold); }
  .roof-s { font-size: 7.7px; color: var(--ink-2); margin-top: 1px; white-space: nowrap; }

  /* CENTER: PAIRED INTELLIGENCE BARS */
  .legend-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: var(--card-2);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 5px;
    padding: 3.5px 8px;
    margin-bottom: 5px;
    font-size: 8.3px;
    font-weight: 700;
    color: var(--ink-2);
  }
  .leg-item { display: flex; align-items: center; gap: 5px; white-space: nowrap; }
  .swatch-g { width: 11px; height: 5px; border-radius: 999px; background: linear-gradient(90deg, #C7A243, #F7E5A8); display: inline-block; }
  .swatch-i { width: 11px; height: 5px; border-radius: 999px; background: linear-gradient(90deg, #3B8FB5, #B4E6F9); display: inline-block; }

  .bars-wrap {
    display: flex;
    flex-direction: column;
    gap: 0;
    flex: 1;
    justify-content: space-between;
    padding: 4px 0 6px 0;
  }

  .dpbar {
    display: flex;
    flex-direction: column;
    gap: 2.5px;
  }
  .dpbar-hdr {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 5px;
  }
  .dpbar-l {
    display: flex;
    align-items: center;
    gap: 5.5px;
    min-width: 0;
  }
  .dpbar-name {
    font-size: 10.8px;
    font-weight: 700;
    color: var(--ink);
    white-space: nowrap;
  }
  .dtag {
    font-size: 7.8px;
    font-weight: 800;
    padding: 1px 5px;
    border-radius: 4px;
    background: var(--gold-soft);
    border: 1px solid var(--gold-dim);
    color: var(--gold);
    white-space: nowrap;
  }
  .dtag.tie {
    background: var(--ice-soft);
    border-color: var(--ice-dim);
    color: var(--ice-bright);
  }
  .dnote {
    font-size: 8.3px;
    color: var(--ink-3);
    white-space: nowrap;
  }
  .dpbar-r {
    display: flex;
    align-items: baseline;
    gap: 4.5px;
    flex-shrink: 0;
    white-space: nowrap;
  }
  .sc-g { font-size: 11.2px; font-weight: 800; color: var(--gold); }
  .sc-sep { font-size: 8.8px; color: var(--ink-3); }
  .sc-i { font-size: 10.8px; font-weight: 800; color: var(--ice-bright); }

  .dual-tracks {
    display: flex;
    flex-direction: column;
    gap: 2.5px;
  }
  .pbar-track {
    height: 5.5px;
    width: 100%;
    background: rgba(255, 255, 255, 0.08);
    border-radius: 999px;
    overflow: hidden;
  }
  .pbar-fill-gold {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #C7A243, #E7CA70, #F7E5A8);
  }
  .pbar-fill-ice {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #3B8FB5, #6EC1E2, #B4E6F9);
  }

  /* FRONTIER v2 CALLOUT STRIP */
  .v2-strip {
    background: linear-gradient(90deg, rgba(231,202,112,0.12), rgba(110,193,226,0.09));
    border: 1px solid var(--gold-dim);
    border-radius: 6px;
    padding: 5.5px 8px;
    font-size: 8.3px;
    font-weight: 600;
    color: var(--ink);
    line-height: 1.44;
    margin: 5px 0 6px 0;
    white-space: nowrap;
  }
  .v2-strip .vk { color: var(--gold); font-weight: 800; }
  .v2-strip .vi { color: var(--ice-bright); font-weight: 800; }

  /* MODE 4-TILE STRIP */
  .mode-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 5.5px;
  }
  .mode-box {
    background: var(--card-2);
    border: 1px solid var(--rule);
    border-radius: 6px;
    padding: 5px 4px;
    text-align: center;
  }
  .mode-box.gold { border-color: var(--gold-dim); }
  .mode-box.ice  { border-color: var(--ice-dim); }
  .mode-k { font-size: 7.8px; font-weight: 800; letter-spacing: 0.05em; color: var(--ink-3); white-space: nowrap; }
  .mode-v { font-size: 13.5px; font-weight: 800; color: var(--gold); margin: 1.5px 0; white-space: nowrap; }
  .mode-box.ice .mode-v { color: var(--ice-bright); }
  .mode-s { font-size: 7.6px; color: var(--ink-2); white-space: nowrap; }

  /* RIGHT: 2x2 VERDICT TILES */
  .win-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 6.5px;
    margin-bottom: 5.5px;
  }
  .win-box {
    background: var(--card-2);
    border: 1px solid var(--rule);
    border-left: 3px solid var(--gold);
    border-radius: 7px;
    padding: 6px 7px;
  }
  .win-box.ice { border-left-color: var(--ice); }
  .win-t { font-size: 7.9px; font-weight: 800; letter-spacing: 0.04em; color: var(--ink-2); white-space: nowrap; }
  .win-m { font-size: 12.2px; font-weight: 800; color: var(--gold); margin: 2px 0; white-space: nowrap; }
  .win-box.ice .win-m { color: var(--ice-bright); }
  .win-d { font-size: 8.1px; color: var(--ink-2); line-height: 1.28; }

  /* VERIFICATION & ARCHITECTURE TABLE (RIGHT) */
  .gate-list {
    display: flex;
    flex-direction: column;
    gap: 5px;
    margin-bottom: 6px;
  }
  .gate-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: var(--card-2);
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 5px;
    padding: 4.8px 7px;
    gap: 5px;
  }
  .gate-k { font-size: 8.8px; font-weight: 600; color: var(--ink-2); white-space: nowrap; }
  .gate-v { font-size: 8.4px; font-weight: 800; white-space: nowrap; }
  .gate-v .i { color: var(--ice-bright); }
  .gate-v .g { color: var(--gold); }
  .gate-v .s { color: var(--ink-3); font-weight: 600; margin: 0 2.5px; }

  .plat-note {
    font-size: 8.7px;
    color: var(--ink-2);
    line-height: 1.38;
    padding: 5.5px 8px;
    border-left: 2.5px solid var(--gold);
    background: rgba(231, 202, 112, 0.06);
    border-radius: 0 5px 5px 0;
    margin-bottom: 5.5px;
  }
  .plat-note .i { color: var(--ice-bright); font-weight: 800; }
  .plat-note .g { color: var(--gold); font-weight: 800; }

  /* BOTTOM 4 BADGES */
  .bot-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 5.5px;
  }
  .bbadge {
    background: var(--card-2);
    border: 1px solid var(--gold-dim);
    border-radius: 6px;
    padding: 5px 3px;
    text-align: center;
  }
  .bbadge.ice { border-color: var(--ice-dim); }
  .bb-v { font-size: 11.4px; font-weight: 800; color: var(--gold); white-space: nowrap; }
  .bbadge.ice .bb-v { color: var(--ice-bright); }
  .bb-l { font-size: 7.2px; font-weight: 700; color: var(--ink-2); margin-top: 1.5px; white-space: nowrap; }

  /* FOOTER */
  .ftr {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding-top: 4px;
    border-top: 1px solid var(--rule);
    font-size: 9.0px;
    color: var(--ink-3);
    white-space: nowrap;
  }
  .ftr strong { color: var(--ink-2); font-weight: 700; }
  .ftr .g { color: var(--gold); font-weight: 700; }
</style>
</head>
<body>
<div class="wrap">

  <!-- HEADER -->
  <header class="hdr">
    <div class="hdr-l">
      <div class="brand-lockup">
        <svg width="34" height="34" viewBox="0 0 64 64" fill="none">
          <polygon points="32,4 56,18 56,46 32,60 8,46 8,18" stroke="#E7CA70" stroke-width="3.6" fill="none"/>
          <polygon points="32,14 48,23 48,41 32,50 16,41 16,23" stroke="#E7CA70" stroke-width="2.6" fill="none"/>
          <polyline points="20,25 32,32 44,25" stroke="#E7CA70" stroke-width="2.8" fill="none"/>
          <line x1="32" y1="32" x2="32" y2="50" stroke="#E7CA70" stroke-width="2.8"/>
        </svg>
        <div class="brand-txt">
          <span class="brand-name">BONELLI</span>
          <span class="brand-sub">SYSTEMS</span>
        </div>
      </div>
      <div class="title-block">
        <div class="title-row">
          <div class="hdr-title"><span class="g">DEEPSEEK-V4.1-1214</span> <span class="m">·</span> <span class="i">WAVE 4</span> <span class="m">vs</span> <span class="g">WAVE 5</span></div>
          <span class="eng-pill mono">4× NVIDIA DGX SPARK</span>
        </div>
        <div class="hdr-sub">Same 4× GB10 Ring (512 GB · 400G CX-7) · Stock 1214 Checkpoint · Runtime MXFP4/OEA + Same-Commit Pure-FP8 Both Measured</div>
      </div>
    </div>
    <div class="hdr-pills mono">
      <div class="hpill ice">
        <div class="hpill-v">WAVE 4 · 79A64C4</div>
        <div class="hpill-l">PRIOR BASE · 658 KRN · 0 TMA</div>
      </div>
      <div class="hpill gold">
        <div class="hpill-v">WAVE 5 · 5B4B673</div>
        <div class="hpill-l">NEW CHAMP · 791 KRN · 27 TMA</div>
      </div>
      <div class="hpill">
        <div class="hpill-v">100% FRESH T2</div>
        <div class="hpill-l">BOTH 1,638 IQ · 10K CHAOS</div>
      </div>
    </div>
  </header>

  <!-- TOP 4 HEAD-TO-HEAD KPI CARDS -->
  <section class="kpi-row">
    <div class="kpi">
      <div class="kpi-top">
        <span class="kpi-title">PEAK AGGREGATE (C=224 OFF)</span>
        <span class="badge mono">+93.2 t/s · -54% p95</span>
      </div>
      <div class="kpi-val mono"><span class="v-ice">2,770</span><span class="v-vs">vs</span><span class="v-gold">2,863</span><span class="kpi-unit">t/s</span></div>
      <div class="kpi-sub">OFF 176 (.28→.22s) · T=1 1,585→1,608 · T=0 2,253</div>
    </div>
    <div class="kpi ice">
      <div class="kpi-top">
        <span class="kpi-title">COLD PREFILL &amp; 1M WARM</span>
        <span class="badge mono">+193 PK · 2.19× WARM</span>
      </div>
      <div class="kpi-val mono"><span class="v-ice">19.4K</span><span class="v-vs">vs</span><span class="v-gold">19.6K</span><span class="kpi-unit">t/s</span></div>
      <div class="kpi-sub">FP8 PF 11.7→12.6K (+8%) · 1M warm 149→68ms (2.19×)</div>
    </div>
    <div class="kpi">
      <div class="kpi-top">
        <span class="kpi-title">KL FIDELITY (SPEED &amp; FP8)</span>
        <span class="badge mono">-16% SPD · -18% FP8</span>
      </div>
      <div class="kpi-val mono"><span class="v-ice">.0130</span><span class="v-vs">vs</span><span class="v-gold">.0109</span><span class="kpi-unit">KL</span></div>
      <div class="kpi-sub">Match 36→49% (+12pp) · FP8 .0062→.0051 (3/8 exact)</div>
    </div>
    <div class="kpi">
      <div class="kpi-top">
        <span class="kpi-title">FRESH IQ v1 &amp; v2 (1,638)</span>
        <span class="badge mono">60/60 AIME · +44% T/S</span>
      </div>
      <div class="kpi-val mono"><span class="v-ice">92.04</span><span class="v-vs">vs</span><span class="v-gold">92.60</span><span class="kpi-unit">v1</span></div>
      <div class="kpi-sub">Frontier v2 89.00→89.04 ★ · Eval 427→615 t/s (+44%) · 0 leaks</div>
    </div>
  </section>

  <!-- 3-COLUMN BODY -->
  <main class="body-grid">

    <!-- LEFT COLUMN: SPEED, SLO & PREFILL DELTA -->
    <section class="panel">
      <div>
        <div class="panel-hdr">
          <div class="panel-title"><span class="dot-ice"></span> SPEED, SLO &amp; PREFILL DELTA</div>
          <span class="col-sub mono panel-sub">p95 &lt; 2s · &ge; 15/u</span>
        </div>

        <table class="cmp mono">
          <thead>
            <tr>
              <th>Concurrency / Mode</th>
              <th class="ci">W4 79a64c4</th>
              <th class="cg">W5 5b4b673</th>
              <th>Delta</th>
            </tr>
          </thead>
          <tbody>
            <tr><td>c=32 OFF (agg)</td><td class="ci">1,481.4</td><td class="cg">1,519.4</td><td class="rat">+38.0</td></tr>
            <tr><td>c=176 OFF SLO</td><td class="ci">2,686.6 (.28s)</td><td class="cg">2,678.8 (.22s)</td><td class="rat">-22% p95</td></tr>
            <tr class="row-hi-gold"><td>c=224 OFF Peak ★</td><td class="ci">2,769.6 (.49s)</td><td class="cg">2,862.8 (.23s)</td><td class="rat">+93.2</td></tr>
            <tr class="row-hi-gold"><td>c=104 low T=1 ★</td><td class="ci">1,585.2</td><td class="cg">1,608.1</td><td class="rat">+22.9</td></tr>
            <tr><td>c=224 low T=0 pk</td><td class="ci">2,170.5</td><td class="cg">2,253.3</td><td class="rat">+82.8</td></tr>
            <tr><td>FP8 c=224 OFF pk</td><td class="ci">2,433.4</td><td class="cg">2,482.4</td><td class="rat">+49.0</td></tr>
          </tbody>
        </table>

        <div class="sub-lbl ice">PREFILL LADDER (SPEED &amp; PURE-FP8) <span class="mini mono">tok/s · 4× Ring</span></div>
        <table class="cmp mono">
          <thead>
            <tr>
              <th>Context Depth</th>
              <th class="ci">W4 79a64c4</th>
              <th class="cg">W5 5b4b673</th>
              <th>Delta</th>
            </tr>
          </thead>
          <tbody>
            <tr><td>32K Cold PF</td><td class="ci">18,997</td><td class="cg">19,161</td><td class="rat">+164</td></tr>
            <tr class="row-hi-gold"><td>64K Peak PF ★</td><td class="ci">19,399</td><td class="cg">19,593</td><td class="rat">+193</td></tr>
            <tr><td>128K / 256K PF</td><td class="ci">19.2 / 19.0K</td><td class="cg">19.4 / 19.2K</td><td class="rat">+1.0%</td></tr>
            <tr><td>1M Cold PF (Spd)</td><td class="ci">17,371</td><td class="cg">17,336</td><td class="rat">-0.2%</td></tr>
            <tr class="row-hi-gold"><td>FP8 128K / 1M ★</td><td class="ci">11.6 / 10.9K</td><td class="cg">12.6 / 11.7K</td><td class="rat">+8.3%</td></tr>
          </tbody>
        </table>
      </div>

      <div>
        <div class="sub-lbl">SOLO C=1 (UNIFORM THINK OFF) <span class="mini mono">W4 Ice vs W5 Gold</span></div>
        <div class="solo-grid mono">
          <div class="solo-box"><div class="solo-k">PROSE</div><div class="solo-i">88.8</div><div class="solo-g">95.9</div><div class="solo-r">+8.0%</div></div>
          <div class="solo-box"><div class="solo-k">CHAT</div><div class="solo-i">112.9</div><div class="solo-g">111.3</div><div class="solo-r">-1.4%</div></div>
          <div class="solo-box"><div class="solo-k">CODE</div><div class="solo-i">144.1</div><div class="solo-g">155.6</div><div class="solo-r">+8.0%</div></div>
          <div class="solo-box"><div class="solo-k">AGENTIC</div><div class="solo-i">184.5</div><div class="solo-g">159.2</div><div class="solo-r">2.4× TTFT</div></div>
          <div class="solo-box"><div class="solo-k">JSON</div><div class="solo-i">173.8</div><div class="solo-g">160.4</div><div class="solo-r">-7.7%</div></div>
        </div>

        <div class="roof-grid mono">
          <div class="roof-box gold"><div class="roof-k">1M WARM TTFT</div><div class="roof-v"><span class="i">149</span> / <span class="g">68.3ms</span></div><div class="roof-s">2.19× faster · 15.3M eff</div></div>
          <div class="roof-box gold"><div class="roof-k">10K CHAOS WALL</div><div class="roof-v"><span class="i">42m</span> / <span class="g">18m52</span></div><div class="roof-s">2.23× faster · -64% ITL</div></div>
          <div class="roof-box ice"><div class="roof-k">CLUSTER POWER</div><div class="roof-v"><span class="i">211W</span> / <span class="g">187W</span></div><div class="roof-s">-24W · FE 71° / HP 64°C</div></div>
        </div>
      </div>
    </section>

    <!-- CENTER COLUMN: FRESH TIER-2 IQ SHOWDOWN (1,638) -->
    <section class="panel">
      <div>
        <div class="panel-hdr">
          <div class="panel-title"><span class="dot-gold"></span> FRESH TIER-2 IQ SHOWDOWN (1,638)</div>
          <span class="panel-sub mono">Pure d=1 · 0 Leaks</span>
        </div>

        <div class="legend-row mono">
          <span class="leg-item"><span class="swatch-g"></span> W5 (5b4b673) · 92.60 v1 / 89.04 v2</span>
          <span class="leg-item"><span class="swatch-i"></span> W4 (79a64c4) · 92.04 v1 / 89.00 v2</span>
        </div>
      </div>

      <div class="bars-wrap">
        <div class="dpbar">
          <div class="dpbar-hdr">
            <div class="dpbar-l"><span class="dpbar-name">AIME 25+26</span><span class="dtag mono">+1.7 pp</span><span class="dnote mono">60/60 PERFECT vs 59/60</span></div>
            <div class="dpbar-r mono"><span class="sc-g">100.00%</span><span class="sc-sep">vs</span><span class="sc-i">98.34%</span></div>
          </div>
          <div class="dual-tracks">
            <div class="pbar-track"><div class="pbar-fill-gold" style="width:100.00%;"></div></div>
            <div class="pbar-track"><div class="pbar-fill-ice" style="width:98.34%;"></div></div>
          </div>
        </div>

        <div class="dpbar">
          <div class="dpbar-hdr">
            <div class="dpbar-l"><span class="dpbar-name">APPS-Competition</span><span class="dtag mono">+6.7 pp</span><span class="dnote mono">26/30 vs 24/30</span></div>
            <div class="dpbar-r mono"><span class="sc-g">86.67%</span><span class="sc-sep">vs</span><span class="sc-i">80.00%</span></div>
          </div>
          <div class="dual-tracks">
            <div class="pbar-track"><div class="pbar-fill-gold" style="width:86.67%;"></div></div>
            <div class="pbar-track"><div class="pbar-fill-ice" style="width:80.00%;"></div></div>
          </div>
        </div>

        <div class="dpbar">
          <div class="dpbar-hdr">
            <div class="dpbar-l"><span class="dpbar-name">HumanEval-164</span><span class="dtag tie mono">-0.6 pp</span><span class="dnote mono">Fast: 99.39% tie</span></div>
            <div class="dpbar-r mono"><span class="sc-g">98.78%</span><span class="sc-sep">vs</span><span class="sc-i">99.39%</span></div>
          </div>
          <div class="dual-tracks">
            <div class="pbar-track"><div class="pbar-fill-gold" style="width:98.78%;"></div></div>
            <div class="pbar-track"><div class="pbar-fill-ice" style="width:99.39%;"></div></div>
          </div>
        </div>

        <div class="dpbar">
          <div class="dpbar-hdr">
            <div class="dpbar-l"><span class="dpbar-name">IFEval Strict</span><span class="dtag mono">+0.2 pp</span><span class="dnote mono">Full 200 · 0 cut</span></div>
            <div class="dpbar-r mono"><span class="sc-g">97.95%</span><span class="sc-sep">vs</span><span class="sc-i">97.74%</span></div>
          </div>
          <div class="dual-tracks">
            <div class="pbar-track"><div class="pbar-fill-gold" style="width:97.95%;"></div></div>
            <div class="pbar-track"><div class="pbar-fill-ice" style="width:97.74%;"></div></div>
          </div>
        </div>

        <div class="dpbar">
          <div class="dpbar-hdr">
            <div class="dpbar-l"><span class="dpbar-name">MMLU-Pro</span><span class="dtag mono">+0.5 pp</span><span class="dnote mono">179 vs 178 / 200</span></div>
            <div class="dpbar-r mono"><span class="sc-g">89.50%</span><span class="sc-sep">vs</span><span class="sc-i">89.00%</span></div>
          </div>
          <div class="dual-tracks">
            <div class="pbar-track"><div class="pbar-fill-gold" style="width:89.50%;"></div></div>
            <div class="pbar-track"><div class="pbar-fill-ice" style="width:89.00%;"></div></div>
          </div>
        </div>

        <div class="dpbar">
          <div class="dpbar-hdr">
            <div class="dpbar-l"><span class="dpbar-name">GPQA Diamond</span><span class="dtag tie mono">-1.0 pp</span><span class="dnote mono">180 vs 182 / 198</span></div>
            <div class="dpbar-r mono"><span class="sc-g">90.91%</span><span class="sc-sep">vs</span><span class="sc-i">91.92%</span></div>
          </div>
          <div class="dual-tracks">
            <div class="pbar-track"><div class="pbar-fill-gold" style="width:90.91%;"></div></div>
            <div class="pbar-track"><div class="pbar-fill-ice" style="width:91.92%;"></div></div>
          </div>
        </div>

        <div class="dpbar">
          <div class="dpbar-hdr">
            <div class="dpbar-l"><span class="dpbar-name">BFCL v3 Tools</span><span class="dtag tie mono">-3.5 pp</span><span class="dnote mono">216 vs 225 / 256</span></div>
            <div class="dpbar-r mono"><span class="sc-g">84.38%</span><span class="sc-sep">vs</span><span class="sc-i">87.89%</span></div>
          </div>
          <div class="dual-tracks">
            <div class="pbar-track"><div class="pbar-fill-gold" style="width:84.38%;"></div></div>
            <div class="pbar-track"><div class="pbar-fill-ice" style="width:87.89%;"></div></div>
          </div>
        </div>
      </div>

      <div>
        <div class="v2-strip mono">
          <div><span class="vk">FRONTIER v2 EXTRA (W5 vs W4):</span> BBEH <strong>80.0</strong> vs 82.2 · Live <strong>91.5</strong> vs 92.9 · MuSR 70.7 tie</div>
          <div><span class="vi">EVAL SPEED &amp; FAST GATE:</span> T2 Eval <strong>615.3</strong> vs 427.3 t/s (<strong>+44%!</strong>) · Fast <strong>88.81</strong> vs 88.75</div>
        </div>
        <div class="mode-grid mono">
          <div class="mode-box gold"><div class="mode-k">W5 IQ v1</div><div class="mode-v">92.60</div><div class="mode-s">+0.56 · &gt;FP8 ★</div></div>
          <div class="mode-box gold"><div class="mode-k">W5 IQ v2</div><div class="mode-v">89.04</div><div class="mode-s">+0.04 · 1,638 ★</div></div>
          <div class="mode-box ice"><div class="mode-k">W4 IQ v1</div><div class="mode-v">92.04</div><div class="mode-s">Prior W4 · 1,638</div></div>
          <div class="mode-box ice"><div class="mode-k">W4 IQ v2</div><div class="mode-v">89.00</div><div class="mode-s">Prior W4 · 1,638</div></div>
        </div>
      </div>
    </section>

    <!-- RIGHT COLUMN: WHAT CHANGED: W4 -> W5 -->
    <section class="panel">
      <div>
        <div class="panel-hdr">
          <div class="panel-title"><span class="dot-gold"></span> WHAT CHANGED: W4 → W5</div>
          <span class="panel-sub mono">4× Blackwell GB10</span>
        </div>

        <div class="win-grid">
          <div class="win-box">
            <div class="win-t">27 sm_121a TMA KERNELS</div>
            <div class="win-m mono">2,863 PK · 19.6K</div>
            <div class="win-d">0→27 TMA (2,113 bulk) + fused<br/>AR+mHC+H32 + KV L2PF</div>
          </div>
          <div class="win-box">
            <div class="win-t">FIDELITY &amp; 60/60 AIME</div>
            <div class="win-m mono">KL -16% · 92.60</div>
            <div class="win-d">H32 + MSE=2 + AWQ α=0 →<br/>48.5% match, FP8 .0051 KL</div>
          </div>
          <div class="win-box ice">
            <div class="win-t">BUG #17/#17B + CHAOS</div>
            <div class="win-m mono">2.23× · 0 VIOL</div>
            <div class="win-d">--no-tool-schema-grammar +<br/>opt-in StrictJF · 18m52 10K</div>
          </div>
          <div class="win-box">
            <div class="win-t">104W VOXEL QUALITY</div>
            <div class="win-m mono">83/104 RICH GL</div>
            <div class="win-d">+15 rich WebGL (68→83) &amp;<br/>+6 clean JS (91→97) @ 104W</div>
          </div>
        </div>

        <div class="sub-lbl">HEAD-TO-HEAD ARCHITECTURE &amp; PROOF</div>
        <div class="gate-list mono">
          <div class="gate-row"><span class="gate-k">Speed KL (exact · match)</span><span class="gate-v"><span class="i">.0130 (1/8·36%)</span><span class="s">→</span><span class="g">.0109 (2/8·49%)</span></span></div>
          <div class="gate-row"><span class="gate-k">Pure-FP8 KL (ALL 5 off)</span><span class="gate-v"><span class="i">.0062 (2/8·55%)</span><span class="s">→</span><span class="g">.0051 (3/8·51%)</span></span></div>
          <div class="gate-row"><span class="gate-k">SASS Kernels / TMA</span><span class="gate-v"><span class="i">658 / 0 TMA</span><span class="s">→</span><span class="g">791 / 27 TMA</span></span></div>
          <div class="gate-row"><span class="gate-k">10K Chaos (Wall · RPS)</span><span class="gate-v"><span class="i">42m04 · 3.96</span><span class="s">→</span><span class="g">18m52 · 8.84</span></span></div>
          <div class="gate-row"><span class="gate-k">Voxel 104W (GL · Clean)</span><span class="gate-v"><span class="i">68 GL · 91 cln</span><span class="s">→</span><span class="g">83 GL · 97 cln</span></span></div>
          <div class="gate-row"><span class="gate-k">Power · FE/HP Thermals</span><span class="gate-v"><span class="i">211W · 68°C</span><span class="s">→</span><span class="g">187W · 71/64°C</span></span></div>
        </div>
      </div>

      <div>
        <div class="plat-note">
          <span class="g">Wave 5 (5b4b673 / f02a091)</span> beats Wave 4 on peak agg (<strong>+93.2</strong>), prefill &amp; warm 1M (<strong>2.19×</strong>), Speed &amp; Pure-FP8 KL (<strong>-16% / -18%</strong>), fresh IQ v1/v2 &amp; <strong>60/60 AIME</strong>, <strong>104W Voxel GL (+15)</strong>, chaos speed (<strong>2.23×</strong>), and power (<strong>-24W</strong>). Same-binary Pure-FP8: <strong>.0051 KL</strong>.
        </div>
        <div class="bot-grid mono">
          <div class="bbadge"><div class="bb-v">+93 PK</div><div class="bb-l">2,863 vs 2,770</div></div>
          <div class="bbadge ice"><div class="bb-v">-16% KL</div><div class="bb-l">.0109 · FP8 .0051</div></div>
          <div class="bbadge"><div class="bb-v">60/60 A</div><div class="bb-l">92.60 vs 92.04</div></div>
          <div class="bbadge"><div class="bb-v">+15 GL</div><div class="bb-l">83 vs 68 @ 104W</div></div>
        </div>
      </div>
    </section>

  </main>

  <!-- FOOTER -->
  <footer class="ftr">
    <div><strong>Bonelli Systems</strong> · Applied AI Engineering · <strong>bonellisystems.com</strong> · Standard: <span class="g">bonellisystems/openllms-bench</span></div>
    <div class="mono">DeepSeek-V4.1-Flash-1214 Wave 4 (79a64c4) vs Wave 5 (5b4b673 / f02a091) · 4K Retina (3840×2160)</div>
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
